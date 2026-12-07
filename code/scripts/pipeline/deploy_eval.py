
"""部署式评估：按病人 7:3 切分 → 训练 decoder → 只对测试病人评估。

用法（容器内）：
  python code/scripts/pipeline/deploy_eval.py --pairs data/curated/zuominglei/pairs/cohort_pairs_v2.npz \
      --gen-dir data/curated/zuominglei/pairs/gen_cellline_queue --holdout-frac 0.3 --seed 0 \
      --out projects/zuominglei/runs/deploy_eval_celltype
"""
from __future__ import annotations
import argparse, glob, json, os, re, subprocess, sys
import numpy as np
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from cellgemma_qa import decoder as dec  # noqa: E402


def regenerate_and_eval(args, z, genes, conds, pre, pert, patients, test_p, gi, dec_dir):
    """测试集完整重跑：用零样本/微调后的 CellGemma 对测试条件重新生成列表。"""
    import time
    from scripts import infer
    from cellgemma_qa import prompt as P
    out_gen = os.path.join(args.out, "gen_test")
    os.makedirs(out_gen, exist_ok=True)
    idx = [i for i, c in enumerate(conds) if c.split("__")[0] in test_p]
    print(f"[gen] regenerating {len(idx)} test conditions x {args.samples} samples")
    tok, model = infer.load_model("model/weights", "auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        print("[gen] adapter:", args.adapter)
    DRUG = "chemotherapy + tislelizumab"
    CELL = ("Patient-derived tumor tissue; pre-treatment single-cell RNA-seq; "
            "standard clinical dose of chemotherapy plus tislelizumab.")
    prompts = []
    for i in idx:
        txt = P.build_drug_text(DRUG, None, "clinical standard dose", None, "patient tissue", CELL)
        prompts.append(P.build_prompt(txt, genes, pre[i], prior_expr=None, regime="unconditioned", k_source=1000))
    t0 = time.time()
    outs = infer.generate_batch(tok, model, prompts, args.samples, 1024, 0, batch_size=min(4, len(prompts)))
    for j, i in enumerate(idx):
        for k in range(args.samples):
            with open(os.path.join(out_gen, f"gen_{conds[i]}_s{k}.txt"), "w", encoding="utf-8") as fh:
                fh.write(outs[j * args.samples + k].replace(" ", "\n") + "\n")
    print(f"[gen] done in {time.time()-t0:.0f}s -> {out_gen}")
    return out_gen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--holdout-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--min-delta", type=float, default=0.0)
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=0, help=">0: regenerate test lists then decode")
    ap.add_argument("--adapter", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    z = np.load(args.pairs, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    conds = [str(c) for c in z["conds"]]
    pre = np.asarray(z["pre_pb"], float)[:, 0, :]
    pert = np.asarray(z["pert_pb"], float)[:, 0, :]
    gi = {g.upper(): i for i, g in enumerate(genes)}
    patients = sorted({c.split("__")[0] for c in conds})
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(patients))
    n_test = max(1, int(round(len(patients) * args.holdout_frac)))
    test_p = sorted({patients[i] for i in order[:n_test]})
    train_p = [p for p in patients if p not in test_p]
    print(f"[split] train {len(train_p)} / test {len(test_p)} patients; test={test_p}")

    # 训练（子进程调用 train_decoder.py，保证与线上一致）
    train_npz = os.path.join(args.out, "train_only.npz")
    keep_tr = [i for i, c in enumerate(conds) if c.split("__")[0] in train_p]
    np.savez_compressed(train_npz, genes=np.array(genes),
        conds=np.array([conds[i] for i in keep_tr]),
        pre_pb=pre[keep_tr][:, None, :], pert_pb=pert[keep_tr][:, None, :],
        matrix=np.asarray(z["ctrl_pb"], float) if "ctrl_pb" in z.files else pre[keep_tr].T,
        x_ctrl=np.asarray(z["x_ctrl"], float))
    dec_dir = os.path.join(args.out, "decoder")
    cmd = [sys.executable, "code/scripts/train_decoder.py", "--pseudobulk", train_npz,
           "--outputs", args.gen_dir, "--out", dec_dir, "--updates", str(args.updates),
           "--batch", str(args.batch), "--task-index", "7", "--x-base", "prior"]
    if args.min_delta: cmd += ["--min-delta", str(args.min_delta)]
    if args.cap: cmd += ["--cap", str(args.cap)]
    print("[train]", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-800:], r.stderr[-400:])

    gen_dir_eval = args.gen_dir
    if args.samples > 0:
        gen_dir_eval = regenerate_and_eval(args, z, genes, conds, pre, pert, patients, test_p, gi, dec_dir)
    deco = dec.Decoder.from_dir(dec_dir) if os.path.isdir(dec_dir) else None
    if deco is None:
        print("[err] decoder not produced"); return 1

    # 测试病人：列表 → 解码 → 与真 delta 比
    prior = np.mean([pert[i] - pre[i] for i, c in enumerate(conds) if c.split("__")[0] in train_p], 0)
    rows = []
    for i, c in enumerate(conds):
        p = c.split("__")[0]
        if p not in test_p: continue
        files = sorted(glob.glob(os.path.join(gen_dir_eval, f"gen_{c}_s*.txt")))
        if not files: continue
        toks = open(files[0], encoding="utf-8").read().replace("\n", " ").split()
        items = [(1 if t[0] == "+" else -1, t[1:].upper()) for t in toks if t[:1] in "+-" and len(t) > 1]
        items = [(s, g) for s, g in items if g in gi]
        if len(items) < 20: continue
        res = deco.reconstruct(items, gi, x_base=pre[i], task_index=7, rank_scope="sign")
        delta = res["delta"]
        truth = pert[i] - pre[i]
        mask = np.abs(truth) > np.percentile(np.abs(truth), 95)
        def r(a, b, m):
            if a[m].std() < 1e-9 or b[m].std() < 1e-9: return float("nan")
            return float(np.corrcoef(a[m], b[m])[0, 1])
        rows.append({"cond": c, "n_listed": len(items),
                     "r_model": r(delta, truth, mask), "r_prior": r(prior, truth, mask)})
    agg = {k: float(np.nanmean([x[k] for x in rows if x[k] == x[k]])) for k in ("r_model", "r_prior", "n_listed")}
    out = {"split": {"train": train_p, "test": test_p},
           "holdout_frac": args.holdout_frac, "updates": args.updates,
           "n_cond": len(rows), **agg}
    print(json.dumps({k: v for k, v in out.items() if k != "split"}, indent=1))
    json.dump({"summary": out, "rows": rows}, open(os.path.join(args.out, "deploy_eval.json"), "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
