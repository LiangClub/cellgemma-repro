
"""检索口径评估：把「全转录组 Pearson」换成「按分数取 top-K 命中真实变化基因」。

对每个留出条件，比较四种打分：
  prior      drug-blind 先验（其它病人同细胞类型均值）
  list       生成列表的 sign / sqrt(rank)
  decoder    训练后 decoder 的 delta_hat
  blend      0.5*prior + 0.5*normalized(decoder)

指标：
  - auroc_sign：预测「真 delta > 0」的 AUROC（只取 |真 delta| 在 top 5% 的基因）
  - auprc_sign：同上 AUPRC
  - p@K_up / r@K_up：top-K 上升命中真实 top-100 上升基因的精确率/召回（K=50,100,200）
  - 配对 bootstrap（1000 次）比较每一路 vs prior

用法：
  python code/scripts/pipeline/retrieval_eval.py --pairs ... --gen-dir ... --decoder ... \
      --patients P12,P13,P16 --out projects/zuominglei/runs/retrieval_cellline.json
"""
import argparse, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402


def auroc(score, label) -> float:
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    pos = label == 1
    if pos.sum() == 0 or (~pos).sum() == 0:
        return 0.5
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def auprc(score, label) -> float:
    order = np.argsort(-score)
    y = label[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    rec = tp / max(1, y.sum())
    # 阶梯积分
    ap, prev_r = 0.0, 0.0
    for p, r in zip(prec, rec):
        ap += p * (r - prev_r)
        prev_r = r
    return float(ap)


def list_score(items, g2i, n_genes, power=0.5):
    s = np.zeros(n_genes)
    for sign in (1, -1):
        grp = [g for ss, g in items if ss == sign]
        for r, g in enumerate(grp, 1):
            j = g2i.get(g.upper())
            if j is not None:
                s[j] = sign / (r ** power)
    sd = s.std()
    return s / sd if sd > 0 else s


def topk_hits(score, truth, k):
    top = np.argsort(-score)[:k]
    pos = set(np.argsort(-truth)[:100].tolist())
    return len([i for i in top if i in pos]) / k


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--patients", default="P12,P13,P16")
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--ks", default="50,100,200")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    z = np.load(args.pairs, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    pre = np.asarray(z["pre_pb"], float).reshape(len(z["conds"]), -1)
    delta = np.asarray(z["pert_pb"], float).reshape(len(z["conds"]), -1) - pre
    conds = [str(c) for c in z["conds"]]
    hold = set(p.strip() for p in args.patients.split(",") if p.strip())
    ks = [int(k) for k in args.ks.split(",")]
    dec = Decoder.from_dir(args.decoder)

    rows = []
    for ci, cond in enumerate(conds):
        if cond.split("__")[0] not in hold:
            continue
        files = sorted(glob.glob(os.path.join(args.gen_dir, f"gen_{cond}_s*.txt")))
        items = []
        for f in files:
            got, _ = parse_gene_list(open(f, encoding="utf-8", errors="replace").read())
            items.extend(got)
        if not items:
            continue
        td = delta[ci]
        prior = (delta.sum(0) - td) / max(1, len(delta) - 1)
        xb = np.clip(pre[ci] + prior, 0, None)
        dhat = dec.reconstruct(items, g2i, xb, args.task_index, rank_scope="sign", sign_clamp=True)["delta"]
        ls = list_score(items, g2i, len(genes))
        blend = 0.5 * prior / max(prior.std(), 1e-9) + 0.5 * dhat / max(dhat.std(), 1e-9)

        # 只在「真 delta 绝对值 top 5%」上算 sign 指标
        thr = np.quantile(np.abs(td), 0.95)
        sel = np.abs(td) >= thr
        label = (td[sel] > 0).astype(int)
        row = {"cond": cond, "n_listed": len(items)}
        for name, sc in (("prior", prior), ("list", ls), ("decoder", dhat), ("blend", blend)):
            row[f"auroc_{name}"] = auroc(sc[sel], label)
            row[f"auprc_{name}"] = auprc(sc[sel], label)
            for k in ks:
                row[f"p{k}_{name}"] = topk_hits(sc, td, k)
        rows.append(row)

    names = ["prior", "list", "decoder", "blend"]
    metrics = [f"auroc_{n}" for n in names] + [f"auprc_{n}" for n in names] + \
              [f"p{k}_{n}" for k in ks for n in names]
    mean = {m: float(np.mean([r[m] for r in rows])) for m in metrics}
    # 配对 bootstrap：vs prior
    rng = np.random.default_rng(0)
    boot = {}
    n = len(rows)
    for m in metrics:
        if m.endswith("_prior"):
            continue
        d = np.array([r[m] - r[m.replace(m.split("_")[-1], "prior")] for r in rows])
        sims = np.array([d[rng.integers(0, n, n)].mean() for _ in range(args.boot)])
        boot[m] = {"diff": float(d.mean()), "ci": [float(np.quantile(sims, 0.025)), float(np.quantile(sims, 0.975))],
                   "p_gt0": float((sims > 0).mean())}

    out = {"n": n, "ks": ks, "mean": mean, "boot_vs_prior": boot, "per_condition": rows}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for m in metrics:
        extra = ""
        if m in boot:
            b = boot[m]
            extra = f"  Δ={b['diff']:+.3f} CI[{b['ci'][0]:+.3f},{b['ci'][1]:+.3f}]"
        print(f"{m:16s} {mean[m]:.4f}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
