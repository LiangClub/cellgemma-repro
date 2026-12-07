"""M-03': 用论文口径重生成「主实验列表」。

与 `gen_pairs_bulk.py` 的区别：
1. regime 用 `cellline`（Table M.3 实例口径），不是 `unconditioned`；
2. 先验 Δ̄ 可来自队列训练折病人，或官方 decoder 的 mean_delta_global.json；
3. 2048 token（旧列表 1024 token 有 52% 撞顶）。

用法（212 容器内）：
    python code/scripts/gen_pairs_prior.py \
        --npz data/curated/zuominglei/pairs/cohort_pairs_v2.npz \
        --out data/curated/zuominglei/pairs/gen_cellline_queue \
        --prior queue --samples 1 --max-new-tokens 2048 --batch 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cellgemma_qa import prompt as P

DRUG_TEXT = (
    "Drug name: tislelizumab + platinum-based chemotherapy\n"
    "Drug description: anti-PD-1 antibody combined with platinum doublet, "
    "given as neoadjuvant therapy at standard clinical dose.\n"
    "Cell name: patient-derived tumor\n"
    "Cell line description: primary tumor tissue from a treatment-naive "
    "patient with non-small cell lung cancer."
)


def load_delta(z, n: int) -> np.ndarray:
    if "delta" in z.files:
        return np.asarray(z["delta"], dtype=np.float32)
    if "pert_pb" in z.files and "pre_pb" in z.files:
        pert = np.asarray(z["pert_pb"], float).reshape(n, -1)
        pre = np.asarray(z["pre_pb"], float).reshape(n, -1)
        return (pert - pre).astype(np.float32)
    if "post_b" in z.files and "pre_b" in z.files:
        return (np.asarray(z["post_b"], float) - np.asarray(z["pre_b"], float)).astype(np.float32)
    raise KeyError(f"npz 里既没有 delta 也没有 pert_pb/post_b：{z.files}")


def load_prior(kind: str, genes: list[str], delta: np.ndarray,
               patients: list[str], holdout: set[str], decoders: Path) -> np.ndarray:
    if kind == "queue":
        keep = np.array([p not in holdout for p in patients])
        if not keep.any():
            raise ValueError("队列先验需要至少一个训练折病人")
        out = delta[keep].mean(axis=0)
        print(f"prior queue: mean over {int(keep.sum())} train-fold conditions")
        return out
    path = decoders / kind / "mean_delta_global.json"
    if not path.exists():
        raise FileNotFoundError(path)
    table = json.loads(path.read_text())
    out = np.zeros(len(genes), dtype=np.float32)
    hit = 0
    for i, g in enumerate(genes):
        v = table.get(g)
        if v is not None:
            out[i] = float(v)
            hit += 1
    print(f"prior {kind}: {hit}/{len(genes)} genes covered")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prior", default="queue")
    ap.add_argument("--decoders", default="model/decoders")
    ap.add_argument("--holdout", default="P12,P13,P16")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--k-source", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="model/weights")
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    conds = [str(c) for c in z["conds"]]
    pre_b = np.asarray(z["pre_pb"], dtype=np.float32).reshape(len(conds), -1)
    delta = load_delta(z, len(conds))
    patients = [c.split("__")[0] for c in conds]
    holdout = {p.strip() for p in args.holdout.split(",") if p.strip()}

    delta_bar = load_prior(args.prior, genes, delta, patients, holdout,
                           Path(args.decoders))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"prior_{args.prior}.npy", delta_bar)

    todo = [(i, c) for i, c in enumerate(conds)
            if not (out_dir / f"gen_{c}_s0.txt").exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(conds)} conditions, {len(todo)} to generate, prior={args.prior}",
          flush=True)
    if not todo:
        return 0

    from scripts.infer import generate_batch, load_model  # noqa: PLC0415
    tok, model = load_model(args.model, "auto")

    for start in range(0, len(todo), args.batch):
        part = todo[start:start + args.batch]
        prompts = []
        for i, _ in part:
            x_ctrl = pre_b[i]
            prior_expr = np.clip(x_ctrl + delta_bar, 0, None)
            prompts.append(P.build_prompt(DRUG_TEXT, genes, x_ctrl,
                                          prior_expr=prior_expr,
                                          regime="cellline",
                                          k_source=args.k_source))
        gens = generate_batch(tok, model, prompts, n_samples=args.samples,
                              max_new_tokens=args.max_new_tokens,
                              seed=0,
                              batch_size=len(prompts))
        if gens and isinstance(gens[0], str):
            gens = [[t] for t in gens]   # n_samples=1 时 generate_batch 返回扁平 list
        for (i, cond), texts in zip(part, gens):
            for k, text in enumerate(texts):
                (out_dir / f"gen_{cond}_s{k}.txt").write_text(text, encoding="utf-8")
        done = start + len(part)
        if done % 20 < args.batch:
            print(f"[{done}/{len(todo)}] {part[-1][1]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
