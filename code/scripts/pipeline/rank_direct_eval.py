
"""名次直读评估：不经 decoder，直接用生成列表的「名次」构造 delta。

对比三种名次权重 × 符号，与 decoder 解码、drug-blind 先验对比。

用法：
  python code/scripts/pipeline/rank_direct_eval.py --pairs data/curated/zuominglei/pairs/cohort_pairs_v2.npz \
      --gen-dir data/curated/zuominglei/pairs/gen_cellline_queue --patients P12,P13,P16 \
      --out projects/zuominglei/runs/rank_direct.json
"""
import argparse, glob, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402


def weights(kind: str, n_sign: int, rank: int) -> float:
    """rank 从 1 开始（同符号内）。"""
    if kind == "linear":
        return (n_sign - rank + 1) / max(n_sign, 1)
    if kind == "inv":
        return 1.0 / rank
    if kind == "flat":
        return 1.0
    if kind == "sqrt":
        return 1.0 / np.sqrt(rank)
    raise ValueError(kind)


def build_delta(text: str, gene_index: dict, kind: str) -> tuple[np.ndarray, int]:
    items, _ = parse_gene_list(text)
    # items: [(sign, gene)]，顺序即模型输出顺序
    up = [(s, g) for s, g in items if s > 0]
    dn = [(s, g) for s, g in items if s < 0]
    d = np.zeros(len(gene_index), dtype=np.float32)
    for s, grp in ((1, up), (-1, dn)):
        n = len(grp)
        for rank, (_, g) in enumerate(grp, start=1):
            j = gene_index.get(g.upper())
            if j is not None:
                d[j] = s * weights(kind, n, rank)
    return d, len(items)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--patients", default="P12,P13,P16")
    ap.add_argument("--kinds", default="linear,inv,sqrt,flat")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    z = np.load(args.pairs, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    gene_index = {g.upper(): i for i, g in enumerate(genes)}
    pre = np.asarray(z["pre_pb"], dtype=np.float64).reshape(len(z["conds"]), -1)
    pert = np.asarray(z["pert_pb"], dtype=np.float64).reshape(len(z["conds"]), -1)
    delta = pert - pre
    conds = [str(c) for c in z["conds"]]
    holdout = [p.strip() for p in args.patients.split(",") if p.strip()]
    idx = [i for i, c in enumerate(conds) if c.split("__")[0] in holdout]
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]

    rows = []
    for i in idx:
        cond = conds[i]
        files = sorted(glob.glob(os.path.join(args.gen_dir, f"gen_{cond}_s*.txt")))
        if not files:
            continue
        # 先验：其他病人同细胞类型条件的均值（drug-blind）
        ct = cond.split("__")[1] if "__" in cond else ""
        same_ct = [j for j, c in enumerate(conds)
                   if j != i and ct and c.split("__")[1] == ct and c.split("__")[0] not in holdout]
        prior = delta[same_ct].mean(axis=0) if same_ct else np.zeros_like(delta[i])
        y = delta[i]
        row = {"condition": cond, "n_prior": len(same_ct),
               "r_prior_loo": float(np.corrcoef(prior, y)[0, 1]) if np.std(prior) > 0 else 0.0}
        for kind in kinds:
            rs, sub = [], []
            for f in files:
                text = open(f, encoding="utf-8", errors="replace").read()
                d, n_listed = build_delta(text, gene_index, kind)
                if np.std(d) > 0:
                    rs.append(float(np.corrcoef(d, y)[0, 1]))
                    nz = d != 0
                    if nz.sum() >= 20:
                        sub.append(float(np.corrcoef(d[nz], y[nz])[0, 1]))
            row[f"r_{kind}"] = float(np.mean(rs)) if rs else 0.0
            row[f"rsub_{kind}"] = float(np.mean(sub)) if sub else 0.0
            row["n_listed"] = n_listed if rs else 0
        rows.append(row)

    out = {"n": len(rows),
           "mean": {k: float(np.mean([r[k] for r in rows])) for k in
                    ["r_prior_loo"] + [f"r_{k}" for k in kinds] + [f"rsub_{k}" for k in kinds]},
           "per_condition": rows}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"n={out['n']}  " + "  ".join(f"{k}={v:.4f}" for k, v in out["mean"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
