
"""列表质量诊断：不经解码器、不受尺度影响，直接看生成列表的符号与名次。

用法：
  python code/scripts/pipeline/list_quality.py --pairs .../cohort_pairs_v2.npz \
      --gen-dir .../gen_cellline_queue --patients P12,P13,P16 --out .../list_quality.json
"""
import argparse, glob, json, os, sys
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402


CAP = [0]


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    pos = label == 1
    if pos.sum() == 0 or (~pos).sum() == 0:
        return 0.5
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def one_file(text: str, gi: dict, y: np.ndarray) -> dict:
    items, _ = parse_gene_list(text)
    cap = CAP[0]
    if cap:
        up = [g for s, g in items if s > 0][:cap]
        dn = [g for s, g in items if s < 0][:cap]
        items = [(1, g) for g in up] + [(-1, g) for g in dn]
    pos = [(gi[g.upper()], s) for s, g in items if g.upper() in gi]
    if not pos:
        return {}
    idx = np.array([p[0] for p in pos])
    sg = np.array([p[1] for p in pos], float)
    rank = np.zeros(len(pos), float)
    for s in (1, -1):
        k = 0
        for i, (_, ss) in enumerate(pos):
            if ss == s:
                k += 1
                rank[i] = k
    yv = y[idx]
    m = np.abs(yv) > 0
    out = {"n_listed": len(items)}
    out["sign_acc"] = float((np.sign(yv[m]) == sg[m]).mean()) if m.sum() else 0.0
    if m.sum() >= 10:
        rho = spearmanr(rank[m], np.abs(yv[m])).statistic
        out["spearman_abs"] = -float(rho) if np.isfinite(rho) else 0.0
    else:
        out["spearman_abs"] = 0.0
    true_top = set(np.argsort(-y)[:100].tolist())
    up = [j for j, s in pos if s > 0][:100]
    out["overlap100"] = len(set(up) & true_top) / 100.0
    out["auroc"] = auroc(sg / rank, (yv > 0).astype(int))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--patients", default="P12,P13,P16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=0, help="每侧最多保留多少条（按生成顺序）")
    args = ap.parse_args()
    CAP[0] = args.cap

    z = np.load(args.pairs, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    gi = {g.upper(): i for i, g in enumerate(genes)}
    delta = np.asarray(z["pert_pb"], float).reshape(len(z["conds"]), -1) - \
        np.asarray(z["pre_pb"], float).reshape(len(z["conds"]), -1)
    conds = [str(c) for c in z["conds"]]
    holdout = [p.strip() for p in args.patients.split(",") if p.strip()]

    rows = []
    for i, cond in enumerate(conds):
        if cond.split("__")[0] not in holdout:
            continue
        files = sorted(glob.glob(os.path.join(args.gen_dir, f"gen_{cond}_s*.txt")))
        per = [one_file(open(f, encoding="utf-8", errors="replace").read(), gi, delta[i])
               for f in files]
        per = [p for p in per if p]
        if not per:
            continue
        keys = ["n_listed", "sign_acc", "spearman_abs", "overlap100", "auroc"]
        row = {"condition": cond}
        row.update({k: float(np.mean([p.get(k, 0.0) for p in per])) for k in keys})
        rows.append(row)

    keys = ["n_listed", "sign_acc", "spearman_abs", "overlap100", "auroc"]
    out = {"n": len(rows), "cap": args.cap, "mean": {k: float(np.mean([r[k] for r in rows])) for k in keys},
           "per_condition": rows}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"n={out['n']} " + " ".join(f"{k}={v:.4f}" for k, v in out["mean"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
