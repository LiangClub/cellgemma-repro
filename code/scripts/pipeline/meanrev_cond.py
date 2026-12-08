#!/usr/bin/env python3
"""条件级 mean-reversion 基线：先验 / 回均值 谁解释条件级 Δ。

条件级（病人×细胞类型）真 Δ = mean(post) - mean(pre)，用 `pseudobulk/celltype`
导出的 `pre`（这里用 micro_pairs 里同一条件所有 pair 的 pre 均值近似）。
两个免训练预测：
  prior    : 同病人留一条件 Δ 均值
  meanrev  : -(pre_cond - 同病人所有条件 pre 均值)
在全部基因 / top-5% |Δ| / 列出基因三种口径上算 Pearson。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    z = np.load(a.pairs, allow_pickle=True)
    conds = [str(c) for c in z["conds"]]
    pre = z["pre_pb"][:, 0, :].astype(np.float32)
    true = z["pert_pb"][:, 0, :].astype(np.float32) - pre
    pats = [c.split("__")[0] for c in conds]

    base = {}
    for i, c in enumerate(conds):
        base.setdefault(c.rsplit("__", 1)[0], []).append(i)

    rows = []
    for key, idx in base.items():
        if len(idx) < 2:
            continue
        pre_c = pre[idx].mean(0)
        true_c = true[idx].mean(0)
        p = pats[idx[0]]
        same = [j for j in range(len(conds)) if pats[j] == p and j not in idx]
        if not same:
            continue
        prior = true[same].mean(0)
        mr = -(pre_c - pre[same].mean(0))
        k = max(1, int(0.05 * len(true_c)))
        top = np.argsort(-np.abs(true_c))[:k]
        rows.append({
            "cond": key, "patient": p, "n_pairs": len(idx),
            "r_prior_all": pearson(prior, true_c), "r_mr_all": pearson(mr, true_c),
            "r_prior_top5": pearson(prior[top], true_c[top]), "r_mr_top5": pearson(mr[top], true_c[top]),
        })
    ok = [r for r in rows if np.isfinite(r["r_prior_all"])]
    out = {
        "n_conditions": len(ok),
        "r_prior_all": float(np.nanmean([r["r_prior_all"] for r in ok])),
        "r_mr_all": float(np.nanmean([r["r_mr_all"] for r in ok])),
        "r_prior_top5": float(np.nanmean([r["r_prior_top5"] for r in ok])),
        "r_mr_top5": float(np.nanmean([r["r_mr_top5"] for r in ok])),
        "prior_wins_all": int(np.sum([r["r_prior_all"] > r["r_mr_all"] for r in ok])),
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"summary": out, "rows": rows}, fh, indent=2, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
