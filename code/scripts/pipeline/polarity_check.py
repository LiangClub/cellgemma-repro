#!/usr/bin/env python3
"""极性体检：列表符号 vs 条件级真 delta（不是 pair 级噪声）。

对每个条件（P__celltype），把该条件下所有 pair 的 (pert-pre) 平均成条件级 delta，
然后统计：
  * 列表 `+GENE` 的 delta 均值、`-GENE` 的 delta 均值；
  * sign_acc（原来符号）/ sign_acc_flip（取反后）；
  * Spearman(带符号名次, delta) 与取反后。
输出汇总 JSON，用于判断「模型的 +/- 是否与真实变化方向相反」。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402

SAMPLE_RE = re.compile(r"^gen_(.+)_s(\d+)\.txt$")


def spearman(a, b):
    if a.size < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    z = np.load(a.pairs, allow_pickle=True)
    conds = [str(c) for c in z["conds"]]
    genes = np.asarray(z["genes"]).astype(str)
    pre = z["pre_pb"][:, 0, :].astype(np.float32)
    delta = z["pert_pb"][:, 0, :].astype(np.float32) - pre
    gidx = {g: i for i, g in enumerate(genes)}

    # 条件级 delta：同一 P__celltype 平均
    base = {}
    for i, c in enumerate(conds):
        key = c.rsplit("__", 1)[0] if c.count("__") >= 2 else c
        base.setdefault(key, []).append(i)
    cond_true = {k: delta[v].mean(0) for k, v in base.items()}

    by_cond = {}
    for f in glob.glob(os.path.join(a.gen_dir, "gen_*_s*.txt")):
        mt = SAMPLE_RE.match(os.path.basename(f))
        if mt:
            by_cond.setdefault(mt.group(1), []).append(f)

    acc_p, acc_n, flip_p, flip_n = [], [], [], []
    up_mean, dn_mean, rhos = [], [], []
    for c in conds:
        fl = sorted(by_cond.get(c, []))
        if not fl:
            continue
        key = c.rsplit("__", 1)[0] if c.count("__") >= 2 else c
        t = cond_true.get(key)
        if t is None:
            continue
        with open(fl[0], encoding="utf-8", errors="replace") as fh:
            items = parse_gene_list(fh.read())[0]
        ranks, vals = [], []
        for k, (s, g) in enumerate(items):
            gi = gidx.get(g)
            if gi is None or t[gi] == 0:
                continue
            ok = (t[gi] > 0) == (s > 0)
            acc_p.append(ok); acc_n.append(~ok)
            flip_p.append(not ok); flip_n.append(ok)
            vals.append(float(t[gi]))
            ranks.append((k + 1) * (1 if s > 0 else -1))
            if s > 0:
                up_mean.append(float(t[gi]))
            else:
                dn_mean.append(float(t[gi]))
        if len(vals) > 5:
            rhos.append(spearman(np.array(ranks), np.array(vals)))

    out = {
        "n_conditions": len(rhos),
        "n_genes": len(acc_p),
        "sign_acc": float(np.mean(acc_p)) if acc_p else None,
        "sign_acc_flip": float(np.mean(flip_p)) if flip_p else None,
        "plus_genes_mean_delta": float(np.mean(up_mean)) if up_mean else None,
        "minus_genes_mean_delta": float(np.mean(dn_mean)) if dn_mean else None,
        "spearman_signed_rank": float(np.nanmean(rhos)) if rhos else None,
        "spearman_flip": float(-np.nanmean(rhos)) if rhos else None,
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
