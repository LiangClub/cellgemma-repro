#!/usr/bin/env python3
"""mean-reversion 基线 vs decoder：谁在预测 pair 级 Δ？

对每个 pair（同一病人、同一细胞类型）：
  meanrev  : pred = -(pre - 同病人所有 pair 的平均 pre)
  model    : decoder 解码该 pair 的列表（task 7, sign_clamp）
  两者都在「该列表列出的基因」上算 Pearson vs 真 Δ（pert - pre）。

再算组合：pred = a·meanrev + b·model（a,b 由训练病人拟合，留出病人测试）。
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
from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402

SAMPLE_RE = re.compile(r"^gen_(.+)_s(\d+)\.txt$")


def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    z = np.load(a.pairs, allow_pickle=True)
    conds = [str(c) for c in z["conds"]]
    genes = np.asarray(z["genes"]).astype(str)
    pre = z["pre_pb"][:, 0, :].astype(np.float32)
    true = z["pert_pb"][:, 0, :].astype(np.float32) - pre
    gidx = {g: i for i, g in enumerate(genes)}
    pats = [c.split("__")[0] for c in conds]

    by_cond = {}
    for f in glob.glob(os.path.join(a.gen_dir, "gen_*_s*.txt")):
        mt = SAMPLE_RE.match(os.path.basename(f))
        if mt:
            by_cond.setdefault(mt.group(1), []).append(f)

    dec = Decoder.from_dir(a.decoder)
    rows = []
    for i, c in enumerate(conds):
        fl = sorted(by_cond.get(c, []))
        if not fl:
            continue
        with open(fl[0], encoding="utf-8", errors="replace") as fh:
            items = parse_gene_list(fh.read())[0]
        pairs = [(s, g) for s, g in items if g in gidx]
        if len(pairs) < 20:
            continue
        out = dec.reconstruct(pairs, gene_index=gidx, x_base=np.clip(pre[i], 0, None),
                              task_index=7, rank_scope="sign", sign_clamp=True)
        d_hat = np.asarray(out["delta"], dtype=float)
        same = [j for j in range(len(conds)) if pats[j] == pats[i] and j != i]
        mr = -(pre[i] - pre[same].mean(0)) if same else np.zeros_like(pre[i])
        gi = np.array([gidx[g] for _, g in pairs])
        r_m = pearson(d_hat[gi], true[i][gi])
        r_r = pearson(mr[gi], true[i][gi])
        rows.append({"cond": c, "patient": pats[i], "n": int(gi.size),
                     "r_model": r_m, "r_meanrev": r_r})

    ok = [r for r in rows if np.isfinite(r["r_model"]) and np.isfinite(r["r_meanrev"])]
    out = {
        "decoder": a.decoder,
        "n_pairs": len(ok),
        "r_model_mean": float(np.nanmean([r["r_model"] for r in ok])),
        "r_meanrev_mean": float(np.nanmean([r["r_meanrev"] for r in ok])),
        "model_wins": int(np.sum([r["r_model"] > r["r_meanrev"] for r in ok])),
    }
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"summary": out, "pairs": rows}, fh, indent=2, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
