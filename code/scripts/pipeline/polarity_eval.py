#!/usr/bin/env python3
"""极性对齐评估：官方 decoder 直接吃我们的列表，比较「原样」与「符号取反」。

背景：`polarity_check.py` 发现我们的列表 `+GENE` 条件级 Δ 均值 −0.0009、`-GENE` +0.0143，
Spearman(带符号名次, Δ) = −0.025 → 轻微系统性反转。若官方 decoder 是在「+ = 上调」
的约定上训练的，那么把我们的符号取反再喂它应当更好。

对每个 (decoder, flip) 组合：
  * 逐条件解码（M=3 的 s0/s1/s2 分别解码后取均值）；
  * 在该条件「列出的基因」上算 Pearson(δ̂, 条件级真 Δ)；
  * 另在「条件级 |Δ| top 5%」基因上算 Pearson（不依赖列表覆盖面）。
输出按 decoder × flip 的汇总与逐条件明细。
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
    if m.sum() < 3 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--decoders", required=True, help="逗号分隔的 decoder 目录")
    ap.add_argument("--conds", default="")
    ap.add_argument("--patients", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    z = np.load(a.pairs, allow_pickle=True)
    conds = [str(c) for c in z["conds"]]
    genes = np.asarray(z["genes"]).astype(str)
    pre = z["pre_pb"][:, 0, :].astype(np.float32)
    true = z["pert_pb"][:, 0, :].astype(np.float32) - pre
    gidx = {g: i for i, g in enumerate(genes)}

    base = {}
    for i, c in enumerate(conds):
        base.setdefault(c.rsplit("__", 1)[0], []).append(i)
    cond_true = {k: true[v].mean(0) for k, v in base.items()}
    cond_pre = {k: pre[v].mean(0) for k, v in base.items()}

    by_cond = {}
    for f in glob.glob(os.path.join(a.gen_dir, "gen_*_s*.txt")):
        mt = SAMPLE_RE.match(os.path.basename(f))
        if mt:
            by_cond.setdefault(mt.group(1), []).append(f)

    pats = set(a.patients.split(",")) if a.patients else set()
    want = [c for c in conds if (not pats or c.split("__")[0] in pats)]
    dec_paths = a.decoders.split(",")
    res = {}
    for dp in dec_paths:
        try:
            dec = Decoder.from_dir(dp)
        except Exception as exc:  # noqa: BLE001
            res[dp] = {"error": str(exc)}
            continue
        for flip in (False, True):
            per_all, per_top = [], []
            for c in sorted(want):
                fl = sorted(by_cond.get(c, []))
                if not fl:
                    continue
                key = c.rsplit("__", 1)[0] if c.count("__") >= 2 else c
                t = cond_true.get(key)
                if t is None:
                    continue
                ds, listed = [], set()
                for f in fl:
                    with open(f, encoding="utf-8", errors="replace") as fh:
                        items = parse_gene_list(fh.read())[0]
                    if flip:
                        items = [(-s, g) for s, g in items]
                    pairs = [(s, g) for s, g in items if g in gidx]
                    listed.update(g for _, g in pairs)
                    out = dec.reconstruct(
                        pairs, gene_index=gidx, x_base=np.clip(cond_pre[key], 0, None),
                        task_index=7, rank_scope="sign", sign_clamp=True,
                    )
                    ds.append(np.asarray(out["delta"], dtype=float))
                if not ds:
                    continue
                d_hat = np.mean(ds, axis=0)
                li = np.array([gidx[g] for g in sorted(listed)])
                per_all.append(pearson(d_hat[li], t[li]) if li.size > 5 else np.nan)
                k = max(1, int(0.05 * len(t)))
                top = np.argsort(-np.abs(t))[:k]
                per_top.append(pearson(d_hat[top], t[top]))
            tag = "flip" if flip else "raw"
            res[f"{os.path.basename(dp)}/{tag}"] = {
                "r_listed": float(np.nanmean(per_all)) if per_all else None,
                "r_top5": float(np.nanmean(per_top)) if per_top else None,
                "n_conds": len(per_all),
            }
            print(f"{os.path.basename(dp)} {tag}: r_listed {res[f'{os.path.basename(dp)}/{tag}']['r_listed']}, "
                  f"r_top5 {res[f'{os.path.basename(dp)}/{tag}']['r_top5']}", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
