#!/usr/bin/env python
"""Evaluate a custom (fine-tuned) decoder with fair baselines.

For each held-out condition:
  r_model      Pearson(decoded delta, true delta) on the top-K |true delta| genes
  r_prior_loo  same, but prediction = mean delta of the *other* conditions (drug-blind)
  r_shuffled   same, but true delta taken from another condition (structure control)
  sign_acc     sign agreement between decoded delta and true delta (non-zero preds)
  overlap100   overlap of top-100 |pred| and top-100 |true|

Usage:
  python code/scripts/eval_custom.py --pairs data/.../cohort_pairs.npz \
      --gen-dir projects/zuominglei/runs/gen_lora_ct \
      --decoder model/decoders_local/zuominglei/lora_brain_ho \
      --patients P12,P13,P16 --out projects/zuominglei/runs/eval_custom_lora_brain
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402


def pearson(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--patients", default="")
    ap.add_argument("--top-k", type=int, default=500)
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--x-base", default="control", choices=["control", "prior"],
                    help="prior = 论文 residual 模式：x_base=ctrl+Delta-bar，pred_delta = Delta-bar + delta_hat")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    z = np.load(args.pairs, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    conds = [c.decode() if isinstance(c, bytes) else str(c) for c in z["conds"]]
    pre = np.asarray(z["pre_pb"], np.float32)[:, 0, :]
    post = np.asarray(z["pert_pb"], np.float32)[:, 0, :]
    delta = (post - pre).astype(np.float64)  # (C, G)

    keep = [i for i, c in enumerate(conds) if not args.patients or c.split("__")[0] in set(args.patients.split(","))]
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    dec = Decoder.from_dir(args.decoder)

    rows = []
    for ci in keep:
        files = sorted(glob.glob(os.path.join(args.gen_dir, f"gen_{conds[ci]}_s*.txt")))
        if not files:
            continue
        items = []
        for f in files:
            got, _ = parse_gene_list(open(f, encoding="utf-8").read().replace("\n", " "))
            items.extend(got)
        if not items:
            continue
        td = delta[ci]
        order = np.argsort(-np.abs(td))[: args.top_k]
        mask = np.zeros_like(td, bool)
        mask[order] = True

        prior = (delta.sum(0) - td) / max(1, len(delta) - 1)
        xb = np.clip(pre[ci] + prior, 0, None) if args.x_base == "prior" else pre[ci]
        dhat = dec.reconstruct(items, g2i, xb, args.task_index, rank_scope="sign", sign_clamp=True)["delta"]
        pred = prior + dhat if args.x_base == "prior" else dhat
        other = (ci + 1) % len(delta)
        r_model = pearson(pred[mask], td[mask])
        r_prior = pearson(prior[mask], td[mask])
        r_shuf = pearson(pred[mask], delta[other][mask])
        both = mask & (pred != 0)
        sign_acc = float(np.mean(np.sign(pred[both]) == np.sign(td[both]))) if both.any() else float("nan")
        tp = set(np.argsort(-np.abs(pred))[:100].tolist())
        tt = set(order[:100].tolist())
        rows.append(dict(cond=conds[ci], r_model=r_model, r_prior_loo=r_prior, r_shuffled=r_shuf,
                         sign_acc=sign_acc, overlap100=len(tp & tt) / 100.0, n_listed=int(np.sum(pred != 0))))

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "per_pair.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    keys = ("r_model", "r_prior_loo", "r_shuffled", "sign_acc", "overlap100", "n_listed")
    summary = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
    summary["n_pairs"] = len(rows)
    summary["x_base"] = args.x_base
    wins = sum(1 for r in rows if r["r_model"] > r["r_prior_loo"])
    summary["wins_vs_prior"] = wins
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
