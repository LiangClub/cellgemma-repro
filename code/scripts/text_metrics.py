#!/usr/bin/env python
"""Text-level metrics for generated gene lists vs true deltas.

For each condition with a generated list, compute:
  sign_acc   : fraction of true DE genes (|delta| >= de_thr) whose listed sign matches
  spearman   : Spearman between signed-rank score (list order) and true delta over DE genes
  coverage   : fraction of true DE genes that appear in the list at all
  hit100     : fraction of true top-100 |delta| genes in the list
and the same for a drug-blind prior baseline (mean delta of the *other* conditions).

Usage:
  python code/scripts/text_metrics.py --pairs data/curated/zuominglei/pairs/cohort_pairs.npz \
      --gen-dir projects/zuominglei/runs/gen_lora_ct --out projects/zuominglei/runs/text_lora_ct
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cellgemma_qa.metrics import pearson_delta  # noqa: E402


def parse_list(text: str) -> list[tuple[int, str]]:
    """Return [(sign, gene)] in order of appearance."""
    out = []
    for tok in text.replace("\n", " ").split():
        if len(tok) > 1 and tok[0] in "+-" and tok[1:].isalnum():
            out.append((1 if tok[0] == "+" else -1, tok[1:].upper()))
    return out


def score_vector(items, gene_index, n_genes):
    """Signed rank score: sign * (1 - (rank-1)/n) so earlier entries weigh more."""
    v = np.zeros(n_genes)
    seen = np.zeros(n_genes, dtype=bool)
    n = max(1, len(items))
    for i, (s, g) in enumerate(items):
        j = gene_index.get(g)
        if j is None or seen[j]:
            continue
        seen[j] = True
        v[j] = s * (1.0 - i / n)
    return v


def spearman(a, b):
    from scipy.stats import spearmanr
    if len(a) < 5 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--de-thr", type=float, default=0.05)
    ap.add_argument("--top-k", type=int, default=100)
    args = ap.parse_args()

    z = np.load(args.pairs, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    conds = [c.decode() if isinstance(c, bytes) else str(c) for c in z["conds"]]
    if "delta" in z:
        delta = np.asarray(z["delta"], dtype=np.float64)          # (G, C)
    else:  # cohort_pairs.npz layout: pert_pb/pre_pb are (C, 1, G)
        delta = (np.asarray(z["pert_pb"], dtype=np.float64)[:, 0, :]
                 - np.asarray(z["pre_pb"], dtype=np.float64)[:, 0, :]).T
    gene_index = {g.upper(): i for i, g in enumerate(genes)}
    n_genes = len(genes)

    files = {}
    for f in glob.glob(os.path.join(args.gen_dir, "gen_*.txt")):
        m = re.match(r"gen_(.+)_s\d+\.txt$", os.path.basename(f))
        if m:
            files.setdefault(m.group(1), []).append(f)

    rows = []
    for ci, cond in enumerate(conds):
        fs = files.get(cond, [])
        if not fs:
            continue
        items = []
        for f in sorted(fs):
            items.extend(parse_list(open(f, encoding="utf-8", errors="replace").read()))
        td = delta[:, ci]
        de = np.where(np.abs(td) >= args.de_thr)[0]
        top = np.argsort(-np.abs(td))[: args.top_k]
        listed = {g for _, g in items}
        listed_idx = {gene_index[g] for g in listed if g in gene_index}

        # model score
        mv = score_vector(items, gene_index, n_genes)
        # prior: mean delta of other conditions (leave-one-out)
        prior = (delta.sum(axis=1) - td) / max(1, delta.shape[1] - 1)
        def _metrics(score):
            if len(de) < 10:
                return dict(sign_acc=float("nan"), spearman=float("nan"))
            s = score[de]
            t = td[de]
            m = s != 0
            sign_acc = float(np.mean(np.sign(s[m]) == np.sign(t[m]))) if m.sum() else float("nan")
            return dict(sign_acc=sign_acc, spearman=spearman(s[m], t[m]))

        mm = _metrics(mv)
        pm = _metrics(prior)
        rows.append(
            dict(
                cond=cond,
                n_listed=len(items),
                coverage=float(len(listed_idx & set(de.tolist())) / max(1, len(de))),
                hit100=float(len(listed_idx & set(top.tolist())) / max(1, len(top))),
                model_sign_acc=mm["sign_acc"],
                prior_sign_acc=pm["sign_acc"],
                model_spearman=mm["spearman"],
                prior_spearman=pm["spearman"],
            )
        )

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "metrics.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def agg(key):
        vals = [r[key] for r in rows if not np.isnan(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    summary = dict(
        n_conditions=len(rows),
        model_sign_acc=agg("model_sign_acc"),
        prior_sign_acc=agg("prior_sign_acc"),
        model_spearman=agg("model_spearman"),
        prior_spearman=agg("prior_spearman"),
        coverage=agg("coverage"),
        hit100=agg("hit100"),
        n_listed_mean=agg("n_listed"),
    )
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
