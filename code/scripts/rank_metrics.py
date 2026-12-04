#!/usr/bin/env python3
"""Ranking metrics: does the generated list beat the mean-shift prior at
recovering the responsive genes?

For each held-out perturbation we compare three rankings of |effect|:
  prior : |mean shift| (delta_cell)
  model : |sum of signed rank scores from the generated list|
  fused : z(prior) + z(model)

Metrics on the Wilcoxon DEG mask (positives) vs the rest:
  recall@100/@500, precision@100, AUROC.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code"))

from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402


def zscore(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else np.zeros_like(x)


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos = score[label]
    neg = score[~label]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(1, order.size + 1)
    return float((ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def load_targets(run: Path) -> list[dict]:
    out = []
    for f in sorted(run.glob("vectors_*.npz")):
        z = np.load(f, allow_pickle=True)
        rec = {k: z[k] for k in z.keys()}
        rec["target"] = f.stem.replace("vectors_", "")
        rec["gen"] = sorted(run.glob(f"gen_{rec['target']}_s*.txt"))
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--mask", default="wilcoxon_mask")
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run = Path(args.run)
    targets = load_targets(run)
    rows = []
    for rec in targets:
        genes = [str(g).upper() for g in rec["genes"]]
        index = {g: i for i, g in enumerate(genes)}
        score = np.zeros(len(genes), dtype=np.float64)
        for p in rec["gen"]:
            items, _invalid = parse_gene_list(p.read_text(encoding="utf-8", errors="replace"))
            up = [g for s, g in items if s > 0 and g in index]
            dn = [g for s, g in items if s < 0 and g in index]
            for lst, sgn in ((up, 1.0), (dn, -1.0)):
                n = len(lst)
                for r, g in enumerate(lst, start=1):
                    score[index[g]] += sgn * (1.0 / r) / max(1, len(rec["gen"]))
        prior = np.abs(rec["delta_cell"])
        label = rec[args.mask].astype(bool)
        fused = zscore(prior) + zscore(score)

        def recall_at(s: np.ndarray, k: int) -> float:
            idx = np.argsort(-s)[:k]
            return float(label[idx].mean()) if label.sum() else float("nan")

        rows.append({
            "target": rec["target"],
            "n_de": int(label.sum()),
            "prior_recall100": recall_at(prior, 100),
            "model_recall100": recall_at(score, 100),
            "fused_recall100": recall_at(fused, 100),
            "prior_recall500": recall_at(prior, 500),
            "model_recall500": recall_at(score, 500),
            "fused_recall500": recall_at(fused, 500),
            "prior_auroc": auroc(prior, label),
            "model_auroc": auroc(score, label),
            "fused_auroc": auroc(fused, label),
        })

    def mean(key: str) -> float:
        return float(np.nanmean([r[key] for r in rows]))

    summary = {
        "run": str(run),
        "n_targets": len(rows),
        "n_de_mean": mean("n_de"),
        "recall100": {k: mean(f"{k}_recall100") for k in ("prior", "model", "fused")},
        "recall500": {k: mean(f"{k}_recall500") for k in ("prior", "model", "fused")},
        "auroc": {k: mean(f"{k}_auroc") for k in ("prior", "model", "fused")},
        "rows": rows,
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    out = Path(args.out) if args.out else run / "rank_metrics.json"
    out.write_text(text, encoding="utf-8")
    print(text[:1600])
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
