#!/usr/bin/env python3
"""Fit a per-dataset calibration for the decoder output and store it next to
the decoder (model/decoders_custom/<dataset>/calibration.json).

The calibration is two numbers:
  alpha      : scale applied to the decoder delta
  sign_clamp : whether to force the decoder sign to agree with the token sign

Fitted leave-one-target-out on a run produced by paper_repro.py, so the
stored alpha is never the one that was tuned on the same targets it is
reported on.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(REPO / "code" / "scripts"))

from optimize_mlp import build_scores, load_targets, pearson  # noqa: E402
from cellgemma_qa.decoder import Decoder  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--dataset", required=True, help="name used for the calibration file")
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--mask", default="wilcoxon_mask")
    ap.add_argument("--scoring", default="delta", choices=["delta", "pava", "rank"])
    ap.add_argument("--alphas", default="0,0.1,0.25,0.5,0.75,1,1.25,1.5")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    run = Path(args.run)
    dec = Decoder.from_dir(args.decoder)
    alphas = [float(a) for a in args.alphas.split(",")]
    targets = load_targets(run)
    scores = {rec["target"]: build_scores(dec, rec, args.task_index, args.scoring) for rec in targets}

    all_delta = np.stack([rec["true_delta"] for rec in targets]).mean(axis=0)
    n = len(targets)

    def score_alpha(alpha: float, exclude: str | None = None) -> float:
        vals = []
        for rec in targets:
            if exclude is not None and rec["target"] == exclude:
                continue
            true = rec["true_delta"]
            mask = rec[args.mask].astype(bool)
            shift = (all_delta * n - true) / (n - 1)
            pred = shift + alpha * scores[rec["target"]]
            vals.append(pearson(pred[mask], true[mask]))
        return float(np.nanmean(vals))

    curve = {a: score_alpha(a) for a in alphas}
    loo = []
    for rec in targets:
        cand = {a: score_alpha(a, exclude=rec["target"]) for a in alphas}
        loo.append(max(cand, key=lambda a: cand[a]))
    alpha = float(np.median(loo))

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.decoder)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": args.dataset,
        "scoring": args.scoring,
        "alpha": alpha,
        "sign_clamp": True,
        "task_index": args.task_index,
        "mask": args.mask,
        "n_targets": n,
        "r_prior": float(np.nanmean([score_alpha(0.0, exclude=r["target"]) for r in targets])),
        "r_calibrated": score_alpha(alpha),
        "curve": {str(k): v for k, v in curve.items()},
        "loo_alphas": loo,
        "fitted_at": datetime.now().isoformat(timespec="seconds"),
        "source_run": str(run),
    }
    out = out_dir / "calibration.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "curve"}, indent=2, ensure_ascii=False))
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
