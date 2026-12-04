#!/usr/bin/env python3
"""Score and calibrate CellGemma output against a mean-shift baseline.

Three scoring modes, all fitted leave-one-target-out:

  delta : decoder output (sign-clamped), delta' = alpha * delta
  pava  : decoder output, magnitude made monotone in rank (PAVA), then clamped
  rank  : no decoder; score = sign * w(rank), w = 1/rank (or linear)

Usage:
  python code/scripts/optimize_mlp.py --run runs/<ts> --decoder model/decoders/norman
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code"))

from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def pava_nonincreasing(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Isotonic regression with decreasing constraint (pool adjacent violators)."""
    y = y.astype(np.float64).copy()
    w = w.astype(np.float64).copy()
    vals: list[float] = []
    weights: list[float] = []
    counts: list[int] = []
    for yi, wi in zip(y, w):
        vals.append(float(yi))
        weights.append(float(wi))
        counts.append(1)
        while len(vals) > 1 and vals[-2] < vals[-1]:
            v2, w2, c2 = vals.pop(), weights.pop(), counts.pop()
            v1, w1, c1 = vals.pop(), weights.pop(), counts.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            weights.append(w1 + w2)
            counts.append(c1 + c2)
    out: list[float] = []
    for v, c in zip(vals, counts):
        out.extend([v] * c)
    return np.asarray(out, dtype=np.float64)


def load_targets(run: Path) -> list[dict]:
    out = []
    for f in sorted(run.glob("vectors_*.npz")):
        z = np.load(f, allow_pickle=True)
        rec = {k: z[k] for k in z.keys()}
        rec["target"] = f.stem.replace("vectors_", "")
        rec["gen"] = sorted(run.glob(f"gen_{rec['target']}_s*.txt"))
        out.append(rec)
    return out


def parse_items(path: Path, index: dict[str, int]) -> list[tuple[int, str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    items, _invalid = parse_gene_list(text)
    return [(s, g) for s, g in items if g in index]


def build_scores(dec: Decoder, rec: dict, task_index: int, kind: str) -> np.ndarray:
    genes = [str(g).upper() for g in rec["genes"]]
    index = {g: i for i, g in enumerate(genes)}
    xb = np.asarray(rec["x_base"] if "x_base" in rec else rec["x_ctrl"], dtype=np.float32)
    acc = np.zeros(len(genes), dtype=np.float64)
    cnt = np.zeros(len(genes), dtype=np.float64)

    for p in rec["gen"]:
        items = parse_items(p, index)
        if not items:
            continue
        if kind == "rank":
            # within-sign 1-based rank from generation order
            up = [g for s, g in items if s > 0]
            dn = [g for s, g in items if s < 0]
            score = np.zeros(len(genes), dtype=np.float64)
            for lst, sgn in ((up, 1.0), (dn, -1.0)):
                n = len(lst)
                for r, g in enumerate(lst, start=1):
                    score[index[g]] = sgn * (1.0 / r)
        else:
            delta = dec.reconstruct(items, index, xb, task_index,
                                    rank_scope="sign", sign_clamp=True)["delta"]
            score = delta.astype(np.float64)
            if kind == "pava":
                up = [g for s, g in items if s > 0]
                dn = [g for s, g in items if s < 0]
                for lst in (up, dn):
                    if not lst:
                        continue
                    idx = np.asarray([index[g] for g in lst])
                    mag = np.abs(score[idx])
                    mono = pava_nonincreasing(mag, np.ones_like(mag))
                    sign = np.sign(score[idx])
                    sign[sign == 0] = 1.0
                    score[idx] = sign * mono
        for _s, g in items:
            acc[index[g]] += score[index[g]]
            cnt[index[g]] += 1.0
    mask = cnt > 0
    acc[mask] /= cnt[mask]
    return acc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--mask", default="wilcoxon_mask")
    ap.add_argument("--scorings", default="delta,pava,rank")
    ap.add_argument("--alphas", default="0,0.05,0.1,0.2,0.3,0.4,0.5,0.75,1,1.5,2")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run = Path(args.run)
    dec = Decoder.from_dir(args.decoder)
    alphas = [float(a) for a in args.alphas.split(",")]
    targets = load_targets(run)
    if not targets:
        raise SystemExit(f"no vectors_*.npz in {run}")

    scores = {kind: {rec["target"]: build_scores(dec, rec, args.task_index, kind)
                     for rec in targets}
              for kind in args.scorings.split(",")}

    all_delta = np.stack([rec["true_delta"] for rec in targets]).mean(axis=0)
    n = len(targets)
    result: dict[str, dict] = {}

    for kind, per_target in scores.items():
        rows = []
        for rec in targets:
            true = rec["true_delta"]
            mask = rec[args.mask].astype(bool)
            shift = (all_delta * n - true) / (n - 1)
            r_shift = pearson(shift[mask], true[mask])
            for alpha in alphas:
                pred = shift + alpha * per_target[rec["target"]]
                rows.append({"target": rec["target"], "alpha": alpha,
                             "r": pearson(pred[mask], true[mask]),
                             "r_shift": r_shift,
                             "resid_r": pearson((true - shift)[mask], per_target[rec["target"]][mask])})
        curve = {}
        for alpha in alphas:
            vals = [r["r"] for r in rows if r["alpha"] == alpha]
            curve[alpha] = float(np.nanmean(vals))
        best = max(curve, key=lambda a: curve[a])
        loo = []
        for rec in targets:
            name = rec["target"]
            cand = {}
            for alpha in alphas:
                vals = [r["r"] for r in rows if r["alpha"] == alpha and r["target"] != name]
                cand[alpha] = float(np.nanmean(vals))
            a_best = max(cand, key=lambda a: cand[a])
            row = [r for r in rows if r["target"] == name and r["alpha"] == a_best][0]
            loo.append({"target": name, "alpha": a_best, "r": row["r"]})
        result[kind] = {
            "curve_r": curve,
            "best_alpha": best,
            "best_r": curve[best],
            "r_at_alpha1": curve.get(1.0),
            "r_shift_mean": float(np.nanmean([r["r_shift"] for r in rows if r["alpha"] == alphas[0]])),
            "resid_r_mean": float(np.nanmean([r["resid_r"] for r in rows if r["alpha"] == alphas[0]])),
            "loo_mean_r": float(np.nanmean([r["r"] for r in loo])),
            "loo_alphas": [r["alpha"] for r in loo],
        }

    summary = {"run": str(run), "task_index": args.task_index, "mask": args.mask,
               "n_targets": n, "scorings": result}
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    out = Path(args.out) if args.out else run / "optimize_mlp.json"
    out.write_text(text, encoding="utf-8")
    print(json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                          for kk, vv in v.items() if kk != "curve_r"} for k, v in result.items()},
                     indent=2, ensure_ascii=False))
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

