"""Sweep decoder task index / rank scope / shrinkage on saved generations.

Answers: is the residual the model emits usable *at all* once the task slot and
the amplitude are chosen correctly?  Every combination is scored on the same
DEG mask with delta-level Pearson, and the best shrinkage per target is
reported so amplitude and direction are not conflated.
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


def welch_z(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na, nb = a.shape[0], b.shape[0]
    se = np.sqrt(a.var(0, ddof=1) / na + b.var(0, ddof=1) / nb) + 1e-12
    return (b.mean(0) - a.mean(0)) / se


def pearson(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def parse_generated(path: str) -> list[tuple[int, str]]:
    text = open(path, encoding="utf-8").read().replace("\n", " ")
    out = []
    for tok in text.split():
        if len(tok) > 1 and tok[0] in "+-":
            gene = "".join(c for c in tok[1:] if c.isalnum() or c in "-_.")
            out.append((1 if tok[0] == "+" else -1, gene.upper()))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pseudobulk", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--decoder", default="weights/decoders/norman")
    ap.add_argument("--cutoff", type=float, default=4.2)
    ap.add_argument("--alphas", default="0,0.1,0.2,0.4,0.6,0.8,1.0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    z = np.load(args.pseudobulk, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    gene_index = {g: i for i, g in enumerate(genes)}
    x_ctrl = np.asarray(z["x_ctrl"], float)
    ctrl_pb = np.asarray(z["ctrl_pb"], float)
    conds = [str(c) for c in z["conds"]]
    pert_pb = np.asarray(z["pert_pb"], float)
    deltas = pert_pb.mean(1) - x_ctrl
    cond_index = {c.upper(): i for i, c in enumerate(conds)}
    alphas = [float(a) for a in args.alphas.split(",")]

    decoder = Decoder.from_dir(args.decoder)
    targets = []
    for path in sorted(glob.glob(os.path.join(args.run, "gen_*_s0.txt"))):
        t = os.path.basename(path)[4:-7].upper()
        if t in cond_index:
            targets.append(t)

    results = []
    for task in range(8):
        for scope in ("sign", "all"):
            rows = []
            for t in targets:
                ci = cond_index[t]
                td = deltas[ci]
                mask = np.abs(welch_z(ctrl_pb, pert_pb[ci])) >= args.cutoff
                loo = np.delete(deltas, ci, 0).mean(0)
                x_base = np.clip(x_ctrl + loo, 0, None)
                lists = [parse_generated(p) for p in sorted(glob.glob(os.path.join(args.run, f"gen_{t}_s*.txt")))]
                try:
                    dec = [
                        decoder.reconstruct(lst, gene_index, x_base, task_index=task, rank_scope=scope)["delta"]
                        for lst in lists
                    ]
                except Exception:
                    rows = []
                    break
                d = np.mean(dec, axis=0)
                if not np.isfinite(d).all():
                    rows = []
                    break
                best = max(((pearson((loo + a * d)[mask], td[mask]), a) for a in alphas))
                rows.append((t, pearson((loo + d)[mask], td[mask]), best[0], best[1],
                             pearson(d[mask], (td - loo)[mask]), float(d[mask].std()), float((td - loo)[mask].std())))
            if not rows:
                continue
            m = lambda k: float(np.mean([r[k] for r in rows]))
            results.append(dict(task=task, scope=scope, mean_r=m(1), mean_best_r=m(2),
                                mean_alpha=m(3), mean_resid_r=m(4), std_d=m(5), std_resid=m(6)))

    results.sort(key=lambda r: -r["mean_best_r"])
    print(f"{'task':>4} {'scope':>5} {'r@1':>7} {'best_r':>7} {'alpha':>6} {'resid_r':>8} {'sd_d':>6} {'sd_res':>6}")
    for r in results:
        print(f"{r['task']:>4} {r['scope']:>5} {r['mean_r']:>7.3f} {r['mean_best_r']:>7.3f} "
              f"{r['mean_alpha']:>6.2f} {r['mean_resid_r']:>8.3f} {r['std_d']:>6.3f} {r['std_resid']:>6.3f}")
    if args.out:
        json.dump(results, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
