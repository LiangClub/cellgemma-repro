"""Rank readout: use the generated list directly instead of the trained decoder.

The trained decoder maps ``[sign, rank, N_up, N_down, task, x_base]`` to a
residual magnitude; on this screen its output correlates with the true residual
at only ~0.15, while the list itself recovers the sign of the change with ~0.95
accuracy and two thirds of the 100 strongest DEGs.  So score the list directly:

    score_g = sign_g * w(rank_g),  w = linear | 1/rank | flat

standardised over the listed genes, zero elsewhere, and shrunk by one scalar
fitted on the *other* targets (leave-one-out), so nothing is fitted on the
target being predicted.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np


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


def parse(path: str) -> list[tuple[int, str]]:
    text = open(path, encoding="utf-8").read().replace("\n", " ")
    out = []
    for tok in text.split():
        if len(tok) > 1 and tok[0] in "+-":
            gene = "".join(c for c in tok[1:] if c.isalnum() or c in "-_.").upper()
            out.append((1 if tok[0] == "+" else -1, gene))
    return out


def score_from_list(lst, gene_index, n_genes, mode: str) -> np.ndarray:
    vec = np.zeros(n_genes)
    n = max(len(lst), 1)
    for rank, (sign, gene) in enumerate(lst):
        i = gene_index.get(gene)
        if i is None:
            continue
        if mode == "linear":
            w = 1.0 - rank / n
        elif mode == "inv":
            w = 1.0 / (rank + 1.0)
        else:
            w = 1.0
        vec[i] = sign * w
    if vec.std() > 0:
        vec = (vec - vec.mean()) / vec.std()
    return vec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pseudobulk", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--cutoff", type=float, default=4.2)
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

    targets = []
    for path in sorted(glob.glob(os.path.join(args.run, "gen_*_s0.txt"))):
        t = os.path.basename(path)[4:-7].upper()
        if t in cond_index:
            targets.append(t)

    summary = {}
    for mode in ("linear", "inv", "flat"):
        scores, masks, residuals, loos = {}, {}, {}, {}
        for t in targets:
            ci = cond_index[t]
            mask = np.abs(welch_z(ctrl_pb, pert_pb[ci])) >= args.cutoff
            loo = np.delete(deltas, ci, 0).mean(0)
            lists = [parse(p) for p in sorted(glob.glob(os.path.join(args.run, f"gen_{t}_s*.txt")))]
            scores[t] = np.mean([score_from_list(l, gene_index, len(genes), mode) for l in lists], axis=0)
            masks[t] = mask
            residuals[t] = deltas[ci] - loo
            loos[t] = loo

        rows = []
        for t in targets:
            m = masks[t]
            # fit one scalar on the other targets
            num = sum(float(np.dot(residuals[o][m], scores[o][m])) for o in targets if o != t)
            den = sum(float(np.dot(scores[o][m], scores[o][m])) for o in targets if o != t) + 1e-12
            alpha = num / den
            pred = loos[t] + alpha * scores[t]
            td = deltas[cond_index[t]]
            r_cell = pearson(loos[t][m], td[m])
            r_shift = pearson(deltas.mean(0)[m], td[m])
            r = pearson(pred[m], td[m])
            upper = split_half(pert_pb[cond_index[t]], x_ctrl, m)
            rows.append(dict(target=t, alpha=alpha, r=r, r_cell=r_cell, r_shift=r_shift,
                             nr_shift=(r - r_shift) / (upper - r_shift) if upper > r_shift else None))
        mean = lambda k: float(np.mean([row[k] for row in rows if row[k] is not None]))
        summary[mode] = dict(rows=rows, mean_r=mean("r"), mean_r_cell=mean("r_cell"),
                             mean_r_shift=mean("r_shift"), mean_nr_shift=mean("nr_shift"),
                             beats_shift=int(sum(1 for row in rows if row["r"] > row["r_shift"])),
                             beats_cell=int(sum(1 for row in rows if row["r"] > row["r_cell"])),
                             alpha=mean("alpha"))
        s = summary[mode]
        print(f"[{mode:6s}] r={s['mean_r']:.3f} cell={s['mean_r_cell']:.3f} shift={s['mean_r_shift']:.3f} "
              f"alpha={s['alpha']:.2f} NR_shift={s['mean_nr_shift']:+.3f} beats shift {s['beats_shift']}/{len(rows)} "
              f"beats cell {s['beats_cell']}/{len(rows)}")

    best = max(("linear", "inv", "flat"), key=lambda k: summary[k]["mean_r"])
    print(f"best mode: {best}  r={summary[best]['mean_r']:.3f}")
    for row in summary[best]["rows"]:
        print(f"  {row['target']:8s} r={row['r']:+.3f} cell={row['r_cell']:+.3f} shift={row['r_shift']:+.3f} alpha={row['alpha']:+.3f}")
    if args.out:
        json.dump(summary, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
        print(f"saved {args.out}")
    return 0


def split_half(pert_pb: np.ndarray, x_ctrl: np.ndarray, mask: np.ndarray) -> float:
    h = pert_pb.shape[0] // 2
    if h < 1:
        return float("nan")
    a = pert_pb[:h].mean(0) - x_ctrl
    b = pert_pb[h : 2 * h].mean(0) - x_ctrl
    r = pearson(a[mask], b[mask])
    return float(2 * r / (1 + r)) if r > -1 else float("nan")


if __name__ == "__main__":
    raise SystemExit(main())
