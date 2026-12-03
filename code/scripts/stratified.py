"""Stratified evaluation: where does the model beat the mean prior?

Averaging Pearson over a DEG mask hides the fact that most DEGs are small: the
prior alone already correlates ~0.69 with them.  The question a product cares
about is "on the genes that actually move, does the model add anything?".

For every target we compare, inside |true delta| deciles:

    r_prior   correlation of the leave-one-out mean prior with truth
    r_model   correlation of prior + alpha * decoder delta with truth
    rmse_prior / rmse_model
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np


def welch_z(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na, nb = a.shape[0], b.shape[0]
    se = np.sqrt(a.var(0, ddof=1) / na + b.var(0, ddof=1) / nb) + 1e-12
    return (b.mean(0) - a.mean(0)) / se


def pearson(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--pseudobulk", required=True)
    ap.add_argument("--cutoff", type=float, default=4.2)
    ap.add_argument("--alpha", type=float, default=0.09)
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--out", default="")
    return run(args=ap.parse_args())


def run(args) -> int:
    z = np.load(args.pseudobulk, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    conds = [str(c) for c in z["conds"]]
    index = {c.upper(): i for i, c in enumerate(conds)}
    x_ctrl = np.asarray(z["x_ctrl"], float)
    ctrl_pb = np.asarray(z["ctrl_pb"], float)
    pert_pb = np.asarray(z["pert_pb"], float)
    deltas = pert_pb.mean(1) - x_ctrl
    gidx = {g: i for i, g in enumerate(genes)}

    table = {b: dict(n=0, rp=[], rm=[], ep=[], em=[]) for b in range(args.bins)}
    per_target = []
    for path in sorted(glob.glob(os.path.join(args.run, "vectors_*.npz"))):
        t = os.path.basename(path)[8:-4].upper()
        if t not in index:
            continue
        zz = np.load(path, allow_pickle=True)
        ci = index[t]
        true = np.asarray(zz["true_delta"], float)
        pred = np.asarray(zz["pred_delta"], float)
        prior = np.asarray(zz["delta_cell"], float)
        mask = np.abs(welch_z(ctrl_pb, pert_pb[ci])) >= args.cutoff
        idx = np.where(mask)[0]
        if idx.size < 50:
            continue
        order = idx[np.argsort(-np.abs(true[idx]))]
        chunks = np.array_split(order, args.bins)
        row = dict(target=t, bins=[])
        for b, chunk in enumerate(chunks):
            if chunk.size < 10:
                continue
            rp = pearson(prior[chunk], true[chunk])
            rm = pearson(prior[chunk] + args.alpha * pred[chunk], true[chunk])
            ep = float(np.sqrt(np.mean((prior[chunk] - true[chunk]) ** 2)))
            em = float(np.sqrt(np.mean((prior[chunk] + args.alpha * pred[chunk] - true[chunk]) ** 2)))
            table[b]["n"] += int(chunk.size)
            for key, val in (("rp", rp), ("rm", rm), ("ep", ep), ("em", em)):
                if np.isfinite(val):
                    table[b][key].append(val)
            row["bins"].append(dict(bin=b, n=int(chunk.size), r_prior=rp, r_model=rm))
        per_target.append(row)

    print(f"{'decile':>6} {'n':>6} {'|d| max':>8} {'r_prior':>8} {'r_model':>8} {'rmse_p':>7} {'rmse_m':>7}")
    summary = []
    for b in range(args.bins):
        e = table[b]
        if not e["rp"]:
            continue
        summary.append(dict(decile=b + 1, n=e["n"], r_prior=float(np.mean(e["rp"])),
                            r_model=float(np.mean(e["rm"])), rmse_prior=float(np.mean(e["ep"])),
                            rmse_model=float(np.mean(e["em"]))))
        s = summary[-1]
        print(f"{b+1:>6} {e['n']:>6} {'':>8} {s['r_prior']:>8.3f} {s['r_model']:>8.3f} "
              f"{s['rmse_prior']:>7.4f} {s['rmse_model']:>7.4f}")
    wins = sum(1 for s in summary if s["r_model"] > s["r_prior"])
    print(f"model better in {wins}/{len(summary)} deciles (top decile means largest |delta|)")
    if args.out:
        json.dump(dict(summary=summary, per_target=per_target),
                  open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
        print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
