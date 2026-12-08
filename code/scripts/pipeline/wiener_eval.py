#!/usr/bin/env python3
"""Wiener / Empirical-Bayes SNR shrinkage of decoder residuals (cellgemma-plus 搂5.3).

Replicates the zero-fit recipe of `TimeLordRaps/cellgemma-plus` on our cohort:

    delta_k = decode(list_k)                       # one per sample list
    mu  = mean_k delta_k ;  s2 = var_k delta_k
    w   = mu^2 / (mu^2 + tau * s2 +eps)            # per gene
    r_hat = mu * w
    pred  = prior + rho * r_hat

`prior` is the leave-one-out cell-line prior (same quantity used by the decoder's
residual target).  The script reports Pearson against the true delta on three
masks (all genes / top 5% |true| / top 500 |true|) for a grid of (tau, rho).

Usage (inside the 212 container):
    python code/scripts/pipeline/wiener_eval.py \
      --pairs datasets/atlas-zuominglei/pairs/micro_pairs.npz \
      --gen-dir datasets/atlas-zuominglei/pairs/gen_micro \
      --decoder runs/zuominglei/decoders/micro_ho \
      --conds P12__Bcell,P12__Myeloid,P13__Bcell,P13__Tcell,P16__Bcell,P16__Myeloid \
      --out projects/zuominglei/qc/wiener_eval.json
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


def mask_top(x: np.ndarray, frac: float) -> np.ndarray:
    k = max(1, int(len(x) * frac))
    m = np.zeros(len(x), dtype=bool)
    m[np.argsort(-np.abs(x))[:k]] = True
    return m


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--conds", default="")
    ap.add_argument("--holdout", default="P12,P13,P16")
    ap.add_argument("--taus", default="0.25,1,4")
    ap.add_argument("--rhos", default="0.5,1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    z = np.load(a.pairs, allow_pickle=True)
    conds = [str(c) for c in z["conds"]]
    genes = np.asarray(z["genes"]).astype(str)
    pre_pb = z["pre_pb"]
    pert_pb = z["pert_pb"]
    gidx = {g: i for i, g in enumerate(genes)}
    patients = [c.split("__")[0] for c in conds]

    dec = Decoder.from_dir(a.decoder)

    # condition-level truth and leave-one-out cell-line prior
    true = pert_pb.mean(1) - pre_pb.mean(1)  # (n, G)
    delta_cell = np.zeros_like(true)
    for i, p in enumerate(patients):
        sel = [j for j in range(len(conds)) if patients[j] == p and j != i]
        if sel:
            delta_cell[i] = (
                pert_pb[sel].mean(1) - pre_pb[sel].mean(1)
            ).mean(0)
        else:
            delta_cell[i] = np.zeros(genes.size)

    # per condition: decode every sample list
    want = a.conds.split(",") if a.conds else conds
    taus = [float(t) for t in a.taus.split(",")]
    rhos = [float(r) for r in a.rhos.split(",")]
    grid = {(t, r): [] for t in taus for r in rhos}
    grid[("raw", 1.0)] = []
    detail = {}

    files = glob.glob(os.path.join(a.gen_dir, "gen_*_s*.txt"))
    by_cond: dict[str, list[str]] = {}
    for f in files:
        mt = SAMPLE_RE.match(os.path.basename(f))
        if mt:
            by_cond.setdefault(mt.group(1), []).append(f)

    for i, c in enumerate(conds):
        if c not in want:
            continue
        fl = sorted(by_cond.get(c, []))
        if not fl:
            continue
        ds = []
        for f in fl:
            with open(f, encoding="utf-8", errors="replace") as fh:
                items = parse_gene_list(fh.read())[0]
            pairs = [(s, g) for s, g in items if g in gidx]
            out = dec.reconstruct(
                pairs, gene_index=gidx, x_base=np.clip(pre_pb[i].mean(0), 0, None),
                task_index=7, rank_scope="sign", sign_clamp=True,
            )
            ds.append(np.asarray(out["delta"], dtype=float))
        if len(ds) < 2:
            continue
        D = np.vstack(ds)  # (k, G)
        mu = D.mean(0)
        s2 = D.var(0)
        t = true[i]
        for tau in taus:
            w = mu ** 2 / (mu ** 2 + tau * s2 + 1e-8)
            rhat = mu * w
            for rho in rhos:
                pred = delta_cell[i] + rho * rhat
                grid[(tau, rho)].append((c, pred, t))
        grid[("raw", 1.0)].append((c, delta_cell[i] + mu, t))
        detail[c] = {"n_lists": len(fl), "mu_std": float(mu.std()), "rhat_std": float(rhat.std()),
                     "true_std": float(t.std())}

    res = {"decoder": a.decoder, "n_conditions": len(detail), "grid": {}, "detail": detail}
    for key, rows in grid.items():
        if not rows:
            continue
        t_all = np.concatenate([r[2] for r in rows])
        p_all = np.concatenate([r[1] for r in rows])
        m5 = mask_top(t_all, 0.05)
        m500 = np.zeros(t_all.size, dtype=bool)
        idx = np.argsort(-np.abs(t_all))[: 500 * len(rows)]
        m500[idx] = True
        per = [pearson(r[1], r[2]) for r in rows]
        res["grid"][f"tau={key[0]},rho={key[1]}"] = {
            "r_all": pearson(p_all, t_all),
            "r_top5pct": pearson(p_all[m5], t_all[m5]),
            "r_top500": pearson(p_all[m500], t_all[m500]),
            "mean_cond_r": float(np.nanmean(per)),
            "wins_vs_prior": int(np.sum(np.array(per) > 0)),
        }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: {kk: round(vv, 4) if isinstance(vv, float) else vv
                          for kk, vv in v.items()} for k, v in res["grid"].items()},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

