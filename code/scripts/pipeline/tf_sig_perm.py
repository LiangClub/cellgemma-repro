#!/usr/bin/env python
"""Permutation test for the 4-signature T-cell baseline (the 0.604 reference).

The signature score is a fixed formula (no training), so the direct AUC is the
right statistic to test: shuffle patient labels 200 times and count how often
the shuffled AUC reaches the observed one.

Usage:
  python tf_sig_perm.py --h5ad /work/tf_sub24k.h5ad --sig /work/signatures.json \
      --out /work/tf_sig_perm.json --n-perm 200
"""
import argparse, json
import numpy as np
import anndata as ad
from scipy import sparse
from sklearn.metrics import roc_auc_score

USE = ["ifng_18", "cytolytic", "exhaustion", "t_cell_inflamed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--sig", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=200)
    args = ap.parse_args()

    A = ad.read_h5ad(args.h5ad)
    obs = A.obs.reset_index(drop=True).copy()
    obs["patient"] = obs["patient"].astype(str)
    obs["label"] = obs["label"].astype(int)
    sigs = json.load(open(args.sig))

    X = A.X if sparse.issparse(A.X) else sparse.csr_matrix(A.X)
    X = X.tocsr()
    var = list(A.var_names.astype(str))
    idx = {g: i for i, g in enumerate(var)}

    tc = obs["celltype"].astype(str).str.contains("T|NK", case=False, regex=True).values
    print(f"T/NK cells = {int(tc.sum())} / {A.shape[0]}")
    Xt = X[tc]
    sub = obs["patient"].values[tc]

    plab = obs.groupby("patient", observed=True)["label"].first()
    patients = list(plab.index)
    y = plab.values.astype(int)

    feats, used = [], []
    for name in USE:
        genes = [g for g in (sigs.get(name) or []) if g in idx]
        if not genes:
            continue
        gi = [idx[g] for g in genes]
        v = np.asarray(Xt[:, gi].mean(axis=1)).ravel()
        feats.append(np.array([v[sub == p].mean() if (sub == p).sum() else np.nan for p in patients]))
        used.append((name, len(genes), len(sigs.get(name) or [])))
    F = np.vstack(feats).T
    F = np.nan_to_num(F, nan=np.nanmean(F, axis=0))
    Fz = (F - F.mean(0)) / (F.std(0) + 1e-9)
    score = Fz.mean(axis=1)

    auc = roc_auc_score(y, score)
    print("signatures used:", used)
    print(f"AUC (direct, no training) = {auc:.4f}")

    rng = np.random.default_rng(0)
    null = np.array([roc_auc_score(rng.permutation(y), score) for _ in range(args.n_perm)])
    p = float((null >= auc).mean())
    print(f"perm null mean={null.mean():.3f} sd={null.std():.3f} p={p:.4f}")

    order = np.argsort(-score)
    print("per-patient scores:")
    for i in order:
        print(f"  {patients[i]} label={y[i]} score={score[i]:+.3f}")

    json.dump({"auc": float(auc), "p_value": p, "perm_mean": float(null.mean()),
               "perm_sd": float(null.std()), "patients": patients, "labels": y.tolist(),
               "scores": score.tolist(), "signatures": [u[0] for u in used]},
              open(args.out, "w"), indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
