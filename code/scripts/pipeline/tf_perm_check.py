#!/usr/bin/env python
"""Permutation test for the cell-type-restricted TF embedding probe.

For a given celltype regex: patient-level mean embedding -> PCA(k) -> LOOCV AUC,
then 200 label permutations to get an empirical p-value, plus the per-patient
LOOCV decision scores so a single patient cannot silently drive the result.

Usage:
  python tf_perm_check.py --emb /work/tf_out_sub/embeddings.h5ad --regex 'Epithelial|Tumor' \
      --out /work/tf_perm_epi.json --n-pca 10 --n-perm 200
"""
import argparse, json
import numpy as np
import anndata as ad
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def loocv_scores(X, y, n_pca, C=1.0):
    n = len(y)
    scores = np.zeros(n, dtype=float)
    for i in range(n):
        tr = np.ones(n, dtype=bool); tr[i] = False
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[i:i + 1])
        if n_pca is not None and n_pca < min(Xtr.shape) - 1:
            p = PCA(n_components=n_pca, random_state=0).fit(Xtr)
            Xtr, Xte = p.transform(Xtr), p.transform(Xte)
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
        clf.fit(Xtr, y[tr])
        scores[i] = clf.decision_function(Xte)[0]
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--regex", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pca", type=int, default=10)
    ap.add_argument("--n-perm", type=int, default=200)
    args = ap.parse_args()

    A = ad.read_h5ad(args.emb)
    E = np.asarray(A.obsm["embeddings"], dtype=np.float32)
    obs = A.obs.reset_index(drop=True).copy()
    obs["patient"] = obs["patient"].astype(str)
    obs["label"] = obs["label"].astype(int)

    keep = obs["celltype"].astype(str).str.contains(args.regex, case=False, regex=True).values
    E, obs = E[keep], obs.iloc[keep].copy()
    print(f"cells after filter = {E.shape[0]}")

    plab = obs.groupby("patient", observed=True)["label"].first()
    patients = list(plab.index)
    y = plab.values.astype(int)
    ncell = obs.groupby("patient", observed=True).size()

    X = np.stack([E[np.asarray(idx)].mean(axis=0) for _, idx in
                  obs.groupby("patient", observed=True).indices.items()])
    print(f"patients={len(patients)} MPR={int(y.sum())} dim={X.shape[1]}")

    s = loocv_scores(X, y, args.n_pca)
    auc = roc_auc_score(y, s)
    print(f"AUC = {auc:.4f}")

    rng = np.random.default_rng(0)
    null = []
    for _ in range(args.n_perm):
        yp = rng.permutation(y)
        try:
            null.append(roc_auc_score(yp, loocv_scores(X, yp, args.n_pca)))
        except Exception:
            pass
    null = np.asarray(null)
    p = float((null >= auc).mean())
    print(f"perm null mean={null.mean():.3f} sd={null.std():.3f} p={(p):.4f}")

    order = np.argsort(-s)
    print("per-patient LOOCV scores (desc):")
    for i in order:
        print(f"  {patients[i]}  label={y[i]}  ncell={int(ncell.iloc[i]):5d}  score={s[i]:+.3f}")

    # drop-one-patient sensitivity
    print("drop-one sensitivity:")
    sens = []
    for i in range(len(y)):
        m = np.ones(len(y), dtype=bool); m[i] = False
        try:
            a = roc_auc_score(y[m], s[m])
            sens.append(float(a))
        except Exception:
            pass
    print(f"  AUC range after dropping one patient: {min(sens):.3f} .. {max(sens):.3f}")

    json.dump({"regex": args.regex, "cells": int(E.shape[0]), "n_pca": args.n_pca,
               "auc": float(auc), "perm_mean": float(null.mean()), "perm_sd": float(null.std()),
               "p_value": p, "patients": patients, "labels": y.tolist(),
               "scores": s.tolist(), "n_cells_per_patient": ncell.tolist(),
               "drop_one_auc_min": min(sens), "drop_one_auc_max": max(sens)},
              open(args.out, "w"), indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
