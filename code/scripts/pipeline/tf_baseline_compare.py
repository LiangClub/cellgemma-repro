#!/usr/bin/env python
"""Non-TF baselines on the same cells, for apples-to-apples comparison with TF embeddings.

Three baselines, all patient-level LOOCV:
  P1 pseudobulk mean expression  -> PCA -> LogisticRegression
  P2 celltype composition        -> LogisticRegression
  P3 4-signature score (IFN/cytolytic/exhaustion/T-cell-inflamed) on T cells

Usage (inside TF container):
  python tf_baseline_compare.py --h5ad /work/tf_sub24k.h5ad --out /work/tf_baseline_sub.json
"""
import argparse, json
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def loocv_auc(X, y, n_pca=None, C=1.0):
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
    return roc_auc_score(y, scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-shuffle", type=int, default=20)
    args = ap.parse_args()

    A = ad.read_h5ad(args.h5ad)
    A.obs["patient"] = A.obs["patient"].astype(str)
    A.obs["label"] = A.obs["label"].astype(int)
    plab = A.obs.groupby("patient", observed=True)["label"].first()
    patients = list(plab.index)
    y = plab.values.astype(int)
    print(f"cells={A.shape[0]} genes={A.shape[1]} patients={len(patients)} MPR={int(y.sum())}")

    res = {"n_patients": len(patients), "n_mpr": int(y.sum()), "cells": int(A.shape[0]),
           "patients": patients}

    # ---- P1 pseudobulk mean expression
    X = A.X
    X = sparse.csr_matrix(X) if not sparse.issparse(X) else X.tocsr()
    rows = []
    for p in patients:
        m = (A.obs["patient"].values == p)
        rows.append(np.asarray(X[m].mean(axis=0)).ravel())
    P = np.log1p(np.vstack(rows))
    print("pseudobulk", P.shape)
    for k in [None, 10, 20, 40]:
        auc = loocv_auc(P, y, n_pca=k)
        res[f"pseudobulk_pca{k}"] = float(auc)
        print(f"pseudobulk_pca{k}: AUC={auc:.3f}")

    # ---- P2 celltype composition
    ct = A.obs["celltype"].astype(str)
    comp = pd.crosstab(A.obs["patient"], ct, normalize="index").reindex(patients).fillna(0.0)
    auc = loocv_auc(comp.values.astype(float), y, n_pca=None)
    res["celltype_frac"] = float(auc)
    print(f"celltype_frac: AUC={auc:.3f}")

    # ---- P3 signature score on T cells
    sig_path = "/work/signatures.json"
    try:
        with open(sig_path) as f:
            sigs = json.load(f)
    except Exception:
        sigs = {}
    if sigs:
        var = A.var_names.astype(str)
        idx = {g: i for i, g in enumerate(var)}
        tc = A.obs["celltype"].astype(str).str.contains("T", case=False).values
        if tc.sum() > 100:
            Xt = X[tc]
            sub = A.obs["patient"].values[tc]
            feats = []
            use = ["ifng_18", "cytolytic", "exhaustion", "t_cell_inflamed"]
            for sname in use:
                genes = sigs.get(sname) or []
                gidx = [idx[g] for g in genes if g in idx]
                if not gidx:
                    continue
                v = np.asarray(Xt[:, gidx].mean(axis=1)).ravel()
                per_p = np.array([v[sub == p].mean() if (sub == p).sum() else 0.0 for p in patients])
                feats.append(per_p)
            if feats:
                F = np.vstack(feats).T
                Fz = (F - F.mean(0)) / (F.std(0) + 1e-9)
                score = Fz.mean(axis=1, keepdims=True)
                auc = roc_auc_score(y, score.ravel())
                res["signature_mean_auc_direct"] = float(auc)
                auc2 = loocv_auc(score, y, n_pca=None)
                res["signature_mean_auc_loocv"] = float(auc2)
                print(f"signature direct={auc:.3f} loocv={auc2:.3f}")

    # ---- shuffle control on pseudobulk
    rng = np.random.default_rng(42)
    sh = []
    for _ in range(args.n_shuffle):
        yp = rng.permutation(y)
        try:
            sh.append(float(loocv_auc(P, yp, n_pca=20)))
        except Exception:
            pass
    res["shuffle_pseudobulk"] = float(np.mean(sh)) if sh else None
    res["shuffle_pseudobulk_std"] = float(np.std(sh)) if sh else None
    print("shuffle", res["shuffle_pseudobulk"])

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
