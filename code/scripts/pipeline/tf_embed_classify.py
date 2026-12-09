#!/usr/bin/env python
"""Patient-level MPR classification from TranscriptFormer cell embeddings.

Input : embeddings h5ad produced by TF inference (obsm["embeddings"], obs.patient, obs.label, obs.celltype)
Output: JSON with LOOCV AUC for several aggregations + shuffle control + celltype baseline.
Runs inside the TF container (numpy/pandas/sklearn/anndata available).
"""
import argparse, json, os
import numpy as np
import pandas as pd
import anndata as ad
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def loocv_auc(X, y, n_pca=None, C=1.0):
    """Leave-one-patient-out AUC. X: (n_patients, d)."""
    n = len(y)
    scores = np.zeros(n, dtype=float)
    for i in range(n):
        tr = np.ones(n, dtype=bool); tr[i] = False
        Xtr, ytr = X[tr], y[tr]
        Xte = X[i:i+1]
        sc = StandardScaler().fit(Xtr)
        Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
        if n_pca is not None and n_pca < min(Xtr_s.shape) - 1:
            p = PCA(n_components=n_pca, random_state=0).fit(Xtr_s)
            Xtr_s, Xte_s = p.transform(Xtr_s), p.transform(Xte_s)
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
        clf.fit(Xtr_s, ytr)
        scores[i] = clf.decision_function(Xte_s)[0]
    return roc_auc_score(y, scores), scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pca", type=int, default=20)
    ap.add_argument("--n-shuffle", type=int, default=20)
    ap.add_argument("--max-cells-per-patient", type=int, default=0)
    ap.add_argument("--celltype-regex", default="", help="keep only cells whose celltype matches this regex")
    args = ap.parse_args()

    A = ad.read_h5ad(args.emb)
    E = np.asarray(A.obsm["embeddings"], dtype=np.float32)
    obs = A.obs.copy().reset_index(drop=True)
    obs["patient"] = obs["patient"].astype(str)
    obs["label"] = obs["label"].astype(int)
    print(f"cells={E.shape[0]} dim={E.shape[1]} patients={obs['patient'].nunique()}")
    if args.celltype_regex:
        keep = obs["celltype"].astype(str).str.contains(args.celltype_regex, case=False, regex=True).values
        E = E[keep]; obs = obs.iloc[keep].copy()
        print(f"celltype filter /{args.celltype_regex}/ -> {E.shape[0]} cells")

    if args.max_cells_per_patient and args.max_cells_per_patient > 0:
        rng = np.random.default_rng(0)
        keep = []
        for p, idx in obs.groupby("patient").indices.items():
            idx = np.asarray(idx)
            if len(idx) > args.max_cells_per_patient:
                idx = rng.choice(idx, args.max_cells_per_patient, replace=False)
            keep.append(idx)
        keep = np.concatenate(keep)
        E = E[keep]; obs = obs.iloc[keep].copy()
        print(f"subsampled to {E.shape[0]} cells")

    # patient labels
    plab = obs.groupby("patient")["label"].first()
    patients = list(plab.index)
    y = plab.values.astype(int)
    print(f"patients={len(patients)} MPR={int(y.sum())} nonMPR={int(len(y)-y.sum())}")

    results = {}

    # A) global mean embedding
    pg = {}
    for p, idx in obs.groupby("patient").indices.items():
        pg[p] = E[np.asarray(idx)].mean(axis=0)
    Xg = np.stack([pg[p] for p in patients])
    for n_pca in [None, 5, 10, 20, 40]:
        auc, _ = loocv_auc(Xg, y, n_pca=n_pca)
        results[f"mean_pca{n_pca}"] = float(auc)
        print(f"mean_pca{n_pca}: AUC={auc:.3f}")

    # B) celltype-mean concat
    if "celltype" in obs.columns:
        ct = obs["celltype"].astype(str)
        top = ct.value_counts().head(8).index.tolist()
        feats = []
        for p in patients:
            m = obs["patient"].values == p
            vec = []
            for c in top:
                mm = m & (ct.values == c)
                vec.append(E[mm].mean(axis=0) if mm.sum() > 0 else np.zeros(E.shape[1], dtype=np.float32))
            feats.append(np.concatenate(vec))
        Xc = np.stack(feats)
        for n_pca in [None, 20]:
            auc, _ = loocv_auc(Xc, y, n_pca=n_pca)
            results[f"celltype_concat_pca{n_pca}"] = float(auc)
            print(f"celltype_concat_pca{n_pca}: AUC={auc:.3f}")

        # C) celltype composition baseline (fraction per patient)
        comp = pd.crosstab(obs["patient"], ct, normalize="index")
        comp = comp.reindex(patients).fillna(0.0)
        Xcomp = comp.values.astype(float)
        auc, _ = loocv_auc(Xcomp, y, n_pca=None)
        results["celltype_frac"] = float(auc)
        print(f"celltype_frac: AUC={auc:.3f}")

    # D) shuffle control on global mean
    rng = np.random.default_rng(42)
    sh = []
    for _ in range(args.n_shuffle):
        yp = rng.permutation(y)
        try:
            a, _ = loocv_auc(Xg, yp, n_pca=args.n_pca)
            sh.append(float(a))
        except Exception:
            pass
    results["shuffle_mean"] = float(np.mean(sh)) if sh else None
    results["shuffle_std"] = float(np.std(sh)) if sh else None
    print(f"shuffle: AUC={results['shuffle_mean']}")

    results["n_patients"] = len(patients)
    results["n_mpr"] = int(y.sum())
    results["patients"] = patients
    results["celltype_regex"] = args.celltype_regex
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
