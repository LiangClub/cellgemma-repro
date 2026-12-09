#!/usr/bin/env python
"""Sanity checks: do the TF embeddings encode anything at all?

If the MPR probe is null, we must first rule out "the embeddings are garbage".
Two checks with a plain train/test split over cells:

  S1 patient identification  (16 classes) -- embeddings should recover donor identity
  S2 celltype identification (~n classes) -- embeddings should recover cell state

Both use LogisticRegression on standardized embeddings with a stratified 70/30
split; chance levels are 1/16 = 0.0625 and 1/n_celltype.

Usage:
  python tf_sanity.py --emb /work/tf_out_sub/embeddings.h5ad --out /work/tf_sanity.json
"""
import argparse, json
import numpy as np
import anndata as ad
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def probe(E, labels, name, max_per_class=400):
    rng = np.random.default_rng(0)
    keep = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if len(idx) > max_per_class:
            idx = rng.choice(idx, max_per_class, replace=False)
        keep.append(idx)
    keep = np.concatenate(keep)
    E2, y2 = E[keep], labels[keep]
    Xtr, Xte, ytr, yte = train_test_split(E2, y2, test_size=0.3, random_state=0, stratify=y2)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, n_jobs=4)
    clf.fit(sc.transform(Xtr), ytr)
    acc = float(clf.score(sc.transform(Xte), yte))
    chance = float(1.0 / len(np.unique(y2)))
    print(f"{name}: n={len(y2)} classes={len(np.unique(y2))} acc={acc:.3f} chance={chance:.3f}")
    return {"n": int(len(y2)), "classes": int(len(np.unique(y2))),
            "accuracy": acc, "chance": chance, "lift": acc / chance}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    A = ad.read_h5ad(args.emb)
    E = np.asarray(A.obsm["embeddings"], dtype=np.float32)
    obs = A.obs.reset_index(drop=True)

    res = {}
    res["patient_id"] = probe(E, obs["patient"].astype(str).values, "patient_id")
    res["celltype_id"] = probe(E, obs["celltype"].astype(str).values, "celltype_id")

    # patient-level mean embeddings: pairwise correlation spread
    pg = np.stack([E[np.asarray(i)].mean(0) for _, i in
                   obs.groupby("patient", observed=True).indices.items()])
    C = np.corrcoef(pg)
    off = C[~np.eye(len(C), dtype=bool)]
    res["patient_mean_corr"] = {"mean": float(off.mean()), "min": float(off.min()),
                                "max": float(off.max())}
    print(f"patient mean-embedding corr: mean={off.mean():.3f} range=[{off.min():.3f},{off.max():.3f}]")

    json.dump(res, open(args.out, "w"), indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
