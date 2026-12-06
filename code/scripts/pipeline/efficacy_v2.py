"""Efficacy prediction (MPR vs non-MPR) from pre-treatment profiles.

Three feature families, each evaluated on its own and combined:

A. expression   pre-treatment pseudobulk means (signature scores + pathway proxies)
B. generation   signature coverage / rank statistics of CellGemma's gene lists
C. baseline     simple composition proxies (T-cell / myeloid / epithelial share)

All cross-validation is grouped by patient (LOOCV when the cohort is small), and
every feature is also reported univariately so a 17-patient cohort can still be
read honestly.

Example
-------
    python code/scripts/pipeline/efficacy_v2.py \
        --pseudobulk data/curated/zuominglei_pb \
        --gen-dir projects/zuominglei/gen_pre \
        --labels projects/zuominglei/labels.csv \
        --out projects/zuominglei/efficacy_v2.json
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.io import mmread

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402

SIGNATURES = {
    "t_cell_inflamed": ["CD8A", "CXCL9", "CXCL10", "IDO1", "STAT1", "HLA-DRA", "IFNG", "CCL5", "GZMA", "PRF1"],
    "ifng": ["IFNG", "STAT1", "CXCL9", "CXCL10", "IDO1", "IRF1"],
    "cytolytic": ["GZMA", "GZMB", "GZMK", "PRF1", "NKG7", "GNLY"],
    "checkpoint": ["PDCD1", "CD274", "CTLA4", "LAG3", "TIGIT", "HAVCR2"],
    "antigen_presentation": ["HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "PSMB8", "PSMB9"],
    "proliferation": ["MKI67", "TOP2A", "PCNA", "CCNB1", "BUB1", "AURKA"],
    "tgf_beta": ["TGFB1", "TGFBR1", "TGFBR2", "SMAD2", "SMAD3", "SERPINE1"],
    "emt": ["VIM", "CDH2", "FN1", "SNAI1", "SNAI2", "TWIST1", "ZEB1"],
    "myeloid": ["CD68", "CD14", "LYZ", "ITGAM", "CSF1R", "AIF1"],
    "t_cell": ["CD3D", "CD3E", "CD2", "CD8A", "CD4", "LCK"],
    "b_cell": ["CD19", "MS4A1", "CD79A", "CD79B"],
    "stromal": ["COL1A1", "COL1A2", "DCN", "LUM", "PDGFRB"],
    "epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19"],
    "chemoresistance": ["ERCC1", "RRM1", "TYMS", "GSTP1", "ABCB1", "MDR1"],
}


def load_pseudobulk(d):
    genes = [ln.strip() for ln in open(os.path.join(d, "genes.txt"), encoding="utf-8") if ln.strip()]
    mat = mmread(os.path.join(d, "pseudobulk_mean.mtx")).toarray()
    rows = list(csv.DictReader(open(os.path.join(d, "groups.csv"), encoding="utf-8")))
    return genes, mat, rows


def patient_profiles(genes, mat, rows, group="Pre"):
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    acc = {}
    for j, r in enumerate(rows):
        if r["group"] != group:
            continue
        p = r["patient"]; n = int(r["n_cells"])
        if p not in acc:
            acc[p] = [np.zeros(mat.shape[0]), 0]
        acc[p][0] += mat[:, j] * n
        acc[p][1] += n
    return {p: v[0] / max(v[1], 1) for p, v in acc.items()}, g2i


def expr_features(prof, g2i):
    feats = {}
    for name, gs in SIGNATURES.items():
        idx = [g2i[g.upper()] for g in gs if g.upper() in g2i]
        feats[f"expr_{name}"] = float(np.mean(prof[idx])) if idx else np.nan
    tot = float(np.sum(prof))
    for name in ("t_cell", "myeloid", "epithelial", "stromal", "b_cell"):
        idx = [g2i[g.upper()] for g in SIGNATURES[name] if g.upper() in g2i]
        feats[f"share_{name}"] = float(np.sum(prof[idx]) / tot) if idx and tot > 0 else np.nan
    return feats


def gen_features(gen_dir, patient, g2i):
    files = sorted(glob.glob(os.path.join(gen_dir, f"gen_{patient}__Pre__*_s*.txt")))
    items = []
    for f in files:
        got, _bad = parse_gene_list(open(f, encoding="utf-8").read().replace("\n", " "))
        items.extend(got)
    feats = {"gen_n_listed": len(items)}
    if not items:
        return feats
    up = [g for s, g in items if s > 0]
    down = [g for s, g in items if s < 0]
    ranks = {}
    for sign, gene in items:
        ranks[gene] = ranks.get(gene, 0) + 1
    for name, gs in SIGNATURES.items():
        hit = [ranks[g.upper()] for g in gs if g.upper() in ranks]
        feats[f"gen_{name}"] = float(np.mean(hit)) if hit else 0.0
        feats[f"genfrac_{name}"] = float(len(hit) / max(len(gs), 1))
    feats["gen_up_ratio"] = len(up) / max(len(items), 1)
    return feats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pseudobulk", required=True)
    ap.add_argument("--gen-dir", default="")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--folds", type=int, default=0, help="0 = leave-one-patient-out")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut
    from sklearn.preprocessing import StandardScaler

    genes, mat, rows = load_pseudobulk(args.pseudobulk)
    profs, g2i = patient_profiles(genes, mat, rows)
    labels = {}
    for r in csv.DictReader(open(args.labels, encoding="utf-8")):
        eff = (r.get("effect") or "").strip()
        if eff.lower() in ("mpr", "pcr"):
            labels[r["patient"]] = 1
        elif eff.lower() in ("non-mpr", "nonmpr", "np"):
            labels[r["patient"]] = 0

    fams = {}
    for p in profs:
        if p not in labels:
            continue
        f1 = expr_features(profs[p], g2i)
        fams.setdefault("expr", {})[p] = f1
        if args.gen_dir:
            f2 = gen_features(args.gen_dir, p, g2i)
            fams.setdefault("gen", {})[p] = f2
            fams.setdefault("both", {})[p] = {**f1, **f2}
    patients = sorted(set(labels) & set(profs))
    y = np.array([labels[p] for p in patients])
    print(f"patients {len(patients)} (positive {int(y.sum())})")

    out = {"n_patients": len(patients), "positive": int(y.sum()), "families": {}}
    for fam, table in fams.items():
        if not table:
            continue
        cols = sorted({k for v in table.values() for k in v})
        X = np.array([[table.get(p, {}).get(c, np.nan) for c in cols] for p in patients], float)
        # impute with column median (small cohort: keep it simple and declared)
        med = np.nanmedian(X, axis=0)
        X = np.where(np.isnan(X), med, X)

        # univariate AUC per feature
        uni = {}
        for j, c in enumerate(cols):
            if np.std(X[:, j]) == 0:
                continue
            uni[c] = float(roc_auc_score(y, X[:, j]))

        res = {"features": cols, "univariate_auc": uni}
        for name, mk in [
            ("logreg", lambda: LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")),
            ("logreg_l1", lambda: LogisticRegression(C=0.5, penalty="l1", solver="liblinear", max_iter=2000, class_weight="balanced")),
            ("rf", lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=2, random_state=0, class_weight="balanced")),
            ("gbdt", lambda: GradientBoostingClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, random_state=0)),
        ]:
            aucs = []
            oof = np.full(len(y), np.nan)
            if args.folds and args.folds > 1:
                cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=0)
                splits = list(cv.split(X, y, groups=patients))
            else:
                splits = list(LeaveOneGroupOut().split(X, y, groups=patients))
            for tr, te in splits:
                if len(set(y[tr])) < 2:
                    continue
                sc = StandardScaler().fit(X[tr])
                clf = mk().fit(sc.transform(X[tr]), y[tr])
                proba = clf.predict_proba(sc.transform(X[te]))
                oof[te] = proba[:, 1]
                if len(set(y[te])) == 2:
                    aucs.append(float(roc_auc_score(y[te], proba[:, 1])))
            ok = ~np.isnan(oof)
            pooled = float(roc_auc_score(y[ok], oof[ok])) if ok.sum() > 1 and len(set(y[ok])) == 2 else None
            res[name] = {"fold_aucs": aucs, "pooled_auc": pooled,
                         "mean": pooled if pooled is not None else (float(np.mean(aucs)) if aucs else None)}
            print(f"{fam:9s} {name:9s} pooled AUROC {pooled:.3f} "
                  f"(fold-mean {np.mean(aucs):.3f} over {len(aucs)} folds)" if aucs else
                  f"{fam:9s} {name:9s} pooled AUROC {pooled}")
        out["families"][fam] = res

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, default=float)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
