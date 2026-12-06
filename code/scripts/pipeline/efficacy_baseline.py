"""Efficacy baseline: pre-treatment expression signatures -> MPR (honest CV).

A 17-patient cohort cannot support a big model; this script therefore does the one
thing that is defensible: a fixed, tiny logistic regression on 14 expression
signatures + 5 compartment shares, evaluated with **repeated patient-level CV**
(10 repeats x 4 folds) and a **patient bootstrap** CI, plus a calibration check.

Outputs a JSON with: repeated-CV AUC distribution, bootstrap CI, calibration
(Brier / slope), and the final model coefficients (so it can be applied to new
pre-treatment pseudobulk profiles without retraining).

Example
-------
    python code/scripts/pipeline/efficacy_baseline.py \
        --pseudobulk data/curated/zuominglei_pb \
        --labels projects/zuominglei/labels.csv \
        --out projects/zuominglei/efficacy_baseline.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from efficacy_v2 import expr_features, load_pseudobulk, patient_profiles  # noqa: E402


def auc(y, score):
    y = np.asarray(y)
    s = np.asarray(score, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order), float)
    ranks[order] = np.arange(1, len(order) + 1)
    rsum = ranks[: len(pos)].sum()
    return float((rsum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pseudobulk", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--group", default="Pre")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    genes, mat, rows = load_pseudobulk(args.pseudobulk)
    profs, g2i = patient_profiles(genes, mat, rows, group=args.group)
    labels = {}
    for r in csv.DictReader(open(args.labels, encoding="utf-8")):
        eff = (r.get("effect") or "").strip().lower()
        if eff in ("mpr", "pcr"):
            labels[r["patient"]] = 1
        elif eff in ("non-mpr", "nonmpr", "np"):
            labels[r["patient"]] = 0

    patients = sorted(set(labels) & set(profs))
    y = np.array([labels[p] for p in patients], int)
    table = {p: expr_features(profs[p], g2i) for p in patients}
    cols = sorted({k for v in table.values() for k in v})
    X = np.array([[table[p].get(c, np.nan) for c in cols] for p in patients], float)
    med = np.nanmedian(X, axis=0)
    X = np.where(np.isnan(X), med, X)

    def mk():
        return LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")

    # repeated patient-level CV
    repeat_aucs, oof_all = [], []
    for rep in range(args.repeats):
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=rep)
        oof = np.full(len(y), np.nan)
        for tr, te in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            clf = mk().fit(sc.transform(X[tr]), y[tr])
            oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        a = auc(y, oof)
        repeat_aucs.append(a)
        oof_all.append(oof)
        print(f"repeat {rep}: pooled AUC {a:.3f}")
    oof_mean = np.mean(oof_all, axis=0)

    # patient bootstrap on the averaged OOF scores
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(args.bootstrap):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) < 2:
            continue
        b = auc(y[idx], oof_mean[idx])
        if b is not None:
            boots.append(b)
    boots = np.array(boots)

    # calibration on OOF probabilities
    p = np.clip(oof_mean, 1e-6, 1 - 1e-6)
    brier = float(np.mean((p - y) ** 2))
    # logistic slope: fit y ~ logit(p)
    lg = np.log(p / (1 - p))
    slope_clf = mk().fit(lg.reshape(-1, 1), y)
    slope = float(slope_clf.coef_[0][0])

    # final model for deployment
    sc = StandardScaler().fit(X)
    clf = mk().fit(sc.transform(X), y)

    out = {
        "n_patients": len(patients),
        "positive": int(y.sum()),
        "features": cols,
        "repeat_aucs": repeat_aucs,
        "auc_mean": float(np.mean(repeat_aucs)),
        "auc_std": float(np.std(repeat_aucs)),
        "bootstrap_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "brier": brier,
        "calibration_slope": slope,
        "final_model": {
            "scaler_mean": sc.mean_.tolist(),
            "scaler_scale": sc.scale_.tolist(),
            "coef": clf.coef_[0].tolist(),
            "intercept": float(clf.intercept_[0]),
            "median_fill": med.tolist(),
        },
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"repeated CV AUC {out['auc_mean']:.3f} ± {out['auc_std']:.3f} "
          f"| bootstrap 95% CI [{out['bootstrap_ci'][0]:.3f}, {out['bootstrap_ci'][1]:.3f}] "
          f"| Brier {brier:.3f} | slope {slope:.2f}")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
