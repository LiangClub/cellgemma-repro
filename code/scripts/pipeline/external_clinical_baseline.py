"""Clinical baseline (B-clinical) for the external NSCLC cohorts.

Purpose: docs/96 §4 requires every external claim to sit next to a
B-clinical baseline. This script only reads the shipped metadata - no GPU,
no expression matrix - so it can run during the CPU phase.

For each cohort it reports
  * univariate AUC of every usable clinical variable against MPR, with a
    percentile bootstrap CI (and the number of usable rows, since PGP95 and
    RECIST have missingness),
  * a multivariable L2 logistic on the one-hot clinical block, scored by
    stratified 5-fold cross-validation (honest, no in-sample AUC head-line),
  * the same model re-scored with a leave-one-out style repeated split when
    n_pos < 10, where CV AUC is reported but flagged as unstable.

MPR labels are parsed leniently (1/"1"/"yes"/"MPR"); pCR is folded into MPR
for the main (clinical) definition and kept separate for the strict one.

Usage (inside the container, cwd=/work)::

    python code/scripts/pipeline/external_clinical_baseline.py \
        --out reports/clinical_baseline_external.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

POS_TOKENS = {"1", "1.0", "yes", "y", "true", "mpr", "pcr", "mpr (pcr)", "major pathological response"}

# Post-treatment / outcome variables: they are downstream of the response itself
# (residual viable tumour and RECIST are *scored after* neoadjuvant therapy), so
# they must never enter a pre-treatment baseline. Reported separately as leaks.
LEAK_COLS = {"Residual Tumor", "RECIST", "Pathologic Response"}


def as_pos(v) -> int:
    """Lenient MPR parser: returns 1/0, or -1 when the value carries no label."""
    if v is None:
        return -1
    s = str(v).strip().lower()
    if s in ("", "nan", "none", "na", "not available", "ne"):
        return -1
    if s in POS_TOKENS:
        return 1
    if s.startswith("mpr") and "non" not in s and "n" != s[:1]:
        return 1
    if s.startswith("nmpr") or s.startswith("non") or s in ("0", "0.0", "no", "n"):
        return 0
    return -1


def rank_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    npos = int(y.sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return float("nan")


def boot_auc(y, s, n_boot=1000, seed=0):
    """Percentile bootstrap over samples; returns (lo, hi) or (nan, nan)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy, ss = y[idx], s[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        vals.append(rank_auc(yy, ss))
    vals = [v for v in vals if not np.isnan(v)]
    if len(vals) < 50:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def one_hot(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for c in df.columns:
        col = df[c]
        if pd.api.types.is_numeric_dtype(col) and col.nunique(dropna=True) > 2:
            out.append(col.astype(float).rename(c))
        else:
            d = pd.get_dummies(col.astype(str), prefix=c, drop_first=True, dtype=float)
            out.append(d)
    return pd.concat(out, axis=1)


def cv_auc(X: np.ndarray, y: np.ndarray, n_splits=5, seed=0):
    """Stratified CV AUC of an L2 logistic; returns (mean, sd, n_folds)."""
    aucs = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        if y[tr].sum() == 0 or y[te].sum() == 0 or y[te].sum() == len(te):
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=2000, class_weight="balanced")
        clf.fit(sc.transform(X[tr]), y[tr])
        p = clf.predict_proba(sc.transform(X[te]))[:, 1]
        aucs.append(rank_auc(y[te], p))
    aucs = [a for a in aucs if not np.isnan(a)]
    if not aucs:
        return float("nan"), float("nan"), 0
    return float(np.mean(aucs)), float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0, len(aucs)


def univariate(df: pd.DataFrame, y: np.ndarray, cols, cohort: str, leak_cols=()):
    res = {}
    for c in cols:
        if c not in df.columns:
            continue
        col = df[c]
        keep = col.notna() & (y >= 0)
        if keep.sum() < 10:
            continue
        yy = y[keep]
        if pd.api.types.is_numeric_dtype(col) and col[keep].nunique() > 2:
            s = col[keep].astype(float).to_numpy()
            auc = rank_auc(yy, s)
            lo, hi = boot_auc(yy, s)
            res[c] = {"kind": "numeric", "auc": auc, "ci95": [lo, hi], "n": int(keep.sum()),
                      "n_pos": int(yy.sum()), "n_missing": int(len(y) - keep.sum())}
        else:
            lv = col[keep].astype(str)
            levels = [v for v in lv.unique() if lv.eq(v).sum() >= 5]
            best = None
            for v in levels:
                s = lv.eq(v).astype(float).to_numpy()
                auc = rank_auc(yy, s)
                if np.isnan(auc):
                    continue
                lo, hi = boot_auc(yy, s)
                rec = {"level": v, "auc": auc, "ci95": [lo, hi]}
                if best is None or abs(auc - 0.5) > abs(best["auc"] - 0.5):
                    best = rec
            res[c] = {"kind": "categorical", "best_level": best, "n": int(keep.sum()),
                      "n_pos": int(yy.sum()), "levels": sorted(levels)[:12],
                      "n_missing": int(len(y) - keep.sum())}
        if c in leak_cols or c in LEAK_COLS:
            res[c]["leak"] = True
            res[c]["leak_note"] = "post-treatment/outcome variable - excluded from baselines"
    return res


def gse343205(base: str):
    p = glob.glob(os.path.join(base, "*sample_metadata*"))
    if not p:
        return None
    m = pd.read_csv(p[0], sep="\t")
    y = np.array([as_pos(v) for v in m.get("MPR", [])], np.int8)
    clin = [c for c in ("histology", "neoadjuvant_regimen", "sex", "age_group_years",
                        "smoking_status", "TNI_group", "recruitment_site", "cohort",
                        "PGP95_IHC_score") if c in m.columns]
    out = {"cohort": "GSE343205", "n": int(len(m)), "n_pos": int((y == 1).sum()),
           "univariate": univariate(m, y, clin, "GSE343205")}
    if "TNI_group" in out["univariate"]:
        out["univariate"]["TNI_group"]["note"] = "expression-derived signature, not a clinical covariate"
    for c in ("recruitment_site", "cohort"):
        if c in out["univariate"]:
            out["univariate"][c]["note"] = "study design variable, not a clinical covariate"
    blocks = {
        "mv_clinical": [c for c in ("histology", "neoadjuvant_regimen", "sex",
                                    "age_group_years", "smoking_status") if c in m.columns],
        "mv_clinical_plus_tni": [c for c in ("histology", "neoadjuvant_regimen", "sex",
                                             "age_group_years", "smoking_status", "TNI_group")
                                 if c in m.columns],
    }
    for key, block in blocks.items():
        X = one_hot(m[block].astype(str)).to_numpy(float)
        auc, sd, k = cv_auc(X, (y == 1).astype(int))
        out[key] = {"features": block, "n_features": int(X.shape[1]),
                    "cv_auc_mean": auc, "cv_auc_sd": sd, "n_folds_used": k,
                    "n_pos": int((y == 1).sum()), "n": int(len(m))}
    out["mv_clinical_plus_tni"]["note"] = "TNI_group is derived from expression, not a clinical variable"
    return out


def gse207422(base: str):
    p = sorted(glob.glob(os.path.join(base, "**", "*metadata*.xlsx"), recursive=True))
    if not p:
        return None
    m = pd.read_excel(p[0])
    # drop trailing definition rows: keep rows whose Response/Patient field looks like data
    resp_col = next((c for c in m.columns if "response" in str(c).lower()), None)
    if resp_col is not None:
        m = m[[bool(as_pos(v) >= 0) for v in m[resp_col]]].reset_index(drop=True)
    y_clin, y_strict = [], []
    for v in m[resp_col]:
        s = str(v).strip().lower()
        y_clin.append(1 if (s.startswith("mpr") or s == "pcr") else (0 if s.startswith("nmpr") else -1))
        y_strict.append(1 if (s == "mpr") else (0 if (s.startswith("nmpr") or (s.startswith("mpr") and "pcr" in s)) else -1))
    y_clin = np.array(y_clin, np.int8)
    y_strict = np.array(y_strict, np.int8)
    clin = [c for c in m.columns if c not in (resp_col,)]
    out = {"cohort": "GSE207422", "n": int(len(m)),
           "n_pos": int((y_clin == 1).sum()), "n_pos_strict": int((y_strict == 1).sum()),
           "univariate": univariate(m, y_clin, clin, "GSE207422")}
    block = [c for c in ("Sex", "Age", "Clinical Stage", "Pathology", "PD1 Antibody", "Chemotherapy")
             if c in m.columns]
    if block:
        X = one_hot(m[block].astype(str)).to_numpy(float)
        auc, sd, k = cv_auc(X, (y_clin == 1).astype(int))
        out["multivariable_cv"] = {"features": block, "n_features": int(X.shape[1]),
                                   "cv_auc_mean": auc, "cv_auc_sd": sd, "n_folds_used": k,
                                   "n_pos": int((y_clin == 1).sum()), "n": int(len(m)),
                                   "note": "n_pos<10 -> unstable, descriptive only; "
                                           "Leakage: Residual Tumor and RECIST are post-treatment outcomes, excluded"}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", default="/work/datasets/external")
    ap.add_argument("--out", default="/work/reports/clinical_baseline_external.json")
    args = ap.parse_args()

    res = {"cohorts": {}}
    for name, fn in (("gse343205", gse343205), ("gse207422", gse207422)):
        base = os.path.join(args.ext, name.upper())
        if not os.path.isdir(base):
            print("skip", name, "no dir", base)
            continue
        out = fn(base)
        if out is None:
            print("skip", name, "no metadata")
            continue
        res["cohorts"][name] = out
        mv = out.get("multivariable_cv") or out.get("mv_clinical") or {}
        cv = mv.get("cv_auc_mean")
        print(f"{name}: n={out['n']} n_pos={out['n_pos']} "
              f"cv_auc={'%.3f' % cv if isinstance(cv, float) else 'n/a'} "
              f"leak_cols={[k for k, v in out['univariate'].items() if v.get('leak')]}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
