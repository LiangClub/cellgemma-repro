"""Baseline-resolved statistics for the external decoder scores (CPU only).

Reads ``reports/external_random_baseline_<cohort>_scores.npz`` (per-sample scores
dumped by ``external_random_baseline.py --scores-npz``) and answers the only
question that decides whether the external number means anything:

    does the list-driven signature displacement beat (a) the immune-hot
    baseline expression, (b) a random list, (c) an order-shuffled list?

For every decoder it reports, with bootstrap CIs and paired differences:

  auc_pred        AUC of the 4-signature composite displacement
  auc_base        AUC of the immune-hot baseline itself (B-signature)
  auc_resid       AUC after least-squares residualisation on that baseline
  d_pred_base     paired bootstrap of auc_pred - auc_base
  p_null          empirical percentile of auc_pred inside null_gene / shuffle_ord
  auc_resid_null  same residualisation applied to every null replicate, so the
                  residual test is not silently compared against a raw null

Usage (cwd=/work)::

    python code/scripts/pipeline/external_baseline_analysis.py --cohort gse343205
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np


def rank_auc(y, s) -> float:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    npos, nneg = int(y.sum()), int(len(y) - y.sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    sv = s[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def ols_resid(z, b) -> np.ndarray:
    z = np.asarray(z, float)
    b = np.asarray(b, float)
    A = np.column_stack([np.ones(len(b)), b])
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    return z - A @ coef


def boot_ci(y, s, n_boot=1000, seed=0, resid_on=None):
    """Percentile CI of AUC, optionally residualising each replicate on resid_on."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    n = len(y)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy, ss = y[idx], s[idx]
        if resid_on is not None:
            ss = ols_resid(ss, np.asarray(resid_on, float)[idx])
        if yy.sum() in (0, len(yy)):
            continue
        out.append(rank_auc(yy, ss))
    out = np.array(out, float)
    if out.size == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def boot_diff(y, s1, s2, n_boot=1000, seed=0):
    """Paired bootstrap of AUC(s1) - AUC(s2) (same patients resampled)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int)
    s1 = np.asarray(s1, float)
    s2 = np.asarray(s2, float)
    n = len(y)
    d = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.sum() in (0, len(yy)):
            continue
        d.append(rank_auc(yy, s1[idx]) - rank_auc(yy, s2[idx]))
    d = np.array(d, float)
    if d.size == 0:
        return {"mean": float("nan"), "ci95": [float("nan"), float("nan")]}
    return {"mean": float(d.mean()),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_le_0": float((d <= 0).mean())}


def pct_of(v: float, dist) -> float:
    d = np.asarray([x for x in dist if np.isfinite(x)], float)
    if d.size == 0 or not np.isfinite(v):
        return float("nan")
    return float((d < v).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--scores", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    scores_path = args.scores or f"reports/external_random_baseline_{args.cohort}_scores.npz"
    out_path = args.out or f"reports/external_baseline_analysis_{args.cohort}.json"
    z = np.load(scores_path, allow_pickle=False)
    y = np.asarray(z["y"], int)
    base = np.asarray(z["baseline"], float)
    res = {"cohort": args.cohort, "n": int(len(y)), "n_pos": int(y.sum()),
           "scores": scores_path, "n_boot": args.n_boot,
           "auc_base": rank_auc(y, base),
           "auc_base_ci95": boot_ci(y, base, args.n_boot, args.seed),
           "decoders": {}}

    names = sorted({k.split("/")[0] for k in z.files if "/" in k})
    for name in names:
        real = np.asarray(z[f"{name}/real"], float)          # 2 x n : all, listed
        pred_all, pred_listed = real[0], real[1]
        r = {"auc_pred": rank_auc(y, pred_all),
             "auc_pred_ci95": boot_ci(y, pred_all, args.n_boot, args.seed),
             "auc_listed": rank_auc(y, pred_listed),
             "auc_resid": rank_auc(y, ols_resid(pred_all, base)),
             "auc_resid_ci95": boot_ci(y, pred_all, args.n_boot, args.seed, resid_on=base),
             "auc_resid_listed": rank_auc(y, ols_resid(pred_listed, base)),
             "d_pred_base": boot_diff(y, pred_all, base, args.n_boot, args.seed)}
        # residual test against the same residualisation applied to every replicate
        for src in ("null_gene", "shuffle_ord", "shuffle_sgn"):
            key = f"{name}/{src}"
            if key not in z.files:
                continue
            arr = np.asarray(z[key], float)                   # (2, n_rep, n) or (2*n_rep, n)
            if arr.ndim == 3:
                reps = arr[0]
            elif arr.ndim == 2 and arr.shape[0] > 2 and arr.shape[0] % 2 == 0:
                reps = arr.reshape(2, arr.shape[0] // 2, arr.shape[1])[0]
            else:
                reps = arr
            aucs_raw = [rank_auc(y, a) for a in reps]
            aucs_res = [rank_auc(y, ols_resid(a, base)) for a in reps]
            r[src] = {
                "auc_raw_mean": float(np.nanmean(aucs_raw)),
                "auc_raw_p2_5": float(np.nanpercentile(aucs_raw, 2.5)),
                "auc_raw_p97_5": float(np.nanpercentile(aucs_raw, 97.5)),
                "pct_of_dist_raw": pct_of(r["auc_pred"], aucs_raw),
                "auc_resid_mean": float(np.nanmean(aucs_res)),
                "auc_resid_p2_5": float(np.nanpercentile(aucs_res, 2.5)),
                "auc_resid_p97_5": float(np.nanpercentile(aucs_res, 97.5)),
                "pct_of_dist_resid": pct_of(r["auc_resid"], aucs_res),
                "n_rep": int(len(aucs_raw)),
            }
        res["decoders"][name] = r
        print(f"{name:10s} auc={r['auc_pred']:.3f} {r['auc_pred_ci95']} | resid={r['auc_resid']:.3f} "
              f"{r['auc_resid_ci95']} | d(base)={r['d_pred_base']['mean']:+.3f} "
              f"{r['d_pred_base']['ci95']} | p_null={r.get('null_gene', {}).get('pct_of_dist_raw', float('nan')):.2f}",
              flush=True)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump(res, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
