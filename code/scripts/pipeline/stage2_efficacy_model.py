# -*- coding: utf-8 -*-
"""四步漏斗的第 3、4 步：患者级门禁融合 + 校准/不确定性。

静态基线：治疗前 T 细胞区室的 4 个免疫签名（等权 z 均值）
动态虚拟：Stage-2 单元得分聚合（上皮凋亡中位/Q75、顽固比例、T 细胞毒 Q75、T 抗原呈递中位）
门禁：LOOCV 下「基线」vs「基线+动态」的患者级 AUROC，配对 bootstrap + 标签置换；
      只有动态特征显著提升才保留，否则回退基线。
校准：LOO 残差做 split-conformal（90%），报覆盖率与平均区间宽度。
"""
import argparse
import csv
import json
import os

import numpy as np

BASE_SIGS = ["ifng_18", "cytolytic", "exhaustion", "t_cell_inflamed"]


def load_scores(root):
    rows = list(csv.DictReader(open(os.path.join(root, "unit_scores.csv"), encoding="utf-8-sig")))
    for r in rows:
        r["n_cells"] = int(r["n_cells"])
        for k in ("apoptosis", "mhc1", "resistance", "cytotoxic"):
            r[k] = float(r[k]) if r[k] not in ("", "nan") else np.nan
    return rows


def load_units(root):
    shape = [int(x) for x in open(os.path.join(root, "units_shape.txt")).read().split()]
    genes = open(os.path.join(root, "units_genes.txt"), encoding="utf-8").read().split()
    X = np.fromfile(os.path.join(root, "units_expr.bin"), dtype=np.float32).reshape(shape[0], shape[1])
    meta = list(csv.DictReader(open(os.path.join(root, "units_meta.csv"), encoding="utf-8-sig")))
    return X, genes, meta


def load_labels(path):
    lab = {}
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        eff = (r.get("effect") or "").strip()
        if eff in ("MPR", "pCR"):
            lab[r["patient"]] = 1
        elif eff in ("non-MPR", "NMPR"):
            lab[r["patient"]] = 0
    return lab


def baseline_features(X, genes, meta, sigs):
    gi = {g.upper(): i for i, g in enumerate(genes)}
    sets = {k: [gi[g.upper()] for g in sigs.get(k, []) if g.upper() in gi] for k in BASE_SIGS}
    t_idx = [i for i, m in enumerate(meta) if m["celltype"] == "Tcell" and m["Group"] == "Pre"]
    pats = sorted({meta[i]["P_ID"] for i in t_idx})
    raw = {}
    for p in pats:
        idx = [i for i in t_idx if meta[i]["P_ID"] == p]
        raw[p] = {k: float(np.mean(X[np.ix_(idx, v)])) if v else np.nan for k, v in sets.items()}
    # 每个签名跨病人 z 化后等权平均
    out = {}
    for k in BASE_SIGS:
        v = np.array([raw[p][k] for p in pats], dtype=float)
        mu, sd = np.nanmean(v), np.nanstd(v)
        for p, x in zip(pats, v):
            out.setdefault(p, {})[k] = float((x - mu) / sd) if sd > 0 else 0.0
    return {p: float(np.mean([out[p][k] for k in BASE_SIGS])) for p in pats}, sets


def dynamic_features(scores):
    """按病人聚合：上皮凋亡中位/Q75/顽固比例、T 细胞毒 Q75、T 抗原呈递中位。"""
    by = {}
    for r in scores:
        by.setdefault((r["P_ID"], r["celltype"]), []).append(r)
    pats = sorted({r["P_ID"] for r in scores})
    feats = {}
    for p in pats:
        epi = by.get((p, "Epithelial"), [])
        tc = by.get((p, "Tcell"), [])
        ap = np.array([x["apoptosis"] for x in epi], dtype=float)
        ap = ap[~np.isnan(ap)]
        cy = np.array([x["cytotoxic"] for x in tc], dtype=float)
        cy = cy[~np.isnan(cy)]
        mh = np.array([x["mhc1"] for x in tc], dtype=float)
        mh = mh[~np.isnan(mh)]
        feats[p] = {
            "epi_apop_med": float(np.median(ap)) if len(ap) else np.nan,
            "epi_apop_q75": float(np.percentile(ap, 75)) if len(ap) else np.nan,
            "epi_resistant_ratio": float(np.mean(ap < 0)) if len(ap) else np.nan,
            "t_cyto_q75": float(np.percentile(cy, 75)) if len(cy) else np.nan,
            "t_mhc_med": float(np.median(mh)) if len(mh) else np.nan,
        }
    return feats


def auc(y, s):
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def loocv_logit(X, y, C=1.0, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    n = len(y)
    prob = np.zeros(n)
    for i in range(n):
        tr = np.ones(n, bool); tr[i] = False
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=seed)
        m.fit(sc.transform(X[tr]), y[tr])
        prob[i] = m.predict_proba(sc.transform(X[i:i + 1]))[0, 1]
    return prob


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/work/_eff")
    ap.add_argument("--labels", default="/work/datasets/atlas-zuominglei/qc/labels.csv")
    ap.add_argument("--sigs", default="/work/code/scripts/pipeline/signatures.json")
    ap.add_argument("--out", default="/work/reports/stage2_efficacy.json")
    args = ap.parse_args()

    scores = load_scores(args.root)
    X, genes, meta = load_units(args.root)
    sigs = json.load(open(args.sigs, encoding="utf-8"))
    labels = load_labels(args.labels)
    base, sets = baseline_features(X, genes, meta, sigs)
    dyn = dynamic_features(scores)
    print("panel coverage:", {k: len(v) for k, v in sets.items()})
    print("patients with baseline:", len(base), "dynamic:", len(dyn), "labels:", len(labels))

    pats = [p for p in sorted(set(base) & set(dyn) & set(labels))]
    y = np.array([labels[p] for p in pats], dtype=int)
    print("n:", len(pats), "MPR:", int(y.sum()), "non-MPR:", int((1 - y).sum()), pats)

    b = np.array([[base[p]] for p in pats], dtype=float)
    dnames = list(next(iter(dyn.values())).keys())
    d = np.array([[dyn[p][k] for k in dnames] for p in pats], dtype=float)
    d = np.nan_to_num(d, nan=0.0)

    res = {}
    for name, Xm in (("baseline", b), ("baseline_dynamic", np.hstack([b, d])), ("dynamic_only", d)):
        prob = loocv_logit(Xm, y)
        res[name] = {"auc": auc(y, prob), "prob": prob.tolist(), "n_features": int(Xm.shape[1])}

    # 配对 bootstrap：差值
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(2000):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) < 2:
            continue
        a1 = auc(y[idx], np.array(res["baseline_dynamic"]["prob"])[idx])
        a0 = auc(y[idx], np.array(res["baseline"]["prob"])[idx])
        diffs.append(a1 - a0)
    diffs = np.array(diffs)
    delta_ci = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))

    # 标签置换检验
    obs = res["baseline_dynamic"]["auc"] - res["baseline"]["auc"]
    perm = []
    for _ in range(1000):
        yp = rng.permutation(y)
        p1 = loocv_logit(np.hstack([b, d]), yp)
        p0 = loocv_logit(b, yp)
        perm.append(auc(yp, p1) - auc(yp, p0))
    p_perm = float((np.sum(np.array(perm) >= obs) + 1) / (len(perm) + 1))

    # split-conformal（LOO 残差，90%）
    prob = np.array(res["baseline_dynamic"]["prob"])
    resid = np.abs(y - prob)
    q = float(np.percentile(resid, 90))
    lo = np.clip(prob - q, 0, 1)
    hi = np.clip(prob + q, 0, 1)
    cover = float(np.mean((y >= lo) & (y <= hi)))

    gate = bool(delta_ci[0] > 0 and p_perm < 0.05)
    out = {
        "n": len(pats), "n_mpr": int(y.sum()), "patients": pats,
        "dyn_features": dnames,
        "results": {k: {"auc": v["auc"], "n_features": v["n_features"]} for k, v in res.items()},
        "delta_auc": float(obs), "delta_ci95": delta_ci, "perm_p": p_perm,
        "gate_pass": gate,
        "conformal": {"q90": q, "coverage": cover, "mean_width": float(np.mean(hi - lo))},
        "prob": prob.tolist(), "y": y.tolist(),
        "panel_coverage": {k: len(v) for k, v in sets.items()},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("n", "n_mpr", "results", "delta_auc", "delta_ci95", "perm_p", "gate_pass", "conformal")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
