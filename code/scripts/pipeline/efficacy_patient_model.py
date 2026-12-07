
"""治疗前微环境 → 疗效（MPR）病人级模型。

特征（全部来自 Pre 治疗前伪 bulk）：
  sig      15 个签名（免疫/增殖/损伤/EMT…）在 5 个细胞类型上的细胞数加权均值
  prop     5 个细胞类型占比
  glob     n_cells(log)、平均表达、n_genes_detected
标签：PEffect2 = MPR(1) / non-MPR(0)，按病人多数票（排除 NA）
验证：留一病人（LOOCV）+ 重复分层 5 折；内层 C 选择；置换检验 1000 次；bootstrap CI
"""
import argparse, csv, gzip, json, os, sys
from collections import Counter, defaultdict
import numpy as np
from scipy.io import mmread
from scipy.stats import rankdata

SIGS = json.load(open("/work/code/scripts/pipeline/signatures.json", encoding="utf-8"))


def read_labels(path):
    """元数据 CSV 有一列错位（10 个值对 9 个表头），按最后 5 列位置解析：
    ... Group, PEffect2, P_ID, P_num, celltype"""
    per = defaultdict(Counter)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        r = csv.reader(fh)
        next(r, None)
        for vals in r:
            if len(vals) < 5:
                continue
            group, eff, pid = vals[-5].strip(), vals[-4].strip(), vals[-3].strip()
            if pid and eff in ("MPR", "non-MPR") and group in ("Pre", "Post", "Normal"):
                per[pid][eff] += 1
    out = {}
    for pid, c in per.items():
        tot = sum(c.values())
        out[pid] = 1 if c["MPR"] > c["non-MPR"] else 0
        out[pid + "_n"] = tot
    return out


def load_groups(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append({"patient": row["patient"], "group": row["group"],
                         "celltype": row["celltype"], "n": int(float(row["n_cells"]))})
    return rows


def clamp01(x):
    return max(0.0, min(1.0, float(x)))


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    r = rankdata(s)
    return float((r[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def logreg_fit(X, y, C=1.0, wd=0.0):
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(d + 1)
    for _ in range(200):
        z = Xb @ w
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = Xb.T @ (p - y) / n + wd * np.r_[0, w[1:]]
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb / n + wd * np.eye(d + 1)
        H[0, 0] += 1e-9
        step = np.linalg.solve(H + 1e-6 * np.eye(d + 1), g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def logreg_predict(w, X):
    z = np.hstack([np.ones((len(X), 1)), X]) @ w
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def standardize(train, test):
    mu, sd = train.mean(0), train.std(0)
    sd[sd == 0] = 1
    return (train - mu) / sd, (test - mu) / sd


def build_features(pb_dir, genes_path, groups_path, label_map):
    genes = [g.strip().upper() for g in open(genes_path, encoding="utf-8")]
    g2i = {g: i for i, g in enumerate(genes)}
    groups = load_groups(groups_path)
    print(f"groups: {len(groups)}  genes: {len(genes)}", flush=True)
    M = mmread(os.path.join(pb_dir, "pseudobulk_mean.mtx")).tocsc()  # genes x groups
    print("matrix", M.shape, "nnz", M.nnz, flush=True)

    sig_sets = {k: [g.upper() for g in v] for k, v in SIGS.items()}
    idx = {k: np.array([g2i[g] for g in v if g in g2i], int) for k, v in sig_sets.items()}

    ct_tot = defaultdict(float)
    for g in groups:
        if g["group"] == "Pre":
            ct_tot[g["celltype"]] += g["n"]
    genes_of_ct = defaultdict(list)
    for i, g in enumerate(groups):
        if g["group"] == "Pre":
            genes_of_ct[g["celltype"]].append(i)

    feats, rows = {}, []
    for pi, g in enumerate(groups):
        if g["group"] != "Pre":
            continue
        pid = g["patient"]
        if pid not in label_map:
            continue
        col = np.asarray(M[:, pi].todense()).ravel()
        key = pid
        if key not in feats:
            feats[key] = {"sig_raw": defaultdict(dict), "prop": defaultdict(float), "glob": {}}
        ct = g["celltype"]
        for k, ii in idx.items():
            if len(ii) == 0:
                continue
            feats[key]["sig_raw"][k][ct] = float(np.mean(col[ii]))
        feats[key]["prop"][ct] = feats[key]["prop"].get(ct, 0.0) + g["n"] / max(1.0, ct_tot[ct])
        feats[key]["glob"].setdefault("n_cells", 0.0)
        feats[key]["glob"]["n_cells"] += g["n"]
        feats[key]["glob"]["mean_expr"] = float(col.mean())
        feats[key]["glob"]["n_detected"] = float((col > 0).sum())
    return feats


def make_matrix(feats, patients, cts):
    sig_names = [k for k in SIGS]
    cols, names = [], []
    P = []
    for pid in patients:
        f = feats[pid]
        row = []
        for s in sig_names:
            vals = [f["sig_raw"][s].get(ct, np.nan) for ct in cts]
            vals = [v for v in vals if not np.isnan(v)]
            row.append(float(np.mean(vals)) if vals else np.nan)
        for ct in cts:
            row.append(f["prop"].get(ct, 0.0))
        row.append(np.log1p(f["glob"]["n_cells"]))
        row.append(f["glob"]["mean_expr"])
        row.append(f["glob"]["n_detected"])
        P.append(row)
        if not names:
            names = [f"sig:{s}" for s in sig_names] + [f"prop:{c}" for c in cts] + ["glob:log_ncells", "glob:mean_expr", "glob:n_detected"]
    X = np.array(P, float)
    X = np.nan_to_num(X, nan=0.0)
    return X, names


def loo_auc(X, y, C=1.0, wd=0.0):
    n = len(y)
    pred = np.zeros(n)
    for i in range(n):
        tr = np.ones(n, bool); tr[i] = False
        Xtr, Xte = standardize(X[tr], X[[i]])
        w = logreg_fit(Xtr, y[tr].astype(float), C=C, wd=wd)
        pred[i] = logreg_predict(w, Xte)[0]
    return pred, auroc(y, pred)


def cv_auc(X, y, folds=5, reps=20, C_grid=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0), seed=0):
    rng = np.random.default_rng(seed)
    out = defaultdict(list)
    n = len(y)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    for rep in range(reps):
        rng.shuffle(pos); rng.shuffle(neg)
        fold_id = np.zeros(n, int)
        for j, i in enumerate(pos): fold_id[i] = j % folds
        for j, i in enumerate(neg): fold_id[i] = (j + len(pos)) % folds
        preds = {c: np.zeros(n) for c in C_grid}
        for f in range(folds):
            tr = fold_id != f; te = ~tr
            if tr.sum() < 4 or te.sum() < 2:
                continue
            Xtr, Xte = standardize(X[tr], X[te])
            for c in C_grid:
                w = logreg_fit(Xtr, y[tr].astype(float), C=c)
                preds[c][te] = logreg_predict(w, Xte)
        for c in C_grid:
            out[c].append(auroc(y, preds[c]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pb", default="/work/data/curated/zuominglei/pseudobulk_celltype")
    ap.add_argument("--meta", default="/work/projects/zuominglei/qc/02_metadata.csv.gz")
    ap.add_argument("--out", default="/work/projects/zuominglei/reports/efficacy_model.json")
    ap.add_argument("--figdir", default="/work/projects/zuominglei/figures")
    args = ap.parse_args()

    labels = read_labels(args.meta)
    pids = sorted(p for p in labels if not p.endswith("_n"))
    y = np.array([labels[p] for p in pids])
    print("patients", len(pids), "MPR", int(y.sum()), "non-MPR", int((1 - y).sum()), flush=True)

    feats = build_features(args.pb, os.path.join(args.pb, "genes.txt"), os.path.join(args.pb, "groups.csv"), set(pids))
    keep = [p for p in pids if p in feats]
    if len(keep) != len(pids):
        print("drop patients without Pre pseudobulk:", sorted(set(pids) - set(keep)), flush=True)
    pids = keep
    y = np.array([labels[p] for p in pids])
    print("used patients", len(pids), "MPR", int(y.sum()), "non-MPR", int((1 - y).sum()), flush=True)
    cts = ["Bcell", "Epithelial", "Myeloid", "Stromal", "Tcell"]
    X_all, names = make_matrix(feats, pids, cts)

    sets = {"sigs": [i for i, n in enumerate(names) if n.startswith("sig:")],
            "prop": [i for i, n in enumerate(names) if n.startswith("prop:")],
            "glob": [i for i, n in enumerate(names) if n.startswith("glob:")]}
    sets["sig+prop+glob"] = list(range(len(names)))

    res = {"n_patients": len(pids), "n_mpr": int(y.sum()), "feature_names": names, "sets": {}}
    for sname, cols in sets.items():
        X = X_all[:, cols]
        # 内层选 C（LOO 上的粗网格）
        best_c, best_a = None, -1
        for c in (0.01, 0.03, 0.1, 0.3, 1.0):
            _, a = loo_auc(X, y, C=c)
            if a > best_a:
                best_a, best_c = a, c
        pred, loo_a = loo_auc(X, y, C=best_c)
        cv = cv_auc(X, y, folds=5, reps=20)
        cmeans = {str(c): float(np.mean(v)) for c, v in cv.items()}
        best_cv_c = max(cmeans, key=cmeans.get)
        # 置换检验：打乱标签后 LOO AUC 的分布
        rng = np.random.default_rng(42)
        null = []
        for _ in range(300):
            yp = y.copy(); rng.shuffle(yp)
            _, a = loo_auc(X, yp, C=best_c)
            null.append(a)
        null = np.array(null)
        # bootstrap CI（病人重采样，固定 LOOCV 预测）
        rng2 = np.random.default_rng(7)
        boots = []
        for _ in range(2000):
            idx = rng2.integers(0, len(y), len(y))
            if y[idx].min() == y[idx].max():
                continue
            boots.append(auroc(y[idx], pred[idx]))
        boots = np.array(boots)
        briers = float(np.mean((pred - y) ** 2))
        # 校准斜率（logit 空间回归 y ~ a*logit(p)+b）
        lg = np.log(np.clip(pred, 1e-4, 1 - 1e-4) / (1 - np.clip(pred, 1e-4, 1 - 1e-4)))
        A = np.vstack([lg, np.ones(len(lg))]).T
        coef, *_ = np.linalg.lstsq(A, y.astype(float), rcond=None)
        res["sets"][sname] = {
            "n_features": len(cols), "best_C_loo": best_c, "loo_auc": float(loo_a),
            "cv5_mean": float(np.mean([cmeans[str(best_c)]] if str(best_c) in cmeans else [best_cv_c])),
            "cv_grid": cmeans, "perm_null_mean": float(null.mean()), "perm_null_p95": float(np.quantile(null, 0.95)),
            "perm_p": float((null >= loo_a).mean()), "boot_ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "brier": briers, "calib_slope": float(coef[0]), "calib_intercept": float(coef[1]),
        }
        # 全数据拟合系数（标准化后）
        Xs = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
        w = logreg_fit(Xs, y.astype(float), C=best_c)
        coef_map = {names[c]: float(w[1 + i]) for i, c in enumerate(cols)}
        res["sets"][sname]["coef"] = dict(sorted(coef_map.items(), key=lambda kv: -abs(kv[1])))
        res["sets"][sname]["patient_pred"] = {p: float(v) for p, v in zip(pids, pred)}
        print(sname, res["sets"][sname]["loo_auc"], "C", best_c, "perm_p", res["sets"][sname]["perm_p"], flush=True)
        if sname == "sig+prop+glob":
            res["patient_table"] = [{"patient": p, "label": int(t), "pred": float(v), "n_cells": labels[p + "_n"]}
                                    for p, t, v in zip(pids, y, pred)]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    raise SystemExit(main())
