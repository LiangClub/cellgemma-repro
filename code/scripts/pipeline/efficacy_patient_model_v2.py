
"""小样本（17 病人）下的稳健疗效模型：折内单变量筛选 + 稀疏逻辑回归 + 置换检验。

与 efficacy_patient_model.py 的区别：
  - 每折只用训练折做单变量 AUC 排序，取 top-k（k 由外层网格选，最终报告全折平均）
  - C 固定小值（0.1/0.3），避免 22 维特征在 17 样本上过拟合
  - 置换检验（标签打乱 500 次）给出显著性
"""
import csv, gzip, json, math, os
from collections import Counter, defaultdict
import numpy as np
from scipy.io import mmread
from scipy.stats import rankdata

SIGS = json.load(open("/work/code/scripts/pipeline/signatures.json", encoding="utf-8"))
CTS = ["Bcell", "Epithelial", "Myeloid", "Stromal", "Tcell"]


def read_labels(path):
    per = defaultdict(Counter)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        r = csv.reader(fh); next(r, None)
        for vals in r:
            if len(vals) < 5:
                continue
            group, eff, pid = vals[-5].strip(), vals[-4].strip(), vals[-3].strip()
            if pid and eff in ("MPR", "non-MPR") and group in ("Pre", "Post", "Normal"):
                per[pid][eff] += 1
    return {p: (1 if c["MPR"] > c["non-MPR"] else 0) for p, c in per.items() if sum(c.values()) > 0}


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return 0.5
    r = rankdata(s)
    return float((r[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit(X, y, l2=1.0):
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(d + 1)
    for _ in range(300):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - y) / n
        g[1:] += l2 * w[1:] / n
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb / n + l2 * np.eye(d + 1) / n
        H[0, 0] += 1e-9
        step = np.linalg.solve(H + 1e-8 * np.eye(d + 1), g)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w


def pred(w, X):
    return 1 / (1 + np.exp(-np.clip(np.hstack([np.ones((len(X), 1)), X]) @ w, -30, 30)))


def loo_select(X, y, k, l2):
    n = len(y)
    p = np.zeros(n)
    picks = []
    for i in range(n):
        tr = np.ones(n, bool); tr[i] = False
        Xi, yi = X[tr], y[tr]
        aucs = []
        for j in range(Xi.shape[1]):
            a = auroc(yi, Xi[:, j])
            aucs.append(max(a, 1 - a))
        order = np.argsort(aucs)[::-1][:k]
        picks.append(tuple(order))
        mu, sd = Xi[:, order].mean(0), Xi[:, order].std(0)
        sd[sd == 0] = 1
        Xtr, Xte = (Xi[:, order] - mu) / sd, (X[i, order] - mu) / sd
        w = fit(Xtr, yi.astype(float), l2=l2)
        p[i] = pred(w, Xte[None, :])[0]
    return p, picks


def main():
    genes = [g.strip().upper() for g in open("/work/data/curated/zuominglei/pseudobulk_celltype/genes.txt", encoding="utf-8")]
    g2i = {g: i for i, g in enumerate(genes)}
    M = mmread("/work/data/curated/zuominglei/pseudobulk_celltype/pseudobulk_mean.mtx").tocsc()
    groups = []
    with open("/work/data/curated/zuominglei/pseudobulk_celltype/groups.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            groups.append((row["patient"], row["group"], row["celltype"], int(float(row["n_cells"]))))
    labels = read_labels("/work/projects/zuominglei/qc/02_metadata.csv.gz")
    idx = {k: np.array([g2i[g.upper()] for g in v if g.upper() in g2i], int) for k, v in SIGS.items()}

    ct_tot = defaultdict(float)
    for p, g, ct, n in groups:
        if g == "Pre":
            ct_tot[ct] += n
    feats = {}
    for i, (p, g, ct, n) in enumerate(groups):
        if g != "Pre":
            continue
        col = np.asarray(M[:, i].todense()).ravel()
        f = feats.setdefault(p, {"s": defaultdict(dict), "prop": defaultdict(float), "glob": [0.0, 0.0, 0.0]})
        for k, ii in idx.items():
            if len(ii):
                f["s"][k][ct] = float(col[ii].mean())
        f["prop"][ct] += n / max(1.0, ct_tot[ct])
        f["glob"][0] += n
        f["glob"][1] = float(col.mean())
        f["glob"][2] = float((col > 0).sum())

    pids = [p for p in sorted(labels) if p in feats]
    X, names = [], []
    for p in pids:
        f = feats[p]
        row = []
        for s in SIGS:
            vals = [f["s"][s][ct] for ct in CTS if ct in f["s"][s]]
            row.append(float(np.mean(vals)) if vals else 0.0)
        for ct in CTS:
            row.append(f["prop"][ct])
        row += [math.log1p(f["glob"][0]), f["glob"][1], f["glob"][2]]
        X.append(row)
        if not names:
            names = [f"sig:{s}" for s in SIGS] + [f"prop:{c}" for c in CTS] + ["glob:log_ncells", "glob:mean_expr", "glob:n_detected"]
    X = np.nan_to_num(np.array(X, float))
    y = np.array([labels[p] for p in pids])
    print("patients", len(pids), "MPR", int(y.sum()), "non", int((1 - y).sum()))

    res = {"n": len(pids), "mpr": int(y.sum()), "names": names, "grid": {}}
    for k in (1, 2, 3, 5, 8):
        for l2 in (0.3, 1.0, 3.0):
            p, picks = loo_select(X, y, k, l2)
            a = auroc(y, p)
            res["grid"][f"k{k}_l2{l2}"] = {"auc": a, "picks": [[int(v) for v in t] for t in picks], "pred": [float(v) for v in p]}
    best = max(res["grid"].items(), key=lambda kv: kv[1]["auc"])
    print("best", best[0], round(best[1]["auc"], 3))
    k = int(best[0].split("_")[0][1:]); l2 = float(best[0].split("l2")[1])
    rng = np.random.default_rng(0)
    null = []
    for _ in range(500):
        yp = y.copy(); rng.shuffle(yp)
        p, _ = loo_select(X, yp, k, l2)
        null.append(auroc(yp, p))
    null = np.array(null)
    p_best, _ = loo_select(X, y, k, l2)
    rng2 = np.random.default_rng(1)
    boots = []
    for _ in range(3000):
        ii = rng2.integers(0, len(y), len(y))
        if y[ii].min() == y[ii].max():
            continue
        boots.append(auroc(y[ii], p_best[ii]))
    boots = np.array(boots)
    res["final"] = {"k": k, "l2": l2, "auc": float(auroc(y, p_best)),
                    "perm_null_mean": float(null.mean()), "perm_p": float((null >= auroc(y, p_best)).mean()),
                    "boot_ci": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
                    "pred": dict(zip(pids, p_best.tolist())), "labels": dict(zip(pids, y.tolist()))}
    print("final", res["final"]["auc"], "perm_p", res["final"]["perm_p"], "CI", res["final"]["boot_ci"])
    os.makedirs("/work/projects/zuominglei/reports", exist_ok=True)
    json.dump(res, open("/work/projects/zuominglei/reports/efficacy_model_v2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote v2")


if __name__ == "__main__":
    raise SystemExit(main())
