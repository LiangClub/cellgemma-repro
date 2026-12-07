
"""用「默认 MLP」（官方 13 个 decoder）与「我们训练的 decoder」分别提取特征，预测 MPR 疗效，对比。

每个病人取其所有 Pre 条件（来自 cohort_pairs_v2 的 conds），用同一份生成列表
（gen_cellline_queue）分别用 13 个官方 decoder + cellline_ho 解码，得到：
  n_listed        列表长度
  pred_l2         列表基因上的 δ 平均绝对值（幅度）
  prior_corr      δ 与 drug-blind 先验的相关
  up_frac         上升基因占比
病人级特征 = 该病人所有条件的均值；模型 = LOOCV + 折内选 2 特征 + L2=0.3（与 docs/47 同协议）。
标签：PEffect2 多数票（MPR=1）。
"""
import csv, glob, gzip, json, os, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "/work/code")
from cellgemma_qa.decoder import Decoder
from cellgemma_qa.output_qa import parse_gene_list

DECODERS = ["tahoe", "sciplex", "l1000", "emeraldbay", "dong", "parse", "tisch",
            "norman", "k562", "hepg2", "jurkat", "rpe1", "vcc"]
ORDER = ["tahoe", "sciplex", "l1000", "emeraldbay", "dong", "parse", "tisch",
         "norman", "k562", "hepg2", "jurkat", "rpe1", "vcc", "cellline_ho"]


def read_labels(path):
    per = defaultdict(Counter)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        r = csv.reader(fh); next(r, None)
        for v in r:
            if len(v) < 5:
                continue
            g, eff, pid = v[-5].strip(), v[-4].strip(), v[-3].strip()
            if pid and eff in ("MPR", "non-MPR"):
                per[pid][eff] += 1
    return {p: (1 if c["MPR"] > c["non-MPR"] else 0) for p, c in per.items()}


def auroc(y, s):
    from scipy.stats import rankdata
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return 0.5
    r = rankdata(s)
    return float((r[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit(X, y, l2=0.3):
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X]); w = np.zeros(d + 1)
    for _ in range(300):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - y) / n; g[1:] += l2 * w[1:] / n
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb / n + l2 * np.eye(d + 1) / n
        H[0, 0] += 1e-9
        step = np.linalg.solve(H + 1e-8 * np.eye(d + 1), g); w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w


def loo_auc(X, y, k=2, l2=0.3):
    n = len(y); p = np.zeros(n)
    for i in range(n):
        tr = np.ones(n, bool); tr[i] = False
        Xi, yi = X[tr], y[tr]
        aucs = [max(auroc(yi, Xi[:, j]), 1 - auroc(yi, Xi[:, j])) for j in range(Xi.shape[1])]
        idx = np.argsort(aucs)[::-1][:k]
        mu, sd = Xi[:, idx].mean(0), Xi[:, idx].std(0); sd[sd == 0] = 1
        w = fit((Xi[:, idx] - mu) / sd, yi.astype(float), l2)
        p[i] = 1 / (1 + np.exp(-np.clip(np.r_[1, (X[i, idx] - mu) / sd] @ w, -30, 30)))
    return auroc(y, p), p


def main():
    z = np.load("/work/data/curated/zuominglei/pairs/cohort_pairs_v2.npz", allow_pickle=True)
    genes = [str(g) for g in z["genes"]]; g2i = {g.upper(): i for i, g in enumerate(genes)}
    pre = np.asarray(z["pre_pb"], float).reshape(len(z["conds"]), -1)
    delta = np.asarray(z["pert_pb"], float).reshape(len(z["conds"]), -1) - pre
    conds = [str(c) for c in z["conds"]]
    labels = read_labels("/work/projects/zuominglei/qc/02_metadata.csv.gz")

    items_cache = {}
    for ci, c in enumerate(conds):
        its = []
        for f in sorted(glob.glob(f"/work/data/curated/zuominglei/pairs/gen_cellline_queue/gen_{c}_s*.txt")):
            its += parse_gene_list(open(f, encoding="utf-8", errors="replace").read())[0]
        items_cache[c] = its

    decs = {d: Decoder.from_dir(f"/work/model/decoders/{d}") for d in DECODERS}
    decs["cellline_ho"] = Decoder.from_dir("/work/model/decoders_local/zuominglei/cellline_ho")

    table = {}
    for name in ORDER:
        dec = decs[name]
        per = defaultdict(lambda: defaultdict(list))
        for ci, c in enumerate(conds):
            pid = c.split("__")[0]
            if pid not in labels or not items_cache[c]:
                continue
            td = delta[ci]; prior = (delta.sum(0) - td) / max(1, len(delta) - 1)
            xb = np.clip(pre[ci] + prior, 0, None)
            dv = dec.reconstruct(items_cache[c], g2i, xb, 0, rank_scope="sign", sign_clamp=True)["delta"]
            gi = np.array([g2i[g.upper()] for s, g in items_cache[c] if g.upper() in g2i])
            if len(gi) < 10:
                continue
            d = dv[gi]; pr = prior[gi]
            n = len(items_cache[c])
            per[pid]["n_listed"].append(n)
            per[pid]["pred_l2"].append(float(np.mean(np.abs(d))))
            sd = np.std(d) * np.std(pr)
            per[pid]["prior_corr"].append(float(np.mean((d - d.mean()) * (pr - pr.mean())) / sd) if sd > 0 else 0.0)
            per[pid]["up_frac"].append(float((d > 0).mean()))
        pids = [p for p in sorted(per) if labels[p] in (0, 1)]
        if len(pids) < 8:
            table[name] = {"n": len(pids), "note": "too few"}
            continue
        y = np.array([labels[p] for p in pids])
        F = np.array([[np.mean(per[p][k]) for k in ("n_listed", "pred_l2", "prior_corr", "up_frac")] for p in pids])
        ones = {}
        for j, k in enumerate(("n_listed", "pred_l2", "prior_corr", "up_frac")):
            ones[k] = auroc(y, F[:, j])
        auc, pred = loo_auc(F, y, k=2, l2=0.3)
        table[name] = {"n": len(pids), "mpr": int(y.sum()), "single": ones, "loo_auc_k2": auc,
                       "pred": dict(zip(pids, pred.tolist()))}
        print(f"{name:12s} n={len(pids):2d} AUC(k2)={auc:.3f}  single: " +
              " ".join(f"{k}={v:.2f}" for k, v in ones.items()), flush=True)

    json.dump(table, open("/work/projects/zuominglei/reports/efficacy_decoder_compare.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("wrote compare json")


if __name__ == "__main__":
    raise SystemExit(main())
