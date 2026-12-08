"""E-N19 · 目标端去混淆：Δ_clean = Δ − prior − β·(pre − cmean)，5 折患者级 CV（条件级）。

对每个训练折、每个细胞类型：
  x_i = pre_i − ct_mean_pre      （回均值方向）
  y_i = Δ_i − ct_prior           （扣先验后的目标）
  β   = Σ_i <x_i, y_i> / Σ_i <x_i, x_i>        （逐基因最小二乘，最简版本）
训练：8 维特征（同 指南）→ 拟合 target_clean = y − β·x
预测：prior + β·x + resid_pred
评估：r_final vs r_prior vs r_meanrev；另报 r_resid（残差预测 vs target_clean）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402


def load_gen(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return parse_gene_list(fh.read())[0]


def build_conditions(z, gen_dir):
    genes = [str(g) for g in z["genes"]]
    gidx = {g: i for i, g in enumerate(genes)}
    pre = z["pre_pb"][:, 0, :].astype(np.float32)
    pert = z["pert_pb"][:, 0, :].astype(np.float32)
    pid = [str(p) for p in z["pid"]]
    ctn = [str(c) for c in z["celltype"]]
    conds_raw = [str(c) for c in z["conds"]]

    groups = defaultdict(list)
    for i, (p, c) in enumerate(zip(pid, ctn)):
        groups[f"{p}__{c}"].append(i)

    names, X_pre, D, lists, pats, cts = [], [], [], [], [], []
    for key in sorted(groups):
        rows = groups[key]
        x_pre = pre[rows].mean(0)
        delta = (pert[rows] - pre[rows]).mean(0)
        cand = os.path.join(gen_dir, f"gen_{conds_raw[rows[0]]}_s0.txt")
        if not os.path.exists(cand):
            cand = os.path.join(gen_dir, f"gen_{key}_s0.txt")
        if not os.path.exists(cand):
            continue
        toks = load_gen(cand)
        if not toks:
            continue
        names.append(key); X_pre.append(x_pre); D.append(delta); lists.append(toks)
        pats.append(key.split("__")[0]); cts.append(key.split("__")[1])
    return genes, gidx, names, np.stack(X_pre), np.stack(D), lists, pats, cts


def feats_for(tokens, ct_mean, prior, gidx, G):
    F = np.zeros((G, 8), dtype=np.float32)
    L = max(len(tokens), 1)
    for r, (s, g) in enumerate(tokens):
        gi = gidx.get(g)
        if gi is None:
            continue
        F[gi, 0] = 1.0 if s > 0 else -1.0
        F[gi, 1] = 1.0 / (r + 1.0)
        F[gi, 2] = max(0.0, 1.0 - r / L)
    F[:, 3] = L / 1000.0
    F[:, 4] = ct_mean
    F[:, 5] = prior
    F[:, 6] = F[:, 0] * np.sign(prior)
    F[:, 7] = np.abs(prior)
    return F


def train_eval(xtr, ytr, xte, hidden=32, epochs=20, lr=1e-3):
    import torch
    import torch.nn as nn

    net = nn.Sequential(
        nn.Linear(8, hidden), nn.LayerNorm(hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
        nn.Linear(hidden, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    X = torch.tensor(xtr.reshape(-1, 8), dtype=torch.float32)
    Y = torch.tensor(ytr.reshape(-1), dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad()
        pred = net(X).squeeze(-1)
        loss = ((pred - Y) ** 2).mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        p = net(torch.tensor(xte.reshape(-1, 8), dtype=torch.float32)).squeeze(-1).numpy()
    return p.reshape(xte.shape[0], xte.shape[1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="datasets/atlas-zuominglei/pairs/micro_pairs.npz")
    ap.add_argument("--gen-dir", default="datasets/atlas-zuominglei/pairs/gen_micro")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", default="projects/zuominglei/qc/guide_deconf_target_cv.json")
    args = ap.parse_args()

    z = np.load(args.pairs, allow_pickle=True)
    genes, gidx, names, X_pre, D, lists, pats, cts = build_conditions(z, args.gen_dir)
    uniq = sorted(set(pats))
    print(f"conditions={len(names)} patients={len(uniq)} genes={len(genes)}")

    rng = np.random.default_rng(42)
    order = rng.permutation(len(uniq))
    folds = [{uniq[i] for i in order[f::args.folds]} for f in range(args.folds)]

    rows = []
    for fi, hold in enumerate(folds):
        tr = [i for i, p in enumerate(pats) if p not in hold]
        te = [i for i, p in enumerate(pats) if p in hold]
        ct_mean, ct_prior, beta = {}, {}, {}
        for c in set(cts):
            idx = [i for i in tr if cts[i] == c]
            if not idx:
                continue
            ct_mean[c] = X_pre[idx].mean(0)
            ct_prior[c] = D[idx].mean(0)
            num = np.zeros(len(genes), dtype=np.float64)
            den = np.zeros(len(genes), dtype=np.float64)
            for i in idx:
                x = (X_pre[i] - ct_mean[c]).astype(np.float64)
                y = (D[i] - ct_prior[c]).astype(np.float64)
                num += x * y
                den += x * x
            beta[c] = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0).astype(np.float32)

        xtr, ytr = [], []
        for i in tr:
            c = cts[i]
            if c not in ct_mean:
                continue
            x = X_pre[i] - ct_mean[c]
            y = D[i] - ct_prior[c]
            target = y - beta[c] * x
            xtr.append(feats_for(lists[i], ct_mean[c], ct_prior[c], gidx, len(genes)))
            ytr.append(target)
        te_idx = [i for i in te if cts[i] in ct_mean]
        if not xtr or not te_idx:
            continue
        Xte = [feats_for(lists[i], ct_mean[cts[i]], ct_prior[cts[i]], gidx, len(genes)) for i in te_idx]
        resid = train_eval(np.stack(xtr), np.stack(ytr), np.stack(Xte), epochs=args.epochs)

        for k, i in enumerate(te_idx):
            c = cts[i]
            x = X_pre[i] - ct_mean[c]
            final = ct_prior[c] + beta[c] * x + resid[k]
            target = D[i] - ct_prior[c] - beta[c] * x
            r_final = float(np.corrcoef(final, D[i])[0, 1])
            r_prior = float(np.corrcoef(ct_prior[c], D[i])[0, 1])
            r_mr = float(np.corrcoef(-x, D[i])[0, 1])
            r_resid = float(np.corrcoef(resid[k], target)[0, 1])
            base_beta = ct_prior[c] + beta[c] * x
            r_base_beta = float(np.corrcoef(base_beta, D[i])[0, 1])
            rows.append({"fold": fi, "cond": names[i], "r_final": r_final, "r_base_beta": r_base_beta,
                         "r_prior": r_prior,
                         "r_meanrev": r_mr, "r_resid_vs_clean": r_resid,
                         "beta_abs_mean": float(np.abs(beta[c]).mean())})

    def m(k):
        return float(np.mean([r[k] for r in rows])) if rows else float("nan")

    out = {"n_conditions": len(rows), "r_final": m("r_final"), "r_prior": m("r_prior"),
           "r_meanrev": m("r_meanrev"), "r_base_beta": m("r_base_beta"), "r_resid_vs_clean": m("r_resid_vs_clean"),
           "beta_abs_mean": m("beta_abs_mean"), "rows": rows}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("n_conditions", "r_final", "r_prior", "r_meanrev",
                                          "r_resid_vs_clean", "beta_abs_mean")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
