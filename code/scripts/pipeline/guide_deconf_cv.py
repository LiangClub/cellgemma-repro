"""E-N18 · 按外部指南的「去混淆 8 维 decoder」在本队列复测（5 折患者级 CV，条件级）。

数据：micro_pairs.npz 为**配对行**（3,011 行），列为 genes/pre_pb/pert_pb/pid/celltype/conds。
条件 = pid__celltype；每条件对该条件所有配对的 (post - pre) 取均值。
gen 目录：gen_<cond>_s0.txt（按配对命名，取该条件第一条）。

特征（每基因 8 维，不含个体 x_pre）：[sign, 1/rank, 1-rank/L, L/1000, ct_mean_pre, ct_prior, sign*sign(prior), |prior|]
目标：delta - ct_prior；预测：ct_prior + resid。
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
    ct = [str(c) for c in z["celltype"]]
    conds_raw = [str(c) for c in z["conds"]]

    groups = defaultdict(list)
    for i, (p, c) in enumerate(zip(pid, ct)):
        groups[f"{p}__{c}"].append(i)

    names, X_pre, D, lists, pats, cts = [], [], [], [], [], []
    for key in sorted(groups):
        rows = groups[key]
        x_pre = pre[rows].mean(0)
        delta = (pert[rows] - pre[rows]).mean(0)
        # 该条件的第一条生成列表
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


def train_eval(xtr, ytr, xte, hidden=32, epochs=15, lr=1e-3):
    """xtr: (N, G, 8)；ytr: (N, G)；xte: (M, G, 8) → 返回 (M, G)。"""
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
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default="projects/zuominglei/qc/guide_deconf_cv.json")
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
        ct_mean, ct_prior = {}, {}
        for c in set(cts):
            idx = [i for i in tr if cts[i] == c]
            if idx:
                ct_mean[c] = X_pre[idx].mean(0)
                ct_prior[c] = D[idx].mean(0)
        xtr, ytr = [], []
        for i in tr:
            c = cts[i]
            if c not in ct_mean:
                continue
            F = feats_for(lists[i], ct_mean[c], ct_prior[c], gidx, len(genes))
            xtr.append(F); ytr.append(D[i] - ct_prior[c])
        te_idx = [i for i in te if cts[i] in ct_mean]
        if not xtr or not te_idx:
            continue
        Xte = [feats_for(lists[i], ct_mean[cts[i]], ct_prior[cts[i]], gidx, len(genes)) for i in te_idx]
        pred = train_eval(np.stack(xtr), np.stack(ytr), np.stack(Xte), epochs=args.epochs)

        for k, i in enumerate(te_idx):
            c = cts[i]
            model_delta = ct_prior[c] + pred[k]
            r_m = float(np.corrcoef(model_delta, D[i])[0, 1])
            r_p = float(np.corrcoef(ct_prior[c], D[i])[0, 1])
            mr = -(X_pre[i] - ct_mean[c])
            r_mr = float(np.corrcoef(mr, D[i])[0, 1])
            rows.append({"fold": fi, "cond": names[i], "r_model": r_m, "r_prior": r_p, "r_meanrev": r_mr})

    def m(k):
        return float(np.mean([r[k] for r in rows])) if rows else float("nan")

    out = {"n_conditions": len(rows), "r_model": m("r_model"), "r_prior": m("r_prior"),
           "r_meanrev": m("r_meanrev"), "rows": rows}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("n_conditions", "r_model", "r_prior", "r_meanrev")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
