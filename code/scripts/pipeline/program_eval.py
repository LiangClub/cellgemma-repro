"""E-N20 · 程序层（signature-level）方向检验：CellGemma 列表能否预测通路程序的方向。

对每个条件（patient×celltype）：
  list_score_s  = Σ_{g∈s, +} 1/rank − Σ_{g∈s, −} 1/rank   （列表对签名 s 的有符号支持）
  true_score_s  = mean_g∈s Δ_g                             （真实治疗后变化）
  prior_score_s = mean_g∈s prior_g                          （免训练先验）
报告：跨条件 Pearson(list, true)、Pearson(prior, true)、方向一致率、以及按条件符号 AUC。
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


def load_gen(p):
    with open(p, encoding="utf-8", errors="replace") as fh:
        return parse_gene_list(fh.read())[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="datasets/atlas-zuominglei/pairs/micro_pairs.npz")
    ap.add_argument("--gen-dir", default="datasets/atlas-zuominglei/pairs/gen_micro")
    ap.add_argument("--signatures", default="code/scripts/pipeline/signatures.json")
    ap.add_argument("--out", default="projects/zuominglei/qc/program_eval.json")
    args = ap.parse_args()

    z = np.load(args.pairs, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    gidx = {g: i for i, g in enumerate(genes)}
    pre = z["pre_pb"][:, 0, :].astype(np.float32)
    pert = z["pert_pb"][:, 0, :].astype(np.float32)
    pid = [str(p) for p in z["pid"]]
    ct = [str(c) for c in z["celltype"]]
    raw = [str(c) for c in z["conds"]]

    groups = defaultdict(list)
    for i, (p, c) in enumerate(zip(pid, ct)):
        groups[f"{p}__{c}"].append(i)

    names, D, X_pre, lists = [], [], [], []
    for key in sorted(groups):
        rows = groups[key]
        cand = os.path.join(args.gen_dir, f"gen_{raw[rows[0]]}_s0.txt")
        if not os.path.exists(cand):
            cand = os.path.join(args.gen_dir, f"gen_{key}_s0.txt")
        if not os.path.exists(cand):
            continue
        toks = load_gen(cand)
        if not toks:
            continue
        names.append(key)
        X_pre.append(pre[rows].mean(0))
        D.append((pert[rows] - pre[rows]).mean(0))
        lists.append(toks)
    X_pre = np.stack(X_pre)
    D = np.stack(D)
    prior = D.mean(0)
    print(f"conditions={len(names)} genes={len(genes)}")

    sigs = json.load(open(args.signatures, encoding="utf-8"))
    res = {}
    for sname, glist in sigs.items():
        idx = [gidx[g] for g in glist if g in gidx]
        if len(idx) < 3:
            continue
        true_s, list_s, prior_s, agree = [], [], [], 0
        for k, toks in enumerate(lists):
            w = 0.0
            for r, (sign, g) in enumerate(toks):
                gi = gidx.get(g)
                if gi in idx:
                    w += (1.0 if sign > 0 else -1.0) / (r + 1.0)
            list_s.append(w)
            true_s.append(float(D[k][idx].mean()))
            prior_s.append(float(prior[idx].mean()))
            if w != 0 and np.sign(w) == np.sign(D[k][idx].mean()):
                agree += 1
        true_s = np.array(true_s); list_s = np.array(list_s); prior_s = np.array(prior_s)
        if np.std(list_s) < 1e-9 or np.std(true_s) < 1e-9:
            continue
        from scipy.stats import pearsonr, spearmanr

        res[sname] = {
            "n_genes": len(idx),
            "n_conditions": len(true_s),
            "pearson_list_true": float(pearsonr(list_s, true_s)[0]),
            "pearson_prior_true": float(pearsonr(prior_s, true_s)[0]),
            "spearman_list_true": float(spearmanr(list_s, true_s)[0]),
            "sign_agree": agree / len(true_s),
            "true_mean": float(true_s.mean()),
        }

    out = {"n_conditions": len(names), "signatures": res}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    print(f"{'signature':26s} {'r(list,true)':>12s} {'r(prior,true)':>13s} {'sign_agree':>10s}")
    for k, v in sorted(res.items(), key=lambda kv: -kv[1]["pearson_list_true"]):
        print(f"{k:26s} {v['pearson_list_true']:12.3f} {v['pearson_prior_true']:13.3f} {v['sign_agree']:10.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
