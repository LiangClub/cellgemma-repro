"""E-N21 · 程序层 M 次采样平均 + 患者级交叉拟合（极性/映射只在训练折内拟合）。

背景
----
`program_eval.py` 是**单样本（M=1）**的程序层检验：每条件只取一条列表，极性靠事后
全局取反（in-sample），因此 r(t_cell_inflamed)=+0.208 既不平均多次采样、也没有留出。

本脚本做两件事：
  1. **M 次采样平均**：同一条件若有 s0/s1/s2 多条列表（`gen_<cond>_s{k}.txt`），
     支持度取平均后再评估（M=3 → 取前 3 个 seed；目录只有 2 个 seed 时退化为 M=2，
     并在 JSON 里逐条件记录 `n_seeds`）。
  2. **交叉拟合**：5 折按病人切分。训练折内
       * 极性 flip ∈ {+1,−1}：比较 support 与真实 Δ 的相关，翻转前后哪个更正就选哪个；
       * 程序映射：逐程序拟合 `true_program ~ a + b·(flip·support)`；
     留出折只用训练折定下的 flip 与 (a,b) 做预测，最后汇总 OOF 预测与真值的 Pearson，
     并用 2,000 次置换给 p。这样 r/p 不依赖留出折的任何标签信息。

条件 = `pid__celltype`（同条件多配对行先聚合 Δ，与 program_eval.py 一致）。
支持度 = Σ_{g∈sig} s/rank（s=±1 为列表符号，rank 从 1 起）。

用法
----
  python code/scripts/pipeline/program_eval_m3.py \
    --gen-dir datasets/atlas-zuominglei/pairs/gen_micro \
    --out projects/zuominglei/qc/program_eval_m3.json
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


def pearson(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    x, y = a[m], b[m]
    if x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


class ListCache:
    """按 realpath 缓存解析结果（gen_micro 里的 s0 多为指向同一文件的软链）。"""

    def __init__(self) -> None:
        self._toks: dict[str, list] = {}

    def get(self, path: str) -> list:
        rp = os.path.realpath(path)
        if rp not in self._toks:
            with open(rp, encoding="utf-8", errors="replace") as fh:
                self._toks[rp] = parse_gene_list(fh.read())[0]
        return self._toks[rp]


def support(tokens, sig_idx: set, gidx: dict) -> float:
    w = 0.0
    for rank, (sign, gene) in enumerate(tokens):
        gi = gidx.get(gene)
        if gi is not None and gi in sig_idx:
            w += (1.0 if sign > 0 else -1.0) / (rank + 1.0)
    return w


def seed_paths(gen_dir: str, key: str, pair_ids: list, k_max: int) -> dict:
    """返回 {seed: [path,...]}，同一 seed 内按 realpath 去重。"""
    out: dict = {}
    for k in range(k_max):
        seen: dict = {}
        for name in [key] + list(pair_ids):
            p = os.path.join(gen_dir, f"gen_{name}_s{k}.txt")
            if os.path.exists(p):
                seen.setdefault(os.path.realpath(p), p)
        if seen:
            out[k] = list(seen.values())
    return out


def oof_eval(x: np.ndarray, y: np.ndarray, fold_of: np.ndarray, nperm: int, seed: int,
             fixed_flip: float | None = None) -> dict:
    """按病人折做 OOF 评估：折内选极性 + 折内拟合线性映射，留出折预测。

    fixed_flip=+1 时不做极性选择（固定 + 号约定），用于敏感性对照。
    """
    pred = np.full(len(x), np.nan)
    flips, fold_r = {}, {}
    for f in sorted(set(fold_of.tolist())):
        te = np.where(fold_of == f)[0]
        tr = np.where(fold_of != f)[0]
        if te.size < 2 or tr.size < 5:
            continue
        xt, yt = x[tr], y[tr]
        if not (np.std(xt) > 1e-12 and np.std(yt) > 1e-12):
            continue
        flip = fixed_flip if fixed_flip is not None else (
            1.0 if np.corrcoef(xt, yt)[0, 1] >= 0 else -1.0)
        flips[int(f)] = flip
        xx_t = flip * xt
        b = float(np.cov(xx_t, yt, ddof=0)[0, 1] / np.var(xx_t))
        a = float(yt.mean() - b * xx_t.mean())
        pred[te] = a + b * flip * x[te]
        fold_r[int(f)] = pearson(pred[te], y[te])

    r_raw = pearson(pred, y)
    # 汇总口径：先扣掉每折的截距（折均值），否则「留一折均值」的折间差异会让 r 变成伪信号
    pc = fold_center(pred, fold_of)
    yc = fold_center(y, fold_of)
    r = pearson(pc, yc)
    rng = np.random.default_rng(seed)
    cnt = 0
    if np.isfinite(r):
        for _ in range(nperm):
            yp = y.copy()
            for f in sorted(set(fold_of.tolist())):
                idx = np.where(fold_of == f)[0]
                if idx.size > 1:
                    yp[idx] = y[idx][rng.permutation(idx.size)]
            rp = pearson(pc, fold_center(yp, fold_of))
            if np.isfinite(rp) and abs(rp) >= abs(r):
                cnt += 1
    p = (1.0 + cnt) / (nperm + 1.0)
    flip_vals = list(flips.values())
    agree = (max(sum(v > 0 for v in flip_vals), sum(v < 0 for v in flip_vals)) / len(flip_vals)
             if flip_vals else float("nan"))
    return {
        "r_oof": r, "p_perm": float(p),
        "r_oof_foldcentered": r, "r_oof_pooled_raw": r_raw,
        "r_fold_mean": float(np.nanmean(list(fold_r.values()))) if fold_r else float("nan"),
        "flip_agree": float(agree), "fold_r": fold_r,
    }


def fold_center(v: np.ndarray, fold_of: np.ndarray) -> np.ndarray:
    out = np.asarray(v, dtype=float).copy()
    for f in sorted(set(fold_of.tolist())):
        m = fold_of == f
        out[m] = out[m] - out[m].mean()
    return out


def insample_eval(x: np.ndarray, y: np.ndarray) -> dict:
    """全样本（含极性选择）的参考值，用来量化交叉拟合前后的差距。"""
    flip = 1.0 if np.corrcoef(x, y)[0, 1] >= 0 else -1.0
    return {"flip": flip, "r_in": pearson(flip * x, y)}


def decomp(x: np.ndarray, y: np.ndarray, pats: np.ndarray) -> dict:
    """把 list_support 与真值的相关拆成「病人内 / 病人间」两部分。

    病人间：先按病人取均值再算 Pearson（跨病人的组成/基线差异）；
    病人内：先扣掉病人均值再算 Pearson（同一病人不同 celltype 之间）。
    """
    up = sorted(set(pats.tolist()))
    xm = np.array([x[pats == p].mean() for p in up])
    ym = np.array([y[pats == p].mean() for p in up])
    return {
        "r_between_raw": pearson(xm, ym),
        "r_within_raw": pearson(fold_center(x, pats), fold_center(y, pats)),
        "n_patients": len(up),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="datasets/atlas-zuominglei/pairs/micro_pairs.npz")
    ap.add_argument("--gen-dir", default="datasets/atlas-zuominglei/pairs/gen_micro")
    ap.add_argument("--signatures", default="code/scripts/pipeline/signatures.json")
    ap.add_argument("--max-seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--nperm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--polarity", choices=["train", "positive"], default="train",
                    help="train=折内选极性（默认）；positive=固定 + 号约定（敏感性对照，不选极性）")
    ap.add_argument("--out", default="projects/zuominglei/qc/program_eval_m3.json")
    args = ap.parse_args()

    z = np.load(args.pairs, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    gidx = {g: i for i, g in enumerate(genes)}
    pre = z["pre_pb"][:, 0, :].astype(np.float32)
    pert = z["pert_pb"][:, 0, :].astype(np.float32)
    pid = [str(p) for p in z["pid"]]
    ct = [str(c) for c in z["celltype"]]
    raw = [str(c) for c in z["conds"]]

    groups: dict = defaultdict(list)
    for i, (p, c) in enumerate(zip(pid, ct)):
        groups[f"{p}__{c}"].append(i)

    cache = ListCache()
    conds, D, pats, list_sup, n_seeds = [], [], [], [], []
    for key in sorted(groups):
        rows = groups[key]
        sp = seed_paths(args.gen_dir, key, [raw[i] for i in rows], args.max_seeds)
        if not sp:
            continue
        sup_seed = []
        for k in sorted(sp):  # 0 缺省时按已有 seed 顺延，仍保证第一个为 M1
            for p in sp[k]:
                cache.get(p)  # 预热缓存（软链去重后只解析一次）
            sup_seed.append((k, sp[k]))
        conds.append(key)
        D.append((pert[rows] - pre[rows]).mean(0))
        pats.append(key.split("__")[0])
        list_sup.append(sup_seed)
        n_seeds.append(len([k for k in sp if sp[k]]))
    D = np.stack(D)
    pats = np.array(pats)
    n_seeds = np.array(n_seeds)
    print(f"conditions={len(conds)} patients={len(set(pats))} genes={len(genes)} "
          f"seeds>=2={int((n_seeds >= 2).sum())} seeds>=3={int((n_seeds >= 3).sum())} "
          f"polarity={args.polarity}", flush=True)

    uniq = sorted(set(pats.tolist()))
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(uniq))
    pf = {uniq[i]: j for j, i in enumerate(order)}
    fold_of = np.array([pf[p] % args.folds for p in pats])

    sigs = json.load(open(args.signatures, encoding="utf-8"))
    res = {}
    has_multi = n_seeds >= 2
    for sname, glist in sigs.items():
        sig_idx = {gidx[g] for g in glist if g in gidx}
        if len(sig_idx) < 3:
            continue

        m1 = np.zeros(len(conds))
        multi = np.zeros(len(conds))
        n_used = np.zeros(len(conds), dtype=int)
        for c, sup_seed in enumerate(list_sup):
            per_seed = []
            for k, paths in sup_seed:
                vals = [support(cache.get(p), sig_idx, gidx) for p in paths]
                per_seed.append(float(np.mean(vals)))
            m1[c] = per_seed[0]
            use = per_seed[: args.max_seeds]
            multi[c] = float(np.mean(use))
            n_used[c] = len(use)

        # 真值程序分 = 签名基因上的平均 Δ
        idxs = sorted(sig_idx)
        y = D[:, idxs].mean(1)

        fixed = 1.0 if args.polarity == "positive" else None
        out = {
            "n_genes": len(sig_idx),
            "n_conditions": int(len(conds)),
            "m1": {**oof_eval(m1, y, fold_of, args.nperm, args.seed + len(res),
                              fixed_flip=fixed),
                   **insample_eval(m1, y),
                   **decomp(m1, y, pats)},
        }
        out["m1"].pop("flips", None)
        out["m1"]["n_seeds_mean"] = 1.0

        if has_multi.any():
            sub = np.where(has_multi)[0]
            ym = y[sub]
            r1 = oof_eval(m1[sub], ym, fold_of[sub], args.nperm, args.seed + 31 + len(res),
                          fixed_flip=fixed)
            rm = oof_eval(multi[sub], ym, fold_of[sub], args.nperm, args.seed + 61 + len(res),
                          fixed_flip=fixed)
            out["m1_vs_multi"] = {
                "available": True,
                "n": int(sub.size),
                "mean_seeds": float(n_used[sub].mean()),
                "r_m1": r1["r_oof"], "p_m1": r1["p_perm"],
                "r_multi": rm["r_oof"], "p_multi": rm["p_perm"],
                "delta_r": (None if not (np.isfinite(r1["r_oof"]) and np.isfinite(rm["r_oof"]))
                            else float(rm["r_oof"] - r1["r_oof"])),
                "fold_r_m1": r1["fold_r"], "fold_r_multi": rm["fold_r"],
            }
        else:
            out["m1_vs_multi"] = {
                "available": False,
                "reason": "每个条件只有 1 个 seed（M=1 语料），无法做 M>=2 平均对照",
                "r_m1": None, "p_m1": None, "r_multi": None, "p_multi": None, "delta_r": None,
            }
        res[sname] = out

    payload = {
        "meta": {
            "pairs": args.pairs,
            "gen_dir": args.gen_dir,
            "signatures": args.signatures,
            "n_conditions": len(conds),
            "n_patients": len(set(pats.tolist())),
            "folds": args.folds,
            "nperm": args.nperm,
            "seed": args.seed,
            "max_seeds": args.max_seeds,
            "polarity": args.polarity,
            "conditions_with_ge2_seeds": int((n_seeds >= 2).sum()),
            "conditions_with_ge3_seeds": int((n_seeds >= 3).sum()),
            "mean_seeds": float(n_seeds.mean()),
        },
        "programs": res,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    print(f"{'program':24s} {'n_g':>4s} {'r_oof':>8s} {'p':>8s} {'r_in':>8s} "
          f"{'r_wthn':>8s} {'r_btwn':>8s} {'d_r(multi-m1)':>14s}")
    for k, v in sorted(res.items(), key=lambda kv: -(kv[1]["m1"]["r_oof"] if np.isfinite(kv[1]["m1"]["r_oof"]) else -9)):
        d = v["m1_vs_multi"]["delta_r"]
        ds = "n/a" if d is None else f"{d:+.3f}"
        m = v["m1"]
        print(f"{k:24s} {v['n_genes']:4d} {m['r_oof']:8.3f} {m['p_perm']:8.3f} "
              f"{m['r_in']:8.3f} {m['r_within_raw']:8.3f} {m['r_between_raw']:8.3f} {ds:>14s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
