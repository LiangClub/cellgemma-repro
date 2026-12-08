#!/usr/bin/env python3
"""eval_route1.py —— Route 1（零样本：官方 decoder，不做任何微调）内部评估。

规格：docs/94-two-route-eval.md §2–§3；先验/闸门口径见 docs/90-plan-final.md §4。
R2 的指标内核**直接复用**同目录 `eval_final.py`（decoder-eval 的评估脚本，逐字同一实现）：
`pearson / spearman / boot_ci / load_pairs / load_deg / metrics_for / find_list_files`。
因此 R1 与 R2 的 `r_listed / r_all / nr / sign_acc / overlap100` 定义不可能漂移——它们同源。

四个变体（docs/94 §2）
---------------------
R1-a  官方 `k562` decoder（官方 CRISPRi 数据训练）
R1-b  官方 `tahoe` decoder（药物数据训练）
R1-c  官方 13 个 decoder 全跑，报 top-3 + 完整排名（选型敏感性）
R1-d  **不解码**：直接读列表 —— `sign × 1/rank` 与 `sign × 1` 两种直读，
      各报 `prior + w` 与纯 `w` 两种预测口径，用来回答「decoder 是否必要」。

口径（与 R2 一致；逐条写进 JSON 的 `mask_definition`）
-----------------------------------------------------
真值      true_delta  = mean(pert_pb) − mean(pre_pb)
先验      prior       = 训练折（cohort_pairs 去掉 P12/P13/P16）平均 true_delta（global）
基线表达  x_base      = clip(x_pre + prior, 0)
解码      delta_hat   = Decoder.reconstruct(items, gene_index, x_base, task_index=7,
                          rank_scope="sign", sign_clamp=True)["delta"]，M 条列表取均值
预测      pred_delta  = prior + delta_hat
掩码      M1 `deg_wilcoxon`（主，= R2）：列表内 ∩ degs_holdout(p_val_adj<0.05 且 |log2FC|>0.25)
          M2 `top5_true`：列表内 ∩ top-5% |true_delta|（真值定义，无预测侧选择偏差）
          M3 `top5_pred`：列表内 ∩ top-5% |delta_hat|（= eval_final 的 r_top5 口径）
指标      r_listed(M1) / r_listed_top5true(M2) / r_listed_free / r_deg / r_all / r_top5(M3)
          nr = (r_listed − r_prior) / (1 − r_prior)（相对 mean-shift 先验）
          sign_acc（模型自身 δ 方向）/ sign_acc_pred / overlap100 / spearman
自举      条件级配对 bootstrap，n=1000，seed=0
五基线    mean_shift / cellline / freq / shuffled / const_up（定义同 eval_final）

硬约束：纯 numpy，不 import torch，不启动任何 GPU 进程（GPU 归 gen-runner 占用）。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_final as ef  # noqa: E402  R2 评估内核（同目录，逐字复用，不改动它）

from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402

# 官方 13 个 decoder（docs/94 §1；= /work/model/decoders 下 13 个目录）
DECODERS13 = ("tahoe", "l1000", "emeraldbay", "sciplex", "hepg2", "jurkat", "k562",
              "rpe1", "vcc", "norman", "parse", "dong", "tisch")
TASK_INDEX = 7          # 官方参考实现写死的 mean-shift 残差任务（13 维中 index 11）
MIN_MASK = 30
DEG_P_ADJ = float(getattr(ef, "DEG_P_ADJ", 0.05))      # 与 R2 同阈值，不另立常数
DEG_LOG2FC = float(getattr(ef, "DEG_LOG2FC", 0.25))
MAX_RANK = 100


# --------------------------------------------------------------------- 小工具
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def san(x):
    """numpy 标量 / NaN → 可 JSON 序列化的值（NaN→None）。"""
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if np.isfinite(v) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [san(v) for v in obj.ravel().tolist()]
    return san(obj)


def _boot_ci(vals, n_boot: int, seed: int):
    """删掉 NaN 后做条件级 bootstrap。返回 (mean, lo, hi, n)。"""
    v = np.asarray([x for x in vals if x is not None], dtype=np.float64)
    v = v[np.isfinite(v)]
    n = int(v.size)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"), 0)
    if n < 2:
        return (float(v[0]), float("nan"), float("nan"), n)
    mean, lo, hi = ef.boot_ci(v.tolist(), n_boot, seed)
    return (float(mean), float(lo), float(hi), n)


def _lists_fingerprint(lists_meta: dict) -> str:
    """(文件名, sha256) 排序后的整体指纹，用于核对两线是否用同一批生成列表。"""
    pairs = sorted((name, meta)
                   for v in lists_meta.values()
                   for name, meta in (v.get("files") or {}).items())
    h = hashlib.sha256()
    for name, meta in pairs:
        h.update(name.encode("utf-8"))
        h.update(b":")
        h.update(str(meta).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _nanmedian(vals) -> float:
    """有限值中位数；全 NaN 时返回 NaN 且不触发 numpy 全 NaN 切片警告。"""
    v = np.asarray([x for x in vals if x is not None], dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else float("nan")


def _nmean(vals) -> float:
    """有限值均值；全 NaN 时返回 NaN 且不触发 numpy 空切片警告。"""
    v = np.asarray([x for x in vals if x is not None], dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def _boot_pair(a, b, n_boot: int, seed: int):
    """配对 bootstrap（a−b）。返回 (mean_diff, lo, hi, n)。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 2:
        return (float("nan"), float("nan"), float("nan"), n)
    mean, lo, hi = ef.boot_ci(a[ok].tolist(), n_boot, seed, paired=b[ok].tolist())
    return (float(mean), float(lo), float(hi), n)


# ------------------------------------------------------- 不解码：列表直读
def direct_read(items, gene_index: dict[str, int], G: int, weight: str = "rank") -> np.ndarray:
    """不解码直读：把 (sign, gene) 列表直接变成 δ 向量。

    weight="rank": w = sign / rank，rank 在 sign 作用域内 1-based（与
                   rank_scope="sign" 同一顺序语义）；
    weight="unit": w = sign（只看方向，丢掉次序）。

    覆盖语义与 Decoder.reconstruct 一致：重复基因「后出现者覆盖先出现者」，
    排序仍按首次出现顺序（否则 rank 与解码变体不可比）。
    """
    pos: dict[str, int] = {}
    sign_of: dict[str, int] = {}
    for s, g in items:
        j = gene_index.get(g)
        if j is None:
            continue
        pos[g] = j
        sign_of[g] = s
    if not pos:
        return np.zeros(G, dtype=np.float64)
    ordered = [g for g in dict.fromkeys(g for _s, g in items) if g in pos]
    signs = np.array([1.0 if sign_of[g] > 0 else -1.0 for g in ordered], dtype=np.float64)
    if weight == "rank":
        ranks = np.zeros(len(ordered), dtype=np.float64)
        for sv in (1.0, -1.0):
            k = 0.0
            for i, sg in enumerate(signs):
                if sg == sv:
                    k += 1.0
                    ranks[i] = k
        w = signs / ranks
    elif weight == "unit":
        w = signs.copy()
    else:
        raise ValueError(f"weight 只能是 'rank' / 'unit'，收到 {weight}")
    delta = np.zeros(G, dtype=np.float64)
    delta[[pos[g] for g in ordered]] = w
    return delta


def decoder_predictor(dec: Decoder, gene_index, task_index: int, rank_scope: str,
                      sign_clamp: bool):
    def _fn(items, x_base):
        return np.asarray(
            dec.reconstruct(items, gene_index, x_base, task_index,
                            rank_scope=rank_scope, sign_clamp=sign_clamp)["delta"],
            dtype=np.float64)
    return _fn


def direct_predictor(gene_index, G: int, weight: str):
    def _fn(items, x_base):
        return direct_read(items, gene_index, G, weight)
    return _fn


def bn_task_var(dec: Decoder):
    """取 decoder 里 BN 的 running_var（13 维），用于证明 task_index 这一维训练过。"""
    for attr in ("layers", "_layers", "_mods", "modules"):
        layers = getattr(dec, attr, None)
        if not layers:
            continue
        try:
            seq = list(layers.values()) if isinstance(layers, dict) else list(layers)
        except TypeError:
            continue
        for item in seq:
            if isinstance(item, tuple) and item and item[0] == "bn":
                d = item[1]
                if isinstance(d, dict) and "running_var" in d:
                    return np.asarray(d["running_var"], dtype=np.float64)
    return None


# --------------------------------------------------------------------- 掩码
def build_masks(st: dict, delta_hat: np.ndarray, G: int, top_frac: float, min_mask: int):
    """返回 (mask_M1, mask_free, mask_deg_all, mask_top5pred, mask_top5true, src, fallback)。"""
    mask_free = st["mask_free"]
    true_delta = st["true_delta"]

    if st["deg_set"]:
        mask_deg_all = st["mask_deg_all"]
        src = "deg"
    else:
        k = max(1, int(round(G * top_frac)))
        mask_deg_all = np.zeros(G, dtype=bool)
        mask_deg_all[np.argsort(-np.abs(delta_hat), kind="mergesort")[:k]] = True
        mask_deg_all &= true_delta != 0
        src = "top5_fallback"

    mask_primary = mask_free & mask_deg_all
    fallback = bool(mask_primary.sum() < min_mask)
    if fallback:
        mask_primary = mask_free.copy()

    k5 = max(1, int(round(G * top_frac)))
    mask_top5_pred = np.zeros(G, dtype=bool)
    mask_top5_pred[np.argsort(-np.abs(delta_hat), kind="mergesort")[:k5]] = True
    mask_top5_pred &= mask_free

    mask_top5_true = np.zeros(G, dtype=bool)
    mask_top5_true[np.argsort(-np.abs(true_delta), kind="mergesort")[:k5]] = True
    mask_top5_true &= mask_free
    if bool(mask_top5_true.sum() < min_mask):
        mask_top5_true = mask_free.copy()

    return mask_primary, mask_free, mask_deg_all, mask_top5_pred, mask_top5_true, src, fallback


def shuffle_items(items, gi, rng):
    """同条件列表内把基因名位置随机重排，符号不动（= eval_final 的 shuffled）。"""
    base = [(s, g) for s, g in items if g in gi]
    names = [g for _s, g in base]
    perm = rng.permutation(len(names))
    return [(base[i][0], names[int(perm[i])]) for i in range(len(base))]


def constup_items(items, gi):
    """同条件列表全部记成 '+'，顺序不变（= eval_final 的 const_up）。"""
    return [(1, g) for _s, g in items if g in gi]


# ------------------------------------------------------------------ 单变体评估
def run_variant(key: str, pred_fn, st: dict, args, prior_vec, ct_priors, cohort_sign,
                G: int, with_baselines: bool, cond_index: int, pool: list,
                raw_fn=None) -> dict:
    lists = st["lists"]
    x_base = st["x_base"]
    true_delta = st["true_delta"]

    deltas = [pred_fn(it, x_base) for it in lists]
    delta_hat = np.mean(deltas, axis=0)

    sample_agreement = float("nan")
    if len(deltas) > 1:
        pairs = [ef.pearson(deltas[a], deltas[b])
                 for a in range(len(deltas)) for b in range(a + 1, len(deltas))]
        sample_agreement = float(np.nanmean(pairs)) if np.isfinite(pairs).any() else float("nan")

    mask_primary, mask_free, mask_deg_all, mask_top5p, mask_top5t, src, fb = build_masks(
        st, delta_hat, G, args.top_frac, args.min_mask)
    if mask_primary.sum() < args.min_mask:
        return {"skipped": True,
                "reason": f"M1 掩码内 {int(mask_primary.sum())} < {args.min_mask} 个基因",
                "n_listed": int(len(lists[0])), "n_in_space": int(mask_free.sum())}

    pred = prior_vec + delta_hat
    m = ef.metrics_for(delta_hat, pred, true_delta, mask_primary, mask_free,
                       mask_deg_all, mask_top5p)
    # eval_final 里这两个指标叫 *_list_self（R2 同名，语义=「列表符号 vs 真值符号」）；
    # 映射成本脚本/CSV 沿用的 sign_acc / sign_acc_pred 列名，避免整列 NaN。
    m["sign_acc"] = m.get("sign_acc_list_self", float("nan"))
    m["sign_acc_pred"] = m.get("sign_acc_pred_list_self", float("nan"))
    r_prior = ef.pearson(prior_vec[mask_primary], true_delta[mask_primary])
    m["r_prior"] = r_prior
    m["r_prior_all"] = ef.pearson(prior_vec, true_delta)
    m["nr"] = (float((m["r_listed"] - r_prior) / (1.0 - r_prior))
               if (1.0 - r_prior) > 1e-9 else float("nan"))

    # M2：top-5% |true_delta| 掩码（真值定义，无预测侧选择偏差）
    r_t5 = ef.pearson(pred[mask_top5t], true_delta[mask_top5t])
    rp_t5 = ef.pearson(prior_vec[mask_top5t], true_delta[mask_top5t])
    m["r_listed_top5true"] = r_t5
    m["r_prior_top5true"] = rp_t5
    m["nr_top5true"] = (float((r_t5 - rp_t5) / (1.0 - rp_t5)) if (1.0 - rp_t5) > 1e-9
                        else float("nan"))

    pool.append((pred[mask_primary], true_delta[mask_primary]))

    # ---- 机制诊断（不是调参，是解释为什么 r_listed 高/低）
    ls = np.zeros(G, dtype=np.float64)
    for items in lists:
        for s, g in items:
            j = st["gi"].get(g)
            if j is not None:
                ls[j] = float(s)
    m1 = mask_primary
    diag = {
        "agree_list_sign_true": float(np.mean(np.sign(ls[m1]) == np.sign(true_delta[m1]))),
        "pearson_list_true": float(ef.pearson(ls[m1], true_delta[m1])),
        "pos_frac_true": float(np.mean(true_delta[m1] > 0)),
        "pos_frac_list": float(np.mean(ls[m1] > 0)),
        # 幅度层诊断：δ̂ 相对先验的 RMS 幅度，以及 δ̂ 与先验的相关性。
        # 只解释「为什么 prior+δ̂ 不如 prior+w」，不参与任何选择或调参。
        "delta_rms": float(np.sqrt(np.mean(np.square(delta_hat[m1])))),
        "prior_rms": float(np.sqrt(np.mean(np.square(prior_vec[m1])))),
        "pearson_delta_prior_M1": float(ef.pearson(delta_hat[m1], prior_vec[m1])),
        # 与 R2 的 primary.r_resid 同义：δ̂ 与「真值减先验」的相关（decoder 是否提供
        # 先验之外的残余信号）；先验置零的变体里它就等于 r_model_only。
        "r_resid_M1": float(ef.pearson(delta_hat[m1], (true_delta - prior_vec)[m1])),
    }
    diag["delta_over_prior_rms"] = (
        float(diag["delta_rms"] / diag["prior_rms"])
        if diag["prior_rms"] > 1e-12 else float("nan"))
    if not key.startswith("R1-d"):
        pos_in_mask = (ls > 0) & m1
        if pos_in_mask.any():
            diag["frac_posgene_decoded_negative"] = float(
                np.mean(delta_hat[pos_in_mask] < 0))
    if raw_fn is not None:
        # sign_clamp=False 的「原始」解码：用来量化「+GENE 被解成负值」的比例，
        # 也就是 sign_clamp 到底修了什么（社区报告 50.8%）。
        d_raw = np.mean([raw_fn(it, x_base) for it in lists], axis=0)
        pos, neg = (ls > 0) & m1, (ls < 0) & m1
        diag["frac_posgene_decoded_negative_raw"] = (
            float(np.mean(d_raw[pos] < 0)) if pos.any() else float("nan"))
        diag["frac_neggene_decoded_positive_raw"] = (
            float(np.mean(d_raw[neg] > 0)) if neg.any() else float("nan"))
        diag["pearson_raw_true_M1"] = float(ef.pearson(d_raw[m1], true_delta[m1]))
        diag["sign_acc_raw_M1"] = float(
            np.mean(np.sign(d_raw[m1]) == np.sign(true_delta[m1])))

    rec = {
        "cond_id": st["cond"], "pid": st["pid"], "celltype": st["celltype"],
        "n_files": st["n_files"], "n_lists_parsed": len(lists),
        "n_listed": int(len(lists[0])), "list_sizes": st["sizes"],
        "n_listed_in_space": int(mask_free.sum()),
        "n_mask": int(mask_primary.sum()), "n_mask_top5true": int(mask_top5t.sum()),
        "mask_source": src, "mask_fallback": fb,
        "sample_agreement": sample_agreement,
    }
    for k in ("r_listed", "r_listed_free", "r_deg", "r_all", "r_top5", "spearman",
              "sign_acc", "sign_acc_pred", "overlap100", "r_prior", "r_prior_all", "nr",
              "r_model_only", "r_listed_top5true", "r_prior_top5true", "nr_top5true"):
        rec[k] = m.get(k, float("nan"))
    rec.update(diag)
    # 与 R2 的 primary.sign_acc_unclamped 同义（仅 R1-a / R1-b 有 raw_fn 时可得）
    rec["sign_acc_unclamped"] = rec.get("sign_acc_raw_M1", float("nan"))

    if with_baselines:
        rng = np.random.default_rng(args.seed + cond_index)
        d_sh = np.mean([pred_fn(shuffle_items(it, st["gi"], rng), x_base) for it in lists], axis=0)
        d_cu = np.mean([pred_fn(constup_items(it, st["gi"]), x_base) for it in lists], axis=0)
        bl_pred = {
            "mean_shift": prior_vec,
            "cellline": ct_priors.get(str(st["celltype"]), prior_vec),
            "freq": cohort_sign * np.abs(delta_hat),
            "shuffled": prior_vec + d_sh,
            "const_up": prior_vec + d_cu,
        }
        rec["baselines"] = {
            name: {"r_m1": ef.pearson(bp[mask_primary], true_delta[mask_primary]),
                   "r_m2": ef.pearson(bp[mask_top5t], true_delta[mask_top5t])}
            for name, bp in bl_pred.items()}
    return rec


# ------------------------------------------------------------------- 聚合 / 闸门
AGG_KEYS = ("r_listed", "r_listed_free", "r_deg", "r_all", "r_top5",
            "r_listed_top5true", "r_prior", "r_prior_all", "r_prior_top5true",
            "nr", "nr_top5true", "sign_acc", "sign_acc_pred", "overlap100",
            "r_model_only", "sign_acc_unclamped",
            "spearman", "sample_agreement", "n_listed", "n_mask", "n_mask_top5true",
            "agree_list_sign_true", "pearson_list_true", "pos_frac_true", "pos_frac_list",
            "frac_posgene_decoded_negative",
            "delta_rms", "prior_rms", "delta_over_prior_rms", "pearson_delta_prior_M1",
            "r_resid_M1",
            "frac_posgene_decoded_negative_raw", "frac_neggene_decoded_positive_raw",
            "pearson_raw_true_M1", "sign_acc_raw_M1")
BL_NAMES = ("mean_shift", "cellline", "freq", "shuffled", "const_up")


def aggregate(per_cond: dict, n_boot: int, seed: int, with_baselines: bool) -> dict:
    agg: dict[str, dict] = {}
    for k in AGG_KEYS:
        vals = [v[k] for v in per_cond.values() if k in v]
        mean, lo, hi, n = _boot_ci(vals, n_boot, seed)
        agg[k] = {"mean": mean, "ci95": [lo, hi], "n": n, "median": _nanmedian(vals)}
    agg["delta_r_listed_vs_prior"] = dict(zip(
        ("mean", "lo", "hi", "n"),
        _boot_pair([v["r_listed"] for v in per_cond.values()],
                   [v["r_prior"] for v in per_cond.values()], n_boot, seed)))
    agg["delta_r_all_vs_prior"] = dict(zip(
        ("mean", "lo", "hi", "n"),
        _boot_pair([v["r_all"] for v in per_cond.values()],
                   [v["r_prior_all"] for v in per_cond.values()], n_boot, seed)))
    agg["delta_r_listed_top5true_vs_prior"] = dict(zip(
        ("mean", "lo", "hi", "n"),
        _boot_pair([v["r_listed_top5true"] for v in per_cond.values()],
                   [v["r_prior_top5true"] for v in per_cond.values()], n_boot, seed)))
    for b in ("delta_r_listed_vs_prior", "delta_r_all_vs_prior",
              "delta_r_listed_top5true_vs_prior"):
        agg[b]["ci95"] = [agg[b]["lo"], agg[b]["hi"]]

    if with_baselines:
        bl = {}
        for name in BL_NAMES:
            m1 = [v["baselines"][name]["r_m1"] for v in per_cond.values() if "baselines" in v]
            m2 = [v["baselines"][name]["r_m2"] for v in per_cond.values() if "baselines" in v]
            mean, lo, hi, n = _boot_ci(m1, n_boot, seed)
            dd = _boot_pair([v["r_listed"] for v in per_cond.values() if "baselines" in v],
                            m1, n_boot, seed)
            mean2, lo2, hi2, n2 = _boot_ci(m2, n_boot, seed)
            bl[name] = {"r_m1_mean": mean, "r_m1_ci95": [lo, hi], "n": n,
                        "delta_vs_model_m1": {"mean": dd[0], "ci95": [dd[1], dd[2]]},
                        "r_m2_mean": mean2, "r_m2_ci95": [lo2, hi2]}
        agg["baselines"] = bl
    return agg


def gates_for(agg: dict, per_cond: dict, pool: list) -> dict:
    def verdict(ok):
        return "PASS" if ok else "NOT SHOWN"

    # 先验置零的变体（R1-d_*_noprior）里 r_prior / nr 无定义，G1/G2 不适用而非未达标
    _rp = agg["r_prior"]["mean"]
    no_prior = agg["r_prior"]["n"] == 0 or _rp is None or not np.isfinite(float(_rp))

    def verdict_p(ok):
        return "N/A（先验置零，Δ/NR 无定义）" if no_prior else verdict(ok)

    d1 = agg["delta_r_listed_vs_prior"]
    d1a = agg["delta_r_all_vs_prior"]
    sp = (ef.spearman(np.concatenate([p for p, _t in pool]),
                      np.concatenate([t for _p, t in pool])) if pool else float("nan"))
    g1 = d1["mean"] is not None and np.isfinite(d1["mean"]) and d1["mean"] > 0 \
        and d1["lo"] is not None and np.isfinite(d1["lo"]) and d1["lo"] > 0
    g2 = d1a["lo"] is not None and np.isfinite(d1a["lo"]) and d1a["lo"] > -0.01
    g3 = (_nmean([v["sign_acc"] for v in per_cond.values()]) >= 0.52
          and _nmean([v["overlap100"] for v in per_cond.values()]) >= 0.05)
    g4 = bool(sp >= 0.1) if np.isfinite(sp) else False
    return {
        "g1_vs_mean_shift": {
            "rule": "r_listed > r_prior 且配对差值 95%CI 下界 > 0（M1 掩码）",
            "verdict": verdict_p(g1),
            "evidence": {"r_listed": agg["r_listed"]["mean"],
                         "r_prior": agg["r_prior"]["mean"],
                         "delta_mean": d1["mean"], "delta_ci95": d1["ci95"],
                         "n_conditions": len(per_cond)}},
        "g2_r_all": {
            "rule": "r_all 与先验的配对差值 95%CI 下界 > −0.01",
            "verdict": verdict_p(g2),
            "evidence": {"r_all": agg["r_all"]["mean"],
                         "r_prior_all": agg["r_prior_all"]["mean"],
                         "delta_mean": d1a["mean"], "delta_ci95": d1a["ci95"]}},
        "g3_sign_overlap": {
            "rule": "sign_acc ≥ 0.52 且 overlap100 ≥ 0.05（M1 掩码）",
            "verdict": verdict(g3),
            "evidence": {"sign_acc": agg["sign_acc"]["mean"],
                         "overlap100": agg["overlap100"]["mean"]}},
        "g4_cross_cond_spearman": {
            "rule": "跨条件 pooled Spearman ≥ 0.1（各条件 M1 掩码内拼接）",
            "verdict": verdict(g4),
            "evidence": {"spearman_pooled": float(sp)}},
        "g5_track_b": {"rule": "G5 属 Track B（外部数据），R1 内部评估不适用",
                       "verdict": "N/A"},
    }


# ------------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description="Route 1（官方 decoder 零样本）内部评估")
    ap.add_argument("--pairs", default="/work/datasets/atlas-zuominglei/pairs/cohort_hold15.npz")
    ap.add_argument("--prior-from", default="/work/datasets/atlas-zuominglei/pairs/cohort_pairs.npz")
    ap.add_argument("--prior-exclude-patients", default="P12,P13,P16")
    ap.add_argument("--gen-dir", default="/work/runs/final/gen_a_hold")
    ap.add_argument("--decoders-root", default="/work/model/decoders")
    ap.add_argument("--deg", default="/work/datasets/atlas-zuominglei/micro_pb/degs_holdout.csv")
    ap.add_argument("--out", default="/work/reports/route1_internal.json")
    ap.add_argument("--csv", default="/work/reports/route1_internal.csv")
    ap.add_argument("--r2-json", default="/work/reports/decoder_a.json",
                    help="若存在则做 R2 vs R1 的并列比较（docs/94 §6）")
    ap.add_argument("--task-index", type=int, default=TASK_INDEX)
    ap.add_argument("--rank-scope", default="sign", choices=("sign", "all"))
    ap.add_argument("--top-frac", type=float, default=0.05)
    ap.add_argument("--min-mask", type=int, default=MIN_MASK)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-cond", type=int, default=0)
    ap.add_argument("--only", default="", help="只跑指定变体（逗号分隔），调试用")
    ap.add_argument("--strict", action="store_true", help="条件缺列表文件时直接失败")
    ap.add_argument("--union-sensitivity", type=int, default=1, choices=(0, 1),
                    help="1（默认）= 额外跑 R1-u:<decoder> 并集聚合口径敏感性")
    args = ap.parse_args()

    t_start = datetime.now()
    wall0 = time.time()
    rng_master = np.random.default_rng(args.seed)

    ev = ef.load_pairs(args.pairs)
    genes_np = ev["genes"]
    gi = ev["gene_index"]
    G = len(genes_np)
    deg_map = ef.load_deg(args.deg)

    # ---------------- 先验（必须来自训练折）
    excl = tuple(p.strip() for p in args.prior_exclude_patients.split(",") if p.strip())
    pr = ef.load_pairs(args.prior_from)
    if pr["genes"] != genes_np:
        raise SystemExit("先验 npz 与评估 npz 基因空间不同，拒绝继续（口径污染）")
    p_pid = np.array([ef.cond_parts(c)[0] for c in pr["conds"]])
    p_ct = np.array([ef.cond_parts(c)[1] for c in pr["conds"]])
    train_sel = ~np.isin(p_pid, excl)
    n_prior_conds = int(train_sel.sum())
    if n_prior_conds == 0:
        raise SystemExit(f"先验条件数为 0：{args.prior_from} 全在排除列表 {excl}")
    p_td = np.asarray(pr["true_delta"])
    if p_td.ndim == 3:
        p_td = p_td.reshape(p_td.shape[0], -1)
    prior_global = p_td[train_sel].mean(axis=0)
    ct_priors = {}
    for ct in np.unique(p_ct):
        sel = train_sel & (p_ct == ct)
        if sel.sum() >= 3:
            ct_priors[str(ct)] = p_td[sel].mean(axis=0)
    cohort_sign = np.sign(prior_global)
    print(f"[prior] {n_prior_conds} 条件（排除 {list(excl)}）→ global + "
          f"{len(ct_priors)} 个 celltype 先验: {sorted(ct_priors)}", flush=True)

    # ---------------- decoder 载入 + BN 任务维诊断
    dec_root = Path(args.decoders_root)
    dec_paths = {n: dec_root / n for n in DECODERS13 if (dec_root / n).is_dir()}
    missing = [n for n in DECODERS13 if n not in dec_paths]
    if missing:
        print(f"[warn] 缺 decoder 目录: {missing}", flush=True)
    dec_info, decoders = {}, {}
    for n, p in dec_paths.items():
        dec = Decoder.from_dir(p)
        decoders[n] = dec
        var = bn_task_var(dec)
        va = var.tolist() if var is not None else []
        trained = bool(len(va) > 4 + args.task_index and va[4 + args.task_index] > 0)
        weights = sorted(p.glob("*.safetensors"))
        dec_info[n] = {"path": str(p),
                       "sha256": sha256_file(weights[0]) if weights else None,
                       "bn_task_var_4_11": va[4:12] if len(va) >= 12 else va,
                       "task_index_trained": trained}
    n_trained = sum(1 for v in dec_info.values() if v["task_index_trained"])
    print(f"[decoder] 载入 {len(decoders)} 个；task_index={args.task_index} "
          f"对应 BN 维训练过：{n_trained}/{len(decoders)}", flush=True)
    if n_trained != len(decoders):
        bad = [n for n, v in dec_info.items() if not v["task_index_trained"]]
        print(f"[warn] 这些 decoder 的 task_index={args.task_index} 维未训练: {bad}",
              flush=True)

    # ---------------- 逐条件准备
    conds = ev["conds"]
    if args.max_cond:
        conds = conds[: args.max_cond]
    states, excluded = [], {}
    for cond in conds:
        files, _pat = ef.find_list_files(args.gen_dir, cond)
        if not files:
            msg = f"{args.gen_dir} 下没有该条件的列表文件"
            if args.strict:
                raise SystemExit(f"[strict] {cond}: {msg}")
            excluded[cond] = {"cond_id": cond, "variant": "*", "reason": msg}
            print(f"[skip] {cond}: {msg}", flush=True)
            continue
        lists, sizes = [], []
        for fn in files:
            try:
                txt = Path(fn).read_text(encoding="utf-8", errors="replace")
            except OSError as ex:
                print(f"[warn] 读不出 {fn}: {ex}", flush=True)
                continue
            items, _bad = parse_gene_list(txt)
            if items:
                lists.append(items)
                sizes.append(len(items))
        if not lists:
            excluded[cond] = {"cond_id": cond, "variant": "*", "reason": "列表全为空"}
            continue
        ci = ev["conds"].index(cond)
        x_pre = np.ravel(np.asarray(ev["pre"][ci], dtype=np.float64))
        true_delta = np.ravel(np.asarray(ev["true_delta"][ci], dtype=np.float64))
        pid, ctype = ef.cond_parts(cond)
        mask_free = np.zeros(G, dtype=bool)
        for items in lists:
            for _s, g in items:
                j = gi.get(g)
                if j is not None:
                    mask_free[j] = True
        deg_set = deg_map.get((pid, ctype))
        if deg_set:
            mask_deg_all = np.array([g in deg_set for g in genes_np], dtype=bool)
            mask_deg_all &= true_delta != 0
        else:
            mask_deg_all = np.zeros(G, dtype=bool)
        union_items, _seen = [], set()
        for _lst in lists:
            for it in _lst:
                if it[1] in _seen:
                    continue
                _seen.add(it[1])
                union_items.append(it)
        states.append({
            "cond": cond, "pid": pid, "celltype": ctype, "ci": ci,
            "lists": lists, "sizes": sizes, "n_files": len(files),
            "union_items": union_items, "union_size": len(union_items),
            "x_pre": x_pre, "true_delta": true_delta,
            "x_base": np.clip(x_pre + prior_global, 0.0, None),
            "gi": gi, "mask_free": mask_free,
            "deg_set": deg_set, "mask_deg_all": mask_deg_all,
        })
    n_cond = len(states)
    print(f"[data] {n_cond}/{len(conds)} 个条件可评估，缺 {len(excluded)}", flush=True)
    if n_cond == 0:
        raise SystemExit("没有可评估条件")

    # ---------------- 变体执行器
    only = {s.strip() for s in args.only.split(",") if s.strip()}

    def want(key: str) -> bool:
        return (not only) or (key in only)

    variants: dict[str, dict] = {}
    pools: dict[str, list] = {}

    def run_and_store(key: str, pred_fn, prior_vec, with_baselines: bool, meta: dict,
                      raw_fn=None, use_union: bool = False):
        pc, pool = {}, []
        for si, st in enumerate(states):
            if use_union:  # 并集口径：3 个采样列表去重后一次解码（= R2 的聚合方式）
                st = {**st, "lists": [st["union_items"]], "sizes": [st["union_size"]]}
            rec = run_variant(key, pred_fn, st, args, prior_vec, ct_priors,
                              cohort_sign, G, with_baselines, si, pool, raw_fn=raw_fn)
            if rec.get("skipped"):
                excluded[f"{st['cond']}|{key}"] = {"cond_id": st["cond"], "variant": key,
                                                   "reason": rec["reason"]}
                continue
            pc[st["cond"]] = rec
        if not pc:
            print(f"[warn] {key}: 没有条件通过掩码门槛", flush=True)
            return None
        agg = aggregate(pc, args.n_boot, args.seed, with_baselines)
        g = gates_for(agg, pc, pool)
        variants[key] = {"meta": meta, "n_conditions": len(pc),
                         "aggregate": agg, "gates": g, "per_condition": pc}
        # 稳健性（非调参）：只用「三条列表都 ≥200 基因」的条件重算一遍，
        # 以隔离 Stage-1 截断（有些条件只吐了 2–100 行）对 r_listed 的影响。
        full = {c: v for c, v in pc.items()
                if v.get("list_sizes") and min(v["list_sizes"]) >= 200}
        if 0 < len(full) < len(pc):
            af = aggregate(full, args.n_boot, args.seed, False)
            variants[key]["aggregate_full_lists"] = {
                "n_conditions": len(full), "conditions": sorted(full),
                "r_listed": af["r_listed"], "r_prior": af["r_prior"],
                "delta_r_listed_vs_prior": af["delta_r_listed_vs_prior"],
                "nr": af["nr"], "sign_acc": af["sign_acc"],
                "overlap100": af["overlap100"], "r_all": af["r_all"],
                "r_listed_top5true": af["r_listed_top5true"]}
        pools[key] = pool
        lo, hi = agg["r_listed"]["ci95"]
        print(f"[{key}] r_listed={agg['r_listed']['mean']:+.4f} "
              f"CI[{lo:+.4f},{hi:+.4f}] r_prior={agg['r_prior']['mean']:+.4f} "
              f"d={agg['delta_r_listed_vs_prior']['mean']:+.4f} "
              f"nr={agg['nr']['mean']:+.4f} sign={agg['sign_acc']['mean']:.3f} "
              f"ov100={agg['overlap100']['mean']:.3f} r_all={agg['r_all']['mean']:+.4f} "
              f"top5true={agg['r_listed_top5true']['mean']:+.4f} "
              f"{g['g1_vs_mean_shift']['verdict']}", flush=True)
        return variants[key]

    # 主变体：R1-a / R1-b（含五基线）
    if want("R1-a") and "k562" in decoders:
        run_and_store("R1-a", decoder_predictor(decoders["k562"], gi, args.task_index,
                                                args.rank_scope, True),
                      prior_global, True,
                      {"decoder": "k562", "label": "官方 CRISPRi decoder",
                       "exact_path": dec_info["k562"]["path"],
                       "rank_scope": args.rank_scope, "sign_clamp": True,
                       "pred": "prior + delta_hat", "with_baselines": True},
                      raw_fn=decoder_predictor(decoders["k562"], gi, args.task_index,
                                               args.rank_scope, False))
    if want("R1-b") and "tahoe" in decoders:
        run_and_store("R1-b", decoder_predictor(decoders["tahoe"], gi, args.task_index,
                                                args.rank_scope, True),
                      prior_global, True,
                      {"decoder": "tahoe", "label": "官方药物 decoder",
                       "exact_path": dec_info["tahoe"]["path"],
                       "rank_scope": args.rank_scope, "sign_clamp": True,
                       "pred": "prior + delta_hat", "with_baselines": True},
                      raw_fn=decoder_predictor(decoders["tahoe"], gi, args.task_index,
                                               args.rank_scope, False))

    # R1-c：13 个 decoder 全跑（主线，不跑打乱/恒 up 基线）
    if want("R1-c"):
        for n in DECODERS13:
            if n not in decoders:
                continue
            run_and_store(f"R1-c:{n}",
                          decoder_predictor(decoders[n], gi, args.task_index,
                                            args.rank_scope, True),
                          prior_global, False,
                          {"decoder": n, "exact_path": dec_info[n]["path"],
                           "rank_scope": args.rank_scope, "sign_clamp": True,
                           "pred": "prior + delta_hat", "with_baselines": False})

    # R1-u：并集聚合口径（3 个采样列表去重后一次解码，= R2 的聚合方式）
    # 只用于隔离「逐条解码取均值 vs 并集一次解码」这个口径差，不是主口径。
    if args.union_sensitivity:
        for n in DECODERS13:
            if n not in decoders or not want(f"R1-u:{n}"):
                continue
            run_and_store(f"R1-u:{n}",
                          decoder_predictor(decoders[n], gi, args.task_index,
                                            args.rank_scope, True),
                          prior_global, False,
                          {"decoder": n, "aggregation": "3 样本并集列表一次解码",
                           "rank_scope": args.rank_scope, "sign_clamp": True,
                           "pred": "prior + delta_hat", "with_baselines": False,
                           "note": "敏感性：与 R2 同聚合口径，用于隔离列表聚合方式的影响"},
                          use_union=True)

    # R1-d：不解码（两种权重 × 两种预测口径）
    for w_key, w_zh in (("rank", "sign×1/rank"), ("unit", "sign×1")):
        key_p = f"R1-d_{w_key}_prior"
        if want(key_p):
            run_and_store(key_p, direct_predictor(gi, G, w_key), prior_global, True,
                          {"weight": w_key, "label": w_zh, "pred": "prior + w",
                           "note": "与 R1-a/b 同口径（含 mean-shift 先验）",
                           "with_baselines": True})
        key_n = f"R1-d_{w_key}_noprior"
        if want(key_n):
            run_and_store(key_n, direct_predictor(gi, G, w_key),
                          np.zeros(G, dtype=np.float64), False,
                          {"weight": w_key, "label": w_zh, "pred": "w（先验置零）",
                           "note": "纯列表信号，不含先验", "with_baselines": False})

    # 敏感性：sign_clamp=False（官方行为 vs 「符号对齐列表」修正）
    for key, dname in (("S_noclamp:k562", "k562"), ("S_noclamp:tahoe", "tahoe")):
        if want(key) and dname in decoders:
            run_and_store(key, decoder_predictor(decoders[dname], gi, args.task_index,
                                                 args.rank_scope, False),
                          prior_global, False,
                          {"decoder": dname, "sign_clamp": False,
                           "note": "敏感性：不强制 δ 符号对齐列表符号（非主口径）",
                           "with_baselines": False})

    if not variants:
        raise SystemExit("没有产生任何变体结果")

    # ---------------- 排名（R1-c）
    c_keys = [k for k in variants if k.startswith("R1-c:")]
    ranking = sorted(
        ({"decoder": k.split(":", 1)[1],
          "r_listed": variants[k]["aggregate"]["r_listed"]["mean"],
          "r_listed_ci95": variants[k]["aggregate"]["r_listed"]["ci95"],
          "nr": variants[k]["aggregate"]["nr"]["mean"],
          "sign_acc": variants[k]["aggregate"]["sign_acc"]["mean"],
          "overlap100": variants[k]["aggregate"]["overlap100"]["mean"],
          "r_all": variants[k]["aggregate"]["r_all"]["mean"],
          "g1": variants[k]["gates"]["g1_vs_mean_shift"]["verdict"]}
         for k in c_keys),
        key=lambda d: -(d["r_listed"] if d["r_listed"] is not None else -9))
    best_c = ranking[0]["decoder"] if ranking else None

    # ---------------- R2 并列接口（docs/94 §6）
    r2_cmp = {"status": "PENDING", "path": args.r2_json,
              "note": "未找到 reports/decoder_a.json → 留接口；R2 完成后重跑 --r2-json 即可出并列表"}
    if Path(args.r2_json).is_file():
        try:
            r2 = json.loads(Path(args.r2_json).read_text(encoding="utf-8"))
            ev = r2.get("eval") or r2          # 兼容两种布局
            r2pc = ev.get("per_condition") or r2.get("per_condition") or {}
            r2agg = ev.get("aggregate") or {}
            r2agg_all = ev.get("aggregate_all") or {}
            degener = list(ev.get("degenerate_conditions") or [])

            def _flat(agg: dict) -> dict:
                out = {}
                for k in ("r_listed", "r_prior", "nr", "r_all", "r_prior_all",
                          "sign_acc", "sign_acc_list_self", "overlap100",
                          "r_model_only", "sign_acc_unclamped", "r_top5",
                          "delta_r_listed_vs_prior", "delta_r_all_vs_prior"):
                    if k in agg:
                        out[k] = {"mean": (agg.get(k) or {}).get("mean"),
                                  "ci95": (agg.get(k) or {}).get("ci95"),
                                  "n": (agg.get(k) or {}).get("n")}
                    elif k == "sign_acc" and "sign_acc_list_self" in agg:
                        out[k] = {"mean": (agg.get("sign_acc_list_self") or {}).get("mean"),
                                  "ci95": (agg.get("sign_acc_list_self") or {}).get("ci95"),
                                  "n": (agg.get("sign_acc_list_self") or {}).get("n")}
                return out

            # R1 在「R2 主统计条件子集」（R2 排除 degenerate 后的条件）上重算，
            # 只有同条件集的两个 r_listed 才可比。
            cmp_keys = ["R1-a", "R1-b", "R1-d_rank_prior"] + \
                       ([f"R1-c:{best_c}"] if best_c else []) + \
                       ([f"R1-u:{best_c}"] if best_c else [])
            r1_subset = {}
            for k in cmp_keys:
                if k not in variants:
                    continue
                sub = {c: v for c, v in variants[k]["per_condition"].items()
                       if c not in degener}
                a11 = aggregate(sub, args.n_boot, args.seed, with_baselines=False)
                r1_subset[k] = {
                    "conditions": sorted(sub), "n_conditions": len(sub),
                    "r_listed": a11["r_listed"]["mean"],
                    "r_listed_ci95": a11["r_listed"]["ci95"],
                    "r_prior": a11["r_prior"]["mean"],
                    "delta_r_listed_vs_prior": a11["delta_r_listed_vs_prior"]["mean"],
                    "delta_ci95": a11["delta_r_listed_vs_prior"]["ci95"],
                    "nr": a11["nr"]["mean"],
                    "sign_acc": a11["sign_acc"]["mean"],
                    "overlap100": a11["overlap100"]["mean"],
                    "r_all": a11["r_all"]["mean"],
                }

            paired = {}
            for k in cmp_keys:
                if k not in variants:
                    continue
                shared = [c for c in variants[k]["per_condition"] if c in r2pc]
                if not shared:
                    paired[k] = {"status": "no_shared_condition"}
                    continue
                a = [r2pc[c].get("r_listed") for c in shared]
                b = [variants[k]["per_condition"][c]["r_listed"] for c in shared]
                diff, lo, hi, n = _boot_pair(a, b, args.n_boot, args.seed)
                shared11 = [c for c in shared if c not in degener]
                a11 = [r2pc[c].get("r_listed") for c in shared11]
                b11 = [variants[k]["per_condition"][c]["r_listed"] for c in shared11]
                d11, lo11, hi11, n11 = _boot_pair(a11, b11, args.n_boot, args.seed)
                pr_diff = [abs(float(r2pc[c]["r_prior"])
                               - variants[k]["per_condition"][c]["r_prior"])
                           for c in shared if r2pc[c].get("r_prior") is not None
                           and variants[k]["per_condition"][c].get("r_prior") is not None]
                pr_mean = float(np.mean(pr_diff)) if pr_diff else None
                ok11 = (d11 is not None and np.isfinite(d11) and d11 >= 0.05
                        and lo11 is not None and np.isfinite(lo11) and lo11 > 0)
                paired[k] = {
                    "n_conditions_all15": n, "r2_minus_r1_all15": diff,
                    "all15_ci95": [lo, hi],
                    "n_conditions_main": n11, "r2_minus_r1_main": d11,
                    "main_ci95": [lo11, hi11],
                    "r_prior_abs_diff_mean": pr_mean,
                    "r_prior_comparable": (pr_mean is not None and pr_mean < 0.02),
                    "verdict": "R2 显著优于 R1（≥+0.05 且 CI 下界>0）"
                    if ok11 else "未达 docs/94 §6 的 R2 优势门槛",
                }
            r2_cmp = {
                "status": "READY", "path": args.r2_json,
                "r2_created_at": (r2.get("provenance") or {}).get("created_at"),
                "r2_script_sha256": (r2.get("provenance") or {}).get("script_sha256"),
                "r2_decoder": ((r2.get("provenance") or {}).get("decoder") or {}).get("path"),
                "r2_n_conditions_main": (r2agg.get("r_listed") or {}).get("n"),
                "r2_n_files": (r2.get("provenance") or {}).get("gen_files"),
                "r2_degenerate_conditions": degener,
                "r2_aggregate_main": _flat(r2agg),
                "r2_aggregate_all15": _flat(r2agg_all),
                "r2_n_degenerate": r2.get("n_degenerate"),
                "r2_n_main": ev.get("n_main_statistics") or r2.get("n_main"),
                "r2_primary": _flat({k: {"mean": v, "ci95": None, "n": None}
                                     for k, v in (r2.get("primary") or {}).items()
                                     if not isinstance(v, (list, dict))}),
                "r2_gates": {g: (v if isinstance(v, str) else (v or {}).get("verdict"))
                             for g, v in (r2.get("gates") or {}).items()},
                "r2_gates_detail_rules": {g: (v or {}).get("rule")
                                          for g, v in (r2.get("gates_detail") or {}).items()},
                "r1_on_r2_main_subset": r1_subset,
                "paired_r2_minus_r1": paired,
            }
        except Exception as ex:  # noqa: BLE001
            r2_cmp = {"status": "ERROR", "path": args.r2_json, "error": f"{type(ex).__name__}: {ex}"}

    # ---------------- 输出 JSON
    lists_meta = {}
    for st in states:
        _files, _pat = ef.find_list_files(args.gen_dir, st["cond"])
        lists_meta[st["cond"]] = {
            "n_files": st["n_files"], "list_sizes": st["sizes"],
            "files": {Path(f).name: sha256_file(f) for f in _files if Path(f).is_file()}}
    out = {
        "created_at": t_start.isoformat(timespec="seconds"),
        "script": "code/scripts/pipeline/eval_route1.py",
        "route": "R1 零样本（官方 decoder，不微调）",
        "spec": "docs/94-two-route-eval.md §2–§3；闸门 docs/90-plan-final.md §4",
        "args": {k: san(v) for k, v in vars(args).items()},
        "inputs": {
            "pairs": {"path": args.pairs, "sha256": sha256_file(args.pairs)},
            "prior_from": {"path": args.prior_from,
                           "sha256": sha256_file(args.prior_from),
                           "excluded_patients": list(excl),
                           "n_prior_conditions": n_prior_conds},
            "deg": {"path": args.deg, "sha256": sha256_file(args.deg),
                    "rule": "p_val_adj<0.05 且 |avg_log2FC|>0.25"},
            "gen_dir": args.gen_dir,
            "gen_files_per_cond": lists_meta,
            "lists_fingerprint_sha256": _lists_fingerprint(lists_meta),
            "lists_fingerprint_note": "对 (文件名, sha256) 排序后拼接取 sha256；"
                                      "任一侧（R1/R2）复算时先用它核对用的是不是同一批列表",
        },
        "masks": {
            "M1_deg_wilcoxon": "列表内 ∩ degs_holdout（主口径，= R2）",
            "M2_top5_true": "列表内 ∩ top-5% |true_delta|（真值定义）",
            "M3_top5_pred": "列表内 ∩ top-5% |delta_hat|（= eval_final 的 r_top5 口径；"
                            "δ̂ 在列表外恒 0，故实际≈列表全集，仅诊断）",
            "min_mask": args.min_mask, "top_frac": args.top_frac,
            "note": "M1 掩码内 <min_mask 时回退为 mask_free（记录 mask_fallback=true）",
        },
        "decoder_pool": {
            "root": args.decoders_root, "n": len(decoders),
            "task_index": args.task_index, "rank_scope": args.rank_scope,
            "sign_clamp": True,
            "bn_task_index_trained": f"{n_trained}/{len(decoders)}",
            "detail": dec_info,
        },
        "variants": variants,
        "ranking_top3": ranking[:3],
        "ranking_all": ranking,
        "g_joint": {
            "note": "docs/90 §4 闸门；G5 属 Track B。判词只有 PASS / NOT SHOWN",
            "R1-a": variants.get("R1-a", {}).get("gates"),
            "R1-b": variants.get("R1-b", {}).get("gates"),
            "R1-c_best": variants.get(f"R1-c:{best_c}", {}).get("gates") if best_c else None,
        },
        "r2_comparison": r2_cmp,
        "excluded": excluded,
        "bootstrap": {"n": args.n_boot, "seed": args.seed, "unit": "condition"},
        "wall_seconds": round(time.time() - wall0, 1),
    }
    out = clean(out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------------- 输出 CSV（逐条件 + 聚合 + 闸门，一个文件）
    rows = []
    for key, v in variants.items():
        for cond, r in v["per_condition"].items():
            rows.append({"scope": "condition", "variant": key,
                         "decoder": v["meta"].get("decoder") or v["meta"].get("weight"),
                         "cond_id": cond, "pid": r["pid"], "celltype": r["celltype"],
                         "n_files": r["n_files"], "n_lists_parsed": r["n_lists_parsed"],
                         "n_listed": r["n_listed"],
                         "n_listed_in_space": r["n_listed_in_space"],
                         "n_mask": r["n_mask"], "mask_source": r["mask_source"],
                         "mask_fallback": r["mask_fallback"],
                         "r_listed": r["r_listed"], "r_prior": r["r_prior"],
                         "delta_r": (r["r_listed"] - r["r_prior"]),
                         "nr": r["nr"], "r_all": r["r_all"],
                         "r_listed_top5true": r["r_listed_top5true"],
                         "r_prior_top5true": r["r_prior_top5true"],
                         "r_listed_free": r["r_listed_free"], "r_deg": r["r_deg"],
                         "r_top5_pred": r["r_top5"], "spearman": r["spearman"],
                         "sign_acc": r["sign_acc"], "sign_acc_pred": r["sign_acc_pred"],
                         "r_model_only": r.get("r_model_only"),
                         "sign_acc_unclamped": r.get("sign_acc_unclamped"),
                         "overlap100": r["overlap100"],
                         "sample_agreement": r["sample_agreement"],
                         "agree_list_sign_true": r.get("agree_list_sign_true"),
                         "pearson_list_true": r.get("pearson_list_true"),
                         "frac_posgene_decoded_negative": r.get("frac_posgene_decoded_negative"),
                         "frac_posgene_decoded_negative_raw":
                             r.get("frac_posgene_decoded_negative_raw"),
                         "sign_acc_raw_M1": r.get("sign_acc_raw_M1")})
        a = v["aggregate"]
        rows.append({"scope": "aggregate", "variant": key,
                     "decoder": v["meta"].get("decoder") or v["meta"].get("weight"),
                     "cond_id": "ALL", "n_files": v["n_conditions"],
                     "r_listed": a["r_listed"]["mean"],
                     "r_listed_lo": a["r_listed"]["ci95"][0],
                     "r_listed_hi": a["r_listed"]["ci95"][1],
                     "r_prior": a["r_prior"]["mean"],
                     "delta_r": a["delta_r_listed_vs_prior"]["mean"],
                     "delta_r_lo": a["delta_r_listed_vs_prior"]["ci95"][0],
                     "delta_r_hi": a["delta_r_listed_vs_prior"]["ci95"][1],
                     "nr": a["nr"]["mean"], "r_all": a["r_all"]["mean"],
                     "r_prior_all": a["r_prior_all"]["mean"],
                     "r_listed_top5true": a["r_listed_top5true"]["mean"],
                     "r_prior_top5true": a["r_prior_top5true"]["mean"],
                     "r_listed_free": a["r_listed_free"]["mean"],
                     "r_deg": a["r_deg"]["mean"], "r_top5_pred": a["r_top5"]["mean"],
                     "spearman": a["spearman"]["mean"],
                     "sign_acc": a["sign_acc"]["mean"],
                     "sign_acc_pred": a["sign_acc_pred"]["mean"],
                     "r_model_only": a["r_model_only"]["mean"],
                     "sign_acc_unclamped": a["sign_acc_unclamped"]["mean"],
                     "overlap100": a["overlap100"]["mean"],
                     "sample_agreement": a["sample_agreement"]["mean"],
                     "g1": v["gates"]["g1_vs_mean_shift"]["verdict"],
                     "g2": v["gates"]["g2_r_all"]["verdict"],
                     "g3": v["gates"]["g3_sign_overlap"]["verdict"],
                     "g4": v["gates"]["g4_cross_cond_spearman"]["verdict"],
                     "agree_list_sign_true": a.get("agree_list_sign_true", {}).get("mean"),
                     "pearson_list_true": a.get("pearson_list_true", {}).get("mean"),
                     "frac_posgene_decoded_negative":
                         a.get("frac_posgene_decoded_negative", {}).get("mean"),
                     "frac_posgene_decoded_negative_raw":
                         a.get("frac_posgene_decoded_negative_raw", {}).get("mean"),
                     "sign_acc_raw_M1": a.get("sign_acc_raw_M1", {}).get("mean")})
        if "baselines" in a:
            for bname, bv in a["baselines"].items():
                rows.append({"scope": "baseline", "variant": key, "decoder": bname,
                             "cond_id": "ALL", "r_listed": bv["r_m1_mean"],
                             "r_listed_lo": bv["r_m1_ci95"][0],
                             "r_listed_hi": bv["r_m1_ci95"][1],
                             "r_listed_top5true": bv["r_m2_mean"],
                             "delta_r": bv["delta_vs_model_m1"]["mean"],
                             "delta_r_lo": bv["delta_vs_model_m1"]["ci95"][0],
                             "delta_r_hi": bv["delta_vs_model_m1"]["ci95"][1]})
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})

    # ---------------- 终端汇总
    def row_of(label: str, a: dict, gate: str) -> str:
        lo, hi = a["r_listed"]["ci95"]
        return (f"{label:<18}{a['r_listed']['mean']:>+9.4f}"
                f"{f'[{lo:+.3f},{hi:+.3f}]':>20}"
                f"{a['r_prior']['mean']:>+9.4f}"
                f"{a['delta_r_listed_vs_prior']['mean']:>+9.4f}"
                f"{a['nr']['mean']:>+8.3f}{a['sign_acc']['mean']:>7.3f}"
                f"{a['overlap100']['mean']:>7.3f}{a['r_model_only']['mean']:>8.4f}"
                f"{a['r_all']['mean']:>+8.4f}"
                f"{gate:>10}")

    print("\n===== Route 1 内部评估汇总（15 留出条件，M=3，条件级 bootstrap 1000）=====")
    print(f"{'variant':<18}{'r_listed':>9}{'CI95':>20}{'r_prior':>9}{'delta':>9}"
          f"{'nr':>8}{'sign':>7}{'ov100':>7}{'r_model':>8}{'r_all':>8}{'G1':>10}")
    for key in ("R1-a", "R1-b"):
        if key in variants:
            print(row_of(key, variants[key]["aggregate"],
                         variants[key]["gates"]["g1_vs_mean_shift"]["verdict"]))
    for d in ranking[:3]:
        k = f"R1-c:{d['decoder']}"
        print(row_of(k, variants[k]["aggregate"],
                     variants[k]["gates"]["g1_vs_mean_shift"]["verdict"]))
    for key in ("R1-d_rank_prior", "R1-d_unit_prior",
                "R1-d_rank_noprior", "R1-d_unit_noprior"):
        if key in variants:
            print(row_of(key, variants[key]["aggregate"],
                         variants[key]["gates"]["g1_vs_mean_shift"]["verdict"]))
    if any(k.startswith("R1-u:") for k in variants):
        print("\n[并集口径 R1-u] 3 样本去重后一次解码（= R2 聚合方式；非主口径）:")
        for key in ([f"R1-u:{d['decoder']}" for d in ranking[:3]]
                    + ["R1-u:k562", "R1-u:tahoe"]):
            if key in variants:
                print(row_of(key, variants[key]["aggregate"],
                             variants[key]["gates"]["g1_vs_mean_shift"]["verdict"]))
    print("\n[五基线] 各变体掩码内 r（M1）:")
    for key in ("R1-a", "R1-b", "R1-d_rank_prior", "R1-d_unit_prior"):
        if key in variants and "baselines" in variants[key]["aggregate"]:
            bl = variants[key]["aggregate"]["baselines"]
            parts = [f"{n}={bl[n]['r_m1_mean']:+.4f}" for n in BL_NAMES]
            print(f"  {key:<18} " + "  ".join(parts))
    # ---------------- R2 并列（docs/94 §6）
    if r2_cmp.get("status") == "READY":
        print(f"\n[R2 并列] {r2_cmp['path']}  主统计 {r2_cmp['r2_n_conditions_main']} 条件；"
              f"degenerate={r2_cmp['r2_degenerate_conditions']}")
        a = r2_cmp["r2_aggregate_main"]
        print(f"  R2 主口径 r_listed={a['r_listed']['mean']:+.4f} "
              f"r_prior={a['r_prior']['mean']:+.4f} "
              f"d={a['delta_r_listed_vs_prior']['mean']:+.4f} nr={a['nr']['mean']:+.3f} "
              f"sign={a['sign_acc']['mean']:.3f} ov={a['overlap100']['mean']:.3f} "
              f"gates={r2_cmp['r2_gates']}")
        for k, s in r2_cmp["r1_on_r2_main_subset"].items():
            p = r2_cmp["paired_r2_minus_r1"].get(k, {})
            print(f"  {k:<18} 同 {s['n_conditions']} 条件 r_listed={s['r_listed']:+.4f} "
                  f"r_prior={s['r_prior']:+.4f} d={s['delta_r_listed_vs_prior']:+.4f} "
                  f"| R2−R1={p.get('r2_minus_r1_main')!s} CI={p.get('main_ci95')} "
                  f"→ {p.get('verdict')}")
    else:
        print(f"\n[R2 并列] {r2_cmp.get('status')}：{r2_cmp.get('note') or r2_cmp.get('error')}")

    print(f"\n写出 {args.out}  （{os.path.getsize(args.out)} B）")
    print(f"写出 {args.csv}  （{os.path.getsize(args.csv)} B，{len(rows)} 行）")
    print(f"墙钟 {time.time() - wall0:.1f}s；排除项 {len(excluded)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
