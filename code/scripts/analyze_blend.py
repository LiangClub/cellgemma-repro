#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""混合曲线：模型预测到底有没有在基线之上加信息？

对每个 setting 计算
    blend(α) = α · pred_model + (1 − α) · pred_baseline
再扫 α ∈ [0, 1]，看 PearsonΔ 是否出现「α 小更好」的形状：

- 若 α = 0（纯基线）最好 → 模型输出不含可用信息
- 若 α 在 0.3–0.7 出现峰值 → 模型有部分信息，但幅度/符号需要收缩校准
- 若 α = 1 最好 → 模型本来就该赢，是我们的 eval 有问题

性能要点（两个都不做会慢 20 倍）：
1. 相关系数对 α 是闭式的（二次型），任意 α 只需 6 个点积，不必逐 α 重算；
2. 全部扰动的均值用 **一次排序 + np.add.reduceat** 算完，不要逐 label 布尔索引
   （111k × 33.7k 的矩阵上，逐 label 索引会退化成分钟级）。

用法：
    python code/scripts/analyze_blend.py --data data/curated/norman_deep.npz \
        --run runs/20261203-0909-g3-norman-40
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellgemma_qa.replication.dataset import PerturbationDataset  # noqa: E402


def _r(alpha: float, s: dict) -> float:
    denom = np.sqrt(max(s["pp"] * alpha * alpha
                        + 2.0 * s["pb"] * alpha * (1.0 - alpha)
                        + s["bb"] * (1.0 - alpha) ** 2, 1e-30))
    num = s["pt"] * alpha + s["bt"] * (1.0 - alpha)
    return float(num / denom / np.sqrt(max(s["tt"], 1e-30)))


def _stats(p: np.ndarray, b: np.ndarray, t: np.ndarray) -> dict:
    p = p.astype(np.float64) - p.mean()
    b = b.astype(np.float64) - b.mean()
    t = t.astype(np.float64) - t.mean()
    return {"pp": float(p @ p), "bb": float(b @ b), "pb": float(p @ b),
            "pt": float(p @ t), "bt": float(b @ t), "tt": float(t @ t)}


def group_means(ds: PerturbationDataset) -> tuple[list[str], np.ndarray, np.ndarray]:
    """一次排序 + reduceat 求每个扰动的均值。返回 (标签列表, 均值矩阵 [n×g], ctrl 均值)。"""
    lab = np.char.lower(np.asarray(ds.labels, dtype=str))
    ctrl_mask = lab == str(ds.control_label).lower()
    ctrl_mean = ds.mean_expr(np.flatnonzero(ctrl_mask)).astype(np.float32)
    keep = ~ctrl_mask
    uniq, inv = np.unique(lab[keep], return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv, minlength=uniq.size)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    sub = ds.X[np.flatnonzero(keep)[order]]
    sums = np.add.reduceat(sub, starts, axis=0)
    del sub
    means = (sums / counts[:, None]).astype(np.float32)
    return [str(x) for x in uniq], means, ctrl_mean


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--alphas", nargs="*", type=float,
                    default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    ds = PerturbationDataset.load_npz(args.data)
    z = np.load(Path(args.run) / "vectors.npz", allow_pickle=True)
    labels = [str(x) for x in z["labels"]]
    preds = z["pred"]

    uniq, means, ctrl = group_means(ds)
    delta = means - ctrl
    total = delta.sum(axis=0)
    idx_of = {lab: i for i, lab in enumerate(uniq)}
    print(f"[t] {len(labels)} settings, {len(uniq)} perturbations", flush=True)

    base_all, base_deg, true_by = [], [], {}
    for i, lab in enumerate(labels):
        j = idx_of.get(lab)
        if j is None:
            print(f"[warn] {lab} 不在数据里，跳过", flush=True)
            continue
        base = (total - delta[j]) / (len(uniq) - 1)
        pred = np.asarray(preds[i], dtype=np.float32)
        true = delta[j].astype(np.float32)
        base_all.append(_stats(pred, base, true))
        thresh = float(np.quantile(np.abs(true), 0.95))
        mask = np.abs(true) >= max(thresh, 1e-6)
        base_deg.append(_stats(pred[mask], base[mask], true[mask]))

    curve, curve_deg, per_setting = {}, {}, {}
    for alpha in args.alphas:
        rs = [_r(alpha, s) for s in base_all]
        rd = [_r(alpha, s) for s in base_deg]
        key = f"{alpha:.1f}"
        curve[key] = float(np.mean(rs))
        curve_deg[key] = float(np.mean(rd))
        per_setting[key] = [float(x) for x in rs]
        print(f"α={alpha:.1f}  r_all={curve[key]:+.3f}  r_top5%={curve_deg[key]:+.3f}", flush=True)

    best = max(curve, key=curve.get)
    from scipy.stats import ttest_rel, wilcoxon
    paired = {}
    for other in ("0.0", "1.0"):
        a = np.array(per_setting[best], dtype=float)
        b = np.array(per_setting[other], dtype=float)
        d = a - b
        rng = np.random.default_rng(0)
        boot = rng.choice(d, size=(4000, d.size), replace=True).mean(axis=1)
        rec = {"mean_diff": float(d.mean()),
               "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
               "n_better": int((d > 0).sum()), "n": int(d.size)}
        try:
            rec["ttest_p"] = float(ttest_rel(a, b).pvalue)
        except Exception:
            rec["ttest_p"] = float("nan")
        try:
            rec["wilcoxon_p"] = float(wilcoxon(a, b).pvalue)
        except Exception:
            rec["wilcoxon_p"] = float("nan")
        paired[f"best_vs_{other}"] = rec

    out = {"run": str(args.run), "curve_all": curve, "curve_top5pct": curve_deg,
           "per_setting": per_setting, "best_alpha_all": best, "best_r_all": curve[best],
           "paired": paired}
    target = Path(args.out) if args.out else Path(args.run) / "blend.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[best] α={best} r={curve[best]:+.3f}  -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
