#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断「排序是否有信息量」：只看方向与幅度，不看 decoder 的绝对尺度。

对每个 setting（靶基因）：
  1. `spearman_abs`：|pred| 与 |true| 的 Spearman 相关（模型说「变化大」的基因，实际变化是否也大）
  2. `sign_acc_de`：在**真实显著变化基因**（|true| 前 5%）上，预测符号的正确率
  3. `topk_precision@100/500`：pred 绝对值前 k 的基因里，有多少落在真实 5% DE 集合内
  4. 同样三件事对 mean-shift 基线再算一遍（基线 = 其它扰动的平均 Δ）

CPU 即可，几秒级。用法：
    python code/scripts/analyze_signals.py --data data/curated/norman_deep.npz \
        --run runs/20261202-1740-g3-norman-deep
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellgemma_qa.replication.dataset import PerturbationDataset  # noqa: E402


def metrics(pred: np.ndarray, true: np.ndarray, de_mask: np.ndarray, ks=(100, 500)) -> dict:
    order = np.argsort(-np.abs(pred))
    top = {k: float(np.isin(order[:k], np.flatnonzero(de_mask)).mean()) for k in ks}
    rho = float(spearmanr(np.abs(pred[de_mask]), np.abs(true[de_mask])).statistic)
    acc = float((np.sign(pred[de_mask]) == np.sign(true[de_mask])).mean())
    return {"spearman_abs_de": rho, "sign_acc_de": acc,
            **{f"top{k}_precision": v for k, v in top.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--de-quantile", type=float, default=0.95,
                    help="真实 |Δ| 的该分位以上算显著变化")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    ds = PerturbationDataset.load_npz(args.data)
    z = np.load(Path(args.run) / "vectors.npz", allow_pickle=True)
    labels = [str(x) for x in z["labels"]]
    pred_all = z["pred"]

    # 先把所有扰动的 Δ 矩阵算一遍（只算一次），基线＝除自己外的行均值
    all_labels = list(ds.perturbations())
    ctrl_ref = ds.control_mean().astype(np.float32)
    delta_mat = np.stack([ds.perturbed_mean(o).astype(np.float32) for o in all_labels]) - ctrl_ref
    total = delta_mat.sum(axis=0)

    rows, base_rows = [], []
    for i, lab in enumerate(labels):
        pred = np.asarray(pred_all[i], dtype=np.float32)
        true = ds.true_delta(lab).astype(np.float32)
        thresh = float(np.quantile(np.abs(true), args.de_quantile))
        de_mask = np.abs(true) >= max(thresh, 1e-6)

        j = all_labels.index(lab) if lab in all_labels else -1
        base = ((total - delta_mat[j]) / max(1, len(all_labels) - 1)) if j >= 0 else total / len(all_labels)
        rows.append({"label": lab, **metrics(pred, true, de_mask)})
        base_rows.append({"label": lab, **metrics(base, true, de_mask)})

    def agg(items, key):
        return float(np.nanmean([it[key] for it in items]))

    keys = ["spearman_abs_de", "sign_acc_de", "top100_precision", "top500_precision"]
    out = {
        "run": str(args.run),
        "n_settings": len(rows),
        "model": {k: agg(rows, k) for k in keys},
        "baseline": {k: agg(base_rows, k) for k in keys},
        "per_setting": rows,
    }
    print(f"[model]    " + "  ".join(f"{k}={out['model'][k]:+.3f}" for k in keys))
    print(f"[baseline] " + "  ".join(f"{k}={out['baseline'][k]:+.3f}" for k in keys))
    target = Path(args.out) if args.out else Path(args.run) / "signals.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
