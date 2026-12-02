#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""混合曲线：模型预测到底有没有在基线之上加信息？

对每个 setting 计算
    blend(α) = α · pred_model + (1 − α) · pred_baseline
再扫 α ∈ [0, 1]，看 PearsonΔ 是否出现「α 小更好」的形状：

- 若 α=0（纯基线）最好 → 模型输出不含可用信息
- 若 α 在 0.3–0.7 出现峰值 → 模型有部分信息，但幅度/符号需要收缩校准
- 若 α=1 最好 → 模型本来就该赢，是我们的 eval 有问题

CPU 秒级。用法：
    python code/scripts/analyze_blend.py --data data/curated/norman_deep.npz \
        --run runs/20261202-1740-g3-norman-deep
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellgemma_qa.metrics import pearson_delta  # noqa: E402
from cellgemma_qa.replication.dataset import PerturbationDataset  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--alphas", nargs="*", type=float,
                    default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    print("[t] loading data", flush=True)
    ds = PerturbationDataset.load_npz(args.data)
    print("[t] data ok", flush=True)
    z = np.load(Path(args.run) / "vectors.npz", allow_pickle=True)
    labels = [str(x) for x in z["labels"]]
    preds = z["pred"]

    all_labels = list(ds.perturbations())
    print("[t] perturbations", len(all_labels), flush=True)
    ctrl_ref = ds.control_mean().astype(np.float32)
    delta_mat = np.stack([ds.perturbed_mean(o).astype(np.float32) for o in all_labels]) - ctrl_ref
    total = delta_mat.sum(axis=0)
    print("[t] delta_mat done", delta_mat.shape, flush=True)

    curve, curve_deg, per_setting = {}, {}, {}
    for alpha in args.alphas:
        print(f"[t] alpha {alpha}", flush=True)
        rs, rs_deg = [], []
        for i, lab in enumerate(labels):
            j = all_labels.index(lab) if lab in all_labels else -1
            base = ((total - delta_mat[j]) / max(1, len(all_labels) - 1)) if j >= 0 else total / len(all_labels)
            pred = np.asarray(preds[i], dtype=np.float32)
            true = ds.true_delta(lab).astype(np.float32)
            blend = alpha * pred + (1.0 - alpha) * base
            rs.append(float(pearson_delta(blend, true)))
            thresh = float(np.quantile(np.abs(true), 0.95))
            mask = np.abs(true) >= max(thresh, 1e-6)
            rs_deg.append(float(pearson_delta(blend[mask], true[mask])))
        curve[f"{alpha:.1f}"] = float(np.mean(rs))
        per_setting[f"{alpha:.1f}"] = [float(x) for x in rs]
        curve_deg[f"{alpha:.1f}"] = float(np.mean(rs_deg))
        print(f"α={alpha:.1f}  r_all={curve[f'{alpha:.1f}']:+.3f}  r_top5%={curve_deg[f'{alpha:.1f}']:+.3f}")

    best = max(curve, key=curve.get)
    # 配对检验：最佳 α vs 纯基线 / 纯模型（prior-art 的判据要区间，不要只看均值）
    from scipy.stats import ttest_rel, wilcoxon
    best_a = best
    base_a = "0.0"
    model_a = "1.0"
    stats = {}
    for other in (base_a, model_a):
        a = np.array(per_setting[best_a], dtype=float)
        b = np.array(per_setting[other], dtype=float)
        d = a - b
        rng = np.random.default_rng(0)
        boot = [float(np.mean(rng.choice(d, size=d.size, replace=True))) for _ in range(4000)]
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
        stats[f"best_vs_{other}"] = rec

    out = {"run": str(args.run), "curve_all": curve, "curve_top5pct": curve_deg,
           "per_setting": per_setting, "best_alpha_all": best, "best_r_all": curve[best],
           "paired": stats}
    target = Path(args.out) if args.out else Path(args.run) / "blend.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[best] α={best} r={curve[best]:+.3f}  -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
