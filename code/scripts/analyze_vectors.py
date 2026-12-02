#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用已落盘的 vectors.npz 复算「按 DEG 掩码限制」的 PearsonΔ / NR。

为什么需要它：论文的 PearsonΔ 是在 **DEG 子集**上算的（Table M.4 给了每个数据集的
Wilcoxon 阈值，Norman 是 4.2），而 `replicate.py` 在线打印的 r 是**全基因**上的。
全基因 Pearson 会被大量高表达、几乎不变的基因主导，均值基线看起来特别强，
NR 就会被压成很大的负数 —— 这是口径问题，不是模型问题。本脚本把两种口径并排给出。

用法（在 212 容器里）：
    python code/scripts/analyze_vectors.py \
        --data data/curated/norman_sub.npz \
        --run runs/20261202-1646-g3-norman \
        --masks all top100 top500 top2000 abs1 --out runs/20261202-1646-g3-norman/metrics_by_mask.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellgemma_qa.metrics import bootstrap_ci, verdict  # noqa: E402
from cellgemma_qa.replication.dataset import PerturbationDataset  # noqa: E402


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def mask_for(name: str, true_delta: np.ndarray) -> np.ndarray:
    t = np.abs(true_delta)
    if name == "all":
        return np.ones(true_delta.shape, dtype=bool)
    if name.startswith("top"):
        k = min(int(name[3:]), true_delta.size)
        thr = np.partition(t, -k)[-k]
        return t >= thr
    if name.startswith("abs"):
        return t >= float(name[3:])
    raise ValueError(f"未知掩码 {name!r}")


def split_half_upper(ds: PerturbationDataset, label: str, mask: np.ndarray, seed: int = 0,
                     max_cells: int = 1000) -> float:
    """复孔上界：把该扰动的细胞随机对半分，两半均值在 mask 基因上的 Pearson。"""
    idx = ds.cells_for(label)
    if idx.size < 4:
        return float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.choice(idx, size=min(max_cells, idx.size), replace=False)
    rng.shuffle(idx)
    half = idx.size // 2
    m1 = ds.X[idx[:half]][:, mask].mean(axis=0)
    m2 = ds.X[idx[half:]][:, mask].mean(axis=0)
    return pearson(m1, m2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="与 replicate 同一份 npz（要算基线与上界）")
    ap.add_argument("--run", required=True, help="replicate 的输出目录（含 vectors.npz / settings.jsonl）")
    ap.add_argument("--masks", nargs="*", default=["all", "top100", "top500", "top2000", "abs1"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    ds = PerturbationDataset.load_npz(args.data)
    run = Path(args.run)
    z = np.load(run / "vectors.npz", allow_pickle=True)
    pred_all, true_all, labels = z["pred"], z["true"], [str(x) for x in z["labels"]]
    rows = {json.loads(line)["label"]: json.loads(line)
            for line in (run / "settings.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}

    out: dict = {"run": str(run), "data": str(args.data), "masks": {}, "settings": []}
    for name in args.masks:
        per_setting = []
        for i, lab in enumerate(labels):
            true_delta = true_all[i]
            pred = pred_all[i]
            mask = mask_for(name, true_delta)
            # 基线：其它扰动的平均 delta（global mean-shift），论文的对照
            others = [j for j, x in enumerate(labels) if x != lab]
            base = np.mean([true_all[j][mask] for j in others], axis=0)
            r_model = pearson(pred[mask], true_delta[mask])
            r_base = pearson(base, true_delta[mask])
            up = split_half_upper(ds, lab, mask, seed=args.seed)
            up_full = split_half_upper(ds, lab, mask_for(name, true_delta), seed=args.seed + 1)
            denom = (up + up_full) / 2.0 - r_base
            nr = (r_model - r_base) / denom if abs(denom) > 1e-6 else float("nan")
            per_setting.append({"label": lab, "n_deg": int(mask.sum()), "r_model": r_model,
                                "r_baseline": r_base, "r_upper": float((up + up_full) / 2.0),
                                "nr": float(nr)})
        vals = np.asarray([x["nr"] for x in per_setting], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        point, lo, hi = bootstrap_ci(vals, seed=args.seed) if vals.size else (float("nan"),) * 3
        out["masks"][name] = {
            "n_settings": int(vals.size),
            "nr_mean": float(np.mean(vals)) if vals.size else float("nan"),
            "nr_ci": [float(lo), float(hi)],
            "r_model_mean": float(np.mean([x["r_model"] for x in per_setting])),
            "r_baseline_mean": float(np.mean([x["r_baseline"] for x in per_setting])),
            "r_upper_mean": float(np.mean([x["r_upper"] for x in per_setting])),
            "beats_baseline": int(sum(x["r_model"] > x["r_baseline"] for x in per_setting)),
            "verdict": verdict(float(lo), float(hi), 0.0),
            "per_setting": per_setting,
        }
        print(f"[{name:8s}] n_deg≈{per_setting[0]['n_deg']:>6d}  "
              f"r_model={out['masks'][name]['r_model_mean']:+.3f}  "
              f"r_base={out['masks'][name]['r_baseline_mean']:+.3f}  "
              f"r_upper={out['masks'][name]['r_upper_mean']:+.3f}  "
              f"NR={out['masks'][name]['nr_mean']:+.3f} [{lo:+.3f},{hi:+.3f}]  "
              f"胜基线 {out['masks'][name]['beats_baseline']}/{len(labels)}  "
              f"{out['masks'][name]['verdict']}")

    out["settings"] = [rows.get(lab, {}) for lab in labels]
    target = Path(args.out) if args.out else run / "metrics_by_mask.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
