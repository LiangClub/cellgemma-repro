#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 h5ad 预处理成复现管线要的 npz（细胞 × 基因 + 扰动标签），可选只保留指定扰动。

例：
    python code/scripts/prepare_dataset.py \
        --h5ad data/raw/scperturb/NormanWeissman2019_filtered.h5ad \
        --perturbation-key perturbation --control control \
        --labels TP53 KRAS MYC --max-control 500 --max-per-label 200 \
        --out data/curated/norman_sub.npz

为什么要先落 npz：h5ad 全量 111k × 33k 稠密要 15 GB，复现只用一个子集；
npz 让 `replicate.py` 与 `--outputs` 离线回放都不必再碰 anndata。

给了 `--labels` 时默认走**按行流式读**（只读选中的几百行），避免把 30 万 × 3.3 万
稠密矩阵整个读进内存；加 `--no-stream` 可强制走 anndata 全量路径做对照。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellgemma_qa.replication.dataset import (  # noqa: E402
    PerturbationDataset,
    load_h5ad,
    load_h5ad_rows,
    read_obs_labels_h5,
)


def _pick_rows(labels_all: np.ndarray, wanted: list[str] | None, control: str,
               max_control: int, max_per_label: int, seed: int) -> tuple[np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    keep: list[int] = []
    ctrl = np.flatnonzero(labels_all == control)
    if ctrl.size == 0:
        raise SystemExit(f"找不到 control 标签 {control!r}；现有标签示例：{sorted(set(labels_all))[:5]}")
    keep.extend(rng.choice(ctrl, size=min(max_control, ctrl.size), replace=False).tolist())

    present = set(labels_all.tolist())
    chosen = wanted or sorted(present - {control})
    missing = [x for x in chosen if x not in present]
    if missing:
        print(f"[warn] 数据集里没有这些扰动：{missing[:10]}{' ...' if len(missing) > 10 else ''}")
    for lab in chosen:
        idx = np.flatnonzero(labels_all == lab)
        if idx.size == 0:
            continue
        keep.extend(rng.choice(idx, size=min(max_per_label, idx.size), replace=False).tolist())
    return np.asarray(sorted(set(keep)), dtype=np.int64), chosen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--perturbation-key", default="perturbation")
    ap.add_argument("--control", default="control")
    ap.add_argument("--cell-line-key", default=None)
    ap.add_argument("--labels", nargs="*", default=None, help="只保留这些扰动；省略=全部")
    ap.add_argument("--max-control", type=int, default=500)
    ap.add_argument("--max-per-label", type=int, default=200)
    ap.add_argument("--max-cells", type=int, default=None, help="读入前先随机抽样（省内存）")
    ap.add_argument("--stream", dest="stream", action="store_true", default=True,
                    help="按行只读选中细胞（默认开）")
    ap.add_argument("--no-stream", dest="stream", action="store_false",
                    help="强制 anndata 全量读（内存要够）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if args.stream and args.labels:
        print(f"[labels] 只读 obs 列：{args.h5ad}")
        labels_all = read_obs_labels_h5(args.h5ad, args.perturbation_key)
        keep, chosen = _pick_rows(labels_all, args.labels, args.control,
                                  args.max_control, args.max_per_label, args.seed)
        print(f"[rows] 选中 {keep.size} 个细胞 / {len(chosen)} 个扰动")
        ds = load_h5ad_rows(args.h5ad, keep, perturbation_key=args.perturbation_key,
                            control_label=args.control, cell_line_key=args.cell_line_key)
        ds.meta["labels_requested"] = list(chosen)
        sub = ds
    else:
        print(f"[load] {args.h5ad}")
        ds = load_h5ad(args.h5ad, perturbation_key=args.perturbation_key, control_label=args.control,
                       cell_line_key=args.cell_line_key, max_cells=args.max_cells, seed=args.seed)
        print(f"[load] {ds.n_cells} cells × {ds.n_genes} genes; 归一化={ds.meta.get('normalized')}")
        keep, chosen = _pick_rows(ds.labels, args.labels, args.control,
                                  args.max_control, args.max_per_label, args.seed)
        sub = PerturbationDataset(name=Path(args.h5ad).stem, X=ds.X[keep], genes=list(ds.genes),
                                  labels=ds.labels[keep], control_label=ds.control_label,
                                  meta={**ds.meta, "labels_requested": list(chosen)})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.save(str(out))
    print(f"[save] {out}  ({sub.n_cells} cells, {len(set(sub.labels.tolist()))} labels, "
          f"{int(sub.is_control().sum())} control)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
