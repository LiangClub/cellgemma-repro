#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标定 decoder 的 8 维 task one-hot：用**已保存的生成结果**离线重解码，不占 GPU。

背景：`[sign, rank, N_up, N_down, task×8, x_base]` 里的 task 索引在论文里只明确了
7 = mean_global 残差；bn0 统计显示 3/4/5 从未训练、6 只在 norman/emeraldbay 出现、
0/1/2 是另外三种先验。本脚本把同一批输出分别用 task=0..7 解码，给出
「哪个索引与观测 Δ 最相关」，作为标定证据（注意：这是 within-dataset 选择，只能当诊断）。

用法（容器内，CPU）：
    python code/scripts/calibrate_task.py --data data/curated/norman_deep.npz \
        --run runs/20261202-1740-g3-norman-deep --tasks 0 1 2 7
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.metrics import pearson_delta  # noqa: E402
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402
from cellgemma_qa.replication.dataset import PerturbationDataset  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True, help="含 gen/<label>_s*.txt 的目录")
    ap.add_argument("--decoder", default="weights/decoders/norman")
    ap.add_argument("--tasks", nargs="*", type=int, default=[0, 1, 2, 3, 7])
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    ds = PerturbationDataset.load_npz(args.data)
    dec = Decoder.from_dir(args.decoder)
    run = Path(args.run)
    labels = sorted({p.name.rsplit("_s", 1)[0] for p in (run / "gen").glob("*.txt")})
    ctrl = ds.control_mean().astype(np.float32)
    gene_index = {g: i for i, g in enumerate(ds.genes)}

    out = {"run": str(run), "n_settings": len(labels), "tasks": {}}
    for task in args.tasks:
        rs, signs, ranks = [], [], []
        for lab in labels:
            texts = [p.read_text(encoding="utf-8", errors="replace")
                     for p in sorted((run / "gen").glob(f"{lab}_s*.txt"))]
            deltas = []
            for text in texts:
                items_raw, _ = parse_gene_list(text)
                items = [(int(s), str(g).strip().upper()) for s, g in items_raw
                         if str(g).strip().upper() in gene_index]
                if not items:
                    continue
                res = dec.reconstruct(items, gene_index, ctrl, task_index=int(task),
                                      rank_scope="sign", clamp_negative_baseline=True)
                deltas.append(np.asarray(res["delta"], dtype=np.float32))
            if not deltas:
                continue
            pred = np.mean(deltas, axis=0)
            true = ds.true_delta(lab).astype(np.float32)
            rs.append(float(pearson_delta(pred, true)))
            ti = gene_index.get(lab.upper())
            if ti is not None:
                order = np.argsort(-np.abs(pred))
                pos = np.flatnonzero(order == ti)
                ranks.append(int(pos[0]) + 1 if pos.size else None)
                signs.append(bool(np.sign(pred[ti]) == np.sign(true[ti])))
        out["tasks"][str(task)] = {
            "mean_pearson": float(np.mean(rs)) if rs else float("nan"),
            "n": len(rs),
            "sign_ok": int(sum(signs)),
            "median_rank": float(np.median([r for r in ranks if r])) if ranks else float("nan"),
        }
        print(f"[task {task}] r={out['tasks'][str(task)]['mean_pearson']:+.3f}  "
              f"n={len(rs)}  sign_ok={sum(signs)}/{len(signs)}  "
              f"median_rank={out['tasks'][str(task)]['median_rank']:.0f}")

    target = Path(args.out) if args.out else run / "task_calibration.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
