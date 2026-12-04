#!/usr/bin/env python3
"""Build a PerturbationDataset from a manifest (any supported source type).

    python code/scripts/build_dataset.py --spec datasets/my.json --out data/curated/my.npz

`--spec` 是唯一入口：换数据方向时只改 manifest，不改代码。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code"))

from cellgemma_qa.replication.adapters import build  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs-out", default=None, help="paired 模式：把 (x_base, delta) 存成 npz")
    args = ap.parse_args()

    try:
        ds, qc, pairs = build(args.spec)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ds.save(args.out)

    payload = {"spec": args.spec, "out": args.out, "qc": qc,
               "n_cells": int(ds.X.shape[0]), "n_genes": len(ds.genes),
               "n_labels": int(len(np.unique(ds.labels)))}
    if pairs:
        arr_base = np.stack([p["x_base"] for p in pairs])
        arr_delta = np.stack([p["delta"] for p in pairs])
        donors = np.asarray([p["donor"] for p in pairs])
        out_pairs = args.pairs_out or (str(Path(args.out).with_suffix("")) + "_pairs.npz")
        np.savez_compressed(out_pairs, x_base=arr_base, delta=arr_delta, donors=donors,
                            genes=np.array(ds.genes, dtype=object))
        payload["pairs_out"] = out_pairs
        payload["n_pairs"] = len(pairs)

    text = json.dumps(payload, indent=2, ensure_ascii=False)
    (Path(args.out).with_suffix(".qc.json")).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

