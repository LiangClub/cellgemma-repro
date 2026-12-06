"""Build a paired pseudobulk dataset for decoder fine-tuning from qs_export output.

Reads ``pseudobulk_mean.mtx`` / ``genes.txt`` / ``groups.csv`` / ``pairs.csv``
and writes ``cohort_pairs.npz`` with the arrays ``train_decoder.py`` needs:

    genes    (G,)      gene symbols
    conds    (n,)      "<patient>|<celltype>"
    pre_pb   (n,1,G)   pre-treatment pseudobulk mean (log1p)
    pert_pb  (n,1,G)   post-treatment pseudobulk mean (log1p)
    x_ctrl   (G,)      cohort mean of pre-treatment profiles
    meta     (n,4)     patient, celltype, n_pre, n_post

Example
-------
    python code/scripts/pipeline/build_cohort_pairs.py \
        --pseudobulk data/curated/zuominglei_pb \
        --out data/curated/zuominglei/pairs.npz
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
from scipy.io import mmread


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pseudobulk", required=True, help="directory written by qs_export.R")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-cells", type=int, default=30)
    args = ap.parse_args()

    d = args.pseudobulk
    genes = [ln.strip() for ln in open(os.path.join(d, "genes.txt"), encoding="utf-8") if ln.strip()]
    mat = mmread(os.path.join(d, "pseudobulk_mean.mtx")).toarray()  # G x K
    groups = list(csv.DictReader(open(os.path.join(d, "groups.csv"), encoding="utf-8")))
    pairs = list(csv.DictReader(open(os.path.join(d, "pairs.csv"), encoding="utf-8")))
    key = {(g["patient"], g["group"], g["celltype"]): i for i, g in enumerate(groups)}
    print(f"genes {len(genes)}, pseudobulk columns {mat.shape[1]}, pairs {len(pairs)}")

    conds, pre_rows, post_rows, meta = [], [], [], []
    for p in pairs:
        k = (p["patient"], p["celltype"])
        i_pre = key.get((p["patient"], "Pre", p["celltype"]))
        i_post = key.get((p["patient"], "Post", p["celltype"]))
        if i_pre is None or i_post is None:
            continue
        if int(p["n_pre"]) < args.min_cells or int(p["n_post"]) < args.min_cells:
            continue
        conds.append(f"{k[0]}__Pre__{k[1]}")
        pre_rows.append(mat[:, i_pre])
        post_rows.append(mat[:, i_post])
        meta.append([k[0], k[1], p["n_pre"], p["n_post"]])

    if not conds:
        raise SystemExit("no usable pairs")

    pre = np.stack(pre_rows).astype(np.float32)          # n x G
    post = np.stack(post_rows).astype(np.float32)
    np.savez_compressed(
        args.out,
        genes=np.array(genes),
        conds=np.array(conds),
        pre_pb=pre[:, None, :],
        pert_pb=post[:, None, :],
        x_ctrl=pre.mean(0).astype(np.float32),
        meta=np.array(meta, dtype=object),
    )
    dl = (post - pre)
    print(f"wrote {args.out}: {len(conds)} pairs x {len(genes)} genes "
          f"(mean |delta| {np.abs(dl).mean():.4f}, per-pair |delta| median "
          f"{np.median(np.abs(dl).mean(1)):.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
