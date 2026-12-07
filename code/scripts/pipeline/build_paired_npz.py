"""Build a paired pseudobulk npz (train_decoder format) from the mean export.

Reads ``pseudobulk_mean.mtx / genes.txt / groups.csv`` produced by qs_export.R and the
generated lists in ``--gen-dir`` (named ``gen_<patient>__Pre__<celltype>_s*.txt``),
then writes a npz the way ``train_decoder.build_rows`` expects (paired mode):
    genes, x_ctrl, conds, pert_pb (N,1,G), pre_pb (N,1,G), ctrl_pb
and a gen directory with files renamed to ``gen_<patient>__<celltype>_s0.txt``.

    python code/scripts/pipeline/build_paired_npz.py \
        --pb-dir data/curated/zuominglei_pb --gen-dir projects/zuominglei/gen_pre \
        --out-dir data/curated/zuominglei_pairs
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil

import numpy as np
from scipy.io import mmread


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pb-dir", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pre", default="Pre")
    ap.add_argument("--post", default="Post")
    args = ap.parse_args()

    genes = [ln.strip() for ln in open(os.path.join(args.pb_dir, "genes.txt"), encoding="utf-8") if ln.strip()]
    X = np.asarray(mmread(os.path.join(args.pb_dir, "pseudobulk_mean.mtx")).todense(), dtype=np.float32)
    rows = list(csv.DictReader(open(os.path.join(args.pb_dir, "groups.csv"), encoding="utf-8")))
    print(f"matrix {X.shape}, {len(rows)} groups")

    col = {}
    for j, r in enumerate(rows):
        col[(r["patient"], r["group"], r["celltype"])] = j

    out = args.out_dir
    os.makedirs(os.path.join(out, "gen"), exist_ok=True)
    conds, pre_i, post_i = [], [], []
    for (p, g, ct), j in col.items():
        if g != args.pre:
            continue
        k = col.get((p, args.post, ct))
        if k is None:
            continue
        src = os.path.join(args.gen_dir, f"gen_{p}__{args.pre}__{ct}_s0.txt")
        if not os.path.exists(src):
            print(f"  missing list for {p}/{ct}, skip")
            continue
        cond = f"{p}__{ct}"
        shutil.copyfile(src, os.path.join(out, "gen", f"gen_{cond}_s0.txt"))
        conds.append(cond); pre_i.append(j); post_i.append(k)

    pre_pb = X[:, pre_i].T[:, None, :]
    post_pb = X[:, post_i].T[:, None, :]
    npz = os.path.join(out, "cohort_pairs.npz")
    np.savez_compressed(npz,
                        genes=np.array(genes, dtype=object),
                        x_ctrl=pre_pb.mean(1).mean(0),
                        ctrl_pb=pre_pb.mean(1),
                        conds=np.array(conds, dtype=object),
                        pert_pb=post_pb,
                        pre_pb=pre_pb)
    print(f"wrote {npz}: {len(conds)} paired conditions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
