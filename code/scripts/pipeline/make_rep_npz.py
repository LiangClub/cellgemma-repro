"""Turn replicate-level pseudobulk exports into a train_decoder-compatible npz.

qs_export.R --replicates R writes
    pseudobulk_rep.mtx   genes x (condition*rep)   log1p, depth-normalised
    groups_rep.csv       patient, group, celltype, rep, n_cells
    pairs_rep.csv        patient, celltype, rep, n_pre, n_post

train_decoder.build_rows expects a npz with ``genes, x_ctrl, conds, pert_pb, pre_pb``
where ``gen_<cond>_s*.txt`` files exist for every cond.  We therefore name each
paired replicate ``<patient>__<celltype>__r<rep>`` and (optionally) hard-link the
generated list of that patient x celltype to the new name.

Usage (inside the cellgemma container):

    python code/scripts/pipeline/make_rep_npz.py \
        --rep-dir data/curated/zuominglei_rep \
        --gen-dir projects/zuominglei/gen \
        --out-dir data/curated/zuominglei_rep_npz \
        --task-index 7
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
    ap.add_argument("--rep-dir", required=True)
    ap.add_argument("--gen-dir", required=True, help="dir with gen_<patient>__<celltype>_s*.txt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--task-index", type=int, default=7)
    args = ap.parse_args()

    rep = os.path.join(args.rep_dir)
    genes_path = os.path.join(rep, "genes_rep.txt")
    if not os.path.exists(genes_path):
        genes_path = os.path.join(rep, "genes.txt")
    genes = [ln.strip() for ln in open(genes_path, encoding="utf-8") if ln.strip()]
    X = np.asarray(mmread(os.path.join(rep, "pseudobulk_rep.mtx")).todense(), dtype=np.float64)
    groups = list(csv.DictReader(open(os.path.join(rep, "groups_rep.csv"), encoding="utf-8")))
    pairs = list(csv.DictReader(open(os.path.join(rep, "pairs_rep.csv"), encoding="utf-8")))
    print(f"rep matrix {X.shape}, {len(groups)} columns, {len(pairs)} pairs")

    col = {}
    for j, g in enumerate(groups):
        col[(g["patient"], g["group"], g["celltype"], g["rep"])] = j

    out = os.path.join(args.out_dir)
    os.makedirs(out, exist_ok=True)
    gen_out = os.path.join(out, "gen")
    os.makedirs(gen_out, exist_ok=True)

    conds, pre_rows, post_rows = [], [], []
    for p in pairs:
        key_pre = (p["patient"], "Pre", p["celltype"], p["rep"])
        key_post = (p["patient"], "Post", p["celltype"], p["rep"])
        if key_pre not in col or key_post not in col:
            continue
        cands = [
            f"gen_{p['patient']}__{p['celltype']}_s0.txt",
            f"gen_{p['patient']}__Pre__{p['celltype']}_s0.txt",
        ]
        src = ""
        for c in cands:
            if os.path.exists(os.path.join(args.gen_dir, c)):
                src = os.path.join(args.gen_dir, c)
                break
        if not src:
            alt = [f for f in os.listdir(args.gen_dir)
                   if f.startswith(f"gen_{p['patient']}__") and f"_s" in f]
            alt = [f for f in alt if p["celltype"] in f]
            if alt:
                src = os.path.join(args.gen_dir, sorted(alt)[0])
        if not src:
            print(f"  no list for {p['patient']}__{p['celltype']}, skipping")
            continue
        cond = f"{p['patient']}__{p['celltype']}__r{p['rep']}"
        dst = os.path.join(gen_out, f"gen_{cond}_s0.txt")
        shutil.copyfile(src, dst)
        conds.append(cond)
        pre_rows.append(col[key_pre])
        post_rows.append(col[key_post])

    if not conds:
        raise SystemExit("no usable pairs (check patient/celltype names against gen files)")

    pre_pb = X[:, pre_rows].T[:, None, :]      # (N, 1, G)
    post_pb = X[:, post_rows].T[:, None, :]
    x_ctrl = pre_pb.mean(1).mean(0)            # only used as a scale guard by build_rows
    npz = os.path.join(out, "pseudobulk_rep.npz")
    np.savez_compressed(
        npz,
        genes=np.array(genes, dtype=object),
        x_ctrl=x_ctrl.astype(np.float32),
        ctrl_pb=pre_pb.mean(1).astype(np.float32),
        conds=np.array(conds, dtype=object),
        pert_pb=post_pb.astype(np.float32),
        pre_pb=pre_pb.astype(np.float32),
        task_index=np.int64(args.task_index),
    )
    print(f"wrote {npz}: {len(conds)} replica-conditions, {len(genes)} genes")
    print(f"lists linked in {gen_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
