"""Materialise the paper-protocol pseudobulk matrix once, so baselines can be
compared offline (no model reload).

The important knob is ``--control-cells``: the *number of control cells used to
build the three control pseudobulks*.  It has to match the number of cells per
perturbation, otherwise pseudobulk dropout differs between control and
perturbed conditions and every condition inherits the same spurious delta
(high-expression transcripts inflate, mid-expression transcripts deflate).
That single mismatch is what makes a mean-shift baseline look far stronger than
the paper reports.

Outputs ``pseudobulk.npz`` with: genes, x_ctrl, ctrl_pb, conds, pert_means.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cellgemma_qa.replication.pseudobulk import pseudobulk_counts  # noqa: E402


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5ad", default="data/raw/scperturb/NormanWeissman2019_filtered.h5ad")
    ap.add_argument("--control-label", default="control")
    ap.add_argument("--control-cells", type=int, default=300)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--depth", type=float, default=12441.0)
    ap.add_argument("--n-pcs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import anndata as ad

    t0 = time.time()
    log(f"loading {args.h5ad}")
    adata = ad.read_h5ad(args.h5ad)
    genes = np.array([str(g).upper() for g in adata.var_names])
    obs = adata.obs
    col = "perturbation" if "perturbation" in obs else "gene"
    labels = obs[col].astype(str).to_numpy()
    nperts = obs["nperts"].to_numpy() if "nperts" in obs else np.ones(len(labels))
    log(f"cells={adata.n_obs} genes={len(genes)} conditions={len(set(labels))}")

    rng = np.random.default_rng(args.seed)
    ctrl_idx = np.where(labels == args.control_label)[0]
    if ctrl_idx.size > args.control_cells:
        ctrl_idx = rng.choice(ctrl_idx, size=args.control_cells, replace=False)
    log(f"control cells used: {ctrl_idx.size}")

    singles: dict[str, np.ndarray] = {}
    for lab in sorted(set(labels)):
        if lab == args.control_label:
            continue
        idx = np.where(labels == lab)[0]
        if idx.size < args.k * 3:
            continue
        if np.all(nperts[idx] == 1):
            singles[lab] = idx
    log(f"single-gene conditions: {len(singles)}")

    def pb(idx: np.ndarray) -> np.ndarray | None:
        X = adata.X[idx]
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        return pseudobulk_counts(
            X.astype(np.float32), k=args.k, target_depth=args.depth, n_pcs=args.n_pcs, seed=args.seed
        )

    log("pseudobulking control")
    ctrl_pb = pb(ctrl_idx)
    if ctrl_pb is None:
        raise SystemExit("control produced < 3 pseudobulks")
    x_ctrl = ctrl_pb.mean(0)

    conds: list[str] = []
    rows: list[np.ndarray] = []
    sizes: list[int] = []
    skipped = 0
    for i, (lab, idx) in enumerate(singles.items()):
        m = pb(idx)
        if m is None or m.shape[0] != args.k:
            skipped += 1
            continue
        conds.append(lab)
        rows.append(m.astype(np.float32))
        sizes.append(int(idx.size))
        if (i + 1) % 20 == 0:
            log(f"  {i + 1}/{len(singles)} done ({time.time() - t0:.0f}s), skipped={skipped}")

    pert_pb = np.stack(rows)
    pert_means = pert_pb.mean(1).astype(np.float32)
    log(f"matrix {pert_pb.shape}; cell counts min/median/max = {min(sizes)}/{int(np.median(sizes))}/{max(sizes)}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(
        args.out,
        genes=genes,
        x_ctrl=x_ctrl.astype(np.float32),
        ctrl_pb=ctrl_pb.astype(np.float32),
        conds=np.array(conds),
        pert_pb=pert_pb,
        pert_means=pert_means,
        sizes=np.array(sizes),
        control_cells=np.array([args.control_cells]),
        depth=np.array([args.depth]),
    )
    log(f"saved {args.out} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
