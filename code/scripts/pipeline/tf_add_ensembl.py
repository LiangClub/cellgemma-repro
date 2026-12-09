#!/usr/bin/env python
"""Add TF-compatible ensembl_id to a symbol-gene h5ad via mygene.info.

Keeps only genes that map to an Ensembl ID present in TF-Sapiens ESM2 vocab.
Writes a filtered h5ad with var['ensembl_id'] and raw counts intact.
"""
import argparse, json, os, sys
import numpy as np
import anndata as ad
import h5py
import mygene


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-h5ad", default="/work/tf_pre_16.h5ad")
    ap.add_argument("--out-h5ad", default="/work/tf_pre_16_ens.h5ad")
    ap.add_argument("--vocab", default="/work/tf_ckpt/tf_sapiens/vocabs/homo_sapiens_gene.h5")
    args = ap.parse_args()

    with h5py.File(args.vocab, "r") as f:
        vocab = set(x.decode() if isinstance(x, bytes) else x for x in f["keys"][:])
    print(f"[vocab] {len(vocab)} Ensembl IDs", flush=True)

    A = ad.read_h5ad(args.in_h5ad)
    symbols = [str(x).upper() for x in A.var_names]
    print(f"[in] {A.shape} symbols e.g. {symbols[:5]}", flush=True)

    # dedup symbols for query
    uniq = sorted(set(symbols))
    mg = mygene.MyGeneInfo()
    res = mg.querymany(uniq, scopes="symbol", fields="ensembl.gene",
                       species="human", verbose=False)
    mp = {}
    for r in res:
        q = r.get("query")
        if not q:
            continue
        g = r.get("ensembl")
        if isinstance(g, list):
            gid = g[0].get("gene") if g else None
        elif isinstance(g, dict):
            gid = g.get("gene")
        else:
            gid = None
        if gid:
            mp[q] = gid
    print(f"[mygene] mapped {len(mp)}/{len(uniq)} symbols", flush=True)

    ens_ids = [mp.get(s, "") for s in symbols]
    keep = np.array([e in vocab for e in ens_ids])
    print(f"[filter] {keep.sum()}/{len(symbols)} genes in TF vocab", flush=True)

    B = A[:, keep].copy()
    B.var["ensembl_id"] = [e for e, k in zip(ens_ids, keep) if k]
    B.var_names = B.var["ensembl_id"].astype(str).values
    # TF reads adata.raw.X preferentially; set raw to the same matrix
    B.raw = B
    B.write_h5ad(args.out_h5ad)
    print(f"[out] {B.shape} -> {args.out_h5ad}", flush=True)
    print(f"[out] var columns {list(B.var.columns)}", flush=True)
    print(f"[out] obs columns {list(B.obs.columns)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
