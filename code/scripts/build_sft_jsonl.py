# -*- coding: utf-8 -*-
"""Build SFT jsonl from K562 pseudobulk: prompt -> signed gene list (true delta)."""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from cellgemma_qa import prompt as P

TERM = "<turn|>"

def signed_list(delta, genes, min_abs=0.05, cap=120):
    idx = np.where(np.abs(delta) >= min_abs)[0]
    order = idx[np.argsort(-np.abs(delta[idx]))]
    up = [genes[i] for i in order if delta[i] > 0][:cap]
    dn = [genes[i] for i in order if delta[i] < 0][:cap]
    out = []
    for a, b in zip(up, dn):
        out += ["+" + a, "-" + b]
    if len(up) > len(dn):
        out += ["+" + g for g in up[len(dn):]]
    elif len(dn) > len(up):
        out += ["-" + g for g in dn[len(up):]]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--min-abs", type=float, default=0.05)
    ap.add_argument("--cap", type=int, default=120)
    ap.add_argument("--k-source", type=int, default=700)
    args = ap.parse_args()
    z = np.load(args.pb, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    x_ctrl = np.asarray(z["x_ctrl"], float)
    conds = [str(c) for c in z["conds"]]
    deltas = np.asarray(z["pert_pb"], float).mean(1) - x_ctrl
    strength = np.abs(deltas).mean(1)
    pick = np.argsort(-strength)[: args.n]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for ci in pick:
            toks = signed_list(deltas[ci], genes, args.min_abs, args.cap)
            if len(toks) < 20:
                continue
            txt = P.build_gene_text("Gene knockdown", conds[ci], (f"{conds[ci]} functional ACTB",),
                                    "CRISPRi knockdown in K562", "K562", "")
            prompt = P.build_prompt(txt, genes, x_ctrl, None, regime="unconditioned", k_source=args.k_source)
            f.write(json.dumps({"prompt": prompt, "reply": " ".join(toks) + " " + TERM,
                                "cond": conds[ci], "n_genes": len(toks)}, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} records -> {args.out}")

if __name__ == "__main__":
    main()
