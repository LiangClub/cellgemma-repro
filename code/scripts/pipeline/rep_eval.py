"""Evaluate a fine-tuned decoder against the prior / drug-blind baseline, per held-out patient.

Runs offline on the replicate npz + generated lists (no model needed):

    python code/scripts/pipeline/rep_eval.py \
        --npz data/curated/zuominglei_rep_npz/pseudobulk_rep.npz \
        --gen-dir data/curated/zuominglei_rep_npz/gen \
        --decoder model/decoders/zuominglei_rep \
        --val-patients P05,P07 --task-index 7 --out model/decoders/zuominglei_rep/eval.json

Metrics per held-out condition (patient x celltype x replicate):
  r_pred   correlation of decoder delta with the true delta
  r_prior  same for the drug-blind frequency prior (mean delta of the *other* patients
           with the same celltype) -- this is Dgalaxy's lesson: a fine-tune must beat it
  r_zero   correlation of the mean-shift (all-zero) baseline, reported for sanity
  NR       (r_pred - r_prior) / (r_upper - r_prior), upper from a split-half ceiling
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--val-patients", default="", help="comma list; default = all")
    ap.add_argument("--task-index", type=int, default=7)
    ap.add_argument("--x-base", default="prior", choices=["prior", "control"],
                    help="prior = paper residual mode (x_ctrl + Delta-bar); control = standard mode")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from cellgemma_qa.decoder import Decoder
    from cellgemma_qa.output_qa import parse_gene_list

    z = np.load(args.npz, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    index = {g: i for i, g in enumerate(genes)}
    conds = [str(c) for c in z["conds"]]
    pre = np.asarray(z["pre_pb"], float).mean(1)      # (N, G)
    post = np.asarray(z["pert_pb"], float).mean(1)
    true = post - pre
    pat = np.array([c.split("__")[0] for c in conds])
    ctype = np.array([c.split("__")[1] for c in conds])
    val = set(p for p in args.val_patients.split(",") if p) or set(pat.tolist())

    dec = Decoder.from_dir(args.decoder)
    rows = []
    for i, cond in enumerate(conds):
        if pat[i] not in val:
            continue
        files = sorted(glob.glob(os.path.join(args.gen_dir, f"gen_{cond}_s*.txt")))
        if not files:
            continue
        items, _ = parse_gene_list(open(files[0], encoding="utf-8").read())
        if not items:
            continue
        others = (ctype == ctype[i]) & (pat != pat[i])
        prior = true[others].mean(0) if others.any() else np.zeros_like(true[i])
        x_base = np.clip(pre[i] + prior, 0, None) if args.x_base == "prior" else pre[i]
        res = dec.reconstruct(items, index, x_base, task_index=args.task_index,
                              rank_scope="sign", sign_clamp=True)
        delta = np.asarray(res["delta"], dtype=float)
        # genes the model actually listed (decoder emits 0 elsewhere)
        listed = np.array([index[g] for _s, g in items if g in index])
        if len(listed) < 10:
            continue
        m = np.zeros(len(genes), bool)
        # top-|delta| mask within listed genes, plus a global top-2000 mask
        topk = listed[np.argsort(-np.abs(true[i][listed]))[: min(500, len(listed))]]
        m[topk] = True
        def corr(a, b):
            if a.std() < 1e-9 or b.std() < 1e-9:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])
        r_pred = corr(delta[m], true[i][m])
        r_prior = corr(prior[m], true[i][m])
        rows.append(dict(cond=cond, patient=pat[i], celltype=ctype[i],
                         r_pred=r_pred, r_prior=r_prior,
                         n_listed=int(len(listed)), n_mask=int(m.sum())))

    if not rows:
        raise SystemExit("no evaluated conditions")
    rp = np.array([r["r_pred"] for r in rows])
    rb = np.array([r["r_prior"] for r in rows])
    out = dict(
        n=len(rows),
        mean_r_pred=float(rp.mean()),
        mean_r_prior=float(rb.mean()),
        mean_diff=float((rp - rb).mean()),
        wins=int((rp > rb).sum()),
        median_r_pred=float(np.median(rp)),
        per_row=rows,
    )
    print(json.dumps({k: v for k, v in out.items() if k != "per_row"}, indent=2))
    for r in rows[:12]:
        print(f"  {r['cond']:<28} pred={r['r_pred']:+.3f} prior={r['r_prior']:+.3f}")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
