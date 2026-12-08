"""Evaluate decoders on paired treatment-response data (post - pre per patient).

For every (patient, celltype) pair we compare the predicted delta with the
observed post-pre delta on the genes with the largest observed change, and
compare against the decoder's shipped mean-delta prior (mean-shift baseline).

x_base conventions (docs/94 M.1.3, train_decoder.py:101-113):
  --xbase prior   (default) paper residual mode: x_base = clip(pre + Delta-bar, 0);
                  the decoder emits the residual, so the predicted post-pre is
                  Delta-bar + residual (also reported as r_model_only / r_resid).
  --xbase control standard mode: x_base = pre (historical behaviour).
Delta-bar is estimated on training-fold conditions only
(--prior-from <cohort pseudobulk npz> --exclude-patients P12,P13,P16), so a
held-out patient's own post-treatment profile never enters its own x_base.

Example
-------
    python code/scripts/pipeline/eval_cohort_decoder.py \
        --pairs data/curated/zuominglei/pairs.npz \
        --gen-dir projects/zuominglei/gen_pre \
        --decoders tahoe,tisch,sciplex,l1000 \
        --finetuned model/decoders/zuominglei_ft \
        --out projects/zuominglei/decoder_eval.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402


def pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def load_delta_bar(npz_path, genes, exclude_patients):
    """Delta-bar over training conditions, paper residual mode (train_decoder.py:101-113).

    Delta-bar = mean over training conditions of (pert_pb - pre_pb). Conditions
    belonging to excluded patients never enter the estimate, so a held-out
    patient's own post-treatment profile cannot leak into its own x_base.
    Returns (vec aligned to `genes`, n_conditions_used) or (None, 0).
    """
    if not npz_path or not os.path.exists(npz_path):
        return None, 0
    z = np.load(npz_path, allow_pickle=True)
    pgenes = [str(g) for g in z["genes"]]
    p2i = {g.upper(): i for i, g in enumerate(pgenes)}
    pconds = [str(c) for c in z["conds"]]
    sel = [i for i, c in enumerate(pconds) if c.split("__")[0] not in exclude_patients]
    if not sel:
        return None, 0
    pre_pb = np.asarray(z["pre_pb"], float)
    pert_pb = np.asarray(z["pert_pb"], float)
    d = (pert_pb[sel].mean(axis=1) - pre_pb[sel].mean(axis=1)).mean(axis=0)
    vec = np.zeros(len(genes), np.float32)
    for i, g in enumerate(genes):
        j = p2i.get(g.upper())
        if j is not None:
            vec[i] = d[j]
    return vec, len(sel)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--decoder-root", default="/work/model/decoders")
    ap.add_argument("--decoders", default="tahoe,tisch,sciplex,l1000")
    ap.add_argument("--finetuned", default="")
    ap.add_argument("--task-index", type=int, default=7)
    ap.add_argument("--top-k", type=int, default=500)
    ap.add_argument("--patients", default="", help="comma list; restrict to these patients")
    ap.add_argument("--xbase", default="prior", choices=["prior", "control"],
                    help="prior = paper residual mode, x_base = clip(pre + Delta-bar, 0) (default); "
                         "control = standard mode, x_base = pre")
    ap.add_argument("--prior-from", default="",
                    help="pseudobulk npz used to estimate Delta-bar (default: --pairs)")
    ap.add_argument("--exclude-patients", default="",
                    help="comma list of patients whose conditions must not enter Delta-bar "
                         "(e.g. the held-out patients P12,P13,P16)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    z = np.load(args.pairs, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    conds = [str(c) for c in z["conds"]]
    keep_patients = set(p.strip() for p in args.patients.split(",") if p.strip())
    if keep_patients:
        keep_idx = [i for i, c in enumerate(conds) if c.split("__")[0] in keep_patients]
    else:
        keep_idx = list(range(len(conds)))
    conds = [conds[i] for i in keep_idx]
    pre = np.asarray(z["pre_pb"])[keep_idx, 0, :]
    post = np.asarray(z["pert_pb"])[keep_idx, 0, :]
    true_delta = post - pre

    exclude = set(p.strip() for p in args.exclude_patients.split(",") if p.strip())
    dbar, n_prior_conds = (None, 0)
    if args.xbase == "prior":
        dbar, n_prior_conds = load_delta_bar(args.prior_from or args.pairs, genes, exclude)
        if dbar is None:
            raise SystemExit(
                "--xbase prior needs a Delta-bar: pass --prior-from <pseudobulk npz> with "
                "pre_pb/pert_pb/conds (and --exclude-patients for held-out patients)")
        print(f"[xbase=prior] Delta-bar over {n_prior_conds} conditions"
              f" (excluded patients: {sorted(exclude) or 'none'}); "
              f"had {int((dbar != 0).sum())}/{len(genes)} non-zero genes")
    else:
        print("[xbase=control] x_base = pre (standard mode)")

    specs = []
    for name in [d.strip() for d in args.decoders.split(",") if d.strip()]:
        specs.append((name, os.path.join(args.decoder_root, name)))
    if args.finetuned:
        specs.append(("finetuned", args.finetuned))

    results = {}
    for name, path in specs:
        if not os.path.isdir(path):
            print(f"skip {name}: no dir {path}")
            continue
        dec = Decoder.from_dir(path)
        prior = {}
        pj = os.path.join(path, "mean_delta_global.json")
        if os.path.exists(pj):
            prior = {k.upper(): float(v) for k, v in json.load(open(pj)).items()}
        prior_vec = np.array([prior.get(g.upper(), 0.0) for g in genes], np.float32)
        if dbar is not None and not prior:
            # no shipped mean-delta prior (e.g. queue-finetuned final_a): the mean-shift
            # baseline IS the Delta-bar used to build x_base
            prior_vec = dbar.copy()

        rows = []
        for ci, cond in enumerate(conds):
            files = sorted(glob.glob(os.path.join(args.gen_dir, f"gen_{cond}_s*.txt")))
            if not files:
                continue
            items = []
            for f in files:
                got, _bad = parse_gene_list(open(f, encoding="utf-8").read().replace("\n", " "))
                items.extend(got)
            if not items:
                continue
            td = true_delta[ci]
            order = np.argsort(-np.abs(td))[: args.top_k]
            mask = np.zeros_like(td, bool); mask[order] = True
            xb = np.clip(pre[ci] + dbar, 0, None) if dbar is not None else pre[ci]

            out = dec.reconstruct(items, g2i, xb, args.task_index, rank_scope="sign", sign_clamp=True)
            pred_res = out["delta"]
            # paper residual mode: predicted post-pre = Delta-bar + residual
            pred = (pred_res + dbar) if dbar is not None else pred_res
            p_prior = pearson(prior_vec[mask], td[mask])
            p_model = pearson(pred[mask], td[mask])
            p_model_only = pearson(pred_res[mask], td[mask])
            p_resid = pearson(pred_res[mask], (td - (dbar if dbar is not None else 0.0))[mask])
            # fair mean-shift baseline: the SAME Delta-bar for every decoder
            p_dbar = pearson(dbar[mask], td[mask]) if dbar is not None else float("nan")
            both = mask & (pred != 0)
            sign_acc = float(np.mean(np.sign(pred[both]) == np.sign(td[both]))) if both.any() else float("nan")
            top_pred = set(np.argsort(-np.abs(pred))[:100].tolist())
            top_true = set(order[:100].tolist())
            rows.append(dict(cond=cond, n_listed=int(np.sum(pred != 0)),
                             r_prior=p_prior, r_dbar=p_dbar, r_model=p_model,
                             r_model_only=p_model_only, r_resid=p_resid, sign_acc=sign_acc,
                             overlap100=len(top_pred & top_true) / 100.0))
        if not rows:
            continue
        agg = {k: float(np.nanmean([r[k] for r in rows])) for k in
               ("r_prior", "r_dbar", "r_model", "r_model_only", "r_resid", "sign_acc",
                "overlap100", "n_listed")}
        agg["n_pairs"] = len(rows)
        results[name] = {"summary": agg, "per_pair": rows,
                         "xbase": args.xbase, "prior_conds": int(n_prior_conds)}
        print(f"{name:10s} r_dbar={agg['r_dbar']:.3f} r_prior={agg['r_prior']:.3f} "
              f"r_model={agg['r_model']:.3f} "
              f"r_model_only={agg['r_model_only']:.3f} r_resid={agg['r_resid']:.3f} "
              f"sign_acc={agg['sign_acc']:.3f} overlap100={agg['overlap100']:.3f} (n={len(rows)})")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
