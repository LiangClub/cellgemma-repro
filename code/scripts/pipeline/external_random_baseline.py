"""B-random-list / B-shuffle-list baselines for the external cohorts (CPU only).

docs/94 §5.5 requires every external decoder number to sit next to a random-list
baseline. The generator is not needed for that: the *decoder* is a small MLP, so
"decode a list" is pure CPU. This script therefore runs before the GPU window and
answers one question:

    does the predicted signature displacement carry list information,
    or is it (mostly) a list-agnostic function of rank/sign/x_base?

Four list sources per (cohort, decoder):

  real        the actual per-sample top-1000 list (reference, same pipeline as
              external_eval so the two can be cross-checked)
  null_gene   exactly 1000 genes drawn uniformly from the 18,238 space, signs
              balanced (+/- 500), reseeded per replicate
  shuffle_ord the real gene set with the order randomly permuted (signs kept) ->
              isolates the effect of rank position
  shuffle_sgn the real list with signs randomly flipped -> isolates sign usage

Each source is decoded with x_base = clip(X_i + Delta-bar, 0), then scored by the
4-signature immune composite displacement AUC against MPR. Reported: AUC per
replicate (null/shuffles: mean, sd, 2.5/97.5 percentiles) so the real number can
be read against a distribution, not a single point.

Usage (cwd=/work)::

    python code/scripts/pipeline/external_random_baseline.py --cohort gse343205 --n-rep 200
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from cellgemma_qa.decoder import Decoder  # noqa: E402

IMM4 = ("ifng_18", "cytolytic", "exhaustion", "t_cell_inflamed")


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra, rb = _rankdata(a[ok]), _rankdata(b[ok])
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    sv = x[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def ols_resid(z: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Residual of z on [1, b] (least squares) -- removes the part of the decoder
    score that is a linear function of the immune-hot baseline."""
    z = np.asarray(z, float)
    b = np.asarray(b, float)
    A = np.column_stack([np.ones(len(b)), b])
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    return z - A @ coef


def rank_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    npos, nneg = int(y.sum()), int(len(y) - y.sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    sv = s[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def load_dbar(npz_path: str, genes, exclude):
    z = np.load(npz_path, allow_pickle=True)
    pg = [str(g) for g in z["genes"]]
    p2i = {g.upper(): i for i, g in enumerate(pg)}
    pconds = [str(c) for c in z["conds"]]
    sel = [i for i, c in enumerate(pconds) if c.split("__")[0] not in exclude]
    pre = np.asarray(z["pre_pb"], float)
    pert = np.asarray(z["pert_pb"], float)
    d = (pert[sel].mean(axis=1) - pre[sel].mean(axis=1)).mean(axis=0)
    vec = np.zeros(len(genes), np.float64)
    for i, g in enumerate(genes):
        j = p2i.get(g.upper())
        if j is not None:
            vec[i] = d[j]
    return vec, len(sel)


def composite_score(delta: np.ndarray, x_base: np.ndarray, sig_idx, listed=None) -> dict:
    """Two views of the predicted signature displacement.

    all     : mean over ALL signature genes; genes absent from the list get
              delta = 0 (the decoder's own claim: "no change"), so the score is
              the model's absolute predicted shift for the signature.
    listed  : mean over the signature genes that ARE in the list (conditional
              shift); reported with the per-sample coverage, because with 18
              ifng genes and only ~2 listed the two views differ a lot.
    """
    pred = x_base + delta
    allv = [float(pred[ix].mean() - x_base[ix].mean()) for ix in sig_idx]
    if listed is None:
        listed = [ix for ix in sig_idx]
    lis = []
    for ix in sig_idx:
        m = delta[ix] != 0
        lis.append(float(delta[ix][m].mean()) if m.any() else 0.0)
    return {"all": float(np.mean(allv)), "listed": float(np.mean(lis)),
            "cov_listed": int(sum(int((delta[ix] != 0).sum()) for ix in sig_idx)),
            "cov_total": int(sum(len(ix) for ix in sig_idx))}


def decode(recon, items, g2i, x_base, task_index):
    return np.asarray(recon.reconstruct(items, g2i, x_base, task_index,
                                        rank_scope="sign", sign_clamp=True)["delta"], float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="gse343205")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--prior-npz", default="/work/datasets/atlas-zuominglei/pairs/cohort_pairs.npz")
    ap.add_argument("--exclude-patients", default="P12,P13,P16")
    ap.add_argument("--decoders", default="/work/model/decoders/k562,/work/model/decoders/tahoe,"
                                          "/work/model/decoders_local/final_a")
    ap.add_argument("--signatures", default="/work/code/scripts/pipeline/signatures.json")
    ap.add_argument("--task-index", type=int, default=7)
    ap.add_argument("--n-rep", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--scores-npz", default="",
                    help="dump per-sample scores (all/listed) for real and each null source")
    args = ap.parse_args()

    root = "/work/reports/external_prompts/%s" % args.cohort
    prompts = args.prompts or os.path.join(root, "prompts.jsonl")
    baseline = args.baseline or os.path.join(root, "baseline.npz")
    out_path = args.out or ("/work/reports/external_random_baseline_%s.json" % args.cohort)

    recs = [json.loads(l) for l in open(prompts, encoding="utf-8")]
    y = np.array([int(r["y"]) for r in recs], np.int8)
    names = [str(r["sample"]) for r in recs]
    z = np.load(baseline, allow_pickle=True)
    X = np.asarray(z["X"], float)
    genes = [str(g) for g in z["genes"]]
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    set2idx = np.array([set(r["source_genes"]) for r in recs], dtype=object)
    # The prompt only carries the *source sentence*: bare top-1000 gene names, no
    # +/- signs (signs only appear in what the model generates). For CPU-side
    # decoding of the real list we therefore assume every source gene is "up"
    # (the list is a descending-expression top-k), which matches how the encoder
    # sentence is built. Signed decoding of the real route happens on the model's
    # generated list in external_eval.py.
    real_items = [[(1, str(g).upper()) for g in r.get("source_genes", [])] for r in recs]

    exclude = set(p.strip() for p in args.exclude_patients.split(",") if p.strip())
    dbar, n_cond = load_dbar(args.prior_npz, genes, exclude)
    sig_all = json.load(open(args.signatures, encoding="utf-8"))
    sig_idx = []
    for k in IMM4:
        gl = sig_all.get(k) or sig_all.get(k.upper()) or []
        ix = [g2i[g.upper()] for g in gl if g.upper() in g2i]
        if ix:
            sig_idx.append(np.array(ix))
    print(f"[{args.cohort}] n={len(recs)} pos={int(y.sum())} genes={len(genes)} "
          f"Delta-bar conds={n_cond} imm signatures={len(sig_idx)}")

    rng = np.random.default_rng(args.seed)
    res = {"cohort": args.cohort, "n": len(recs), "n_pos": int(y.sum()),
           "n_rep": args.n_rep, "seed": args.seed, "dbar_conds": n_cond,
           "imm_signatures": list(IMM4), "decoders": {}}

    # No-information reference on the SAME samples: B-signature baseline of
    # docs/96a §4.5.1 (mean over the 4 immune signatures of the sample's own
    # expression, fixed denominator).  Its AUC is the number any list-driven
    # displacement has to beat; it is also the covariate the decoder score is
    # residualised on, because a decoder whose |delta| scales with x_base will
    # otherwise inherit "immune-hot tumours respond better".
    base = np.array([float(np.mean([X[i][ix].mean() for ix in sig_idx])) for i in range(len(recs))], float)
    res["auc_baseline"] = rank_auc(y, base)
    print(f"[{args.cohort}] baseline (B-signature) auc={res['auc_baseline']:.3f}", flush=True)
    scores = {"y": y, "baseline": base}

    for dpath in [p.strip() for p in args.decoders.split(",") if p.strip()]:
        if not os.path.isdir(dpath):
            print("skip", dpath)
            continue
        name = os.path.basename(dpath.rstrip("/"))
        dec = Decoder.from_dir(dpath)
        recon = dec
        rows = {}

        # --- real lists (reference; all-positive source list, see note above)
        real_scores = []
        for i in range(len(recs)):
            xb = np.clip(X[i] + dbar, 0, None)
            d = decode(recon, real_items[i], g2i, xb, args.task_index)
            real_scores.append(composite_score(d, xb, sig_idx))
        rows["real"] = {"auc_all": rank_auc(y, np.array([s["all"] for s in real_scores])),
                        "auc_listed": rank_auc(y, np.array([s["listed"] for s in real_scores])),
                        "cov_listed_mean": float(np.mean([s["cov_listed"] for s in real_scores])),
                        "cov_total": int(real_scores[0]["cov_total"]) if real_scores else 0,
                        "n_items_median": float(np.median([len(r) for r in real_items]))}
        ra = np.array([s["all"] for s in real_scores], float)
        rl = np.array([s["listed"] for s in real_scores], float)
        scores[f"{name}/real"] = np.vstack([ra, rl])
        # does the decoder score just re-express the immune-hot baseline?
        rows["real"]["spearman_vs_baseline"] = spearman(ra, base)
        rows["real"]["auc_resid_all"] = rank_auc(y, ols_resid(ra, base))
        rows["real"]["auc_resid_listed"] = rank_auc(y, ols_resid(rl, base))

        # --- null_gene / shuffle_ord / shuffle_sgn
        space = np.arange(len(genes))
        for src in ("null_gene", "shuffle_ord", "shuffle_sgn"):
            auc_all, auc_listed, covs = [], [], []
            acc_all, acc_listed = [], []
            for rep in range(args.n_rep):
                sc = []
                for i in range(len(recs)):
                    if src == "null_gene":
                        gi_ = rng.choice(space, size=1000, replace=False)
                        sgn = np.zeros(1000, int)
                        sgn[:500] = 1
                        sgn[500:] = -1
                        rng.shuffle(sgn)
                        items = [(int(s), genes[int(g)]) for s, g in zip(sgn, gi_)]
                    elif src == "shuffle_ord":
                        items = list(real_items[i])
                        rng.shuffle(items)
                    else:  # shuffle_sgn
                        items = [(int(rng.choice([-1, 1])), g) for _s, g in real_items[i]]
                    xb = np.clip(X[i] + dbar, 0, None)
                    d = decode(recon, items, g2i, xb, args.task_index)
                    sc.append(composite_score(d, xb, sig_idx))
                auc_all.append(rank_auc(y, np.array([s["all"] for s in sc])))
                auc_listed.append(rank_auc(y, np.array([s["listed"] for s in sc])))
                covs.append(float(np.mean([s["cov_listed"] for s in sc])))
                sc_all = np.array([s["all"] for s in sc], float)
                sc_listed = np.array([s["listed"] for s in sc], float)
                acc_all.append(sc_all)
                acc_listed.append(sc_listed)
            owners = {"null_gene": "null_gene", "shuffle_ord": "shuffle_ord", "shuffle_sgn": "shuffle_sgn"}
            scores[f"{name}/{owners[src]}"] = np.stack([np.stack(acc_all), np.stack(acc_listed)])
            a = np.array([v for v in auc_all if not np.isnan(v)], float)
            al = np.array([v for v in auc_listed if not np.isnan(v)], float)
            rows[src] = {
                "auc_all_mean": float(a.mean()) if len(a) else float("nan"),
                "auc_all_sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                "auc_all_p2_5": float(np.percentile(a, 2.5)) if len(a) else float("nan"),
                "auc_all_p97_5": float(np.percentile(a, 97.5)) if len(a) else float("nan"),
                "auc_listed_mean": float(al.mean()) if len(al) else float("nan"),
                "auc_listed_p2_5": float(np.percentile(al, 2.5)) if len(al) else float("nan"),
                "auc_listed_p97_5": float(np.percentile(al, 97.5)) if len(al) else float("nan"),
                "cov_listed_mean": float(np.mean(covs)) if covs else float("nan"),
                "n_rep": int(len(a))}
            print(f"  {name:22s} {src:12s} auc_all={rows[src]['auc_all_mean']:.3f} "
                  f"[{rows[src]['auc_all_p2_5']:.3f},{rows[src]['auc_all_p97_5']:.3f}] "
                  f"auc_listed={rows[src]['auc_listed_mean']:.3f} cov={rows[src]['cov_listed_mean']:.1f}")
        print(f"  {name:22s} {'real':12s} auc_all={rows['real']['auc_all']:.3f} "
              f"auc_listed={rows['real']['auc_listed']:.3f} cov={rows['real']['cov_listed_mean']:.1f} "
              f"| resid_all={rows['real']['auc_resid_all']:.3f} "
              f"resid_listed={rows['real']['auc_resid_listed']:.3f} "
              f"rho_vs_base={rows['real']['spearman_vs_baseline']:.3f}")
        res["decoders"][name] = rows

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump(res, open(out_path, "w"), indent=1)
    print("wrote", out_path)
    if args.scores_npz:
        np.savez_compressed(args.scores_npz, **scores)
        print("wrote", args.scores_npz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
