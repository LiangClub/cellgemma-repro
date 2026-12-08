"""Decode external-cohort lists with R1 (official) and R2 (queue-finetuned) decoders.

External mirror of ``eval_cohort_decoder.py`` / ``arms_eval.py``.  The external
cohorts have **no post-treatment expression**, so the five paired metrics of
``docs/94`` (r_listed / r_all / sign_acc / overlap100 / NR) cannot be computed:
each is emitted as ``{"status": "not_computable", "reason": ...}``.  The report
instead carries what *is* computable:

* list layer        n_items / unique / up-down / Jaccard / cross-sample frequency
* decode layer      n_hits, sign(decoder) vs sign(list), |delta| stats, x_base
* program layer     signature ``support`` (``arms_eval.py:59-66``) for pred and prior
* route agreement   R1 vs R2: pearson/spearman on union of hits, top-k overlap,
                    sign agreement, per-signature support correlation
* label layer (L0)  4-signature composite of the *predicted displacement* -> AUC vs MPR,
                    plus the mean-shift prior composite as the no-information baseline

Model note: the decoder delta for a gene depends only on (sign, rank, x_base), never
on gene identity, so supplying ``g2i`` built from the baseline gene order and a
position-aligned ``x_base`` is faithful (``external_decoder_validate.py`` does the same
with the raw cohort gene order).

Usage (CPU, in container)::

    export PYTHONPATH=/work/code
    python code/scripts/pipeline/external_eval.py --cohort gse343205 \
        --gen-dir reports/external_gen/gse343205 \
        --out-r1 reports/route1_external.json --out-r2 reports/route2_external.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from cellgemma_qa import decoder as dec_mod  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SIG_PATH = os.path.join(HERE, "signatures.json")
IMM4 = ["ifng_18", "cytolytic", "exhaustion", "t_cell_inflamed"]  # docs/52 "免疫四件套"
TOKEN_RE = re.compile(r"^([+-])([A-Za-z0-9_.\-]+)$")
PAIRED_METRICS = ("r_listed", "r_all", "sign_acc", "overlap100", "NR")
REASON = (
    "no post-treatment expression in either external cohort: GSE343205 has 129 pre-treatment "
    "biopsies and 0 post samples; GSE207422 bulk has 24 pre-treatment samples and 0 paired "
    "patients; the GSE207422 scRNA arm samples each patient once (P01-P15, 0 pairs) and its 2 "
    "labelled baseline samples hold 0 MPR positives. A true delta therefore does not exist, so "
    "paired metrics are undefined."
)


# ------------------------------------------------------------------ stats
def rank_auc(y, s) -> float:
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    npos, nneg = int(y.sum()), int((1 - y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="stable")
    sv = s[order]
    ranks = np.empty(len(s), float)
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def auc_ci(y, s, n_boot=1000, seed=0):
    a = rank_auc(y, s)
    if not np.isfinite(a):
        return a, [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    bs = []
    y = np.asarray(y, int)
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() in (0, len(idx)):
            continue
        v = rank_auc(y[idx], np.asarray(s)[idx])
        if np.isfinite(v):
            bs.append(v)
    if len(bs) < 20:
        return a, [float("nan"), float("nan")]
    return a, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return float("nan")
    return pearson(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))


def sf(v, nd=6):
    v = float(v)
    return round(v, nd) if np.isfinite(v) else None


def fx(v, nd=3):
    """Format a maybe-None / maybe-nan statistic without crashing the run."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "na"
    return f"{f:.{nd}f}" if np.isfinite(f) else "na"


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", name)


def agg(vals, fn=np.nanmean):
    """Mean (or other reducer) over the non-null entries; None when nothing is left."""
    v = [float(x) for x in vals if x is not None and np.isfinite(float(x))]
    return sf(fn(v)) if v else None


def ols_resid(z, b):
    """Residual of z after regressing on [1, b] (least squares, no intercept surprise).

    Used for the deck-required ``auc_imm4_resid``: the AUC of the decoder score *after*
    the part linearly explained by the B-signature baseline is removed. Note the
    limitation recorded in docs/96b §4: the decoder's boundary form makes the score
    scale with the per-sample baseline, so a linear residual can only strip the first
    order shadow -- comparisons must still be made against the residualised null
    distribution, never against 0.5 by assumption.
    """
    z = np.asarray(z, float)
    b = np.asarray(b, float)
    if len(z) < 3 or not np.all(np.isfinite(z)) or not np.all(np.isfinite(b)):
        return np.full(len(z), np.nan)
    if np.std(b) == 0:
        return z - z.mean()
    A = np.column_stack([np.ones(len(b)), b])
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    return z - A @ coef


def boot_resid_auc(y, z, b, n_boot=1000, seed=0):
    """AUC of the baseline-residualised score, with a bootstrap CI done *inside* the resample.

    Residualising once and then bootstrapping would understate the uncertainty of the
    residualisation itself, so the OLS fit is redone on every resample.
    """
    y = np.asarray(y, int)
    z = np.asarray(z, float)
    b = np.asarray(b, float)
    a = rank_auc(y, ols_resid(z, b))
    if not np.isfinite(a):
        return a, [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() in (0, len(idx)):
            continue
        v = rank_auc(y[idx], ols_resid(z[idx], b[idx]))
        if np.isfinite(v):
            bs.append(v)
    if len(bs) < 20:
        return a, [float("nan"), float("nan")]
    return a, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def boot_auc_diff(y, z, b, n_boot=1000, seed=0):
    """Paired bootstrap of AUC(score) - AUC(baseline) on the *same* resampled patients.

    This is the ``delta_auc_vs_base`` CI in docs/96b §2.2: it answers "does the decoder
    beat the B-signature baseline on the patients we actually have", and is not a
    surrogate for a p-value.
    """
    y = np.asarray(y, int)
    z = np.asarray(z, float)
    b = np.asarray(b, float)
    d0 = rank_auc(y, z) - rank_auc(y, b)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() in (0, len(idx)):
            continue
        v = rank_auc(y[idx], z[idx]) - rank_auc(y[idx], b[idx])
        if np.isfinite(v):
            bs.append(v)
    ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if len(bs) >= 20 else [float("nan")] * 2
    return d0, ci


def cross_stats(d1, d2, topk=100, n_perm=200, seed=0):
    """Agreement between two decoders' delta matrices (same n x G, same gene order).

    ``sign_agreement_mean`` is the per-patient mean over genes both decoders call, i.e. the only
    honest direction-agreement number (with ``sign_clamp=True`` each decoder is already forced to
    agree with its own list, so a "decoder vs list" figure is a tautology).  The C-shuffle null
    pairs patient i's list with patient j's prediction (derangement, no fixed points), which is the
    zero-distribution for "any two lists of the same cohort".
    """
    m1, m2 = d1.mean(0), d2.mean(0)
    union = np.where((m1 != 0.0) | (m2 != 0.0))[0]
    rng = np.random.default_rng(seed)
    r = pearson(m1[union], m2[union]) if union.size >= 3 else float("nan")
    bs = []
    for _ in range(200):
        if union.size < 3:
            break
        k = rng.integers(0, union.size, union.size)
        v = pearson(m1[union][k], m2[union][k])
        if np.isfinite(v):
            bs.append(v)
    ci_r = [sf(np.percentile(bs, 2.5)), sf(np.percentile(bs, 97.5))] if len(bs) >= 20 else [None, None]

    M1 = d1 != 0.0
    M2 = d2 != 0.0
    both = M2.astype(np.float64) @ M1.T.astype(np.float64)
    prod = np.sign(d2).astype(np.float64) @ np.sign(d1).astype(np.float64).T
    agree = 0.5 * (1.0 + prod / np.maximum(both, 1.0))
    nan_ok = both.diagonal() > 0
    vals = agree.diagonal()[nan_ok]
    sign_mean = float(np.mean(vals)) if vals.size else float("nan")
    ci_sign = [None, None]
    if vals.size >= 3:
        bs2 = [np.mean(vals[rng.integers(0, vals.size, vals.size)]) for _ in range(1000)]
        ci_sign = [sf(np.percentile(bs2, 2.5)), sf(np.percentile(bs2, 97.5))]

    n = d1.shape[0]
    null = []
    for _ in range(n_perm):
        if n < 2:
            break
        perm = rng.permutation(n)
        fix = np.where(perm == np.arange(n))[0]
        for i in fix:  # derangement: never pair a patient with itself
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
        picks = [agree[i, perm[i]] for i in range(n) if both[i, perm[i]] > 0]
        if picks:
            null.append(float(np.mean(picks)))
    null_mean = float(np.mean(null)) if null else float("nan")
    null_sd = float(np.std(null)) if null else float("nan")
    z = (sign_mean - null_mean) / null_sd if np.isfinite(null_sd) and null_sd > 0 else float("nan")

    top1 = set(np.argsort(-np.abs(m1), kind="stable")[:topk].tolist())
    top2 = set(np.argsort(-np.abs(m2), kind="stable")[:topk].tolist())
    return {
        "n_genes_union": int(union.size),
        "n_genes_both": int(np.sum(M1 & M2)),
        "pearson_delta_mean": sf(r), "pearson_delta_mean_ci95": ci_r,
        "spearman_delta_mean": sf(spearman(m1[union], m2[union])),
        "topk_overlap": round(len(top1 & top2) / float(topk), 4),
        "sign_agreement_mean": sf(sign_mean), "sign_agreement_ci95": ci_sign,
        "sign_agreement_null_mean": sf(null_mean), "sign_agreement_null_sd": sf(null_sd),
        "sign_agreement_z": sf(z), "n_shuffle": len(null),
        "corr_per_sample_log_total": sf(pearson(d1.mean(1), d2.mean(1))),
    }


# ------------------------------------------------------------------ main
def load_internal_rank(path: str) -> dict:
    """Internal hold-out r_model per decoder, for choosing "best of the 13" R1 arms.

    Accepts either {name: {"summary": {"r_model": x}}} (eval_cohort_decoder.py output)
    or a flat {name: {"r_model": x}}.  Missing / unreadable file -> {} (no selection).
    """
    if not path or not os.path.isfile(path):
        return {}
    try:
        d = json.load(open(path, encoding="utf-8"))
    except Exception:
        return {}
    out = {}
    for k, v in d.items():
        if not isinstance(v, dict):
            continue
        s = v.get("summary") if isinstance(v.get("summary"), dict) else v
        for key in ("r_model", "r_model_mean", "r_listed"):
            val = s.get(key)
            if isinstance(val, (int, float)) and np.isfinite(val):
                out[k] = float(val)
                break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True, choices=["gse343205", "gse207422"])
    ap.add_argument("--gen-dir", default="")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--pairs", default="datasets/atlas-zuominglei/pairs/cohort_pairs.npz")
    ap.add_argument("--exclude-patients", default="P12,P13,P16",
                    help="patients whose conditions must NOT contribute to the mean-shift prior")
    ap.add_argument("--r1-dirs", default="")
    ap.add_argument("--r2-dirs", default="model/decoders_local/final_a")
    ap.add_argument("--r1-primary", default="k562")
    ap.add_argument("--select-best-from", default="reports/decoder_a_diag_priorfix.json",
                    help="internal diag json used to pick 'best of the R1 arms' by internal r_model")
    ap.add_argument("--task-index", type=int, default=7)
    ap.add_argument("--no-sign-clamp", action="store_true")
    ap.add_argument("--xbase-modes", default="prior_add,sample",
                    help="comma list, first entry = primary. 'sample' (x_base = external log1p profile, "
                         "the buggy convention of eval_cohort_decoder.py v1) and/or 'prior_add' "
                         "(x_base = clip(sample + Delta-bar, 0), the train_decoder.py --x-base prior "
                         "definition, i.e. the paper M.1.3 residual mode; primary per lead ruling 1)")
    ap.add_argument("--report-unclamped", action="store_true",
                    help="extra pass with sign_clamp=False so that sign(delta) can disagree with the "
                         "list; the only honest source for direction fidelity (lead ruling 2)")
    ap.add_argument("--n-shuffle", type=int, default=200, help="C-shuffle null permutations")
    ap.add_argument("--min-items", type=int, default=200)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--out-r1", default="reports/route1_external.json")
    ap.add_argument("--out-r2", default="reports/route2_external.json")
    ap.add_argument("--out-cross", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true",
                    help="resolve inputs and decoder dirs, print the wiring, decode nothing")
    args = ap.parse_args()

    gen_dir = args.gen_dir or f"reports/external_gen/{args.cohort}"
    prompts_path = args.prompts or f"reports/external_prompts/{args.cohort}/prompts.jsonl"
    base_path = args.baseline or f"reports/external_prompts/{args.cohort}/baseline.npz"

    recs = [json.loads(line) for line in open(prompts_path, encoding="utf-8")]
    if args.limit:
        recs = recs[: args.limit]
    base = np.load(base_path, allow_pickle=True)
    X = np.asarray(base["X"], float)
    genes = [str(g) for g in base["genes"]]
    g2i = {g: i for i, g in enumerate(genes)}
    sample_pos = {str(s): i for i, s in enumerate(base["samples"])}
    y_all = np.asarray(base["y"], int)
    print(f"[eval] cohort={args.cohort} samples={len(recs)} space={len(genes)} pos={int(y_all.sum())}", flush=True)

    sigs = {k: v for k, v in json.load(open(SIG_PATH, encoding="utf-8")).items() if isinstance(v, list)}
    g2i_ci = {}
    for _g, _i in g2i.items():
        g2i_ci.setdefault(str(_g).upper(), _i)   # signatures.json mixes cases (e.g. HLA-A)
    sig_idx = {k: [g2i_ci[str(g).upper()] for g in v if str(g).upper() in g2i_ci] for k, v in sigs.items()}
    sig_avail = {k: [g for g in v if str(g).upper() in g2i_ci] for k, v in sigs.items()}
    print("[eval] signatures in space:", {k: f"{len(sig_idx[k])}/{len(v)}" for k, v in sigs.items()}, flush=True)

    # ---- mean-shift prior, same definition as the decoders' mean_delta_global.json:
    # ---- mean over the TRAINING conditions of (pert_bp - pre_bp), mapped onto the
    # ---- external gene space.  Held-out patients (default P12,P13,P16) must be dropped,
    # ---- otherwise the internal hold-out leaks into the "no-information" baseline and
    # ---- the prior disagrees with the one embedded in the Stage-1 prompts.
    prior = np.zeros(len(genes), np.float32)
    prior_meta = {"source": None, "note": "pairs npz unavailable"}
    if os.path.exists(args.pairs):
        z = np.load(args.pairs, allow_pickle=True)
        zgenes = [str(g) for g in z["genes"]]
        conds = [str(c) for c in z["conds"]]
        excl = {p.strip().upper() for p in (args.exclude_patients or "").split(",") if p.strip()}
        keep = [i for i, c in enumerate(conds) if c.split("__")[0].upper() not in excl]
        delta = np.asarray(z["pert_pb"], float) - np.asarray(z["pre_pb"], float)
        md = delta[keep].mean(axis=(0, 1)) if keep else np.zeros(len(zgenes))
        zg = {}
        for i, g in enumerate(zgenes):
            zg.setdefault(g.upper(), i)   # case-insensitive: npz symbols are mixed-case
        n_match = 0
        for j, g in enumerate(genes):
            i = zg.get(g.upper())
            if i is not None:
                prior[j] = md[i]
                n_match += 1
        prior_meta = {"source": args.pairs, "n_matched": n_match,
                      "n_conds": len(keep), "n_conds_total": len(conds),
                      "excluded_patients": sorted(excl),
                      "definition": f"mean over {len(keep)} training conditions of pert_pb - pre_pb "
                                    f"(held-out patients dropped)"}
        # A zero prior silently collapses ``prior_add`` onto ``sample`` (both x_base modes
        # then produce identical numbers), which is indistinguishable from "the prior does
        # not matter". Refuse instead of reporting a configuration that was never tested.
        if not keep or n_match == 0:
            print(f"[eval] FATAL: Delta-bar is degenerate (n_conds={len(keep)} after excluding "
                  f"{sorted(excl)}, n_matched={n_match}) from {args.pairs}. Pass "
                  f"--pairs datasets/atlas-zuominglei/pairs/cohort_pairs.npz (82 conditions).",
                  flush=True)
            return 2

    # ---- parse lists
    lists, unmappable = {}, {}
    gen = {"dir": gen_dir, "files": 0, "missing": [], "degenerate": [], "n_items": []}
    for rec in recs:
        s = str(rec["sample"])
        path = os.path.join(gen_dir, f"gen_{safe(s)}_s0.txt")
        if not os.path.exists(path):
            gen["missing"].append(s)
            lists[s] = []
            continue
        gen["files"] += 1
        items, seen, n_unk = [], set(), 0
        for tok in open(path, encoding="utf-8").read().replace("\n", " ").split(" "):
            m = TOKEN_RE.match(tok.strip())
            if not m:
                continue
            g = m.group(2)
            if g not in g2i:
                # Parsed as a signed gene but absent from the 18,238 space: this is the
                # only honest "unknown / undecodeable" count (the model happily emits
                # tokens such as B2M or HLA-A that have no column in the dataset table).
                n_unk += 1
                continue
            if g in seen:
                continue
            seen.add(g)
            items.append((1 if m.group(1) == "+" else -1, g))
        lists[s] = items
        unmappable[s] = n_unk
        gen["n_items"].append(len(items))
        if len(items) < args.min_items:
            gen["degenerate"].append({"sample": s, "n_items": len(items)})
    ni = np.array(gen["n_items"] or [0])
    gen.update({"n_degenerate": len(gen["degenerate"]),
                "n_items_median": sf(np.median(ni)) if len(ni) else 0,
                "n_items_min": int(ni.min()) if len(ni) else 0,
                "n_items_max": int(ni.max()) if len(ni) else 0,
                "n_unmappable_median": sf(np.median(list(unmappable.values()))) if unmappable else 0,
                "n_unmappable_total": int(sum(unmappable.values()))})
    print(f"[eval] lists files={gen['files']}/{len(recs)} missing={len(gen['missing'])} "
          f"degenerate={gen['n_degenerate']} median_items={gen['n_items_median']} "
          f"unmappable_total={gen['n_unmappable_total']}", flush=True)
    if gen["files"] == 0 and not args.dry_run:
        print(f"[eval] FATAL: no generated lists in {gen_dir} -- run external_gen.py first "
              f"(this is the GPU step; nothing is reported rather than reporting a fake 0.500)",
              flush=True)
        return 2
    if gen["files"] == 0:
        print("[dry-run] no generated lists yet (expected before the GPU step)", flush=True)

    ranks = {}
    for s, items in lists.items():
        r, up, dn = {}, 0, 0
        for sg, g in items:
            if sg > 0:
                up += 1
                r[g] = up
            else:
                dn += 1
                r[g] = dn
        ranks[s] = r

    # ---- list layer
    sets = [set(g for _, g in lists[str(r["sample"])]) for r in recs]
    jac = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = len(sets[i] | sets[j])
            if u:
                jac.append(len(sets[i] & sets[j]) / u)
    cnt = {}
    for st in sets:
        for g in st:
            cnt[g] = cnt.get(g, 0) + 1
    list_stats = {
        "n_samples": len(recs),
        "source_len": sorted({len(sets[i]) for i in range(len(sets))}),
        "jaccard_mean": sf(np.nanmean(jac)) if jac else None,
        "jaccard_p10": sf(np.nanpercentile(jac, 10)) if jac else None,
        "jaccard_p90": sf(np.nanpercentile(jac, 90)) if jac else None,
        "n_distinct_genes": len(cnt),
        "n_genes_ge50pct": int(sum(1 for v in cnt.values() if v >= 0.5 * len(recs))),
        "top_genes": sorted(cnt.items(), key=lambda kv: -kv[1])[:10],
    }
    print("[eval] list layer:", json.dumps({k: list_stats[k] for k in
                                            ("source_len", "jaccard_mean", "n_distinct_genes",
                                             "n_genes_ge50pct")}), flush=True)

    def eval_decoder(dirpath, xmode="sample", clamps=True):
        t0 = time.time()
        deco = dec_mod.Decoder.from_dir(dirpath)
        rows, D = [], []
        for rec in recs:
            s = str(rec["sample"])
            items = lists[s]
            i = sample_pos[s]
            xb = X[i] if xmode == "sample" else np.clip(X[i] + prior, 0, None)
            if not items:
                rows.append({"sample": s, "missing_list": True})
                continue
            out = deco.reconstruct(items, g2i, xb, args.task_index,
                                   rank_scope="sign", sign_clamp=(not args.no_sign_clamp) and clamps)
            delta = np.clip(np.nan_to_num(np.asarray(out["delta"], float)), -1e3, 1e3)
            D.append(delta)
            hit = [(sg, g) for sg, g in items if delta[g2i[g]] != 0.0]
            # Under sign_clamp a listed gene whose predicted direction contradicts
            # the list is clipped to exactly 0 and therefore disappears from `hit`.
            # Reporting |delta| / sign agreement on `hit` alone is tautological
            # (all remaining entries agree by construction), so the honest numbers
            # below are computed over ALL listed genes, zeros included.
            cols_all = np.array([g2i[g] for _, g in items], int)
            sg_all = np.array([sg for sg, _ in items], float)
            ds_all = np.asarray(delta[cols_all], float)
            nz = ds_all != 0.0
            ds = ds_all[nz]
            sg_ = sg_all[nz]
            sig_out, comp = {}, []
            for k, idx in sig_idx.items():
                md = float(np.mean(delta[idx])) if idx else float("nan")
                sup, nh = 0.0, 0
                for sg, g in hit:
                    if g in sig_avail_set[k]:
                        sup += sg / ranks[s][g]
                        nh += 1
                lst = [delta[g2i[g]] for sg, g in hit if g in sig_avail_set[k]]
                sig_out[k] = {"mean_delta": sf(md), "mean_delta_listed": agg(lst),
                              "support": sf(sup), "n_hit": nh, "n_genes": len(idx)}
                if k in IMM4:
                    comp.append(md)
            # No-information reference = "predicted expression = sample baseline +
            # mean-shift prior", i.e. the B-signature baseline of docs/96a §4.5.1
            # (score = mean_{g in sig}(X_i,g) + mean(Delta-bar_g)).  Using the prior
            # alone would be constant across samples and give AUC 0.500 by
            # construction, which is *not* the baseline we must beat.
            pcomp = [float(np.mean(X[i][idx] + prior[idx])) if idx else float("nan") for idx in
                     (sig_idx[k] for k in IMM4)]
            # "listed" view of the same composite: only immune-signature genes that the
            # model actually listed for THIS patient, with the coverage reported next to it.
            # Without the coverage a near-empty list would silently score on 1-2 genes.
            li, tot_sig = [], 0
            for k in IMM4:
                idxk = sig_idx.get(k) or []
                tot_sig += len(idxk)
                li.extend(g2i[g] for _, g in items if g in sig_avail_set[k])
            li = sorted(set(li))
            pcl = float(np.mean(delta[li])) if li else float("nan")
            rows.append({
                "sample": s, "split": rec.get("split"), "y": int(rec.get("y", 0)),
                "n_items": len(items), "n_hits": int(nz.sum()),
                "n_zero": int(len(items) - int(nz.sum())),
                "n_unknown": int(unmappable.get(s, 0)),
                "cov_listed": sf(len(li) / float(tot_sig)) if tot_sig else None,
                "sign_agreement_decoder_vs_list": sf(np.mean(np.sign(ds_all) == sg_all)),
                "sign_agreement_on_nonzero": sf(np.mean(np.sign(ds) == sg_)) if len(ds) else None,
                "delta_mean_abs": sf(np.mean(np.abs(ds_all))),
                "delta_p95_abs": sf(np.percentile(np.abs(ds_all), 95)),
                "delta_frac_negative": sf(np.mean(ds_all < 0)),
                "delta_frac_zero": sf(np.mean(ds_all == 0.0)),
                "x_base_mean": sf(np.mean([xb[g2i[g]] for _, g in items])),
                "sig_composite_pred": sf(np.mean(comp)), "sig_composite_prior": sf(np.mean(pcomp)),
                "sig_composite_pred_listed": sf(pcl),
                "sig": sig_out,
            })
        ok = [r for r in rows if "n_items" in r]
        if not ok:
            return ({"decoder_dir": dirpath, "n_samples": 0, "xbase_mode": xmode,
                     "status": "no_lists", "elapsed_s": round(time.time() - t0, 1)},
                    rows, np.zeros((0, len(genes)), np.float32))
        yy = np.array([r["y"] for r in ok], int)
        cp = np.array([r["sig_composite_pred"] for r in ok], float)
        cq = np.array([r["sig_composite_prior"] for r in ok], float)
        cl = np.array([r.get("sig_composite_pred_listed") or np.nan for r in ok], float)
        auc_p, ci_p = auc_ci(yy, cp)
        auc_q, ci_q = auc_ci(yy, cq)
        auc_r, ci_r = boot_resid_auc(yy, cp, cq, seed=11)
        d_ab, ci_ab = boot_auc_diff(yy, cp, cq, seed=12)
        auc_l, ci_l = auc_ci(yy, cl)
        per_split = {}
        for sp in sorted({r["split"] for r in ok if r.get("split")}):
            k = np.array([r["split"] == sp for r in ok])
            per_split[sp] = {"n": int(k.sum()), "mpr": int(yy[k].sum()),
                             "auc_pred": sf(rank_auc(yy[k], cp[k])), "auc_prior": sf(rank_auc(yy[k], cq[k]))}
        summ = {
            "decoder_dir": dirpath, "n_samples": len(ok), "xbase_mode": xmode,
            "n_items_median": sf(np.median([r["n_items"] for r in ok])),
            "n_hits_median": sf(np.median([r["n_hits"] for r in ok])),
            "n_zero_median": sf(np.median([r["n_zero"] for r in ok])),
            "n_unknown_median": sf(np.median([r["n_unknown"] for r in ok])),
            "n_unknown_total": int(sum(r["n_unknown"] for r in ok)),
            "n_hits_min": int(min([r["n_hits"] for r in ok])),
            "n_hits_max": int(max([r["n_hits"] for r in ok])),
            "sign_agreement_mean": agg([r["sign_agreement_decoder_vs_list"] for r in ok]),
            "sign_agreement_note": ("tautology: sign_clamp=True forces sign(delta) == sign(list item), "
                                    "so this only shows parser/clamp wiring, not agreement") if not args.no_sign_clamp else None,
            "delta_mean_abs_mean": agg([r["delta_mean_abs"] for r in ok]),
            "delta_frac_negative_mean": agg([r["delta_frac_negative"] for r in ok]),
            "delta_frac_zero_mean": agg([r["delta_frac_zero"] for r in ok]),
            "x_base_mean": agg([r["x_base_mean"] for r in ok]),
            # ---- the four numbers docs/96b §2.2 declares as the decision fields (fixed names)
            "auc_imm4_pred": sf(auc_p), "auc_imm4_pred_ci95": [sf(v) for v in ci_p],
            "auc_imm4_base": sf(auc_q), "auc_imm4_base_ci95": [sf(v) for v in ci_q],
            "auc_imm4_resid": sf(auc_r), "auc_imm4_resid_ci95": [sf(v) for v in ci_r],
            "delta_auc_vs_base": sf(d_ab), "delta_auc_vs_base_ci95": [sf(v) for v in ci_ab],
            "auc_imm4_listed": sf(auc_l), "auc_imm4_listed_ci95": [sf(v) for v in ci_l],
            "cov_listed_mean": agg([r["cov_listed"] for r in ok]),
            # aliases kept so that older notes / cross-checks still line up
            "auc_pred_imm4": sf(auc_p), "auc_pred_imm4_ci95": [sf(v) for v in ci_p],
            "auc_prior_imm4": sf(auc_q), "auc_prior_imm4_ci95": [sf(v) for v in ci_q],
            "sig_composite_pred_mean": agg(cp), "sig_composite_prior_mean": agg(cq),
            "n_mpr": int(yy.sum()), "per_split": per_split,
            "sig_mean_delta": {k: agg([r["sig"][k]["mean_delta"] for r in ok]) for k in sigs},
            "sig_mean_delta_listed": {k: agg([r["sig"][k]["mean_delta_listed"] for r in ok]) for k in sigs},
            "sig_support_mean": {k: agg([r["sig"][k]["support"] for r in ok]) for k in sigs},
            "sig_nhit_mean": {k: agg([r["sig"][k]["n_hit"] for r in ok]) for k in sigs},
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"[eval] {os.path.basename(os.path.normpath(dirpath))}[{xmode}]: "
              f"items={fx(summ['n_items_median'], 0)} hits={fx(summ['n_hits_median'], 0)} "
              f"unk={fx(summ['n_unknown_median'], 0)} |d|={fx(summ['delta_mean_abs_mean'], 4)} "
              f"AUC pred={fx(auc_p)} base={fx(auc_q)} resid={fx(auc_r)} "
              f"d_base={fx(d_ab)} ({time.time()-t0:.0f}s)", flush=True)
        return summ, rows, (np.vstack(D) if D else np.zeros((0, len(genes)), np.float32))

    sig_avail_set = {k: set(v) for k, v in sig_avail.items()}

    def expand_decoder_dirs(dirs):
        """Accept both a list of decoder dirs and a container of them.

        `--r1-dirs model/decoders` is the natural way to ask for "all official
        decoders", but Decoder.from_dir needs the directory that directly holds
        config.json/model.safetensors.  Expand a container into its children so
        both spellings work.
        """
        out, seen = [], set()
        for d in dirs:
            d = os.path.normpath(d)
            if os.path.isfile(os.path.join(d, "model.safetensors")):
                kids = [d]
            elif os.path.isdir(d):
                kids = sorted(p.path for p in os.scandir(d)
                              if p.is_dir() and os.path.isfile(os.path.join(p.path, "model.safetensors")))
                if not kids:
                    kids = [d]  # let the caller report it as missing
            else:
                kids = [d]
            for k in kids:
                if k not in seen:
                    seen.add(k)
                    out.append(k)
        return out

    r1_dirs = ([d.strip() for d in args.r1_dirs.split(",")] if args.r1_dirs
               else sorted(glob.glob("model/decoders/*")))
    r2_dirs = [d.strip() for d in args.r2_dirs.split(",") if d.strip()]
    r1_dirs = expand_decoder_dirs(r1_dirs)
    r2_dirs = expand_decoder_dirs(r2_dirs)

    if args.dry_run:
        # Wiring check only: no torch, no decode.  Verifies that every decoder
        # path the two routes will use still resolves after a retrain, and that
        # the prompt / baseline / prior inputs line up sample-for-sample.
        def probe(dirs):
            rows = []
            for d in dirs:
                has_w = os.path.isfile(os.path.join(d, "model.safetensors"))
                has_cfg = os.path.isfile(os.path.join(d, "config.json"))
                summ = os.path.join(d, "train_summary.json")
                extra = {}
                if os.path.isfile(summ):
                    try:
                        s = json.load(open(summ, encoding="utf-8"))
                        extra = {k: s.get(k) for k in
                                 ("task_index", "hidden", "epochs", "val_r", "train_rows",
                                  "x_base", "prior_mode") if k in s}
                    except Exception:
                        extra = {"error": "unreadable train_summary.json"}
                rows.append({"dir": d, "weights": has_w, "config": has_cfg, **extra})
            return rows

        print("[dry-run] cohort", args.cohort)
        print("[dry-run] prompts", args.prompts, "records", len(recs))
        print("[dry-run] baseline", args.baseline, "X", getattr(X, "shape", None), "genes", len(genes))
        print("[dry-run] y_total", int(y_all.sum()), "/", len(y_all))
        print("[dry-run] prior", prior_meta)
        print("[dry-run] signatures", {k: len(v) for k, v in sig_idx.items()})
        print("[dry-run] generated", gen)
        print("[dry-run] xbase modes", args.xbase_modes, "| sign_clamp", not args.no_sign_clamp,
              "| report_unclamped", args.report_unclamped, "| n_shuffle", args.n_shuffle)
        for route, dirs in (("R1", r1_dirs), ("R2", r2_dirs)):
            print(f"[dry-run] {route}: {len(dirs)} decoder dirs")
            for r in probe(dirs):
                flag = "OK " if (r["weights"] and r["config"]) else "BAD"
                print(f"[dry-run]   {flag} {r['dir']} {({k: v for k, v in r.items() if k not in ('dir', 'weights', 'config')})}")
        missing = [d for d in r1_dirs + r2_dirs
                   if not os.path.isfile(os.path.join(d, "model.safetensors"))]
        if missing:
            print("[dry-run] MISSING:", missing)
        print("[dry-run] ok" if not missing else "[dry-run] incomplete")
        return 0 if not missing else 3

    common = {"cohort": args.cohort, "n_samples": len(recs), "n_pos": int(y_all.sum()),
              "generated": gen, "list": list_stats, "prior": prior_meta,
              "task_index": args.task_index, "sign_clamp": not args.no_sign_clamp,
              "signatures_available": {k: len(v) for k, v in sig_idx.items()},
              "metrics": {k: {"status": "not_computable", "reason": REASON} for k in PAIRED_METRICS}}

    blocks, eval_rows, deltas = {}, {}, {}
    xmodes = [m.strip() for m in args.xbase_modes.split(",") if m.strip()]
    primary_mode = "prior_add" if "prior_add" in xmodes else xmodes[0]
    common["xbase_primary"] = primary_mode
    common["xbase_modes"] = xmodes
    # R1 "best of 13" must be chosen by an INTERNAL criterion, never by external AUC.
    rank_int = load_internal_rank(args.select_best_from)
    if rank_int:
        common["r1_internal_rank"] = {k: sf(v, 4) for k, v in rank_int.items()}
        best = max(rank_int, key=lambda k: rank_int[k])
        common["r1_best_by_internal"] = {"name": best, "r_model_internal": sf(rank_int[best], 4),
                                         "source": args.select_best_from,
                                         "note": "selected on the internal hold-out cohort, not on "
                                                 "external AUC (no data snooping)"}
    for route, dirs in (("r1", r1_dirs), ("r2", r2_dirs)):
        for d in dirs:
            base = os.path.basename(os.path.normpath(d))
            if not os.path.isdir(d):
                blocks.setdefault(route, {})[base] = {"status": "missing", "dir": d}
                continue
            for xm in xmodes:
                name = base if xm == primary_mode else f"{base}@{xm}"
                summ, rows, D = eval_decoder(d, xm)
                summ["is_primary"] = (base == args.r1_primary) or (route == "r2" and xm == primary_mode)
                if base in rank_int:
                    summ["internal_r_model"] = sf(rank_int[base], 4)
                blocks.setdefault(route, {})[name] = summ
                eval_rows[name] = rows
                if xm == primary_mode and (base == args.r1_primary or route == "r2"):
                    deltas[name] = D
    primaries = {args.r1_primary} | {os.path.basename(os.path.normpath(d)) for d in r2_dirs}
    for route in ("r1", "r2"):
        for name in list(blocks.get(route, {})):
            if name in primaries and name in eval_rows:
                blocks[route][name]["per_sample"] = eval_rows[name]

    # ---- sign metrics with sign_clamp OFF: the only way sign(delta) can disagree with the
    # ---- list, so the only honest source for a "direction fidelity" number (lead ruling 2)
    deltas_un = {}
    if args.report_unclamped:
        for route, dirs in (("r1", r1_dirs), ("r2", r2_dirs)):
            for d in dirs:
                base = os.path.basename(os.path.normpath(d))
                if not os.path.isdir(d) or base not in primaries:
                    continue
                summ, _rows, _D = eval_decoder(d, primary_mode, clamps=False)
                name = f"{base}@unclamped"
                keep = ("n_samples", "n_items_median", "n_hits_median", "n_zero_median",
                        "n_unknown_median", "sign_agreement_mean", "delta_mean_abs_mean",
                        "delta_frac_negative_mean", "delta_frac_zero_mean", "x_base_mean",
                        "elapsed_s", "xbase_mode")
                blocks.setdefault(route, {})[name] = {k: summ[k] for k in keep if k in summ}
                if _D.size:
                    deltas_un[base] = _D

    # ---- route agreement (R1 primary vs every R2 decoder), with a C-shuffle null.
    # ---- The sign-agreement figure is only meaningful WITHOUT sign_clamp: with clamping each
    # ---- decoder's delta sign is forced to equal its own list, and both routes read the same
    # ---- list, so R1-vs-R2 agreement would be 1.0 by construction (verified in the v3 smoke).
    cross = {}
    src, basis = (deltas_un, "unclamped") if len(deltas_un) >= 2 else (deltas, "clamped")
    d1 = src.get(args.r1_primary)
    if d1 is not None and d1.size:
        for name, D in src.items():
            if name == args.r1_primary or D.size == 0 or D.shape != d1.shape:
                continue
            rows1 = {str(r["sample"]): r for r in eval_rows.get(args.r1_primary, []) if "n_items" in r}
            rows2 = {str(r["sample"]): r for r in eval_rows.get(name, []) if "n_items" in r}
            sig_corr = {}
            for k in sigs:
                a, b = [], []
                for s0 in rows1:
                    if s0 in rows2 and rows1[s0]["sig"][k]["support"] is not None and rows2[s0]["sig"][k]["support"] is not None:
                        a.append(rows1[s0]["sig"][k]["support"])
                        b.append(rows2[s0]["sig"][k]["support"])
                sig_corr[k] = {"pearson_support": sf(pearson(a, b)), "n": len(a)}
            cross[name] = {**cross_stats(d1, D, args.topk, n_perm=args.n_shuffle, seed=7),
                           "signature_support": sig_corr}
            c = cross[name]
            print(f"[eval] cross {name}: n={c['n_genes_union']} r={c['pearson_delta_mean']} "
                  f"sign={c['sign_agreement_mean']} null={c['sign_agreement_null_mean']} "
                  f"z={c['sign_agreement_z']} top{args.topk}={c['topk_overlap']}", flush=True)

    os.makedirs(os.path.dirname(args.out_r1) or ".", exist_ok=True)
    payload1 = {"route": "R1_official", **common, "decoders": blocks.get("r1", {})}
    payload2 = {"route": "R2_queue_finetuned", **common, "decoders": blocks.get("r2", {})}
    if cross:
        payload1["route_comparison"] = {"reference": args.r1_primary, "basis": basis, "vs": cross}
        payload2["route_comparison"] = {"reference": args.r1_primary, "basis": basis, "vs": cross}
    json.dump(payload1, open(args.out_r1, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(payload2, open(args.out_r2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if args.out_cross:
        json.dump({"cohort": args.cohort, "reference": args.r1_primary, "basis": basis, "vs": cross},
                  open(args.out_cross, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[eval] wrote {args.out_r1} / {args.out_r2}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
