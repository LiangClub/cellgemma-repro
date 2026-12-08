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


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", name)


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True, choices=["gse343205", "gse207422"])
    ap.add_argument("--gen-dir", default="")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--pairs", default="datasets/atlas-zuominglei/pairs/cohort_hold15.npz")
    ap.add_argument("--r1-dirs", default="")
    ap.add_argument("--r2-dirs", default="model/decoders_local/final_a")
    ap.add_argument("--r1-primary", default="k562")
    ap.add_argument("--task-index", type=int, default=7)
    ap.add_argument("--no-sign-clamp", action="store_true")
    ap.add_argument("--min-items", type=int, default=200)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--out-r1", default="reports/route1_external.json")
    ap.add_argument("--out-r2", default="reports/route2_external.json")
    ap.add_argument("--out-cross", default="")
    ap.add_argument("--limit", type=int, default=0)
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
    sig_idx = {k: [g2i[g] for g in v if g in g2i] for k, v in sigs.items()}
    sig_avail = {k: [g for g in v if g in g2i] for k, v in sigs.items()}
    print("[eval] signatures in space:", {k: f"{len(sig_idx[k])}/{len(v)}" for k, v in sigs.items()}, flush=True)

    # ---- only a scaffold prior is possible on CPU; every report states it, listings/metrics
    # ---- that do not depend on it are the real content here.  The prior is loaded in the
    # ---- GPU-phase inference bundle (model_weights/.../scaffold_prior.npy) if present.
    prior_path = os.path.join(os.environ.get("EXTERNAL_PRIOR_DIR", "model/weights"), "scaffold_prior.npy")
    if os.path.exists(prior_path):
        prior = np.load(prior_path)
        prior_meta = {"source": prior_path, "n": int(prior.size)}
    else:
        prior = np.zeros(len(genes), np.float32)
        prior_meta = {"source": None, "note": "scaffold prior unavailable on this host"}

    # ---- parse lists
    lists, gen = {}, {"dir": gen_dir, "files": 0, "missing": [], "degenerate": [], "n_items": []}
    for rec in recs:
        s = str(rec["sample"])
        path = os.path.join(gen_dir, f"gen_{safe(s)}_s0.txt")
        if not os.path.exists(path):
            gen["missing"].append(s)
            lists[s] = []
            continue
        gen["files"] += 1
        items, seen = [], set()
        for tok in open(path, encoding="utf-8").read().replace("\n", " ").split(" "):
            m = TOKEN_RE.match(tok.strip())
            if not m:
                continue
            g = m.group(2)
            if g not in g2i or g in seen:
                continue
            seen.add(g)
            items.append((1 if m.group(1) == "+" else -1, g))
        lists[s] = items
        gen["n_items"].append(len(items))
        if len(items) < args.min_items:
            gen["degenerate"].append({"sample": s, "n_items": len(items)})
    ni = np.array(gen["n_items"] or [0])
    gen.update({"n_degenerate": len(gen["degenerate"]),
                "n_items_median": sf(np.median(ni)) if len(ni) else 0,
                "n_items_min": int(ni.min()) if len(ni) else 0,
                "n_items_max": int(ni.max()) if len(ni) else 0})
    print(f"[eval] lists files={gen['files']}/{len(recs)} missing={len(gen['missing'])} "
          f"degenerate={gen['n_degenerate']} median_items={gen['n_items_median']}", flush=True)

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

    def eval_decoder(dirpath):
        t0 = time.time()
        deco = dec_mod.Decoder.from_dir(dirpath)
        rows, D = [], []
        for rec in recs:
            s = str(rec["sample"])
            items = lists[s]
            i = sample_pos[s]
            xb = X[i]
            if not items:
                rows.append({"sample": s, "missing_list": True})
                continue
            out = deco.reconstruct(items, g2i, xb, args.task_index,
                                   rank_scope="sign", sign_clamp=not args.no_sign_clamp)
            delta = np.clip(np.nan_to_num(np.asarray(out["delta"], float)), -1e3, 1e3)
            D.append(delta)
            hit = [(sg, g) for sg, g in items if delta[g2i[g]] != 0.0]
            ds = np.array([delta[g2i[g]] for _, g in hit], float)
            sg_ = np.array([sg for sg, _ in hit], int)
            sig_out, comp = {}, []
            for k, idx in sig_idx.items():
                md = float(np.mean(delta[idx])) if idx else float("nan")
                sup, nh = 0.0, 0
                for sg, g in hit:
                    if g in sig_avail_set[k]:
                        sup += sg / ranks[s][g]
                        nh += 1
                sig_out[k] = {"mean_delta": sf(md), "support": sf(sup), "n_hit": nh, "n_genes": len(idx)}
                if k in IMM4:
                    comp.append(md)
            pcomp = [float(np.mean(prior[idx])) if idx else float("nan") for idx in
                     (sig_idx[k] for k in IMM4)]
            rows.append({
                "sample": s, "split": rec.get("split"), "y": int(rec.get("y", 0)),
                "n_items": len(items), "n_hits": len(hit),
                "sign_agreement_decoder_vs_list": sf(np.mean(np.sign(ds) == sg_)) if len(ds) else None,
                "delta_mean_abs": sf(np.mean(np.abs(ds))) if len(ds) else None,
                "delta_p95_abs": sf(np.percentile(np.abs(ds), 95)) if len(ds) else None,
                "delta_frac_negative": sf(np.mean(ds < 0)) if len(ds) else None,
                "x_base_mean": sf(np.mean([xb[g2i[g]] for _, g in items])),
                "sig_composite_pred": sf(np.mean(comp)), "sig_composite_prior": sf(np.mean(pcomp)),
                "sig": sig_out,
            })
        ok = [r for r in rows if "n_items" in r]
        yy = np.array([r["y"] for r in ok], int)
        cp = np.array([r["sig_composite_pred"] for r in ok], float)
        cq = np.array([r["sig_composite_prior"] for r in ok], float)
        auc_p, ci_p = auc_ci(yy, cp)
        auc_q, ci_q = auc_ci(yy, cq)
        per_split = {}
        for sp in sorted({r["split"] for r in ok if r.get("split")}):
            k = np.array([r["split"] == sp for r in ok])
            per_split[sp] = {"n": int(k.sum()), "mpr": int(yy[k].sum()),
                             "auc_pred": sf(rank_auc(yy[k], cp[k])), "auc_prior": sf(rank_auc(yy[k], cq[k]))}
        summ = {
            "decoder_dir": dirpath, "n_samples": len(ok),
            "n_hits_median": sf(np.median([r["n_hits"] for r in ok])) if ok else 0,
            "n_hits_min": int(min([r["n_hits"] for r in ok])) if ok else 0,
            "n_hits_max": int(max([r["n_hits"] for r in ok])) if ok else 0,
            "sign_agreement_mean": sf(np.nanmean([r["sign_agreement_decoder_vs_list"] for r in ok])),
            "delta_mean_abs_mean": sf(np.nanmean([r["delta_mean_abs"] for r in ok])),
            "delta_frac_negative_mean": sf(np.nanmean([r["delta_frac_negative"] for r in ok])),
            "x_base_mean": sf(np.nanmean([r["x_base_mean"] for r in ok])),
            "sig_composite_pred_mean": sf(np.nanmean(cp)) if len(cp) else None,
            "sig_composite_prior_mean": sf(np.nanmean(cq)) if len(cq) else None,
            "auc_pred_imm4": sf(auc_p), "auc_pred_imm4_ci95": [sf(v) for v in ci_p],
            "auc_prior_imm4": sf(auc_q), "auc_prior_imm4_ci95": [sf(v) for v in ci_q],
            "n_mpr": int(yy.sum()), "per_split": per_split,
            "sig_mean_delta": {k: sf(np.nanmean([r["sig"][k]["mean_delta"] for r in ok])) for k in sigs},
            "sig_support_mean": {k: sf(np.nanmean([r["sig"][k]["support"] for r in ok])) for k in sigs},
            "sig_nhit_mean": {k: sf(np.nanmean([r["sig"][k]["n_hit"] for r in ok])) for k in sigs},
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"[eval] {os.path.basename(os.path.normpath(dirpath))}: hits_med={summ['n_hits_median']:.0f} "
              f"sign_agree={summ['sign_agreement_mean']:.3f} |d|={summ['delta_mean_abs_mean']:.4f} "
              f"AUC_pred={auc_p:.3f} AUC_prior={auc_q:.3f} ({time.time()-t0:.0f}s)", flush=True)
        return summ, rows, (np.vstack(D) if D else np.zeros((0, len(genes)), np.float32))

    sig_avail_set = {k: set(v) for k, v in sig_avail.items()}

    r1_dirs = ([d.strip() for d in args.r1_dirs.split(",")] if args.r1_dirs
               else sorted(glob.glob("model/decoders/*")))
    r2_dirs = [d.strip() for d in args.r2_dirs.split(",") if d.strip()]

    common = {"cohort": args.cohort, "n_samples": len(recs), "n_pos": int(y_all.sum()),
              "generated": gen, "list": list_stats, "prior": prior_meta,
              "task_index": args.task_index, "sign_clamp": not args.no_sign_clamp,
              "signatures_available": {k: len(v) for k, v in sig_idx.items()},
              "metrics": {k: {"status": "not_computable", "reason": REASON} for k in PAIRED_METRICS}}

    blocks, eval_rows, deltas, summaries = {}, {}, {}, {}
    for route, dirs in (("r1", r1_dirs), ("r2", r2_dirs)):
        for d in dirs:
            name = os.path.basename(os.path.normpath(d))
            if not os.path.isdir(d):
                b = blocks.setdefault(route, {})
                b[name] = {"status": "missing", "dir": d}
                continue
            summ, rows, D = eval_decoder(d)
            blocks.setdefault(route, {})[name] = summ
            summaries[name] = summ
            eval_rows[name] = rows
            if name == args.r1_primary or route == "r2":
                deltas[name] = D
    # attach per-sample rows only for the primaries (keep json small)
    for route, dirs in (("r1", r1_dirs), ("r2", r2_dirs)):
        for name in list(blocks.get(route, {})):
            if name in args_primary_set(args):
                blocks[route][name]["per_sample"] = eval_rows.get(name, [])
    os.makedirs(os.path.dirname(args.out_r1) or ".", exist_ok=True)
    json.dump({"route": "R1_official", **common, "decoders": blocks.get("r1", {})},
              open(args.out_r1, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"route": "R2_queue_finetuned", **common, "decoders": blocks.get("r2", {})},
              open(args.out_r2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[eval] wrote {args.out_r1} / {args.out_r2}", flush=True)
    return 0


def args_primary_set(args):
    return {args.r1_primary} | {os.path.basename(os.path.normpath(d)) for d in
                                [x.strip() for x in args.r2_dirs.split(",") if x.strip()]}


if __name__ == "__main__":
    raise SystemExit(main())
