"""Decode external-cohort lists with R1 (official) and R2 (queue-finetuned) decoders.

This is the external mirror of ``eval_cohort_decoder.py``/``arms_eval.py``.  The
external cohorts have **no post-treatment expression**, so the five paired
metrics of ``docs/94`` (r_listed / r_all / sign_acc / overlap100 / NR) cannot be
computed; every such key is written as ``{"status": "not_computable", ...}``
with its reason, and the report carries the quantities that *are* computable:

* list layer            n_items / n_unique / up-down split / degeneracy flag
* decode layer          n_hits, sign(decoder) vs sign(list) agreement, |delta| stats
* program layer         signature ``support`` (``arms_eval.py:59-66``) for pred and prior
* route agreement       R1 vs R2: pearson/spearman on the union of hits,
                        top-k(|delta|) overlap, sign agreement, per-signature support corr
* label layer (L0)      4-signature composite of the *predicted displacement* ->
                        AUC vs MPR, plus the same for the mean-shift prior (baseline)

Usage (CPU, container)::

    export PYTHONPATH=/work/code
    python code/scripts/pipeline/external_eval.py --cohort gse343205 \
        --gen-dir reports/external_gen/gse343205 \
        --out-r1 reports/route1_external.json \
        --out-r2 reports/route2_external.json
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

SIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "signatures.json")
IMM4 = ["ifng_18", "cytolytic", "exhaustion", "t_cell_inflamed"]  # docs/52 "免疫四件套"
TOKEN_RE = re.compile(r"^([+-])([A-Za-z0-9_.\-]+)$")
PAIRED_METRICS = ("r_listed", "r_all", "sign_acc", "overlap100", "nr")
NOT_COMPUTABLE_REASON = (
    "external cohort has no post-treatment expression: GSE343205 is pre-treatment biopsy only "
    "(0 post samples) and GSE207422 bulk is 24 pre-treatment samples with 0 paired patients; "
    "the GSE207422 scRNA arm samples each patient once (P01-P15, 0 pairs) and its 2 labelled "
    "baseline samples contain 0 MPR positives, so no true delta exists"
)


# ---------------------------------------------------------------- helpers
def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", name)


def rank_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC with mid-ranks (no scipy dependency)."""
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    npos, nneg = int(y.sum()), int((1 - y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    # mid-ranks for ties
    sv = s[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def auc_ci(y, s, n_boot=1000, seed=0):
    a = rank_auc(y, s)
    if not np.isfinite(a):
        return a, [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() in (0, len(idx)):
            continue
        v = rank_auc(y[idx], s[idx])
        if np.isfinite(v):
            bs.append(v)
    if len(bs) < 20:
        return a, [float("nan"), float("nan")]
    return a, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def spearman(a, b):
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def support(signs, ranks, idx_set):
    """arms_eval.py:59-66 signature support: sum(sign/rank) over listed genes of the program."""
    tot = 0.0
    for s, r, g in zip(signs, ranks, idx_set):  # pragma: no cover - replaced below
        tot += s / r
    return tot


def sig_support(items, g2i, sig_genes, sig_index):
    """support = Σ_{g ∈ list ∩ sig} sign(g)/rank(g); rank is 1-based within its sign group."""
    tot, n = 0.0, 0
    for sign, g in items:
        j = sig_index.get(g)
        if j is None:
            continue
        tot += sign / g2i_rank[g]
        n += 1
    return tot, n


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True, choices=["gse343205", "gse207422"])
    ap.add_argument("--gen-dir", default="")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--pairs", default="datasets/atlas-zuominglei/pairs/cohort_hold15.npz",
                    help="internal pairs npz, used only to rebuild the mean-shift prior")
    ap.add_argument("--r1-dirs", default="", help="comma list; default = every model/decoders/*")
    ap.add_argument("--r2-dirs", default="model/decoders_local/final_a")
    ap.add_argument("--r1-primary", default="k562")
    ap.add_argument("--task-index", type=int, default=7)
    ap.add_argument("--no-sign-clamp", action="store_true")
    ap.add_argument("--min-items", type=int, default=200, help="degnerate-list threshold")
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

    sig = json.load(open(SIG_PATH, encoding="utf-8"))
    sigs = {k: v for k, v in sig.items() if isinstance(v, list)}
    sig_avail = {k: [g for g in v if g.upper() in g2i] for k, v in sigs.items()}
    print("[eval] signature availability (genes in 18,238 space):",
          {k: f"{len(v)}/{len(sigs[k])}" for k, v in sig_avail.items()}, flush=True)

    # ---- mean-shift prior from the internal paired cohort (train patients only)
    prior = np.zeros(len(genes), np.float32)
    prior_meta = {}
    if os.path.exists(args.pairs):
        z = np.load(args.pairs, allow_pickle=True)
        ig = [str(g).upper() for g in z["genes"]]
        pre = np.asarray(z["pre_pb"], float)[:, 0, :]
        pert = np.asarray(z["pert_pb"], float)[:, 0, :]
        conds = [str(c) for c in z["conds"]]
        val_pat = set()
        for d in glob.glob("model/decoders_local/*/train_summary.json"):
            try:
                val_pat |= set(json.load(open(d, encoding="utf-8")).get("val_patients") or [])
            except Exception:
                pass
        train = [i for i, c in enumerate(conds) if c.split("__")[0] not in val_pat]
        dmean = (pert[train] - pre[train]).mean(axis=0)
        for k, g in enumerate(ig):
            j = g2i.get(g)
            if j is not None:
                prior[j] = dmean[k]
        prior_meta = {"source": args.pairs, "n_train_conditions": len(train), "val_patients": sorted(val_pat),
                      "mean_pre": float(pre[train].mean()), "mean_post": float(pert[train].mean()),
                      "mean_delta": float(dmean.mean()), "n_space_mapped": int((prior != 0).sum())}
        print("[eval] prior:", json.dumps(prior_meta), flush=True)

    # ---- parse generated lists
    lists = {}
    gen_meta = {"dir": gen_dir, "files": 0, "missing": [], "degenerate": [], "n_items": []}
    for rec in recs:
        s = str(rec["sample"])
        path = os.path.join(gen_dir, f"gen_{safe(s)}_s0.txt")
        if not os.path.exists(path):
            gen_meta["missing"].append(s)
            lists[s] = []
            continue
        gen_meta["files"] += 1
        items, seen = [], set()
        for tok in open(path, encoding="utf-8").read().replace("\n", " ").split(" "):
            m = TOKEN_RE.match(tok.strip())
            if not m:
                continue
            g = m.group(2).upper()
            if g not in g2i or g in seen:
                continue
            seen.add(g)
            items.append((1 if m.group(1) == "+" else -1, g))
        lists[s] = items
        gen_meta["n_items"].append(len(items))
        if len(items) < args.min_items:
            gen_meta["degenerate"].append({"sample": s, "n_items": len(items)})
    n_items = np.array(gen_meta["n_items"] or [0])
    gen_meta["n_degenerate"] = len(gen_meta["degenerate"])
    gen_meta["n_items_median"] = float(np.median(n_items)) if len(n_items) else 0.0
    gen_meta["n_items_min"] = int(n_items.min()) if len(n_items) else 0
    gen_meta["n_items_max"] = int(n_items.max()) if len(n_items) else 0
    print(f"[eval] lists: files={gen_meta['files']}/{len(recs)} missing={len(gen_meta['missing'])} "
          f"degenerate={gen_meta['n_degenerate']} items med={gen_meta['n_items_median']:.0f}", flush=True)

    # rank within sign group (rank_scope="sign"), 1-based
    ranks_by_sample = {}
    for s, items in lists.items():
        up = [g for sg, g in items if sg > 0]
        dn = [g for sg, g in items if sg < 0]
        r = {}
        for k, g in enumerate(up, 1):
            r[g] = k
        for k, g in enumerate(dn, 1):
            r[g] = k
        ranks_by_sample[s] = r

    def list_layer(recs, lists, ranks_by_sample):
        n = len(recs)
        out = {"n_samples": n, "source_len": sorted({len(lists[str(r["sample"])]) for r in recs}),
               "n_up": int(np.mean([sum(1 for sg, _ in lists[str(r["sample"])] if sg > 0) for r in recs])) if n else 0,
               "n_down": int(np.mean([sum(1 for sg, _ in lists[str(r["sample"])] if sg < 0) for r in recs])) if n else 0}
        sh = [set(g for _, g in lists[str(r["sample"])]) for r in recs]
        jac = []
        for i in range(len(sh)):
            for j in range(i + 1, len(sh)):
                u = len(sh[i] | sh[j])
                jac.append(len(sh[i] & sh[j]) / u if u else float("nan"))
        out["jaccard_mean"] = float(np.nanmean(jac)) if jac else float("nan")
        out["jaccard_p10"] = float(np.nanpercentile(jac, 10)) if jac else float("nan")
        out["jaccard_p90"] = float(np.nanpercentile(jac, 90)) if jac else float("nan")
        cnt = {}
        for s in sh:
            for g in s:
                cnt[g] = cnt.get(g, 0) + 1
        out["n_distinct_genes"] = len(cnt)
        out["n_genes_ge50pct"] = sum(1 for v in cnt.values() if v >= 0.5 * n)
        return out

    list_stats = list_layer(recs, lists, ranks_by_sample)
    print("[eval] list layer:", json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                            for k, v in list_stats.items()}), flush=True)

    def eval_decoder(dirpath: str, tag: str):
        t0 = time.time()
        deco = dec_mod.Decoder.from_dir(dirpath)
        rows = []
        for rec in recs:
            s = str(rec["sample"])
            items = lists[s]
            if not items:
                continue
            i = sample_pos[s]
            xb = X[i]
            out = deco.reconstruct(items, g2i, xb, args.task_index, rank_scope="sign",
                                   sign_clamp=not args.no_sign_clamp)
            delta = np.asarray(out["delta"], float)
            hit = [(sg, g) for sg, g in items if delta[g2i[g]] != 0.0]
            signs = np.array([sg for sg, _ in hit])
            ds = np.array([delta[g2i[g]] for _, g in hit])
            sa = float(np.mean(np.sign(ds) == signs)) if len(hit) else float("nan")
            sig_out = {}
            comp_pred = []
            for k, gl in sig_avail.items():
                idx = [g2i[g] for g in gl]
                nan = 0.0 if len(idx) == 0 else float(np.mean(delta[idx]))
                sp, nh = 0.0, 0
                for sg, g in hit:
                    if g in set(gl):
                        sp += sg / ranks_by_sample[s][g]
                        nh += 1
                sig_out[k] = {"mean_delta": nan, "support": sp, "n_hit": nh, "n_genes": len(idx)}
                if k in IMM4:
                    comp_pred.append(nan)
            prior_comp = []
            for k in IMM4:
                idx = [g2i[g] for g in sig_avail[k]]
                prior_comp.append(0.0 if not idx else float(np.mean(prior[idx])))
            rows.append({
                "sample": s, "split": rec.get("split"), "y": int(rec.get("y", 0)),
                "n_items": len(items), "n_hits": len(hit),
                "sign_agreement_decoder_vs_list": sa,
                "delta_mean_abs": float(np.mean(np.abs(ds))) if len(ds) else float("nan"),
                "delta_p95_abs": float(np.percentile(np.abs(ds), 95)) if len(ds) else float("nan"),
                "delta_frac_negative": float(np.mean(ds < 0)) if len(ds) else float("nan"),
                "x_base_mean": float(np.mean(xb[list(g2i[g] for _, g in items)])),
                "sig_composite_pred": float(np.mean(comp_pred)) if comp_pred else float("nan"),
                "sig_composite_prior": float(np.mean(prior_comp)) if prior_comp else float("nan"),
                "sig": {k: {kk: round(vv, 6) for kk, vv in v.items()} for k, v in sig_out.items()},
            })
        yy = np.array([r["y"] for r in rows], int)
        cp = np.array([r["sig_composite_pred"] for r in rows], float)
        cq = np.array([r["sig_composite_prior"] for r in rows], float)
        auc_p, ci_p = auc_ci(yy, cp)
        auc_q, ci_q = auc_ci(yy, cq)
        sl = {r["sample"]: r["split"] for r in rows}
        splits = sorted({v for v in sl.values() if v})
        per_split = {}
        for sp in splits:
            k = np.array([sl[r["sample"]] == sp for r in rows])
            per_split[sp] = {"n": int(k.sum()), "mpr": int(yy[k].sum()),
                             "auc_pred": rank_auc(yy[k], cp[k]), "auc_prior": rank_auc(yy[k], cq[k])}
        summ = {
            "decoder_dir": dirpath, "tag": tag, "n_samples": len(rows),
            "n_hits_median": float(np.median([r["n_hits"] for r in rows])) if rows else 0.0,
            "n_hits_min": int(np.min([r["n_hits"] for r in rows])) if rows else 0,
            "sign_agreement_mean": float(np.nanmean([r["sign_agreement_decoder_vs_list"] for r in rows])),
            "delta_mean_abs_mean": float(np.nanmean([r["delta_mean_abs"] for r in rows])),
            "delta_frac_negative_mean": float(np.nanmean([r["delta_frac_negative"] for r in rows])),
            "x_base_mean": float(np.nanmean([r["x_base_mean"] for r in rows])),
            "sig_composite_pred_mean": float(np.nanmean(cp)) if len(cp) else float("nan"),
            "sig_composite_prior_mean": float(np.nanmean(cq)) if len(cq) else float("nan"),
            "auc_pred_imm4": auc_p, "auc_pred_imm4_ci": ci_p,
            "auc_prior_imm4": auc_q, "auc_prior_imm4_ci": ci_q,
            "n_mpr": int(yy.sum()), "per_split": per_split,
            "sig_mean": {k: float(np.nanmean([r["sig"][k]["mean_delta"] for r in rows])) for k in sigs},
            "sig_support_mean": {k: float(np.nanmean([r["sig"][k]["support"] for r in rows])) for k in sigs},
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"[eval] {tag}: hits_med={summ['n_hits_median']:.0f} sign_agree={summ['sign_agreement_mean']:.3f} "
              f"|d|={summ['delta_mean_abs_mean']:.4f} AUC_pred={auc_p:.3f} AUC_prior={auc_q:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        return summ, rows, delta_store

    # ---- R1
    r1_dirs = ([d.strip() for d in args.r1_dirs.split(",")]
               if args.r1_dirs else sorted(glob.glob("model/decoders/*")))
    r2_dirs = [d.strip() for d in args.r2_dirs.split(",") if d.strip()]

    delta_store = {}
    deltas = {}
    res = {"cohort": args.cohort, "cohort_n": len(recs), "n_pos": int(y_all.sum()),
           "generated": gen_meta, "list": list_stats, "prior": prior_meta,
           "task_index": args.task_index, "sign_clamp": not args.no_sign_clamp,
           "signatures_available": {k: len(v) for k, v in sig_avail.items()},
           "metrics": {k: {"status": "not_computable", "reason": NOT_COMPUTABLE_REASON} for k in PAIRED_METRICS},
           "note": "external cohorts are pre-treatment only; no true post-treatment delta exists"}

    for route, dirs in (("r1", r1_dirs), ("r2", r2_dirs)):
        block = {}
        for d in dirs:
            name = os.path.basename(os.path.normpath(d))
            if not os.path.isdir(d):
                block[name] = {"status": "missing", "dir": d}
                continue
            summ, rows, _ = eval_decoder(d, name)
            block[name] = summ
            deltas[name] = np.stack([np.asarray([])]) if False else None  # placeholder
            if name in (args.r1_primary,) or route == "r2":
                block[name]["per_sample"] = rows
        res["decoders"] = block if route == "r1" else res.get("decoders", {})
        if route == "r1":
            r1_block = block
        else:
            r2_block = block
    res_r1 = {"route": "R1_official", **{k: v for k, v in res.items() if k != "decoders"}, "decoders": r1_block}
    res_r2 = {"route": "R2_queue_finetuned", **{k: v for k, v in res.items() if k != "decoders"}, "decoders": r2_block}
    os.makedirs(os.path.dirname(args.out_r1) or ".", exist_ok=True)
    json.dump(res_r1, open(args.out_r1, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(res_r2, open(args.out_r2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[eval] wrote {args.out_r1} and {args.out_r2}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
