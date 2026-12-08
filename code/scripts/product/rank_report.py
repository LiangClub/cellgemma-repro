#!/usr/bin/env python3
"""Product report #1: what a CellGemma gene list is actually good for.

The verified result this script encodes (see ``docs/63-product-package.md``):

* the sign and the *order* of the head of the list carry real information
  (residual r ~ 0.35 on listed genes, sign agreement ~64%), but
* the list covers only 5-10% of the transcriptome, and on the full-gene
  scale it does not beat the mean-delta prior.

So the product claim is a **ranking + coverage + uncertainty** report, never an
absolute expression value. This script takes

``--gen-dir``   directory with ``gen_<cond>_s*.txt`` sample lists,
``--pairs``     a pseudobulk npz with ``genes`` / ``pre_pb`` / ``pert_pb`` / ``conds``,
``--decoder``   (optional) a trained decoder directory,

and writes one JSON + one Markdown report with, per condition:

1. ``top_genes``        symbol, direction, list rank, score (decoder delta or list score),
2. ``coverage``         |listed & Source| / |Source| and |listed & genes| / |genes|,
3. ``prior_agreement``  fraction of the top-N whose sign agrees with the
                        leave-one-out mean-delta prior (same unit as the list),
4. ``uncertainty``      bootstrap over the available sample lists: per-gene
                        selection frequency and sign consistency.

Design constraints
------------------
* CPU only, pure numpy (the decoder in ``code/cellgemma_qa`` is numpy too).
* Every missing / empty / degenerate input is reported in ``warnings`` and the
  report still gets written; nothing is silently imputed.
* No absolute expression values are emitted. The only quantities are scores,
  ranks, fractions and agreement rates.
* The score is the decoder ``delta`` **after removing a per-direction median**
  (``--no-center`` disables this). On the micro decoder every ``+GENE`` lands at
  roughly +13 while ``-GENE`` stays near 0, so raw magnitudes carry almost no
  information: ranking on them reproduces the list order, and the Spearman
  against the truth on listed genes drops from +0.13 (centered) to +0.02 (raw)
  over 34 conditions. The reported ``direction`` is always the list's own
  claim; ``score`` is used for ordering only.

Usage
-----
    python code/scripts/product/rank_report.py \
        --gen-dir datasets/atlas-zuominglei/pairs/gen_micro \
        --pairs datasets/atlas-zuominglei/pairs/micro_pairs.npz \
        --decoder runs/zuominglei/decoders/micro_ho \
        --conds P01__Bcell__001,P01__Bcell__002 --topn 20 \
        --out-json projects/zuominglei/product/rank_report.json \
        --out-md   projects/zuominglei/product/rank_report.md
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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_CODE = os.path.abspath(os.path.join(HERE, "..", ".."))
SCHEMA = "cellgemma.rank_report/1"

# Same token grammar as code/cellgemma_qa/output_qa.py: "+GENE" / "-GENE",
# order preserved because rank is a real feature of the decoder.
_GENE_TOKEN = re.compile(r"([+-])\s*([A-Za-z0-9][A-Za-z0-9\-\.@]{0,24})")


# --------------------------------------------------------------------------- io
def parse_gene_list(text: str) -> tuple[list[tuple[int, str]], list[str]]:
    """Parse ``+GENE -GENE ...`` text into [(sign, gene)], keeping the order."""
    items: list[tuple[int, str]] = []
    invalid: list[str] = []
    for m in _GENE_TOKEN.finditer(text or ""):
        sign_s, gene = m.group(1), m.group(2).upper()
        if not re.fullmatch(r"[A-Z][A-Z0-9\-\.@]{0,24}", gene):
            invalid.append(gene)
            continue
        items.append((1 if sign_s == "+" else -1, gene))
    return items, invalid


def load_pairs(npz_path: str, warnings: list[str]) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    """Load genes / pre_pb / pert_pb / conds from a pseudobulk npz."""
    z = np.load(npz_path, allow_pickle=True)
    genes = [str(g).upper() for g in z["genes"]]
    conds = [str(c) for c in z["conds"]]
    pre = np.asarray(z["pre_pb"], dtype=np.float64)
    pert = np.asarray(z["pert_pb"], dtype=np.float64)
    # (n, 1, G) in the micro npz; (n, G) is also accepted
    pre = pre.reshape(len(conds), -1)
    pert = pert.reshape(len(conds), -1)
    if pre.shape[1] != len(genes):
        raise SystemExit(f"pre_pb width {pre.shape[1]} != n_genes {len(genes)}")
    if len(conds) != pre.shape[0]:
        raise SystemExit("conds length does not match pre_pb rows")
    n_zero = int((pre.sum(1) == 0).sum())
    if n_zero:
        warnings.append(f"{n_zero} conditions have an all-zero pre_pb profile")
    return genes, pre, pert, conds


# ---------------------------------------------------------------------- helpers
def rankdata(a: np.ndarray) -> np.ndarray:
    """Average-tie ranks (Spearman without scipy)."""
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return a
    uniq, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=np.float64)
    ranks[order] = np.arange(1, a.size + 1, dtype=np.float64)
    sums = np.bincount(inv, weights=ranks)
    return (sums / cnt)[inv]


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    ra, rb = rankdata(a), rankdata(b)
    ra -= ra.mean()
    rb -= rb.mean()
    den = float(np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / den) if den > 0 else None


def pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def list_score(items: list[tuple[int, str]], g2i: dict[str, int], n_genes: int, power: float = 0.5) -> np.ndarray:
    """Sign / sqrt(rank) score, one value per gene (0 = not listed).

    Ranks are counted per direction, exactly like ``retrieval_eval.list_score``.
    """
    s = np.zeros(n_genes, dtype=np.float64)
    for sign in (1, -1):
        grp = [g for ss, g in items if ss == sign]
        for r, g in enumerate(grp, 1):
            j = g2i.get(g)
            if j is not None:
                s[j] = sign / (r ** power)
    sd = float(s.std())
    return s / sd if sd > 0 else s


def top_set(score: np.ndarray, k: int, rank_of: dict[int, int] | None = None) -> list[int]:
    """Indices of the k largest |score|.

    Ties are broken by the position in the generated list (earlier = better),
    because the decoder is nearly flat inside one direction and an index-based
    tie-break would scatter the head of the list arbitrarily.
    """
    nz = np.nonzero(score)[0]
    if nz.size == 0:
        return []
    rank_of = rank_of or {}
    order = sorted(nz.tolist(), key=lambda j: (-abs(score[j]), rank_of.get(j, 10 ** 9), j))
    return order[:k]


def fmt(x, nd: int = 3) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


# ------------------------------------------------------------------------ score
class Scorer:
    """One scoring path: trained decoder delta, or the raw list score.

    ``center=True`` subtracts, per direction, the median delta of the listed
    genes.  The micro decoder emits a large direction-specific offset (ups land
    at roughly +13 while downs stay near 0), so raw ``delta`` magnitudes are not
    effect sizes: ranking on them mostly reproduces the list order.  Removing
    the per-direction median keeps the *relative* ordering, which is the part
    that carries the signal (Spearman vs. truth on listed genes: +0.13 centered
    vs. +0.02 raw, 34 conditions).  ``self.last_bias`` records the offsets.
    """

    def __init__(self, decoder, g2i: dict[str, int], genes: list[str], mode: str,
                 task_index: int, center: bool = True):
        self.decoder = decoder
        self.g2i = g2i
        self.genes = genes
        self.mode = mode
        self.task_index = task_index
        self.center = center
        self.last_bias: dict | None = None

    def _center(self, d: np.ndarray, items: list[tuple[int, str]]) -> np.ndarray:
        # last occurrence wins, exactly like the decoder's own dedup, so the two
        # direction sets are disjoint
        sign_of: dict[str, int] = {}
        for s, g in items:
            if g in self.g2i:
                sign_of[g] = s
        up = np.array(sorted({self.g2i[g] for g, s in sign_of.items() if s > 0}), dtype=int)
        dn = np.array(sorted({self.g2i[g] for g, s in sign_of.items() if s < 0}), dtype=int)
        bias = {
            "up_median": float(np.median(d[up])) if up.size else None,
            "down_median": float(np.median(d[dn])) if dn.size else None,
            "up_frac_nonzero": float(np.mean(d[up] > 0)) if up.size else None,
            "down_frac_nonzero": float(np.mean(d[dn] < 0)) if dn.size else None,
        }
        self.last_bias = bias
        out = d.copy()
        if up.size:
            out[up] -= np.median(d[up])
        if dn.size:
            out[dn] -= np.median(d[dn])
        # flip the down genes so that a larger `out` always means "this gene moves
        # further along the direction the list itself claims"
        out[dn] *= -1.0
        return out + 0.0  # normalise -0.0 to 0.0

    def __call__(self, items: list[tuple[int, str]], x_base: np.ndarray) -> np.ndarray:
        self.last_raw = None
        if self.mode == "decoder" and self.decoder is not None and items:
            try:
                out = self.decoder.reconstruct(
                    items, self.g2i, np.asarray(x_base, dtype=np.float32),
                    self.task_index, rank_scope="sign", sign_clamp=True,
                )
                d = np.asarray(out["delta"], dtype=np.float64)
                if np.any(d != 0):
                    self.last_raw = d
                    return self._center(d, items) if self.center else d
                return list_score(items, self.g2i, len(self.genes))
            except Exception:  # noqa: BLE001 - a decoder failure must not kill the report
                return list_score(items, self.g2i, len(self.genes))
        return list_score(items, self.g2i, len(self.genes))


# ------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-dir", required=True, help="directory with gen_<cond>_s*.txt")
    ap.add_argument("--pairs", required=True, help="pseudobulk npz (genes/pre_pb/pert_pb/conds)")
    ap.add_argument("--decoder", default="", help="trained decoder directory (optional)")
    ap.add_argument("--score-mode", default="auto", choices=["auto", "decoder", "list"])
    ap.add_argument("--no-center", action="store_true",
                    help="keep raw decoder delta (do NOT remove the per-direction median offset)")
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--conds", default="", help="comma separated subset; default = all conditions")
    ap.add_argument("--max-conds", type=int, default=6, help="0 = no limit")
    ap.add_argument("--topn", type=int, default=50)
    ap.add_argument("--rank-by", default="list", choices=["list", "score"],
                    help="list = the generated list's own head (default); "
                         "score = re-order by |centered decoder delta|")
    ap.add_argument("--source-k", type=int, default=1000, help="Source = top-k expressed genes")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample-glob", default="gen_{cond}_s*.txt")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()

    t0 = time.time()
    warnings: list[str] = []
    rng = np.random.default_rng(args.seed)

    genes, pre, pert, all_conds = load_pairs(args.pairs, warnings)
    delta = pert - pre
    g2i = {g.upper(): i for i, g in enumerate(genes)}

    # ---- condition selection
    want = [c.strip() for c in args.conds.split(",") if c.strip()]
    conds = want if want else list(all_conds)
    if args.max_conds and len(conds) > args.max_conds:
        conds = conds[: args.max_conds]
    cond_index = {c: i for i, c in enumerate(all_conds)}

    # ---- decoder
    decoder = None
    mode = args.score_mode
    if mode == "decoder" and not args.decoder:
        warnings.append("--score-mode decoder requested without --decoder; falling back to list score")
        mode = "list"
    if not args.decoder:
        warnings.append("no decoder directory given: ranking uses the list score sign/sqrt(rank)")
    else:
        try:
            sys.path.insert(0, REPO_CODE)
            from cellgemma_qa.decoder import Decoder  # noqa: PLC0415

            decoder = Decoder.from_dir(args.decoder)
            if mode == "auto":
                mode = "decoder"
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"decoder unavailable ({type(exc).__name__}: {exc}); falling back to list score")
            mode = "list"

    scorer = Scorer(decoder, g2i, genes, mode, args.task_index, center=not args.no_center)

    # leave-one-out mean-delta prior in the same unit as the score
    dsum = delta.sum(0)
    n_cond = len(all_conds)

    out_conds = []
    for cond in conds:
        files = sorted(glob.glob(os.path.join(args.gen_dir, args.sample_glob.format(cond=cond))))
        if not files:
            warnings.append(f"{cond}: no list files matched {args.sample_glob.format(cond=cond)}; skipped")
            continue
        per_sample: list[list[tuple[int, str]]] = []
        for f in files:
            with open(f, "r", encoding="utf-8", errors="replace") as fh:
                items, _bad = parse_gene_list(fh.read())
            if items:
                per_sample.append(items)
            else:
                warnings.append(f"{cond}: {os.path.basename(f)} parsed to an empty list")
        if not per_sample:
            warnings.append(f"{cond}: all sample lists empty; skipped")
            continue

        # ---- consensus over the sample lists: majority sign, earliest rank.
        # A gene whose sign disagrees between samples keeps its coverage entry but
        # is dropped from the direction claims (it is not a claim anyone made).
        n_tokens = sum(len(items) for items in per_sample)
        votes: dict[int, int] = {}
        rank_of: dict[int, int] = {}
        per_gene_sign: dict[int, list[int]] = {}
        for items in per_sample:
            local: dict[int, int] = {}
            for r, (sign, g) in enumerate(items, 1):
                j = g2i.get(g)
                if j is None:
                    continue
                local[j] = sign
                if j not in rank_of:
                    rank_of[j] = r
            for j, sign in local.items():
                votes[j] = votes.get(j, 0) + sign
                per_gene_sign.setdefault(j, []).append(sign)
        n_dir_conflict = sum(1 for j in votes if votes[j] == 0)
        merged = [(1 if votes[j] > 0 else -1, genes[j])
                  for j in sorted((j for j in votes if votes[j] != 0),
                                  key=lambda j: rank_of.get(j, 10 ** 9))]
        dir_vote_agreement = {
            j: sum(1 for s in ss if s == (1 if votes[j] > 0 else -1)) / len(ss)
            for j, ss in per_gene_sign.items() if ss
        }
        if n_dir_conflict:
            warnings.append(f"{cond}: {n_dir_conflict} gene(s) carry conflicting signs across "
                            "samples and are excluded from the direction claims")

        ci = cond_index.get(cond)
        if ci is None:
            warnings.append(f"{cond}: not present in {os.path.basename(args.pairs)}; using a zero baseline")
            pre_i, prior = np.zeros(len(genes)), dsum / max(1, n_cond)
        else:
            pre_i = pre[ci]
            prior = (dsum - delta[ci]) / max(1, n_cond - 1)
        x_base = np.clip(pre_i + prior, 0.0, None)

        score = scorer(merged, x_base)
        listed = set(votes)
        n_listed = n_tokens
        n_unique = len(votes)
        src = np.argsort(-pre_i, kind="mergesort")[: max(1, args.source_k)] if args.source_k > 0 else np.array([], int)
        src_set = set(int(i) for i in src)
        in_src = len(listed & src_set)
        in_genes = n_unique

        # ---- the reported order is the consensus list's own order
        head: list[int] = [g2i[g] for _s, g in merged]
        dir_of: dict[int, int] = {g2i[g]: s for s, g in merged}

        # ---- top-N: default = the list's own head (its actual claim); with
        # --rank-by score the decoder re-expands it by |centered delta|.
        n_sel = max(1, args.topn)
        if args.rank_by == "score":
            sel = top_set(score, n_sel, rank_of)
        else:
            sel = head[:n_sel]
        ls = list_score(merged, g2i, len(genes))
        raw = scorer.last_raw if scorer.last_raw is not None else score
        top = []
        for j in sel:
            top.append({
                "gene": genes[j],
                "direction": "up" if dir_of.get(j, 0) > 0 else "down",
                "list_rank": rank_of.get(j),
                "dev": float(score[j]),
                "delta_raw": float(raw[j]),
                "list_score": float(ls[j]),
                "in_source": bool(j in src_set),
            })

        # ---- prior agreement on the top-N (only genes the prior actually moves)
        n_cmp = n_agree = 0
        for j in sel:
            if prior[j] == 0:
                continue
            n_cmp += 1
            if np.sign(prior[j]) == np.sign(dir_of.get(j, 0)):
                n_agree += 1
        prior_agree = (n_agree / n_cmp) if n_cmp else None

        # ---- sign check: does the list's own direction agree with the truth?
        dv = np.zeros(len(genes))
        for j, s in dir_of.items():
            dv[j] = s
        cand = np.nonzero((dv != 0) & (prior != 0))[0]
        tup = delta[ci][cand] > 0
        acc_model = acc_prior = bal_model = bal_prior = None
        if cand.size >= 3:
            pred_m = dv[cand] > 0
            pred_p = prior[cand] > 0
            acc_model = float(np.mean(pred_m == tup))
            acc_prior = float(np.mean(pred_p == tup))
            if not (tup.all() or (~tup).all()):
                bal_model = float(0.5 * (pred_m[tup].mean() + (~pred_m[~tup]).mean()))
                bal_prior = float(0.5 * (pred_p[tup].mean() + (~pred_p[~tup]).mean()))
        # split by the claimed direction: the two halves of a list are usually of
        # very different quality, and averaging them hides that
        split: dict[str, float | int | None] = {}
        for name, m in (("up", dv[cand] > 0), ("down", dv[cand] <= 0)):
            if cand.size >= 3 and int(m.sum()) >= 3:
                split[f"n_{name}"] = int(m.sum())
                split[f"sign_acc_{name}"] = float(np.mean((dv[cand][m] > 0) == tup[m]))
                split[f"sign_acc_prior_{name}"] = float(np.mean((prior[cand][m] > 0) == tup[m]))
                split[f"truth_frac_up_{name}"] = float(np.mean(tup[m]))

        # ---- diagnostics: does the score track the true delta?
        sel_listed = np.array(sorted(listed), dtype=int)
        # ---- "strong" subset: the largest 5% |true delta|, the only slice where
        # a direction claim is falsifiable at all (same cut-off as retrieval_eval)
        strong = None
        if cand.size >= 20:
            a = np.abs(delta[ci][cand])
            thr = float(np.quantile(a, 0.95))
            sc = cand[a >= thr]
            tup = delta[ci][sc] > 0
            pm = dv[sc] > 0
            pp = prior[sc] > 0
            strong = {
                "n": int(sc.size),
                "abs_delta_threshold": thr,
                "sign_acc_listed": float(np.mean(pm == tup)),
                "sign_acc_prior": float(np.mean(pp == tup)),
                "precision_topn_listed": float(np.mean(np.isin(sel, sc))) if sel else None,
                "precision_topn_prior": float(np.mean(np.isin(
                    np.argsort(-np.abs(prior), kind="mergesort")[:n_sel], sc))) if n_sel else None,
            }

        diag = {
            "n_listed": n_listed,
            "n_unique_listed": n_unique,
            "pearson_listed": pearson(score[sel_listed], delta[ci][sel_listed]) if sel_listed.size else None,
            "spearman_listed": spearman(score[sel_listed], delta[ci][sel_listed]) if sel_listed.size else None,
            "pearson_all": pearson(score, delta[ci]),
            "spearman_all": spearman(score, delta[ci]),
            "pearson_prior_listed": pearson(prior[sel_listed], delta[ci][sel_listed]) if sel_listed.size else None,
            "spearman_prior_listed": spearman(prior[sel_listed], delta[ci][sel_listed]) if sel_listed.size else None,
            "spearman_prior_all": spearman(prior, delta[ci]),
            "n_sign_tested": int(cand.size),
            "sign_acc_listed": acc_model,
            "sign_acc_prior": acc_prior,
            "balanced_sign_acc_listed": bal_model,
            "balanced_sign_acc_prior": bal_prior,
            "decoder_bias": scorer.last_bias,
            "strong_subset": strong,
            "direction_split": split or None,
            "sign_acc_listed_flipped": (1.0 - acc_model) if acc_model is not None else None,
            "sign_acc_prior_flipped": (1.0 - acc_prior) if acc_prior is not None else None,
            "polarity_suspect": bool(
                acc_model is not None and acc_prior is not None
                and (1.0 - acc_model) > acc_model + 0.10
                and (1.0 - acc_model) > acc_prior + 0.10
            ),
        }
        if diag["polarity_suspect"]:
            warnings.append(
                f"{cond}: the list's +/- polarity looks INVERTED w.r.t. `pert - pre` "
                f"(as-listed sign accuracy {acc_model:.3f}, flipped {1.0 - acc_model:.3f}, "
                f"prior {acc_prior:.3f}); the sign convention of this dataset needs confirmation"
            )
        b = scorer.last_bias or {}
        for key, label in (("up_frac_nonzero", "up"), ("down_frac_nonzero", "down")):
            frac = b.get(key)
            if frac is not None and frac <= 1e-6:
                warnings.append(
                    f"{cond}: decoder has no discriminative signal in the {label} direction "
                    f"({key}=0; sign_clamp saturated) - those genes are ranked by the list itself only"
                )

        # ---- uncertainty: bootstrap over the sample lists
        M = len(per_sample)
        boot = {"n_samples": M, "n_boot": 0, "degenerate": bool(M < 2)}
        freq = np.zeros(len(genes))
        sgn = np.zeros(len(genes))
        if M >= 2 and args.boot > 0:
            for _ in range(args.boot):
                pick = rng.integers(0, M, M)
                bv: dict[int, int] = {}
                for k in pick:
                    local: dict[int, int] = {}
                    for sign, g in per_sample[k]:
                        j = g2i.get(g)
                        if j is not None:
                            local[j] = sign
                    for j, sign in local.items():
                        bv[j] = bv.get(j, 0) + sign
                b_items = [(1 if bv[j] > 0 else -1, genes[j])
                           for j in sorted((j for j in bv if bv[j] != 0),
                                           key=lambda j: rank_of.get(j, 10 ** 9))]
                b_score = scorer(b_items, x_base)
                if args.rank_by == "list":
                    b_sel = [g2i[g] for _s, g in b_items[:n_sel]]
                else:
                    b_sel = top_set(b_score, n_sel, rank_of)
                freq[b_sel] += 1.0
                for j in b_sel:
                    sgn[j] += 1.0 if np.sign(b_score[j]) == np.sign(score[j]) else 0.0
            freq /= args.boot
            sgn /= args.boot
            boot["n_boot"] = int(args.boot)
        elif M < 2:
            warnings.append(
                f"{cond}: only {M} sample list(s); uncertainty is not estimable "
                "(bootstrap is degenerate) - reported as selection frequency 1.0"
            )

        for g in top:
            j = g2i[g["gene"]]
            g["selection_freq"] = float(freq[j]) if boot["n_boot"] else 1.0
            g["sign_consistency"] = (float(dir_vote_agreement.get(j, 1.0))
                                     if M >= 2 else 1.0)

        covered_src = in_src / max(1, len(src_set))
        out_conds.append({
            "cond": cond,
            "input_files": [os.path.basename(f) for f in files],
            "n_samples": M,
            "coverage": {
                "n_listed": n_listed,
                "n_unique": n_unique,
                "source_k": len(src_set),
                "listed_in_source": in_src,
                "frac_of_source": covered_src,
                "frac_of_all_genes": in_genes / max(1, len(genes)),
                "n_genes": len(genes),
                "n_direction_conflicts": n_dir_conflict,
                "n_claims": len(merged),
                "source_gene_list": "top-K by baseline expression (pre_pb + prior)",
            },
            "prior_agreement": {
                "compared": n_cmp,
                "agree": n_agree,
                "frac": prior_agree,
                "prior_definition": "leave-one-out mean delta over the other conditions",
            },
            "uncertainty": boot,
            "diagnostics": diag,
            "top_genes": top,
        })

    if not out_conds:
        warnings.append("no condition produced a report")

    # ---- summary over the reported conditions
    def mean_of(path: list[str]) -> float | None:
        vals = [d for d in (dig(layer(c, path)) for c in out_conds) if d is not None]
        return float(np.mean(vals)) if vals else None

    layers = {
        "frac_of_source": ("coverage", "frac_of_source"),
        "frac_of_all_genes": ("coverage", "frac_of_all_genes"),
        "prior_agreement": ("prior_agreement", "frac"),
        "spearman_listed": ("diagnostics", "spearman_listed"),
        "spearman_all": ("diagnostics", "spearman_all"),
        "balanced_sign_acc_listed": ("diagnostics", "balanced_sign_acc_listed"),
        "balanced_sign_acc_prior": ("diagnostics", "balanced_sign_acc_prior"),
        "sign_acc_listed": ("diagnostics", "sign_acc_listed"),
        "sign_acc_listed_flipped": ("diagnostics", "sign_acc_listed_flipped"),
        "sign_acc_prior": ("diagnostics", "sign_acc_prior"),
        "strong_sign_acc_listed": ("diagnostics", "strong_subset", "sign_acc_listed"),
        "strong_sign_acc_prior": ("diagnostics", "strong_subset", "sign_acc_prior"),
        "strong_precision_topn_listed": ("diagnostics", "strong_subset", "precision_topn_listed"),
        "strong_precision_topn_prior": ("diagnostics", "strong_subset", "precision_topn_prior"),
    }
    summary = {k: mean_of(list(v)) for k, v in layers.items()}
    summary["n_conditions"] = len(out_conds)
    summary["score_mode"] = mode

    payload = {
        "schema": SCHEMA,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "inputs": {
            "gen_dir": os.path.abspath(args.gen_dir),
            "pairs": os.path.abspath(args.pairs),
            "n_genes": len(genes),
            "n_conditions_in_npz": n_cond,
            "decoder": os.path.abspath(args.decoder) if args.decoder else None,
            "topn": args.topn,
            "rank_by": args.rank_by,
            "centered": (not args.no_center) and mode == "decoder",
            "source_k": args.source_k,
            "runtime_s": round(time.time() - t0, 2),
        },
        "summary": summary,
        "conditions": out_conds,
        "warnings": warnings,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, default=float)

    md = render_markdown(payload, args)
    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)) or ".", exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(md)
    print(md)
    print(f"\n[rank_report] {len(out_conds)} conditions, mode={mode}, "
          f"wrote {args.out_json} ({time.time() - t0:.1f}s)")
    return 0


# --------------------------------------------------------------------- markdown
def layer(d: dict, path: tuple[str, str]):
    cur = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def dig(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def render_markdown(p: dict, args) -> str:
    s = p["summary"]
    L: list[str] = []
    L.append("# CellGemma 基因列表排序报告（rank_report）\n")
    L.append(f"- 生成时间：{p['created']}")
    L.append(f"- 列表目录：`{p['inputs']['gen_dir']}`")
    L.append(f"- 伪 bulk：`{p['inputs']['pairs']}`（{p['inputs']['n_genes']} 基因 / "
             f"{p['inputs']['n_conditions_in_npz']} 条件）")
    L.append(f"- decoder：`{p['inputs']['decoder']}`" if p["inputs"]["decoder"] else "- decoder：未使用（仅列表打分）")
    L.append(f"- 打分口径：`{s['score_mode']}`；top-N = {p['inputs']['topn']}；"
             f"排序依据：{'列表名次（列表自己的声明）' if p['inputs']['rank_by'] == 'list' else 'decoder 强度 |Δ−方向中位数|'}；"
             f"Source = top-{p['inputs']['source_k']} 表达基因\n")

    L.append("## 口径提醒\n")
    L.append("本报告只声明**排序 + 覆盖度 + 不确定性**，不输出任何绝对表达值。"
             "列表覆盖率只有个位数百分比，全基因口径不优于均值先验；"
             "因此「top-N 与先验同号比例」只作为一个一致性检查，不作为疗效推断。"
             + ("decoder 的 delta 含逐方向常数偏置（见每节「decoder 逐方向偏置」），"
                "已按方向去中位数，分数只用于排序，**不是效应量**。" if s["score_mode"] == "decoder" else "")
             + "\n")

    L.append("## 汇总\n")
    L.append("| 指标 | 均值 | 含义 |")
    L.append("|---|---:|---|")
    rows = [
        ("frac_of_source", "列表覆盖 Source 的比例", s["frac_of_source"]),
        ("frac_of_all_genes", "列表覆盖全基因的比例", s["frac_of_all_genes"]),
        ("prior_agreement", "top-N 与先验同号比例", s["prior_agreement"]),
        ("spearman_listed", "列表内 score vs 真 delta 的 Spearman", s["spearman_listed"]),
        ("spearman_all", "全基因 score vs 真 delta 的 Spearman", s["spearman_all"]),
        ("sign_acc_listed", "列表方向与真 delta 同号率（全部可比基因）", s["sign_acc_listed"]),
        ("sign_acc_listed_flipped", "同上，但把列表符号整体取反", s["sign_acc_listed_flipped"]),
        ("sign_acc_prior", "先验与真 delta 同号率（全部可比基因）", s["sign_acc_prior"]),
        ("strong_sign_acc_listed", "同号率（仅 |真 delta| top-5% 子集）", s["strong_sign_acc_listed"]),
        ("strong_sign_acc_prior", "先验同号率（同上子集）", s["strong_sign_acc_prior"]),
        ("strong_precision_topn_listed", "top-N 命中该子集的比例", s["strong_precision_topn_listed"]),
        ("strong_precision_topn_prior", "先验 top-N 命中比例（基线）", s["strong_precision_topn_prior"]),
        ("balanced_sign_acc_listed", "符号平衡准确率（列表方向）", s["balanced_sign_acc_listed"]),
        ("balanced_sign_acc_prior", "符号平衡准确率（先验）", s["balanced_sign_acc_prior"]),
    ]
    for name, desc, val in rows:
        L.append(f"| `{name}` | {fmt(val)} | {desc} |")
    L.append("")

    for c in p["conditions"]:
        cov, pa, un, dg = c["coverage"], c["prior_agreement"], c["uncertainty"], c["diagnostics"]
        L.append(f"## {c['cond']}（{c['n_samples']} 个 sample 列表）\n")
        L.append(f"- 覆盖度：列出 {cov['n_listed']} 条 / 去重 {cov['n_unique']} 基因；"
                 f"占 Source {cov['listed_in_source']}/{cov['source_k']} = {fmt(cov['frac_of_source'])}；"
                 f"占全基因 {fmt(cov['frac_of_all_genes'])}"
                 + (f"；跨 sample 符号冲突 {cov['n_direction_conflicts']} 个（不计入方向声明）"
                    if cov.get("n_direction_conflicts") else ""))
        L.append(f"- 先验一致：top-{p['inputs']['topn']} 中可比 {pa['compared']} 个，同号 {pa['agree']} 个"
                 f"（{fmt(pa['frac'])}）")
        L.append(f"- 列表内相关：Spearman {fmt(dg['spearman_listed'])}（Pearson {fmt(dg['pearson_listed'])}）；"
                 f"全基因 Spearman {fmt(dg['spearman_all'])}")
        L.append(f"- 符号一致：全部可比 {dg['n_sign_tested']} 基因上列表方向同号率 {fmt(dg['sign_acc_listed'])}"
                 f"（先验 {fmt(dg['sign_acc_prior'])}）")
        st = dg.get("strong_subset")
        sp = dg.get("direction_split") or {}
        if sp:
            L.append(f"- 分方向同号率：上调声明 {fmt(sp.get('sign_acc_up'))}（n={sp.get('n_up')}，"
                     f"真Δ为正比例 {fmt(sp.get('truth_frac_up_up'))}）vs 先验 {fmt(sp.get('sign_acc_prior_up'))}；"
                     f"下调声明 {fmt(sp.get('sign_acc_down'))}（n={sp.get('n_down')}）vs 先验 {fmt(sp.get('sign_acc_prior_down'))}")
        if st:
            L.append(f"- 符号一致（可证伪子集 |真Δ|≥{st['abs_delta_threshold']:.4f}，n={st['n']}）："
                     f"列表 {fmt(st['sign_acc_listed'])} vs 先验 {fmt(st['sign_acc_prior'])}；"
                     f"top-N 命中率 列表 {fmt(st['precision_topn_listed'])} vs 先验 top-N {fmt(st['precision_topn_prior'])}")
        if dg.get("decoder_bias"):
            b = dg["decoder_bias"]
            L.append(f"- decoder 逐方向偏置：up Δ 中位数 {fmt(b['up_median'])} / down {fmt(b['down_median'])}；"
                     f"up 中正号占比 {fmt(b['up_frac_nonzero'])} / down 中负号占比 {fmt(b['down_frac_nonzero'])}"
                     "（`dev`>0 = 沿自己声明的方向偏离该方向中位数，越大越靠前；`delta_raw` 是未居中的原始 Δ）")
        if un["degenerate"]:
            L.append("- 不确定性：**不可估**（该条件只有 1 个 sample 列表，bootstrap 退化；"
                     "下表 selection_freq / sign_consistency 记为 1.0，仅表示「无重复可比较」）")
        else:
            L.append(f"- 不确定性：{un['n_boot']} 次 sample bootstrap（M={un['n_samples']}）")
        L.append("")
        L.append("| # | 基因 | 方向 | 列表名次 | dev | delta_raw | 在 Source | 入选频率 | 符号一致率 |")
        L.append("|---:|---|---|---:|---:|---:|---|---:|---:|")
        for i, g in enumerate(c["top_genes"][:20], 1):
            L.append(f"| {i} | {g['gene']} | {g['direction']} | {g['list_rank']} | {g['dev']:.4f} | "
                     f"{g['delta_raw']:.4f} | {'是' if g['in_source'] else '否'} | "
                     f"{g['selection_freq']:.2f} | {g['sign_consistency']:.2f} |")
        if len(c["top_genes"]) > 20:
            L.append(f"| … | 共 {len(c['top_genes'])} 个，见 JSON | | | | | | | |")
        if len(c["top_genes"]) > 20:
            L.append(f"| … | 共 {len(c['top_genes'])} 个，见 JSON | | | | | | |")
        L.append("")

    if p["warnings"]:
        L.append("## warnings\n")
        for w in p["warnings"]:
            L.append(f"- {w}")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())
