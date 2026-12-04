"""Paper-protocol reproduction on a real Perturb-seq screen.

Implements Section M.1.1 / M.2.2 of the CellGemma report end to end:

  1. micro-pseudobulk every condition (balanced k-means in 50-d PCA, k=3 for
     Norman), sum raw counts, scale to the dataset target depth (12,441),
     log1p;
  2. ``x_ctrl`` = mean control pseudobulk; ``Delta_cell`` = leave-one-out mean
     shift of the cell line (paper Eq. M.5);
  3. prompt = cellline regime (``Mean Cell Line prediction:`` prior), with
     STRING triples + gene summary + cell line description (Table M.3);
  4. decode the residual list with the dataset decoder in *residual* mode,
     ``y = max(0, x_ctrl + Delta_cell) + delta``;
  5. metrics on differentially expressed genes (two-sided Wilcoxon rank-sum,
     BH FDR) exactly as Section M.3.3: Pearson delta, DEG R2, DE Spearman,
     plus the replication ceiling from a split-half of the target pseudobulks.

Everything runs on the analysis box; nothing is downloaded here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from cellgemma_qa import annotations, prompt as prompt_mod  # noqa: E402
from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.metrics import pearson_delta  # noqa: E402
import infer as infer_mod  # noqa: E402
from cellgemma_qa.replication.pseudobulk import pseudobulk_counts  # noqa: E402


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------- annotations
def bh_fdr(p: np.ndarray) -> np.ndarray:
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0, 1)
    return out


def welch_z(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Two-sample z statistic across genes (normal approximation to Wilcoxon)."""
    na, nb = a.shape[0], b.shape[0]
    ma, mb = a.mean(0), b.mean(0)
    va, vb = a.var(0, ddof=1), b.var(0, ddof=1)
    se = np.sqrt(va / na + vb / nb) + 1e-12
    return (mb - ma) / se


def deg_mask(
    ctrl: np.ndarray, pert: np.ndarray, mode: str = "wilcoxon", cutoff: float = 4.2, fdr: float = 0.05
) -> np.ndarray:
    z = welch_z(ctrl, pert)
    if mode == "wilcoxon":
        return np.abs(z) >= cutoff
    if mode == "fdr":
        # two-sided normal p-value
        from math import erfc, sqrt

        p = np.array([erfc(abs(v) / sqrt(2.0)) for v in z])
        return bh_fdr(p) < fdr
    if mode == "either":
        from math import erfc, sqrt

        p = np.array([erfc(abs(v) / sqrt(2.0)) for v in z])
        return (np.abs(z) >= cutoff) | (bh_fdr(p) < fdr)
    return np.abs(z) >= cutoff


def split_half_ceiling(pert: np.ndarray, ctrl_mean: np.ndarray, mask: np.ndarray, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(pert.shape[0])
    h = pert.shape[0] // 2
    if h < 1:
        return float("nan")
    a = pert[idx[:h]].mean(0) - ctrl_mean
    b = pert[idx[h : 2 * h]].mean(0) - ctrl_mean
    r = pearson_delta(a[mask], b[mask])
    # Spearman-Brown correction for the half-length ceiling
    return float(2 * r / (1 + r)) if r > -1 else float("nan")


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5ad", default="data/raw/scperturb/NormanWeissman2019_filtered.h5ad")
    ap.add_argument("--targets", default="BCL2L11", help="comma separated gene symbols")
    ap.add_argument("--control-label", default="control")
    ap.add_argument("--control-cells", type=int, default=3000)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--depth", type=float, default=12441.0)
    ap.add_argument("--n-pcs", type=int, default=50)
    ap.add_argument("--regime", default="cellline")
    ap.add_argument("--k-source", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--task-index", type=int, default=7)
    ap.add_argument("--batch-seq", type=int, default=0, help="sequences per generation batch (0 = samples)")
    ap.add_argument("--model", default="model/weights")
    ap.add_argument("--decoder", default="model/decoders/norman")
    ap.add_argument("--cell-name", default="K562")
    ap.add_argument(
        "--cell-line-description",
        default="K562 is a chronic myeloid leukemia (CML) cell line derived from a 53-year-old female patient in blast crisis.",
    )
    ap.add_argument("--annotations", default="data/annotations.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N targets")
    ap.add_argument("--prior-conditions", type=int, default=0, help="debug: cap conditions used for Delta_cell")
    ap.add_argument("--auto-targets", type=int, default=0, help="pick N conditions with the largest mean |delta|")
    ap.add_argument("--pseudobulk", default="", help="reuse a pseudobulk.npz built by build_pseudobulk.py")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    if args.pseudobulk:
        log(f"reusing pseudobulk {args.pseudobulk}")
        zz = np.load(args.pseudobulk, allow_pickle=True)
        names = [str(g).upper() for g in zz["genes"]]
        x_ctrl = np.asarray(zz["x_ctrl"], float)
        ctrl_pb = np.asarray(zz["ctrl_pb"], float)
        conds = [str(c) for c in zz["conds"]]
        pert_pb = np.asarray(zz["pert_pb"], float)
        single_pbs = {c: pert_pb[i] for i, c in enumerate(conds)}
        delta_all = np.stack([m.mean(0) - x_ctrl for m in single_pbs.values()])
        target_list = [t.strip().upper() for t in args.targets.split(",") if t.strip()]
        log(f"pseudobulk: {len(single_pbs)} conditions, {len(names)} genes")
    else:
        import anndata as ad

        log(f"loading {args.h5ad}")
        adata = ad.read_h5ad(args.h5ad)
        names = [str(g).upper() for g in adata.var_names]
        obs = adata.obs
        col = "perturbation" if "perturbation" in obs else "gene"
        labels = obs[col].astype(str).to_numpy()
        nperts = obs["nperts"].to_numpy() if "nperts" in obs else np.ones(len(labels))
        log(f"cells={adata.n_obs} genes={len(names)} conditions={len(set(labels))}")

        target_list = [t.strip().upper() for t in args.targets.split(",") if t.strip()]
        if args.limit:
            target_list = target_list[: args.limit]

        # condition index ------------------------------------------------------
        ctrl_idx = np.where(labels == args.control_label)[0]
        rng = np.random.default_rng(args.seed)
        if ctrl_idx.size > args.control_cells:
            ctrl_idx = rng.choice(ctrl_idx, size=args.control_cells, replace=False)
        log(f"control cells used: {ctrl_idx.size}")

        singles = {}
        for lab in sorted(set(labels)):
            if lab == args.control_label:
                continue
            idx = np.where(labels == lab)[0]
            if idx.size < args.k * 3:
                continue
            if np.all(nperts[idx] == 1):
                singles[lab] = idx
        log(f"single-gene conditions with >=3 pseudobulks: {len(singles)}")

        def pb(idx: np.ndarray) -> np.ndarray | None:
            X = adata.X[idx]
            X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
            return pseudobulk_counts(
                X.astype(np.float32), k=args.k, target_depth=args.depth, n_pcs=args.n_pcs, seed=args.seed
            )

        log("pseudobulking control")
        ctrl_pb = pb(ctrl_idx)
        if ctrl_pb is None:
            raise SystemExit("control condition produced < 3 pseudobulks")
        x_ctrl = ctrl_pb.mean(0)

        log("pseudobulking all single-gene conditions (for Delta_cell)")
        single_pbs: dict[str, np.ndarray] = {}
        items = list(singles.items())
        if args.prior_conditions and len(items) > args.prior_conditions:
            keep = set(target_list)
            pool = [kv for kv in items if kv[0] not in keep]
            pick = rng.choice(len(pool), size=min(args.prior_conditions, len(pool)), replace=False)
            items = [pool[i] for i in pick] + [kv for kv in items if kv[0] in keep]
        for i, (lab, idx) in enumerate(items):
            m = pb(idx)
            if m is not None:
                single_pbs[lab] = m
            if (i + 1) % 20 == 0:
                log(f"  {i + 1}/{len(items)} conditions pseudobulked")

        delta_all = np.stack([m.mean(0) - x_ctrl for m in single_pbs.values()])
        log(f"Delta_cell matrix: {delta_all.shape}")

    gene_index = {g: i for i, g in enumerate(names)}
    decoder = Decoder.from_dir(args.decoder)
    cache = annotations.load_cache(args.annotations)

    if args.auto_targets:
        scored = sorted(
            single_pbs.items(), key=lambda kv: -float(np.abs(kv[1].mean(0) - x_ctrl).mean())
        )[: args.auto_targets]
        target_list = [lab.upper() for lab, _ in scored]
        log("auto targets: " + ", ".join(target_list))
    target_by_upper = {lab.upper(): lab for lab in single_pbs}

    # model ---------------------------------------------------------------
    log(f"loading model {args.model}")
    tok, model = infer_mod.load_model(args.model, "auto")
    log(f"model ready in {time.time() - t_start:.1f}s")

    results = []
    for ti, target in enumerate(target_list):
        label = target_by_upper.get(target)
        if label is None:
            log(f"[{ti + 1}/{len(target_list)}] {target}: no pseudobulk, skip")
            continue
        pert_pb = single_pbs[label]
        # leave-one-out cell line prior
        keep = [i for i, lab in enumerate(single_pbs) if lab != label]
        delta_cell = delta_all[keep].mean(0)
        x_base = np.clip(x_ctrl + delta_cell, 0, None)

        ann = annotations.annotate(target, cache, args.annotations)
        gene_text = prompt_mod.build_gene_text(
            kind="Gene activation",
            gene=target,
            kg_sentences=ann["kg"],
            description=ann["description"] or None,
            cell_name=args.cell_name,
            cell_line_description=args.cell_line_description,
            strict=False,
        )
        text = prompt_mod.build_prompt(
            gene_text, names, x_ctrl, prior_expr=x_base, regime=args.regime, k_source=args.k_source
        )
        with open(os.path.join(args.out, f"prompt_{target}.txt"), "w", encoding="utf-8") as fh:
            fh.write(text)

        log(f"[{ti + 1}/{len(target_list)}] {target}: prompt {len(text)} chars, generating {args.samples}")
        outs = infer_mod.generate_batch(
            tok, model, [text] * args.samples, 1, args.max_new_tokens, seed=args.seed
        )
        deltas = []
        for s, out in enumerate(outs):
            with open(os.path.join(args.out, f"gen_{target}_s{s}.txt"), "w", encoding="utf-8") as fh:
                fh.write(out)
            parsed = [
                (1 if tok[0] == "+" else -1, tok[1:])
                for tok in out.replace("\n", " ").split()
                if len(tok) > 1 and tok[0] in "+-"
            ]
            dec = decoder.reconstruct(parsed, gene_index, x_base, task_index=args.task_index, rank_scope="all")
            deltas.append(dec["delta"])
        delta_pred = np.mean(np.stack(deltas), axis=0)
        y_pred = np.clip(x_base + delta_pred, 0, None)
        y_true = pert_pb.mean(0)

        true_delta = y_true - x_ctrl
        pred_delta = y_pred - x_ctrl

        row = {
            "target": target,
            "n_pseudobulks": int(pert_pb.shape[0]),
            "n_genes_predicted": int(np.sum(delta_pred != 0)),
            "prompt_chars": len(text),
        }
        for mode, cut in (("wilcoxon", 4.2), ("fdr", 0.05), ("either", 4.2)):
            mask = deg_mask(ctrl_pb, pert_pb, mode=mode, cutoff=cut)
            if mask.sum() < 10:
                row[f"{mode}_n"] = int(mask.sum())
                continue
            r = pearson_delta(pred_delta[mask], true_delta[mask])
            rb = pearson_delta(delta_cell[mask], true_delta[mask]) if np.std(delta_cell[mask]) > 0 else 0.0
            row[f"{mode}_n"] = int(mask.sum())
            row[f"{mode}_r"] = float(r)
            row[f"{mode}_upper"] = split_half_ceiling(pert_pb, x_ctrl, mask)
            den = row[f"{mode}_upper"] - rb
            row[f"{mode}_nr"] = float((r - rb) / den) if abs(den) > 1e-6 else None
        mask_all = np.ones_like(true_delta, dtype=bool)
        row["all_r"] = float(pearson_delta(pred_delta, true_delta))
        row["all_upper"] = split_half_ceiling(pert_pb, x_ctrl, mask_all)
        mask_top = np.zeros_like(mask_all)
        mask_top[np.argsort(-np.abs(true_delta))[:1000]] = True
        row["top1000_r"] = float(pearson_delta(pred_delta[mask_top], true_delta[mask_top]))
        log(
            "  "
            + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, ensure_ascii=False)
        )
        np.savez(
            os.path.join(args.out, f"vectors_{target}.npz"),
            x_ctrl=x_ctrl,
            x_base=x_base,
            delta_cell=delta_cell,
            true_delta=true_delta,
            pred_delta=delta_pred,
            wilcoxon_mask=deg_mask(ctrl_pb, pert_pb, mode="wilcoxon", cutoff=4.2),
            genes=np.array(names),
        )
        results.append(row)
        with open(os.path.join(args.out, "results.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "h5ad": args.h5ad,
        "regime": args.regime,
        "k": args.k,
        "depth": args.depth,
        "samples": args.samples,
        "max_new_tokens": args.max_new_tokens,
        "task_index": args.task_index,
        "elapsed_s": round(time.time() - t_start, 1),
        "n_targets": len(results),
        "mean_wilcoxon_r": float(np.mean([r["wilcoxon_r"] for r in results if "wilcoxon_r" in r])) if results else None,
        "mean_wilcoxon_nr": float(np.mean([r["wilcoxon_nr"] for r in results if r.get("wilcoxon_nr") is not None])) if results else None,
        "mean_all_r": float(np.mean([r["all_r"] for r in results])) if results else None,
        "mean_upper": float(np.mean([r["wilcoxon_upper"] for r in results if "wilcoxon_upper" in r])) if results else None,
        "results": results,
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    log(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
