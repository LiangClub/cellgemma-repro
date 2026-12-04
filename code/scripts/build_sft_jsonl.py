#!/usr/bin/env python
"""Build CellGemma SFT jsonl from an h5ad (one row = one perturbation condition).

Schema expected in ``adata.obs`` (rename with the CLI flags):

    condition      unique condition id, e.g. "K562_DMSO_0.1uM"
    perturbation   gene symbol or drug name
    pert_type      gene | drug | cytokine | control
    cell_line      cell line name
    prompt_block   OPTIONAL pre-built perturbation paragraph (paper Table M.1)
    smiles / concentration / pert_description / cell_line_description / kg
                   OPTIONAL, used when prompt_block is absent

The script writes one jsonl row per condition::

    {"prompt": "<bos><|turn>user\\n...<turn|>\\n<|turn>model\\n",
     "target": "+A +B -C", "split": "train", ...}

Only the target segment is trained (the label mask is built in train_lora.py).
Run ``python code/scripts/build_sft_jsonl.py --help`` for all options.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np
import scipy.sparse as sp
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cellgemma_qa.prompt import build_prompt, check_prompt_contract, wrap_turns  # noqa: E402

EPS = 1e-12


def log_norm(X: sp.spmatrix, target_sum: float = 1e4) -> sp.csr_matrix:
    """Library-size normalise + log1p, keeping the matrix sparse."""
    X = X.tocsr().astype(np.float64)
    lib = np.asarray(X.sum(axis=1)).ravel()
    X = sp.diags(target_sum / np.maximum(lib, 1.0)) @ X
    X.data = np.log1p(X.data)
    return X.tocsr()


def mean_var(X: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(X.mean(axis=0)).ravel()
    sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
    return mean, np.maximum(sq - mean * mean, 0.0)


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaN-safe)."""
    p = np.asarray(p, dtype=np.float64)
    ok = np.isfinite(p)
    out = np.ones_like(p)
    q = p[ok]
    if q.size == 0:
        return out
    order = np.argsort(q)
    ranked = q[order] * q.size / np.arange(1, q.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty_like(q)
    adj[order] = np.clip(ranked, 0.0, 1.0)
    out[ok] = adj
    return out


def welch_p(mt: np.ndarray, vt: np.ndarray, nt: int, mc: np.ndarray, vc: np.ndarray, nc: int) -> np.ndarray:
    se2 = vt / max(nt, 1) + vc / max(nc, 1)
    se2 = np.maximum(se2, EPS)
    t = (mt - mc) / np.sqrt(se2)
    df_num = se2 * se2
    df_den = (vt / max(nt, 1)) ** 2 / max(nt - 1, 1) + (vc / max(nc, 1)) ** 2 / max(nc - 1, 1)
    df = np.maximum(df_num / np.maximum(df_den, EPS), 1.0)
    return 2.0 * stats.t.sf(np.abs(t), df)


def split_of(pert: str, val_frac: float, test_frac: float, salt: str) -> str:
    h = hashlib.sha1(f"{salt}:{pert}".encode("utf-8")).hexdigest()
    u = int(h[:8], 16) / 0xFFFFFFFF
    if u < test_frac:
        return "test"
    if u < test_frac + val_frac:
        return "val"
    return "train"


def row_get(obs, idx: int, col: str, default=""):
    if col not in obs.columns:
        return default
    v = obs.iloc[idx][col]
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return default
    return v


def make_block(obs, idx: int, args) -> str:
    block = row_get(obs, idx, args.prompt_block_col, "")
    if str(block).strip():
        return str(block).strip()
    pert = str(row_get(obs, idx, args.pert_col, "")).strip()
    ptype = str(row_get(obs, idx, args.pert_type_col, "")).strip().lower()
    cell = str(row_get(obs, idx, args.cell_line_col, "")).strip()
    lines: list[str] = []
    if ptype == "gene" or ptype == "cytokine":
        kind = str(row_get(obs, idx, "pert_kind", "Gene knockdown"))
        lines.append(f"{kind}: {pert}")
        kg = row_get(obs, idx, "kg", "")
        if isinstance(kg, str) and kg.strip():
            lines.extend([s.strip() for s in kg.splitlines() if s.strip()])
        desc = row_get(obs, idx, "pert_description", "")
        if str(desc).strip():
            lines.append(f"Gene description: {str(desc).strip()}")
    elif ptype == "drug":
        conc = str(row_get(obs, idx, "concentration", "")).strip()
        if not conc:
            raise ValueError(
                f"condition {row_get(obs, idx, args.condition_col)!r}: drug concentration is empty; "
                "the prompt contract requires a value with a unit (e.g. '0.5 uM'). "
                "Fill obs.concentration or provide obs.prompt_block."
            )
        smiles = str(row_get(obs, idx, "smiles", "")).strip()
        lines.append(f"Drug name: {pert}")
        if smiles:
            lines.append(f"Drug SMILES: {smiles}")
        lines.append(f"Concentration: {conc}")
        desc = row_get(obs, idx, "pert_description", "")
        if str(desc).strip():
            lines.append(f"Drug description: {str(desc).strip()}")
    else:
        lines.append(f"Perturbation: {pert}")
    if cell:
        lines.append(f"Cell name: {cell}")
        cdesc = row_get(obs, idx, "cell_line_description", "")
        if str(cdesc).strip():
            lines.append(f"Cell line description: {str(cdesc).strip()}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--condition-col", default="condition")
    ap.add_argument("--pert-col", default="perturbation")
    ap.add_argument("--pert-type-col", default="pert_type")
    ap.add_argument("--cell-line-col", default="cell_line")
    ap.add_argument("--prompt-block-col", default="prompt_block")
    ap.add_argument("--control-labels", default="control,DMSO,NT,unperturbed")
    ap.add_argument("--k-source", type=int, default=700, help="top-k Source genes (1000 is official; 700 fits 4096)")
    ap.add_argument("--max-target", type=int, default=300, help="total signed genes in the target")
    ap.add_argument("--min-target", type=int, default=5)
    ap.add_argument("--min-cells", type=int, default=10)
    ap.add_argument("--min-logfc", type=float, default=0.25)
    ap.add_argument("--padj", type=float, default=0.05)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--holdout-cell-lines", default="", help="comma separated; forced into test")
    ap.add_argument("--seed", type=int, default=42, help="split salt")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N conditions")
    args = ap.parse_args()

    import anndata as ad

    adata = ad.read_h5ad(args.h5ad, backed="r")
    obs = adata.obs
    for col in (args.condition_col, args.pert_col, args.pert_type_col):
        if col not in obs.columns:
            raise SystemExit(f"obs.{col} not found; pass the matching --*-col flag")
    gene_col = "gene_symbol" if "gene_symbol" in adata.var.columns else None
    raw_genes = adata.var[gene_col] if gene_col else adata.var_names
    genes = [str(g).upper() for g in raw_genes]
    if len(set(genes)) != len(genes):
        raise SystemExit("adata gene names have duplicates after upper-casing")

    conds = obs[args.condition_col].astype(str).values
    ptypes = obs[args.pert_type_col].astype(str).str.lower().values
    cells = obs[args.cell_line_col].astype(str).values if args.cell_line_col in obs.columns else np.array(["unknown"] * obs.shape[0])
    control_labels = {s.strip().lower() for s in args.control_labels.split(",") if s.strip()}
    perts = obs[args.pert_col].astype(str).values
    is_ctrl = np.array(
        [(ptypes[i] == "control") or (perts[i].strip().lower() in control_labels) for i in range(obs.shape[0])]
    )

    unique_conds = [c for c in dict.fromkeys(conds) if c not in control_labels]
    if args.limit:
        unique_conds = unique_conds[: args.limit]
    holdout = {s.strip() for s in args.holdout_cell_lines.split(",") if s.strip()}

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    stats_counter: Counter = Counter()
    skipped: list[dict] = []
    rows: list[dict] = []

    for ci, cond in enumerate(unique_conds):
        idx_t = np.where(conds == cond)[0]
        if idx_t.size < args.min_cells:
            skipped.append({"condition": cond, "reason": f"treated cells {idx_t.size} < {args.min_cells}"})
            continue
        cell_line = cells[idx_t[0]]
        idx_c = np.where(is_ctrl & (cells == cell_line))[0]
        if idx_c.size < args.min_cells:
            skipped.append({"condition": cond, "reason": f"control cells {idx_c.size} < {args.min_cells}"})
            continue

        Xt = log_norm(adata[idx_t].X)
        Xc = log_norm(adata[idx_c].X)
        mt, vt = mean_var(Xt)
        mc, vc = mean_var(Xc)
        delta = mt - mc
        p = welch_p(mt, vt, idx_t.size, mc, vc, idx_c.size)
        padj = bh_fdr(p)

        expressed = (mt > 0) | (mc > 0)
        up = np.where(expressed & (padj < args.padj) & (delta >= args.min_logfc))[0]
        dn = np.where(expressed & (padj < args.padj) & (delta <= -args.min_logfc))[0]
        up = up[np.argsort(delta[up])[::-1]][: args.max_target // 2]
        dn = dn[np.argsort(delta[dn])][: args.max_target // 2]
        n_up, n_down = len(up), len(dn)
        if n_up + n_down < args.min_target:
            skipped.append({"condition": cond, "reason": f"target genes {n_up + n_down} < {args.min_target}"})
            continue

        target = " ".join([f"+{genes[i]}" for i in up] + [f"-{genes[i]}" for i in dn])
        block = make_block(obs, int(idx_t[0]), args)
        prompt = build_prompt(block, genes, mc, prior_expr=None, regime="unconditioned", k_source=args.k_source)
        problems = check_prompt_contract(prompt, regime="unconditioned")
        if problems:
            skipped.append({"condition": cond, "reason": "prompt contract: " + "; ".join(problems)})
            continue
        wrapped = wrap_turns(prompt)
        if not wrapped.startswith("<bos><|turn>user\n") or not wrapped.endswith("<|turn>model\n"):
            raise AssertionError("turn template drift")

        pert = str(perts[idx_t[0]])
        split = "test" if cell_line in holdout else split_of(pert, args.val_frac, args.test_frac, str(args.seed))
        stats_counter[split] += 1
        stats_counter[f"{split}_up"] += n_up
        stats_counter[f"{split}_down"] += n_down
        rows.append(
            {
                "id": f"{cond}",
                "condition": cond,
                "cell_line": cell_line,
                "perturbation": pert,
                "pert_type": str(ptypes[idx_t[0]]),
                "split": split,
                "prompt": wrapped,
                "target": target,
                "n_up": n_up,
                "n_down": n_down,
                "k_source": args.k_source,
                "regime": "unconditioned",
                "token_est": 231 + 4 * args.k_source + 3 * (n_up + n_down) + 2,
            }
        )

    rows.sort(key=lambda r: (r["split"], r["condition"]))
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "h5ad": os.path.abspath(args.h5ad),
        "out": os.path.abspath(args.out),
        "n_rows": len(rows),
        "splits": {k: v for k, v in stats_counter.items() if not k.endswith(("_up", "_down"))},
        "mean_up": round(stats_counter["train_up"] / max(stats_counter["train"], 1), 1),
        "mean_down": round(stats_counter["train_down"] / max(stats_counter["train"], 1), 1),
        "skipped": skipped,
        "args": vars(args),
    }
    with open(os.path.splitext(args.out)[0] + ".summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in ("n_rows", "splits")}, ensure_ascii=False))
    print(f"wrote {args.out}")
    if skipped:
        print(f"skipped {len(skipped)} conditions (see .summary.json)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
