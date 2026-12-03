"""Offline comparison of priors vs the model, on a materialised pseudobulk matrix.

Answers one question: given the *same* generated gene lists, how strong is each
baseline once control and perturbation pseudobulks have the same number of
cells?

Metrics are delta-level Pearson on the DEG mask (two-sample z >= 4.2, the
Norman threshold in Table M.4), with the split-half ceiling corrected by
Spearman-Brown.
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


def welch_z(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na, nb = a.shape[0], b.shape[0]
    se = np.sqrt(a.var(0, ddof=1) / na + b.var(0, ddof=1) / nb) + 1e-12
    return (b.mean(0) - a.mean(0)) / se


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def split_half(pert_pb: np.ndarray, x_ctrl: np.ndarray, mask: np.ndarray) -> float:
    h = pert_pb.shape[0] // 2
    if h < 1:
        return float("nan")
    a = pert_pb[:h].mean(0) - x_ctrl
    b = pert_pb[h : 2 * h].mean(0) - x_ctrl
    r = pearson(a[mask], b[mask])
    return float(2 * r / (1 + r)) if r > -1 else float("nan")


def parse_generated(path: str) -> list[tuple[int, str]]:
    text = open(path, encoding="utf-8").read().replace("\n", " ")
    out = []
    for tok in text.split():
        if len(tok) > 1 and tok[0] in "+-":
            gene = "".join(c for c in tok[1:] if c.isalnum() or c in "-_.")
            out.append((1 if tok[0] == "+" else -1, gene.upper()))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pseudobulk", required=True)
    ap.add_argument("--run", required=True, help="run dir with gen_<target>_s*.txt")
    ap.add_argument("--decoder", default="weights/decoders/norman")
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--rank-scope", default="sign")
    ap.add_argument("--cutoff", type=float, default=4.2)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    z = np.load(args.pseudobulk, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    gene_index = {g: i for i, g in enumerate(genes)}
    x_ctrl = np.asarray(z["x_ctrl"], dtype=float)
    ctrl_pb = np.asarray(z["ctrl_pb"], dtype=float)
    conds = [str(c) for c in z["conds"]]
    pert_pb = np.asarray(z["pert_pb"], dtype=float)
    pert_means = pert_pb.mean(1)
    deltas = pert_means - x_ctrl  # (n_cond, n_genes)
    cond_index = {c.upper(): i for i, c in enumerate(conds)}
    print(f"[pb] conds={len(conds)} genes={len(genes)} control_cells={int(z['control_cells'][0])}")

    decoder = Decoder.from_dir(args.decoder)
    rows = []
    for path in sorted(glob.glob(os.path.join(args.run, "gen_*_s0.txt"))):
        target = os.path.basename(path)[4:-7].upper()
        ci = cond_index.get(target)
        if ci is None:
            print(f"[skip] {target}: not in pseudobulk matrix")
            continue
        td = deltas[ci]
        mask = np.abs(welch_z(ctrl_pb, pert_pb[ci])) >= args.cutoff
        if mask.sum() < 50:
            print(f"[skip] {target}: only {int(mask.sum())} DEG")
            continue
        loo = np.delete(deltas, ci, axis=0).mean(0)
        glob_mean = deltas.mean(0)
        x_base = np.clip(x_ctrl + loo, 0, None)
        lists = [parse_generated(p) for p in sorted(glob.glob(os.path.join(args.run, f"gen_{target}_s*.txt")))]
        decoded = [
            decoder.reconstruct(lst, gene_index, x_base, task_index=args.task_index, rank_scope=args.rank_scope)["delta"]
            for lst in lists
        ]
        delta_model = np.mean(decoded, axis=0)
        upper = split_half(pert_pb[ci], x_ctrl, mask)
        r_model = pearson((loo + delta_model)[mask], td[mask])
        r_cell = pearson(loo[mask], td[mask])
        r_shift = pearson(glob_mean[mask], td[mask])
        r_model_only = pearson(delta_model[mask], (td - loo)[mask])
        row = dict(
            target=target,
            n_deg=int(mask.sum()),
            upper=upper,
            r_model=r_model,
            r_cell=r_cell,
            r_shift=r_shift,
            r_residual=r_model_only,
            nr_cell=(r_model - r_cell) / (upper - r_cell) if upper > r_cell else None,
            nr_shift=(r_model - r_shift) / (upper - r_shift) if upper > r_shift else None,
            signs=int(sum(s for lst in lists for s, _ in lst)),
            n_listed=float(np.mean([len(lst) for lst in lists])),
        )
        rows.append(row)
        print(
            "[{target}] deg={n_deg} upper={upper:.3f} r_model={r_model:+.3f} r_cell={r_cell:+.3f} "
            "r_shift={r_shift:+.3f} r_resid={r_residual:+.3f}".format(
                **{k: (0.0 if v is None else v) for k, v in row.items()}
            )
        )

    if rows:
        def m(key):
            vals = [r[key] for r in rows if r[key] is not None]
            return float(np.mean(vals)) if vals else float("nan")

        summary = {
            "n_targets": len(rows),
            "mean_upper": m("upper"),
            "mean_r_model": m("r_model"),
            "mean_r_cell": m("r_cell"),
            "mean_r_shift": m("r_shift"),
            "mean_r_residual": m("r_residual"),
            "mean_nr_cell": m("nr_cell"),
            "mean_nr_shift": m("nr_shift"),
            "beats_cell": int(sum(1 for r in rows if r["r_model"] > r["r_cell"])),
            "beats_shift": int(sum(1 for r in rows if r["r_model"] > r["r_shift"])),
            "rows": rows,
        }
        print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, ensure_ascii=False, indent=2)
            print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
