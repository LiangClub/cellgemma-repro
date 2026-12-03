"""Re-decode saved generations with every task one-hot index and score them.

For a ``paper_repro.py`` output directory this answers two questions offline
(no GPU):

* which decoder task index matches the prompt regime (the paper's Table M.2
  priors map to different one-hot slots);
* whether the model's residual adds **any** signal on top of the cell-line
  prior, i.e. ``corr(pred - prior, true - prior)`` on the DEG mask.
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
from cellgemma_qa.metrics import pearson_delta  # noqa: E402


def parse_list(text: str) -> list[tuple[int, str]]:
    out = []
    for tok in text.replace("\n", " ").split():
        if len(tok) > 1 and tok[0] in "+-":
            out.append((1 if tok[0] == "+" else -1, tok[1:]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--decoder", default="weights/decoders/norman")
    ap.add_argument("--tasks", default="0,1,2,3,7")
    ap.add_argument("--rank-scope", default="all")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dec = Decoder.from_dir(args.decoder)
    tasks = [int(t) for t in args.tasks.split(",")]
    rows = []
    for vec_path in sorted(glob.glob(os.path.join(args.run, "vectors_*.npz"))):
        target = os.path.basename(vec_path)[len("vectors_") : -len(".npz")]
        z = np.load(vec_path, allow_pickle=True)
        genes = [str(g) for g in z["genes"]]
        gene_index = {g: i for i, g in enumerate(genes)}
        x_base = z["x_base"]
        delta_cell = z["delta_cell"]
        true_delta = z["true_delta"]
        mask = z["wilcoxon_mask"]
        if mask.sum() < 10:
            mask = np.abs(true_delta) > np.quantile(np.abs(true_delta), 0.95)
        gen_files = sorted(glob.glob(os.path.join(args.run, f"gen_{target}_s*.txt")))
        if not gen_files:
            continue
        per_task = {}
        for task in tasks:
            deltas = []
            for gf in gen_files:
                with open(gf, encoding="utf-8") as fh:
                    items = parse_list(fh.read())
                d = dec.reconstruct(items, gene_index, x_base, task_index=task, rank_scope=args.rank_scope)
                deltas.append(d["delta"])
            delta_pred = np.mean(np.stack(deltas), axis=0)
            pred = delta_cell + delta_pred
            r = float(pearson_delta(pred[mask], true_delta[mask]))
            resid_r = float(pearson_delta(delta_pred[mask], (true_delta - delta_cell)[mask]))
            # optimal shrink of the model part
            a = pred[mask] - delta_cell[mask]
            b = true_delta[mask] - delta_cell[mask]
            alphas = np.linspace(0, 1, 21)
            blends = [float(pearson_delta((delta_cell + al * a)[mask], true_delta[mask])) for al in alphas]
            per_task[task] = {
                "r": r,
                "residual_r": resid_r,
                "best_alpha": float(alphas[int(np.argmax(blends))]),
                "best_r": float(np.max(blends)),
                "n_listed": int(np.sum(delta_pred != 0)),
            }
        base_r = float(pearson_delta(delta_cell[mask], true_delta[mask])) if np.std(delta_cell[mask]) > 0 else 0.0
        rows.append({"target": target, "baseline_r": base_r, "tasks": per_task})
        print(
            f"{target}: baseline {base_r:+.3f} text(sign_acc {txt['sign_acc_mean']:.2f}, n {txt['n_listed_mean']:.0f}) | "
            + " ".join(f"t{t}={v['r']:+.3f}/res{v['residual_r']:+.3f}/a{v['best_alpha']:.1f}" for t, v in per_task.items()),
            flush=True,
        )

    if rows:
        for task in tasks:
            vals = [r["tasks"][task]["r"] for r in rows if task in r["tasks"]]
            res = [r["tasks"][task]["residual_r"] for r in rows if task in r["tasks"]]
            print(f"mean task {task}: r={np.mean(vals):+.4f} residual_r={np.mean(res):+.4f} (n={len(vals)})")
    out = args.out or os.path.join(args.run, "task_analysis.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"run": args.run, "rows": rows}, fh, ensure_ascii=False, indent=2, default=float)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
