"""Decode every generated list with each task one-hot and sweep one shrinkage alpha.

Works directly from ``vectors_*.npz`` (true_delta / delta_cell / genes) plus the
raw ``gen_*.txt`` files, so it can be re-run on any dataset without rebuilding
pseudobulks or touching the run directory.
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
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--tasks", default="0,1,2,3,6,7")
    ap.add_argument("--alphas", default="0,0.02,0.05,0.1,0.2,0.4,0.8,1.0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dec = Decoder.from_dir(args.decoder)
    tasks = [int(t) for t in args.tasks.split(",")]
    alphas = [float(a) for a in args.alphas.split(",")]
    results = {}
    for task in tasks:
        rows = []
        for vec_path in sorted(glob.glob(os.path.join(args.run, "vectors_*.npz"))):
            name = os.path.basename(vec_path)[8:-4]
            z = np.load(vec_path, allow_pickle=True)
            genes = [str(g) for g in z["genes"]]
            index = {g: i for i, g in enumerate(genes)}
            true = np.asarray(z["true_delta"], float)
            prior = np.asarray(z["delta_cell"], float)
            mask = np.asarray(z["wilcoxon_mask"], bool) if "wilcoxon_mask" in z else np.ones(len(genes), bool)
            gen = [p for p in sorted(glob.glob(os.path.join(args.run, f"gen_{name}_s*.txt")))]
            if not gen:
                continue
            acc = np.zeros(len(genes))
            for path in gen:
                lst, _bad = parse_gene_list(open(path, encoding="utf-8").read())
                out = dec.reconstruct(lst, index, x_base=prior, task_index=task, rank_scope="sign")
                acc += np.asarray(out["delta"], float)
            delta = acc / len(gen)
            row = dict(target=name, n_listed=len(lst))
            for al in alphas:
                pred = prior + al * delta
                row[f"a{al}"] = float(pearson_delta(pred[mask], true[mask]))
            row["r_prior"] = float(pearson_delta(prior[mask], true[mask]))
            rows.append(row)
        if not rows:
            continue
        mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("target", "n_listed")}
        best = max((al for al in alphas), key=lambda al: mean[f"a{al}"])
        results[task] = dict(rows=rows, mean=mean, best_alpha=best, best_r=mean[f"a{best}"])
        print(f"task {task}: prior {mean['r_prior']:+.3f} " + "  ".join(f"a{al}={mean[f'a{al}']:+.3f}" for al in alphas)
              + f"  best a={best} r={mean[f'a{best}']:+.3f}")

    if results:
        top = max(results, key=lambda t: results[t]["best_r"])
        print(f"best task {top} r={results[top]['best_r']:+.3f} at alpha={results[top]['best_alpha']}")
    if args.out:
        json.dump(results, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
        print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
