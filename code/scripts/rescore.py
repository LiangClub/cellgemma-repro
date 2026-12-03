"""Re-score a finished paper_protocol run with corrected decoder settings.

The first protocol run used ``task_index=7`` (mean-global) with global ranks,
which is wrong for the ``cellline`` regime: the paper's Table M.2 maps the
cell-line prior to the first decoder slot (index 0) and ranks genes *within
each sign*.  Re-decoding the *same* generations offline is enough to fix the
score -- no GPU needed.

Usage::

    python code/scripts/rescore.py --run runs/20261203-1145-paper-norman \
        --task-index 0 --rank-scope sign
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
from cellgemma_qa.metrics import bootstrap_ci, paired_stats, pearson_delta  # noqa: E402


def parse_list(text: str) -> list[tuple[int, str]]:
    return [
        (1 if tok[0] == "+" else -1, tok[1:])
        for tok in text.replace("\n", " ").split()
        if len(tok) > 1 and tok[0] in "+-"
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--decoder", default="weights/decoders/norman")
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--rank-scope", default="sign")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dec = Decoder.from_dir(args.decoder)
    uppers = {}
    res_path = os.path.join(args.run, "results.jsonl")
    if os.path.exists(res_path):
        for line in open(res_path, encoding="utf-8"):
            row = json.loads(line)
            uppers[row["target"]] = row.get("wilcoxon_upper")

    rows = []
    for vec_path in sorted(glob.glob(os.path.join(args.run, "vectors_*.npz"))):
        target = os.path.basename(vec_path)[len("vectors_") : -len(".npz")]
        z = np.load(vec_path, allow_pickle=True)
        genes = [str(g) for g in z["genes"]]
        gi = {g: i for i, g in enumerate(genes)}
        xb, dc, td, mask = z["x_base"], z["delta_cell"], z["true_delta"], z["wilcoxon_mask"]
        gen_files = sorted(glob.glob(os.path.join(args.run, f"gen_{target}_s*.txt")))
        if not gen_files or mask.sum() < 10:
            continue
        deltas = []
        for gf in gen_files:
            with open(gf, encoding="utf-8") as fh:
                items = [(s, g) for s, g in parse_list(fh.read()) if g in gi]
            deltas.append(dec.reconstruct(items, gi, xb, task_index=args.task_index, rank_scope=args.rank_scope)["delta"])
        delta_pred = np.mean(np.stack(deltas), axis=0)
        pred = dc + delta_pred
        r = float(pearson_delta(pred[mask], td[mask]))
        rb = float(pearson_delta(dc[mask], td[mask])) if np.std(dc[mask]) > 0 else 0.0
        upper = uppers.get(target) or float("nan")
        nr = float((r - rb) / (upper - rb)) if abs(upper - rb) > 1e-6 else float("nan")
        rows.append(
            {
                "target": target,
                "n_deg": int(mask.sum()),
                "r": r,
                "base_r": rb,
                "upper": upper,
                "nr": nr,
                "model_part_r": float(pearson_delta(delta_pred[mask], (td - dc)[mask])),
            }
        )
        print(f"{target:8s} r={r:+.3f} base={rb:+.3f} upper={upper:.3f} NR={nr:+.3f} resid_r={rows[-1]['model_part_r']:+.3f}")

    if rows:
        rs = [x["r"] for x in rows]
        nrs = [x["nr"] for x in rows if np.isfinite(x["nr"])]
        print(
            f"\nmean r={np.mean(rs):+.4f} (n={len(rs)})  mean NR={np.mean(nrs):+.4f} (n={len(nrs)})"
            f"  paper Norman NR 0.49/0.55"
        )
        point, lo, hi = bootstrap_ci(np.array(rs))
        print(f"95% CI of mean r: [{lo:+.3f}, {hi:+.3f}]")
    out = args.out or os.path.join(args.run, "rescore.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "task_index": args.task_index,
                "rank_scope": args.rank_scope,
                "mean_r": float(np.mean([x["r"] for x in rows])) if rows else None,
                "mean_nr": float(np.mean([x["nr"] for x in rows if np.isfinite(x["nr"])])) if rows else None,
                "rows": rows,
            },
            fh,
            ensure_ascii=False,
            indent=2,
            default=float,
        )
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
