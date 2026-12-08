"""Build a SYNTHETIC generation directory that mimics external_gen.py output.

Purpose: exercise external_eval.py end-to-end on CPU before the GPU is free, so
that the only unknown left is the model's real token stream. Signs are assigned
semi-realistically (first 60% up, rest down, order shuffled) -- this is NOT a
result, only a plumbing test. Files are named exactly like external_gen.py's
`gen_<safe(sample)>_s<k>.txt` and use the same one-token-per-line syntax.
"""
from __future__ import annotations

import json
import os
import random
import re


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", name)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N prompt records (0 = all)")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    recs = [json.loads(line) for line in open(args.prompts, encoding="utf-8") if line.strip()]
    if args.limit:
        recs = recs[:args.limit]
    rng = random.Random(args.seed)
    n_written = 0
    for rec in recs:
        genes = [str(g).upper() for g in rec.get("source_genes", [])]
        if not genes:
            continue
        cut = int(len(genes) * 0.6)
        toks = [("+" if i < cut else "-") + g for i, g in enumerate(genes)]
        rng.shuffle(toks)
        for s in range(args.samples):
            path = os.path.join(args.out, f"gen_{safe(rec['sample'])}_s{s}.txt")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(toks) + "\n")
            n_written += 1
    print(f"[external_synth_gen] {n_written} synthetic files -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
