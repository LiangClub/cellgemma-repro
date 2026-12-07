"""Generate signed gene lists for every condition in a paired pseudobulk npz.

Used for the subcluster (Anno) experiment, where the condition names are
``<patient>__<subcluster>`` and the prompt Source is that condition's pre-treatment
profile.  Writes ``gen_<cond>_s<i>.txt`` in the flat format ``train_decoder.py`` reads.

Run inside the container::

    python code/scripts/gen_pairs_bulk.py --pairs data/curated/zuominglei_anno_pairs.npz \
        --out projects/zuominglei/gen_anno --samples 1 --max-new-tokens 1024 --batch 4
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cellgemma_qa import prompt as P  # noqa: E402
from scripts.infer import generate_batch, load_model, load_tokenizer  # noqa: E402

DRUG = "chemotherapy + tislelizumab"
CELL_LINE = ("Patient-derived tumor tissue; pre-treatment single-cell RNA-seq; "
             "standard clinical dose of chemotherapy plus tislelizumab.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="model/weights")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--k-source", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    z = np.load(args.pairs, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    x_ctrl = np.asarray(z["x_ctrl"], float)
    conds = [str(c) for c in z["conds"]]
    print(f"[gen] {len(conds)} conditions x {args.samples} samples", flush=True)

    t0 = time.time()
    tok = load_tokenizer(args.model)
    model = load_model(args.model, "auto")
    print(f"[gen] model ready in {time.time()-t0:.0f}s", flush=True)

    prompts = []
    for i in range(len(conds)):
        txt = P.build_drug_text(DRUG, None, None, None, "patient tissue", CELL_LINE)
        prompts.append(P.wrap_turns(P.build_prompt(txt, genes, x_ctrl[:, i],
                                                   prior_expr=None, regime="unconditioned",
                                                   k_source=args.k_source)))

    for k0 in range(0, len(conds), args.batch):
        chunk = prompts[k0:k0 + args.batch]
        outs = generate_batch(tok, model, chunk, args.samples, args.max_new_tokens, args.seed + k0)
        for j, cond in enumerate(conds[k0:k0 + args.batch]):
            for s in range(args.samples):
                path = os.path.join(args.out, f"gen_{cond}_s{s}.txt")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(outs[j * args.samples + s])
        done = min(k0 + args.batch, len(conds))
        if done % 20 < args.batch:
            print(f"[gen] {done}/{len(conds)} {time.time()-t0:.0f}s", flush=True)
    print(f"[gen] done in {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
