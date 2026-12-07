"""Generate signed gene lists for K562 (Replogle) conditions, for decoder pre-training.

Reads the pseudobulk npz, builds one prompt per condition (Source = cohort control
profile, top-1000 genes), generates ``-samples`` lists with the model and writes
``gen_<cond>_s<i>.txt`` in the flat format ``train_decoder.py`` expects.

Run inside the container::

    python code/scripts/gen_k562_bulk.py --pb projects/reproduction/runs/20261203-1730-pb-k562/pseudobulk.npz \
        --out projects/reproduction/k562_gen --n 200 --samples 1 --max-new-tokens 1024
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cellgemma_qa import prompt as P  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="model/weights")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--min-abs-delta", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    z = np.load(args.pb, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    x_ctrl = np.asarray(z["x_ctrl"], float)
    conds = [str(c) for c in z["conds"]]
    deltas = np.asarray(z["pert_pb"], float).mean(1) - x_ctrl
    strength = np.abs(deltas).mean(1)
    order = np.argsort(-strength)
    pick = [int(i) for i in order if strength[i] >= args.min_abs_delta][: args.n]
    prompts = []
    for ci in pick:
        txt = P.build_gene_text("Gene knockdown", conds[ci], (f"{conds[ci]} functional ACTB",),
                                "CRISPRi knockdown in K562", "K562", "")
        prompts.append(P.wrap_turns(P.build_prompt(txt, genes, x_ctrl, None,
                                                   regime="unconditioned", k_source=1000)))
    print(f"[gen] {len(prompts)} conditions, max_new_tokens={args.max_new_tokens}", flush=True)

    from scripts import infer  # repo scripts package

    tok, model = infer.load_model(args.model, "auto")
    t0 = time.time()
    for b in range(0, len(prompts), args.batch):
        chunk = prompts[b : b + args.batch]
        outs = infer.generate_batch(tok, model, chunk, args.samples, args.max_new_tokens, args.seed)
        for k, cond_i in enumerate(pick[b : b + args.batch]):
            for j in range(args.samples):
                text = outs[k * args.samples + j]
                with open(os.path.join(args.out, f"gen_{conds[cond_i]}_s{j}.txt"), "w", encoding="utf-8") as f:
                    f.write(text.replace(" ", "\n") + "\n")
        done = min(len(prompts), b + args.batch)
        print(f"[gen] {done}/{len(prompts)} {time.time()-t0:.0f}s", flush=True)
    print("done", args.out)
    return 0


PREAMBLE_GLOBAL = (
    "Using the details below, predict the gene expression changes in the single-cell sample, "
    "as represented by the cell sentence in 'Source:', following treatment with the specified "
    "perturbation."
)

if __name__ == "__main__":
    sys.exit(main())
