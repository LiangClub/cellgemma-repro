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
from scripts import infer  # noqa: E402

DRUG = "chemotherapy + tislelizumab"
CELL_LINE = ("Patient-derived tumor tissue; pre-treatment single-cell RNA-seq; "
             "standard clinical dose of chemotherapy plus tislelizumab.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="model/weights")
    ap.add_argument("--adapter", default="", help="optional PEFT LoRA adapter dir")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--k-source", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N conditions (testing)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    z = np.load(args.pairs, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    x_ctrl = np.asarray(z["x_ctrl"], float)
    conds = [str(c) for c in z["conds"]]
    if "pre_pb" in z.files:
        profiles = np.asarray(z["pre_pb"], float)[:, 0, :]      # per-condition pre-treatment mean
    else:
        profiles = np.tile(x_ctrl[None, :], (len(conds), 1))
    if args.limit:
        conds, profiles = conds[: args.limit], profiles[: args.limit]
    print(f"[gen] {len(conds)} conditions x {args.samples} samples", flush=True)

    t0 = time.time()
    tok, model = infer.load_model(args.model, "auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
        print("[gen] adapter merged:", args.adapter, flush=True)
    print(f"[gen] model ready in {time.time()-t0:.0f}s", flush=True)

    todo = [i for i, c in enumerate(conds)
            if not all(os.path.exists(os.path.join(args.out, f"gen_{c}_s{j}.txt")) for j in range(args.samples))]
    print(f"[gen] {len(todo)} of {len(conds)} conditions still missing", flush=True)
    prompts, keep = [], []
    for i in todo:
        txt = P.build_drug_text(DRUG, None, "clinical standard dose", None, "patient tissue", CELL_LINE)
        prompts.append(P.build_prompt(txt, genes, profiles[i],
                                      prior_expr=None, regime="unconditioned",
                                      k_source=args.k_source))
        keep.append(i)

    for k0 in range(0, len(prompts), args.batch):
        chunk = prompts[k0:k0 + args.batch]
        outs = infer.generate_batch(tok, model, chunk, args.samples, args.max_new_tokens, args.seed + k0, batch_size=len(chunk))
        for j, ci in enumerate(keep[k0:k0 + args.batch]):
            cond = conds[ci]
            for s in range(args.samples):
                path = os.path.join(args.out, f"gen_{cond}_s{s}.txt")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(outs[j * args.samples + s].replace(" ", "\n") + "\n")
        done = min(k0 + args.batch, len(prompts))
        if done % 20 < args.batch:
            print(f"[gen] {done}/{len(prompts)} {time.time()-t0:.0f}s", flush=True)
    print(f"[gen] done in {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
