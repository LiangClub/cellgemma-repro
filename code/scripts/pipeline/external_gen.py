"""Generate CellGemma signed gene lists for external cohort prompts (route R1/R2 input).

Consumes ``reports/external_prompts/<cohort>/prompts.jsonl`` produced by
``code/scripts/pipeline/external_prompts.py`` and writes one flat list file per
sample in the same grammar ``gen_pairs_bulk.py`` uses::

    gen_<sample>_s0.txt        # one "+GENE" / "-GENE" token per line

Run inside the container (GPU)::

    export PYTHONPATH=/work/code
    python code/scripts/pipeline/external_gen.py --cohort gse343205 \
        --out reports/external_gen/gse343205 --samples 1 --max-new-tokens 8192 --batch 4

Design notes
------------
* Resumable: a sample whose output file already exists is skipped (same rule as
  ``gen_pairs_bulk.py``), so an interrupted run can be restarted as-is.
* ``--dry-run`` validates the prompt file, counts work and estimates cost
  without loading the model (safe to run while the GPU is busy).
* A manifest (``manifest.jsonl``) records sample -> file mapping, wall time and
  the number of parsed tokens, so the eval step never has to guess filenames.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

TOKEN_RE = re.compile(r"^[+-][A-Za-z0-9_.\-]+$")


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", name)


def count_tokens(text: str) -> int:
    n = 0
    for tok in text.replace("\n", " ").split(" "):
        if TOKEN_RE.match(tok):
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True, choices=["gse343205", "gse207422"])
    ap.add_argument("--prompts", default="", help="default reports/external_prompts/<cohort>/prompts.jsonl")
    ap.add_argument("--out", default="", help="default reports/external_gen/<cohort>")
    ap.add_argument("--model", default="model/weights")
    ap.add_argument("--adapter", default="", help="optional PEFT LoRA adapter dir")
    ap.add_argument("--samples", type=int, default=1, help="M: lists per prompt (1 = M=1 budget path)")
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N samples (smoke test)")
    ap.add_argument("--seconds-per-file", type=float, default=45.0, help="dry-run cost estimate only")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    prompts_path = args.prompts or f"reports/external_prompts/{args.cohort}/prompts.jsonl"
    out_dir = args.out or f"reports/external_gen/{args.cohort}"
    recs = [json.loads(line) for line in open(prompts_path, encoding="utf-8")]
    if args.limit:
        recs = recs[: args.limit]

    todo, done = [], []
    for r in recs:
        files = [os.path.join(out_dir, f"gen_{safe(r['sample'])}_s{s}.txt") for s in range(args.samples)]
        ok = [os.path.exists(f) for f in files]
        (done if all(ok) else todo).append(r)

    print(f"[ext-gen] cohort={args.cohort} prompts={len(recs)} samples={args.samples} "
          f"M={args.samples} done={len(done)} todo={len(todo)}", flush=True)
    est = len(todo) * args.samples * args.seconds_per_file
    print(f"[ext-gen] estimate ~{est/60:.1f} min for {len(todo)} prompts "
          f"({args.seconds_per_file:.0f} s/file)", flush=True)
    if args.dry_run:
        for r in todo[:3]:
            print(f"[ext-gen] dry sample={r['sample']} len={r['prompt_len']} sha1={r['prompt_sha1'][:12]}", flush=True)
        print("[ext-gen] dry-run only, model not loaded", flush=True)
        return 0
    if not todo:
        print("[ext-gen] nothing to do", flush=True)
        return 0

    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    from scripts import infer  # noqa: E402  (heavy import only on the real path)

    tok, model = infer.load_model(args.model, "auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
        print(f"[ext-gen] adapter merged: {args.adapter}", flush=True)
    print(f"[ext-gen] model ready in {time.time()-t0:.0f}s", flush=True)

    man_path = os.path.join(out_dir, "manifest.jsonl")
    with open(man_path, "a", encoding="utf-8") as man:
        for k0 in range(0, len(todo), args.batch):
            chunk = todo[k0:k0 + args.batch]
            outs = infer.generate_batch(tok, model, [c["prompt"] for c in chunk], args.samples,
                                        args.max_new_tokens, args.seed + k0, batch_size=len(chunk))
            for j, rec in enumerate(chunk):
                for s in range(args.samples):
                    text = outs[j * args.samples + s]
                    path = os.path.join(out_dir, f"gen_{safe(rec['sample'])}_s{s}.txt")
                    with open(path, "w", encoding="utf-8") as fh:
                        fh.write(text.replace(" ", "\n") + "\n")
                    man.write(json.dumps({
                        "sample": rec["sample"], "file": os.path.basename(path), "s": s,
                        "cohort": args.cohort, "split": rec.get("split"), "y": rec.get("y"),
                        "n_tokens": count_tokens(text), "wall_s": round(time.time() - t0, 1),
                        "sample_index": rec.get("sample_index"), "prompt_sha1": rec.get("prompt_sha1"),
                    }, ensure_ascii=False) + "\n")
                man.flush()
            done_n = min(k0 + args.batch, len(todo))
            el = time.time() - t0
            eta = el / done_n * (len(todo) - done_n)
            print(f"[ext-gen] {done_n}/{len(todo)} elapsed={el:.0f}s eta={eta:.0f}s", flush=True)
    print(f"[ext-gen] done in {time.time()-t0:.0f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
