#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测「一次喂多个 setting」的吞吐：batch=1/2/4/8 个不同 prompt 同批生成。

目的：单卡 24 GB 里权重 14.4 GB + KV 很小，真正空转的是「每步只有一个 batch」
导致的低 GPU 利用率。若并发能到 4–8 路，wall-clock 可省 3–5 倍。

在 212 容器里：
    cd /work && export USE_HUB_KERNELS=NO && \
    python -u code/scripts/bench_batch.py --prompts runs/20261202-1646-g3-norman/prompts \
        --batch 1 2 4 8 --new-tokens 256 --out runs/bench-batch.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.infer import load_model  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model/weights")
    ap.add_argument("--prompts", required=True, help="含 *.txt 的目录")
    ap.add_argument("--batch", nargs="*", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/bench-batch.json")
    args = ap.parse_args(argv)

    files = sorted(Path(args.prompts).glob("*.txt"))[: max(args.batch)]
    texts = [p.read_text(encoding="utf-8") for p in files]
    print(f"[prompts] {len(texts)} 个：{[p.stem for p in files]}")

    import torch
    tok, model = load_model(args.model, "auto")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    rows = []
    for b in args.batch:
        batch = texts[:b]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=8192)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        torch.manual_seed(args.seed)
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=args.new_tokens, do_sample=True,
                                 temperature=0.7, top_p=0.95, eos_token_id=tok.eos_token_id,
                                 pad_token_id=tok.pad_token_id)
        dt = time.time() - t0
        gen_tokens = int((out.shape[1] - enc["input_ids"].shape[1]) * b)
        tps = gen_tokens / dt if dt > 0 else 0.0
        peak = torch.cuda.max_memory_allocated() / 2**30
        rows.append({"batch": b, "seconds": round(dt, 1), "tokens": gen_tokens,
                     "tok_per_s": round(tps, 1), "peak_gib": round(peak, 2)})
        print(f"[batch {b}] {dt:6.1f}s  {gen_tokens:5d} tok  {tps:6.1f} tok/s  peak {peak:.2f} GiB")
        torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"new_tokens": args.new_tokens, "rows": rows}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"[save] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
