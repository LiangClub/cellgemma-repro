"""Generate signed gene lists for decoder training, without loading a decoder.

This is the missing half of ``train_decoder.py``: that script trains the tiny
residual decoder from ``gen_<condition>_s*.txt`` files, but ``paper_repro.py``
always instantiates a decoder (so it cannot be used before the decoder exists)
and defaults to a single target.  This CLI walks every condition in a
pseudobulk pack, builds the same cellline-regime prompt, and writes one file
per sample with the exact naming ``train_decoder.py`` expects::

    <out>/gen_<condition>_s0.txt
    <out>/gen_<condition>_s1.txt

Only generation is done here.  No labels, no decoder, no metrics.

Example::

    python code/scripts/gen_lists.py \
        --pseudobulk runs/pb-mine/pseudobulk.npz \
        --model weights --samples 1 --max-new-tokens 2048 \
        --k-source 700 --out runs/gen-mine
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import infer as infer_mod  # noqa: E402
from cellgemma_qa import prompt as prompt_mod  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_conditions(path: str | None) -> list[str] | None:
    """Comma list or one-per-line file; None means all conditions."""
    if not path:
        return None
    if os.path.exists(path):
        text = open(path, encoding="utf-8").read()
    else:
        text = path
    items = [x.strip() for x in text.replace("\n", ",").split(",") if x.strip()]
    return [x.upper() for x in items]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pseudobulk", required=True, help="build_pseudobulk.py 产出的 pseudobulk.npz")
    ap.add_argument("--model", default="weights", help="HF 权重目录（bf16）")
    ap.add_argument("--out", required=True, help="输出目录，写 gen_<cond>_s*.txt")
    ap.add_argument("--conditions", default=None, help="逗号列表或每行一个；默认全部条件")
    ap.add_argument("--samples", type=int, default=1, help="每个条件生成几条（decoder 训练 1 条够用）")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--k-source", type=int, default=700,
                    help="Source 基因数；4096 上下文下 700 是安全值（见手册 §3）")
    ap.add_argument("--regime", default="cellline", choices=["cellline", "unconditioned", "global"])
    ap.add_argument("--cell-name", default="K562")
    ap.add_argument("--cell-line-description", default="")
    ap.add_argument("--kind", default="Gene activation", choices=["Gene knockdown", "Gene activation"])
    ap.add_argument("--batch", type=int, default=1, help="同时生成几个 prompt（24GB 建议 1）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task-index", type=int, default=7, help="decoder 的 8 维 task one-hot 下标，仅记录")
    args = ap.parse_args()

    if args.samples < 1:
        raise SystemExit("--samples 必须 >= 1")
    if args.conditions:
        wanted = set(read_conditions(args.conditions) or [])
    else:
        wanted = None

    z = np.load(args.pseudobulk, allow_pickle=True)
    names = [str(g) for g in z["genes"]]
    x_ctrl = np.asarray(z["x_ctrl"], dtype=np.float32)
    conds = [str(c) for c in z["conds"]]
    pert_means = np.asarray(z["pert_means"], dtype=np.float32)
    if pert_means.shape != (len(conds), len(names)):
        raise SystemExit(f"pert_means 形状 {pert_means.shape} 与 ({len(conds)}, {len(names)}) 不一致")

    # 与 paper_repro 一致：留一细胞系漂移。这里 pseudobulk 只有一个细胞系，
    # 用除当前条件外所有条件的平均 delta 近似它。
    deltas = pert_means - x_ctrl[None, :]
    keep_all = np.ones(len(conds), dtype=bool)
    order = list(range(len(conds)))
    targets = [i for i in order if conds[i].upper() != "CONTROL" and (wanted is None or conds[i].upper() in wanted)]
    if not targets:
        raise SystemExit("没有匹配的条件；检查 --conditions 与 pseudobulk 的 conds")
    log(f"条件 {len(targets)}/{len(conds)}，每条件 {args.samples} 条 -> {args.out}")

    os.makedirs(args.out, exist_ok=True)
    log(f"加载模型 {args.model}")
    tok, model = infer_mod.load_model(args.model, "auto")

    written = 0
    t0 = time.time()
    for base in range(0, len(targets), max(1, args.batch)):
        block = targets[base:base + max(1, args.batch)]
        texts, labels = [], []
        for i in block:
            label = conds[i]
            keep = keep_all.copy()
            keep[i] = False
            delta_cell = deltas[keep].mean(0) if keep.any() else np.zeros_like(x_ctrl)
            x_base = np.clip(x_ctrl + delta_cell, 0, None)
            gene_text = prompt_mod.build_gene_text(
                kind=args.kind,
                gene=label.upper(),
                kg_sentences=[],
                description=None,
                cell_name=args.cell_name,
                cell_line_description=args.cell_line_description or None,
                strict=False,
            )
            text = prompt_mod.build_prompt(
                gene_text, names, x_ctrl,
                prior_expr=None if args.regime == "unconditioned" else x_base,
                regime=args.regime, k_source=args.k_source,
            )
            texts.append(text)
            labels.append(label)
        per = max(1, args.samples)
        outs = infer_mod.generate_batch(
            tok, model, texts, per, args.max_new_tokens, seed=args.seed
        )
        # generate_batch 返回 prompt 主序：p0 的 n 条、p1 的 n 条……
        for i, (label, text) in enumerate(zip(labels, texts)):
            safe = str(label).replace("/", "_").replace(" ", "_")
            with open(os.path.join(args.out, f"prompt_{safe}.txt"), "w", encoding="utf-8") as fh:
                fh.write(text)
            chunk = outs[i * per:(i + 1) * per] if isinstance(outs, list) else [outs]
            for s, one in enumerate(chunk):
                with open(os.path.join(args.out, f"gen_{safe}_s{s}.txt"), "w", encoding="utf-8") as fh:
                    fh.write(one)
                written += 1
        if (base // max(1, args.batch) + 1) % 10 == 0:
            log(f"  {base + len(block)}/{len(targets)}，已写 {written} 条，{time.time() - t0:.0f}s")

    log(f"完成：{written} 条 -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
