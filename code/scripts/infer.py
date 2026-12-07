"""G1 冒烟：CellGemma 真实推理（torch / transformers）。

这是"能跑通吗"的最小闭环，不是产品代码。它刻意把论文里每一步都显式写出来，
方便在任何一步出问题时立刻定位：

    prompt 组装 → 生成 → 解析基因列表 → decoder 解码 → 落盘 TSV

依赖：torch>=2.4, transformers>=4.50（需支持 gemma4 架构）, numpy, scipy
显存：bf16 约 16–18GB；**绝对不要用 fp16**（论文说会出 NaN）。

用法
----
    # 只组装 prompt（不需要 GPU、不需要权重）
    python scripts/infer.py --dry-run --genes-file ../data/samples/k562_source_top1000.tsv \
        --gene BAX --kg "BCL2L11 functional MCL1"

    # 真跑：10 条样本 → TSV
    python scripts/infer.py --model ../weights --decoder ../model/decoders/k562 \
        --task-index 0 --genes-file ../data/samples/k562_source_top1000.tsv --gene BAX \
        --kg "BCL2L11 functional MCL1" --cell-name K562 --samples 10 --out runs/g1_k562_bax.tsv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402
from cellgemma_qa.prompt import build_gene_text, build_prompt, wrap_turns  # noqa: E402


def read_gene_table(path: Path, k: int | None = None) -> tuple[list[str], np.ndarray]:
    """读 `gene \\t expr`，按表达降序取前 k 个（论文：top-1000 表达>0 的基因）。"""
    genes, vals = [], []
    text = Path(path).read_text(encoding="utf-8-sig")  # 吃掉 BOM
    for line in text.splitlines():
        line = line.strip().lstrip("\ufeff")
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t") if "\t" in line else line.split()
        genes.append(parts[0].upper().lstrip("\ufeff"))
        vals.append(float(parts[1]))
    order = np.argsort(-np.asarray(vals, dtype=float), kind="stable")
    genes = [genes[i] for i in order]
    vals = np.asarray(vals, dtype=float)[order]
    if k:
        genes, vals = genes[:k], vals[:k]
    return genes, vals


def load_model(model_dir: str, device_map: str = "auto"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,  # 论文：必须 bf16，fp16 会 NaN
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return tok, model


def generate(tok, model, prompt: str, n_samples: int, max_new_tokens: int, seed: int | None):
    import torch

    text = wrap_turns(prompt)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    if seed is not None:
        torch.manual_seed(seed)
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **enc,
            do_sample=True,
            temperature=0.7,
            max_new_tokens=max_new_tokens,
            num_return_sequences=n_samples,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    dt = time.time() - t0
    new_tokens = int((out.shape[1] - enc["input_ids"].shape[1]) * n_samples)
    texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return texts, dt, new_tokens


def generate_batch(tok, model, prompts: list[str], n_samples: int, max_new_tokens: int,
                   seed: int | None, batch_size: int | None = None,
                   min_new_tokens: int | None = None):
    """把多个**不同** prompt 拼成一批一起生成（左填充）。

    单卡 24 GB 里权重 14.4 GB 是常驻的，真正空转的是 batch=1 时每步太小的矩阵。
    实测同一进程内 batch 1→8 吞吐 6.5→72.2 tok/s（256 token/条）。
    返回顺序是 prompt 主序：p0 的 n 条、p1 的 n 条……
    ``batch_size`` 把长列表切成几批，避免一次性占满显存。
    """
    import torch

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    old_side = tok.padding_side
    tok.padding_side = "left"          # decoder-only 必须左填充
    texts_out: list[str] = []
    try:
        bs = batch_size or len(prompts)
        for start in range(0, len(prompts), bs):
            chunk = prompts[start:start + bs]
            texts_in = [wrap_turns(p) for p in chunk]
            enc = tok(texts_in, return_tensors="pt", padding=True, truncation=True,
                      max_length=8192, add_special_tokens=False).to(model.device)
            if seed is not None:
                torch.manual_seed(seed)
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    do_sample=True,
                    temperature=0.7,
                    max_new_tokens=max_new_tokens,
                    num_return_sequences=n_samples,
                    pad_token_id=tok.pad_token_id or tok.eos_token_id,
                    **({'min_new_tokens': min_new_tokens} if min_new_tokens else {}),
                )
            gen = out[:, enc["input_ids"].shape[1]:]
            texts_out.extend(tok.batch_decode(gen, skip_special_tokens=True))
    finally:
        tok.padding_side = old_side
    return texts_out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CellGemma G1 冒烟推理")
    ap.add_argument("--model", default="../model/weights")
    ap.add_argument("--decoder", default=None, help="decoders/<name> 目录；不给则跳过解码")
    ap.add_argument("--task-index", type=int, default=None, help="decoder 8 维 task one-hot 下标")
    ap.add_argument("--genes-file", required=True, help="两列 tsv: gene<TAB>expression")
    ap.add_argument("--k-source", type=int, default=1000)
    ap.add_argument("--kind", default="Gene knockdown", choices=["Gene knockdown", "Gene activation"])
    ap.add_argument("--gene", required=True, help="扰动基因，如 BAX")
    ap.add_argument("--kg", nargs="*", default=[], help='STRING 三元组，如 "BCL2L11 functional MCL1"')
    ap.add_argument("--cell-name", default="K562")
    ap.add_argument("--cell-line-description", default="")
    ap.add_argument("--regime", default=None,
                    choices=["unconditioned", "perturbation", "cellline", "global", "additive"],
                    help="条件化方式；不给则：有 --prior-tsv 时用 global，否则 unconditioned")
    ap.add_argument("--prior-tsv", default=None, help="先验表达 tsv；regime=unconditioned 时不使用")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true", help="只组装 prompt，不加载模型")
    ap.add_argument("--device-map", default="auto")
    args = ap.parse_args(argv)

    genes, expr = read_gene_table(Path(args.genes_file), args.k_source)
    print(f"[data] {len(genes)} 个 source 基因, 表达 {expr.min():.3f}–{expr.max():.3f}")

    if not args.kg:
        print("[warn] 没有 --kg STRING 三元组：论文明确说裸基因名会明显掉点。", file=sys.stderr)
    pert = build_gene_text(
        kind=args.kind,
        gene=args.gene,
        kg_sentences=args.kg or [f"{args.gene} interacts with {args.gene}"],
        cell_name=args.cell_name,
        cell_line_description=args.cell_line_description,
    )

    prior = None
    regime = args.regime
    if args.prior_tsv and regime != "unconditioned":
        pg, pv = read_gene_table(Path(args.prior_tsv), None)
        lookup = dict(zip(pg, pv))
        # 先验必须与 source 基因同序对齐；先验文件里没有的基因按 0 处理并计数
        prior = np.asarray([lookup.get(g, 0.0) for g in genes], dtype=np.float32)
        miss = sum(1 for g in genes if g not in lookup)
        if miss:
            print(f"[warn] 先验缺 {miss}/{len(genes)} 个 source 基因，按 0 处理", file=sys.stderr)
    elif args.prior_tsv and regime == "unconditioned":
        print("[warn] regime=unconditioned 下忽略 --prior-tsv", file=sys.stderr)

    if regime is None:
        regime = "global" if prior is not None else "unconditioned"
    if regime != "unconditioned" and prior is None:
        raise SystemExit(f"regime='{regime}' 需要 --prior-tsv；或显式指定 --regime unconditioned")

    prompt = build_prompt(pert, genes, expr, prior_expr=prior, regime=regime, k_source=args.k_source)
    print(f"[prompt] regime={regime} {len(prompt)} 字符")
    if args.dry_run:
        print("\n" + "=" * 70 + "\n" + prompt + "\n" + "=" * 70 + "\n[dry-run] 未加载模型。")
        return 0

    tok, model = load_model(args.model, args.device_map)
    import torch
    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"[model] dtype={model.dtype} params={n_params:.2f}B")
    if model.dtype != torch.bfloat16:
        print("[warn] 不是 bf16 —— 论文说 fp16 会 NaN，请改回 bfloat16。", file=sys.stderr)

    texts, dt, ntok = generate(tok, model, prompt, args.samples, args.max_new_tokens, args.seed)
    print(f"[gen] {args.samples} 条, {ntok} tokens, {dt:.1f}s, {ntok / dt:.1f} tok/s")

    decoder = None
    if args.decoder:
        if args.task_index is None:
            print("[warn] 未给 --task-index，decoder 的 task one-hot 先用 0（推断值，需按数据集核对）。",
                  file=sys.stderr)
        decoder = Decoder.from_dir(args.decoder)
        print(f"[decoder] {args.decoder}")

    base = dict(zip(genes, expr))
    x_base = np.asarray(expr, dtype=np.float32)
    gene_index = {g: i for i, g in enumerate(genes)}
    rows = []
    for i, t in enumerate(texts):
        items, dropped = parse_gene_list(t)
        print(f"  sample {i}: 解析 {len(items)} 条(+{len(dropped)} 无效), 首 3 = {[g for _, g in items[:3]]}")
        if decoder is None:
            continue
        res = decoder.reconstruct(items, gene_index, x_base, args.task_index or 0)
        delta = res["delta"]
        rows.append((i, items, res))
        hit = np.nonzero(delta)[0]
        if hit.size:
            print(f"    -> 命中 {hit.size} 基因, δ {delta[hit].min():+.3f}~{delta[hit].max():+.3f}, "
                  f"y≥0: {bool((res['y_pred'] >= -1e-6).all())}")

    if args.out and rows:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        neg = {}
        for _i, _items, res in rows:
            for idx in np.nonzero(res["delta"])[0]:
                g = genes[idx]
                sign = 1 if res["delta"][idx] > 0 else -1
                neg.setdefault(g, []).append(sign)
        with out.open("w", encoding="utf-8", newline="") as fh:
            fh.write("gene\tn_hits\tdelta_mean\tdelta_std\tsign_consistency\n")
            for g, signs in sorted(neg.items(), key=lambda kv: -len(kv[1])):
                vals = []
                for _i, _items, res in rows:
                    j = gene_index[g]
                    if res["delta"][j]:
                        vals.append(float(res["delta"][j]))
                v = np.asarray(vals) if vals else np.zeros(1)
                fh.write(f"{g}\t{len(v)}\t{v.mean():.6g}\t{v.std():.6g}\t"
                         f"{abs(np.mean(np.sign(v))):.3f}\n")
        print(f"[out] 写入 {out}（按基因聚合 {len(neg)} 个）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
