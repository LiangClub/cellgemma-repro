"""G1 吞吐基准：max_new_tokens × samples 网格，落 JSON + markdown 表。

设计原则
--------
1. **模型只加载一次**，网格内复用；加载耗时与显存单独记账。
2. 每次测量前 `empty_cache + reset_peak_memory_stats`，测的是"这一次生成"的峰值，
   不是累积值；峰值同时记 allocated 与 reserved。
3. 截断判定不靠"长度 == max_new_tokens"猜，而是逐行找 eos：没找到 eos 才算撞上限。
4. 每个配置的输出文本都落盘，便于离线用 `cellgemma_qa.output_qa` 复算。
5. OOM 不让脚本整体挂掉：该配置记 status=OOM，继续下一档。

用法（容器内，$W=/work）
------------------------
    python code/scripts/bench.py \
        --model /work/weights --decoder /work/model/decoders/k562 \
        --genes-file /work/runs/<ts>-g1/data/k562_source.tsv \
        --vocab-file /work/runs/<ts>-g1/data/k562_vocab.txt \
        --gene BCL2L11 --kind "Gene knockdown" --regime global \
        --prior-tsv /work/runs/<ts>-g1/data/k562_source.tsv \
        --max-new-tokens 512 2048 8192 --samples 1 4 \
        --out-dir /work/runs/<ts>-g1/bench
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.output_qa import (  # noqa: E402
    effective_length,
    parse_gene_list,
    repetition_rate,
    target_recall,
)
from cellgemma_qa.prompt import build_gene_text, build_prompt, wrap_turns  # noqa: E402

GIB = 1024 ** 3


# --------------------------------------------------------------------------- 数据
def read_gene_table(path: Path, k: int | None = None) -> tuple[list[str], np.ndarray]:
    """读 `gene \\t expr`，按表达降序取前 k 个（与 scripts/infer.py 完全一致）。"""
    genes, vals = [], []
    text = Path(path).read_text(encoding="utf-8-sig")
    for line in text.splitlines():
        line = line.strip().lstrip("\ufeff")
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t") if "\t" in line else line.split()
        if len(parts) < 2:
            continue
        genes.append(parts[0].upper().lstrip("\ufeff"))
        vals.append(float(parts[1]))
    order = np.argsort(-np.asarray(vals, dtype=float), kind="stable")
    genes = [genes[i] for i in order]
    vals = np.asarray(vals, dtype=float)[order]
    if k:
        genes, vals = genes[:k], vals[:k]
    return genes, vals


def read_vocab(path: Path | None, fallback: list[str]) -> set[str]:
    if path is None:
        return set(fallback)
    out = set()
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip().lstrip("\ufeff")
        if not line:
            continue
        out.add(line.split()[0].upper())
    return out or set(fallback)


# --------------------------------------------------------------------------- 模型
def load_model(model_dir: str, device_map: str, load_8bit: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    kw = dict(device_map=device_map, low_cpu_mem_usage=True)
    if load_8bit:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kw.pop("device_map", None)
        kw["device_map"] = device_map or "auto"
    else:
        kw["dtype"] = torch.bfloat16  # 论文：必须 bf16，fp16 会 NaN

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(model_dir, **kw)
    model.eval()
    torch.cuda.synchronize()
    dt = time.time() - t0
    info = {
        "load_s": round(dt, 3),
        "load_peak_alloc_gib": round(torch.cuda.max_memory_allocated() / GIB, 3),
        "load_peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 3),
        "dtype": str(getattr(model, "dtype", "?")),
        "params_b": round(sum(p.numel() for p in model.parameters()) / 1e9, 3),
    }
    return tok, model, info


def env_fingerprint(model_dir: str) -> dict:
    import torch
    import transformers

    p = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    return {
        "gpu": p.name if p else None,
        "gpu_total_gib": round(p.total_memory / GIB, 2) if p else None,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "model_dir": model_dir,
        "platform": sys.platform,
    }


# --------------------------------------------------------------------------- 单次生成
def one_run(tok, model, prompt: str, n_samples: int, max_new_tokens: int,
            seed: int | None, warmup: bool = False, force_full: bool = False) -> dict:
    import torch

    text = wrap_turns(prompt)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    prompt_tokens = int(enc["input_ids"].shape[1])
    eos_id = tok.eos_token_id

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated()
    if seed is not None:
        torch.manual_seed(seed)

    t0 = time.time()
    extra = {}
    if force_full:
        # 强制跑满上限：只测最坏情况下的耗时/显存/长尾重复，模型本身会在 ~922 token 处自发 EOS
        extra["min_new_tokens"] = max(2, max_new_tokens - 1)
    with torch.inference_mode():
        out = model.generate(
            **enc,
            do_sample=True,
            temperature=0.7,
            max_new_tokens=max_new_tokens,
            num_return_sequences=n_samples,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
            **extra,
        )
    torch.cuda.synchronize()
    dt = time.time() - t0

    gen = out[:, prompt_tokens:]
    total_new = int(gen.numel()) if not warmup else 0
    # 逐行找 eos：找不到 = 撞上限截断
    lengths, truncated = [], []
    for row in gen.tolist():
        cut = len(row)
        if eos_id is not None and eos_id in row:
            cut = row.index(eos_id)
            truncated.append(False)
        else:
            truncated.append(cut >= max_new_tokens)
        lengths.append(cut)

    texts = tok.batch_decode(gen, skip_special_tokens=True)
    return {
        "prompt_tokens": prompt_tokens,
        "gen_tokens": total_new,
        "wall_s": round(dt, 3),
        "tok_per_s": round(total_new / dt, 2) if dt > 0 and total_new else None,
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / GIB, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 3),
        "mem_before_gib": round(mem_before / GIB, 3),
        "lengths": lengths,
        "truncated": truncated,
        "texts": texts,
    }


def text_stats(texts: list[str], vocab: set[str], target: str) -> dict:
    rows = []
    for t in texts:
        items, invalid = parse_gene_list(t)
        up = [g for s, g in items if s > 0]
        down = [g for s, g in items if s < 0]
        valid = sum(1 for _, g in items if g in vocab) / len(items) if items else 0.0
        rows.append({
            "n_entries": len(items),
            "n_up": len(up),
            "n_down": len(down),
            "n_invalid_tokens": len(invalid),
            "unique_entries": effective_length(items),
            "repetition_after_3000": round(repetition_rate(items, 3000), 4),
            "validity": round(valid, 4),
            "target": target_recall(items, target),
            "first20": [g for _, g in items[:20]],
        })
    agg = {
        "n_entries_mean": round(float(np.mean([r["n_entries"] for r in rows])), 1),
        "unique_ratio_mean": round(float(np.mean([
            r["unique_entries"] / r["n_entries"] if r["n_entries"] else 0.0 for r in rows
        ])), 4),
        "repetition_after_3000_max": round(max(r["repetition_after_3000"] for r in rows), 4),
        "validity_mean": round(float(np.mean([r["validity"] for r in rows])), 4),
        "target_listed_any": any(r["target"]["listed"] for r in rows),
        "target_listed_n": sum(1 for r in rows if r["target"]["listed"]),
    }
    return {"per_sample": rows, "agg": agg}


# --------------------------------------------------------------------------- 汇总
def to_markdown(payload: dict) -> str:
    m = payload["meta"]
    lines = [
        "# CellGemma G1 吞吐基准",
        "",
        f"- GPU: {m['env']['gpu']} ({m['env']['gpu_total_gib']} GiB), torch {m['env']['torch']} (cu{m['env']['torch_cuda']}), transformers {m['env']['transformers']}",
        f"- 权重: `{m['env']['model_dir']}`  dtype={m['load']['dtype']}  params={m['load']['params_b']}B",
        f"- 模型加载: {m['load']['load_s']} s, 峰值 allocated {m['load']['load_peak_alloc_gib']} GiB / reserved {m['load']['load_peak_reserved_gib']} GiB",
        f"- prompt: {m['prompt']['prompt_tokens']} tokens, regime={m['prompt']['regime']}, 基因={m['prompt']['gene']}, 扰动={m['prompt']['kind']}",
        f"- 采样: T={m['gen']['temperature']}, seed={m['gen']['seed']}, warmup {m['gen']['warmup_s']} s",
        "",
        "| max_new_tokens | samples | status | wall (s) | s/cell | tok/s | gen tokens | peak VRAM alloc/reserved (GiB) | 截断行数 | 条目/样本 | 唯一率 | 长尾重复率 | 合法率 | 靶基因列出 |",
        "|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["runs"]:
        if r["status"] != "ok":
            lines.append(
                f"| {r['max_new_tokens']} | {r['samples']} | {r['status']} | - | - | - | - | - | - | - | - | - | - | - |"
            )
            continue
        s = r["stats"]["agg"]
        lines.append(
            f"| {r['max_new_tokens']} | {r['samples']} | ok | {r['wall_s']:.1f} | "
            f"{r['wall_s'] / r['samples']:.2f} | {r['tok_per_s']:.1f} | {r['gen_tokens']} | "
            f"{r['peak_alloc_gib']:.2f} / {r['peak_reserved_gib']:.2f} | "
            f"{sum(r['truncated'])}/{len(r['truncated'])} | {s['n_entries_mean']} | "
            f"{s['unique_ratio_mean']:.3f} | {s['repetition_after_3000_max']:.3f} | "
            f"{s['validity_mean']:.3f} | {s['target_listed_n']}/{len(r['stats']['per_sample'])} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CellGemma 吞吐基准")
    ap.add_argument("--model", default="/work/model/weights")
    ap.add_argument("--decoder", default=None)
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--genes-file", required=True)
    ap.add_argument("--vocab-file", default=None, help="全基因组名单（每行一个基因），用于合法率")
    ap.add_argument("--k-source", type=int, default=1000)
    ap.add_argument("--gene", required=True)
    ap.add_argument("--kind", default="Gene knockdown")
    ap.add_argument("--kg", nargs="*", default=[])
    ap.add_argument("--cell-name", default="K562")
    ap.add_argument("--regime", default="global")
    ap.add_argument("--prior-tsv", default=None)
    ap.add_argument("--max-new-tokens", type=int, nargs="+", default=[512, 2048, 8192])
    ap.add_argument("--samples", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--load-8bit", action="store_true")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--warmup-tokens", type=int, default=8)
    ap.add_argument("--force-full", action="store_true",
                    help="强制跑满 max_new_tokens（min_new_tokens=max-1），测最坏情况")
    ap.add_argument("--skip", nargs="*", default=[], help='跳过某档，如 "8192:4"')
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    (out_dir / "gen").mkdir(parents=True, exist_ok=True)

    # ---------------- prompt
    genes, expr = read_gene_table(Path(args.genes_file), args.k_source)
    vocab = read_vocab(Path(args.vocab_file) if args.vocab_file else None, genes)
    print(f"[data] {len(genes)} source genes, {len(vocab)} vocab", flush=True)
    pert = build_gene_text(
        kind=args.kind, gene=args.gene,
        kg_sentences=args.kg or [f"{args.gene} interacts with {args.gene}"],
        cell_name=args.cell_name,
    )
    prior = None
    if args.prior_tsv and args.regime != "unconditioned":
        pg, pv = read_gene_table(Path(args.prior_tsv), None)
        lookup = dict(zip(pg, pv))
        prior = np.asarray([lookup.get(g, 0.0) for g in genes], dtype=np.float32)
    prompt = build_prompt(pert, genes, expr, prior_expr=prior, regime=args.regime, k_source=args.k_source)
    print(f"[prompt] regime={args.regime} {len(prompt)} chars", flush=True)
    (out_dir / "prompt.txt").write_text(wrap_turns(prompt), encoding="utf-8")

    # ---------------- model
    print("[model] loading ...", flush=True)
    tok, model, load_info = load_model(args.model, args.device_map, args.load_8bit)
    print(f"[model] loaded in {load_info['load_s']}s peak={load_info['load_peak_alloc_gib']}GiB", flush=True)

    # ---------------- decoder (只做解码可用性验证，不进吞吐计时)
    decoder_info = None
    if args.decoder:
        try:
            Decoder.from_dir(args.decoder)
            decoder_info = {"dir": args.decoder, "ok": True}
        except Exception as exc:  # noqa: BLE001
            decoder_info = {"dir": args.decoder, "ok": False, "error": repr(exc)}
        print(f"[decoder] {decoder_info}", flush=True)

    # ---------------- warmup
    t0 = time.time()
    try:
        _ = one_run(tok, model, prompt, 1, args.warmup_tokens, args.seed, warmup=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[warmup] failed: {exc!r}", file=sys.stderr, flush=True)
    warmup_s = round(time.time() - t0, 3)
    print(f"[warmup] {warmup_s}s", flush=True)

    # ---------------- grid
    skip = set(args.skip or [])
    runs = []
    for mnt in args.max_new_tokens:
        for ns in args.samples:
            tag = f"t{mnt}_n{ns}"
            if f"{mnt}:{ns}" in skip:
                runs.append({"max_new_tokens": mnt, "samples": ns, "status": "skipped",
                             "reason": "explicit --skip"})
                print(f"[run] {tag} SKIPPED", flush=True)
                continue
            print(f"[run] {tag} start", flush=True)
            try:
                r = one_run(tok, model, prompt, ns, mnt, args.seed, force_full=args.force_full)
            except Exception as exc:  # noqa: BLE001
                import torch

                oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
                runs.append({"max_new_tokens": mnt, "samples": ns,
                             "status": "OOM" if oom else "error", "error": repr(exc)[:500]})
                print(f"[run] {tag} {'OOM' if oom else 'ERROR'}: {exc!r}"[:300], flush=True)
                torch.cuda.empty_cache()
                continue

            stats = text_stats(r["texts"], vocab, args.gene)
            d = out_dir / "gen" / tag
            d.mkdir(parents=True, exist_ok=True)
            for i, t in enumerate(r["texts"]):
                (d / f"row{i}.txt").write_text(t, encoding="utf-8")
            rec = {
                "max_new_tokens": mnt,
                "samples": ns,
                "status": "ok",
                "prompt_tokens": r["prompt_tokens"],
                "gen_tokens": r["gen_tokens"],
                "wall_s": r["wall_s"],
                "s_per_cell": round(r["wall_s"] / ns, 3),
                "tok_per_s": r["tok_per_s"],
                "peak_alloc_gib": r["peak_alloc_gib"],
                "peak_reserved_gib": r["peak_reserved_gib"],
                "mem_before_gib": r["mem_before_gib"],
                "lengths": r["lengths"],
                "truncated": r["truncated"],
                "stats": stats,
            }
            runs.append(rec)
            print(
                f"[run] {tag} ok wall={rec['wall_s']}s s/cell={rec['s_per_cell']} "
                f"tok/s={rec['tok_per_s']} peak={rec['peak_alloc_gib']}GiB "
                f"entries={stats['agg']['n_entries_mean']} trunc={sum(r['truncated'])}/{ns}",
                flush=True,
            )

    payload = {
        "meta": {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "env": env_fingerprint(args.model),
            "load": load_info,
            "decoder": decoder_info,
            "prompt": {
                "regime": args.regime, "gene": args.gene, "kind": args.kind,
                "cell_name": args.cell_name, "prompt_tokens": runs[0].get("prompt_tokens") if runs else None,
                "chars": len(prompt),
            },
            "gen": {"temperature": 0.7, "seed": args.seed, "warmup_s": warmup_s,
                    "load_8bit": bool(args.load_8bit), "force_full": bool(args.force_full)},
            "args": vars(args),
        },
        "runs": runs,
    }
    (out_dir / "bench.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md = to_markdown(payload)
    (out_dir / "bench.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    print(f"[out] {out_dir/'bench.json'} / {out_dir/'bench.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
