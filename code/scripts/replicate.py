#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端复现：真实单细胞扰动数据 → prompt → CellGemma 生成 → 解码 → NR。

用法（容器内）：
    python code/scripts/replicate.py \
        --data /work/data/raw/norman_sample.h5ad \
        --perturbation-key perturbation --control control \
        --model /work/weights --decoder /work/model/decoders/norman \
        --n-perturbations 20 --samples 10 --baseline global \
        --out /work/runs/$(date +%Y%m%d-%H%M)-g3-norman

产物：
    <out>/settings.jsonl   每个 setting 一行（含 pearson/baseline/upper/nr/rank/sign）
    <out>/summary.json     聚合（mean_nr、CI、配对差、benchmark_score）
    <out>/gen/<label>_s{i}.txt   原始生成（可复跑）
    <out>/prompts/<label>.txt    prompt 全文
    <out>/report.md        人读的报告
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from cellgemma_qa import metrics as M                      # noqa: E402
from cellgemma_qa.decoder import Decoder                   # noqa: E402
from cellgemma_qa.replication import (                     # noqa: E402
    PerturbationDataset, build_setting, evaluate_setting, load_h5ad, summarize,
)
from cellgemma_qa.replication.runner import make_prompt      # noqa: E402


def _load_infer():
    """按路径加载 scripts/infer.py（它不是 package，直接用 importlib）。"""
    path = CODE_DIR / "scripts" / "infer.py"
    spec = importlib.util.spec_from_file_location("cellgemma_infer", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def pick_labels(ds, vocab: set[str], n: int, min_cells: int, kind: str, seed: int = 0) -> list[str]:
    """挑靶基因：在词表里、扰动细胞数足够、标签看起来像基因名。"""
    rng = np.random.default_rng(seed)
    cands = []
    for lab in ds.perturbations():
        g = lab.strip().upper()
        if g not in vocab or not g.replace("-", "").replace(".", "").isalnum():
            continue
        if ds.cells_for(lab).size < min_cells:
            continue
        cands.append(lab)
    if not cands:
        raise SystemExit("没有可用的靶基因：检查开头的 perturbation 列与 control 标签")
    if len(cands) > n:
        cands = [cands[i] for i in rng.choice(len(cands), size=n, replace=False)]
    return sorted(cands)


def global_baseline_delta(ds, labels: list[str]) -> np.ndarray:
    """mean-shift 基线：数据集内各扰动 delta 的均值（论文的 mean-shift predictor）。"""
    ctrl = ds.control_mean()
    deltas = []
    for lab in labels:
        try:
            deltas.append(ds.perturbed_mean(lab) - ctrl)
        except KeyError:
            continue
    return np.mean(deltas, axis=0) if deltas else np.zeros_like(ctrl)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="h5ad 或 npz")
    ap.add_argument("--outputs", help="离线评估：给一个目录，内含 <label>_*.txt 生成结果，跳过模型")
    ap.add_argument("--perturbation-key", default="perturbation")
    ap.add_argument("--control", default="control")
    ap.add_argument("--cell-line-key", default="cell_line")
    ap.add_argument("--kind", default="Gene knockdown", choices=["Gene knockdown", "Gene activation"])
    ap.add_argument("--labels", nargs="*", help="指定靶基因；不给就自动挑")
    ap.add_argument("--n-perturbations", type=int, default=10)
    ap.add_argument("--min-cells", type=int, default=5)
    ap.add_argument("--max-cells", type=int, default=200, help="每个 setting 参与求均值的最大细胞数")
    ap.add_argument("--k-source", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--baseline", default="global", choices=["global", "zero"])
    ap.add_argument("--task-index", type=int, default=7)
    ap.add_argument("--cell-line-description", default="",
                    help="写进 prompt 的细胞系描述（论文 Table M.1 字段）")
    ap.add_argument("--model", default="/work/model/weights")
    ap.add_argument("--decoder", default="/work/model/decoders/k562")
    ap.add_argument("--batch-settings", type=int, default=0,
                    help="一次同批生成几个 setting（0=自动：让 batch*samples≈12，实测 batch 8 是 72 tok/s）")
    ap.add_argument("--decode-mode", default="standard", choices=["standard", "residual"],
                    help="residual: x_base=max(0, x_ctrl+Δ̄)，论文的残差模式")
    ap.add_argument("--save-vectors", action="store_true", help="把 pred/true 矩阵存成 vectors.npz（fig3 用）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    # 允许 --labels "A,B,C" 这种写法（否则 argparse 会当成一个标签）
    if args.labels and len(args.labels) == 1 and "," in args.labels[0]:
        args.labels = [x.strip() for x in args.labels[0].split(",") if x.strip()]

    out = Path(args.out)
    (out / "gen").mkdir(parents=True, exist_ok=True)
    (out / "prompts").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if Path(args.data).suffix.lower() == ".npz":
        ds = PerturbationDataset.load_npz(args.data)
    else:
        ds = load_h5ad(args.data, perturbation_key=args.perturbation_key, control_label=args.control,
                       cell_line_key=args.cell_line_key)
    print(f"[data] {ds.n_cells} 细胞 × {ds.n_genes} 基因，{len(ds.perturbations())} 个扰动，"
          f"control={ds.control_label}")

    decoder = Decoder.from_dir(args.decoder)
    vocab: set[str] = set(ds.genes)

    labels = args.labels or pick_labels(ds, vocab, args.n_perturbations, args.min_cells, args.kind, args.seed)
    print(f"[labels] {len(labels)} 个：{', '.join(labels[:12])}{' …' if len(labels) > 12 else ''}")

    base_delta = np.zeros(ds.n_genes, dtype=np.float32) if args.baseline == "zero" else global_baseline_delta(ds, labels)

    # ---- 生成：在线推理（默认）或离线回放（--outputs，用于复算已有结果）----
    infer = None
    if not args.outputs:
        infer = _load_infer()
        tok, model = infer.load_model(args.model, "auto")
        print(f"[model] 加载完成 {time.time() - t0:.1f}s")

    # 先把所有 setting 的 prompt 建好：批量生成需要「一次性拿到全部 prompt」
    specs, prompts = [], []
    for lab in labels:
        spec = build_setting(ds, lab, kind=args.kind, k_source=args.k_source,
                             max_cells=args.max_cells, seed=args.seed, task_index=args.task_index)
        prompts.append(make_prompt(spec))
        (out / "prompts" / f"{lab}.txt").write_text(prompts[-1], encoding="utf-8")
        specs.append(spec)

    batch_settings = args.batch_settings or max(1, 12 // max(1, args.samples))
    print(f"[gen] batch_settings={batch_settings} × samples={args.samples} "
          f"= {batch_settings * args.samples} 路并发")

    rows, results, pred_vecs, true_vecs = [], [], [], []
    for start in range(0, len(labels), batch_settings):
        block = list(range(start, min(start + batch_settings, len(labels))))
        if args.outputs:
            per_setting = {}
            for bi in block:
                files = sorted(Path(args.outputs).glob(f"{labels[bi]}_*.txt"))
                per_setting[bi] = [p.read_text(encoding="utf-8", errors="replace") for p in files]
        else:
            flat = infer.generate_batch(tok, model, [prompts[bi] for bi in block],
                                        args.samples, args.max_new_tokens, args.seed)
            per_setting = {bi: flat[k * args.samples:(k + 1) * args.samples] for k, bi in enumerate(block)}

        for k, bi in enumerate(block):
            lab, spec, outputs = labels[bi], specs[bi], per_setting.get(bi, [])
            if not outputs:
                print(f"  [{bi + 1}/{len(labels)}] {lab}: 没有离线输出，跳过")
                continue
            if not args.outputs:
                for j, text in enumerate(outputs):
                    (out / "gen" / f"{lab}_s{j}.txt").write_text(text, encoding="utf-8")

            res = evaluate_setting(spec, lambda p, n, o=outputs: o, decoder, ds=ds,
                                   n_samples=len(outputs), baseline_delta=base_delta, seed=args.seed,
                                   decode_mode=args.decode_mode)
            rows.append(res.as_row())
            results.append(res)
            if args.save_vectors:
                pred_vecs.append(np.asarray(res.meta.get("_pred"), dtype=np.float32))
                true_vecs.append(np.asarray(res.meta.get("_true"), dtype=np.float32))
            print(f"  [{bi + 1}/{len(labels)}] {lab:<12} r={res.pearson:+.3f} base={res.baseline_pearson:+.3f} "
                  f"upper={res.upper:.3f} NR={res.nr:+.3f} rank={res.target_rank} sign_ok={res.target_sign_ok} "
                  f"t={time.time() - t0:.0f}s")

    summary = summarize(results)
    summary.update({"dataset": str(args.data), "kind": args.kind, "k_source": args.k_source,
                    "samples": args.samples, "baseline": args.baseline,
                    "decoder": args.decoder, "elapsed_s": round(time.time() - t0, 1)})

    (out / "settings.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.save_vectors and pred_vecs:
        np.savez_compressed(out / "vectors.npz", pred=np.vstack(pred_vecs), true=np.vstack(true_vecs),
                            labels=np.array([r["label"] for r in rows], dtype=object))
        print(f"[vectors] {out / 'vectors.npz'}")

    # ---- 人读报告 ----
    lines = [
        f"# G3 复现报告 · {Path(args.data).stem}",
        "",
        f"- 数据集：`{args.data}`（{ds.n_cells} 细胞 × {ds.n_genes} 基因）",
        f"- 扰动类型：{args.kind}；靶基因 {len(labels)} 个；每 setting {args.samples} 次采样",
        f"- decoder：`{args.decoder}`；task_index={args.task_index}；baseline={args.baseline}",
        f"- 耗时：{summary['elapsed_s']} s",
        "",
        "## 汇总",
        "",
        f"- 平均 PearsonΔ（模型）：**{summary['mean_pearson']:+.3f}**",
        f"- 平均 PearsonΔ（mean-shift 基线）：{summary['mean_baseline']:+.3f}",
        f"- 平均 NR：**{summary['mean_nr']:+.3f}**" + (f"（95% CI {summary['nr_ci95'][0]:+.3f} ~ {summary['nr_ci95'][1]:+.3f}）" if "nr_ci95" in summary else ""),
        f"- 符号命中率：{summary['sign_ok_rate']:.1%}",
    ]
    if "paired_diff" in summary:
        lines.append(f"- 与基线的配对差：{summary['paired_diff']:+.3f}"
                     f"（95% CI {summary['paired_diff_ci95'][0]:+.3f} ~ {summary['paired_diff_ci95'][1]:+.3f}）")
    lines += ["", "## 逐 setting", "",
              "| 靶基因 | 细胞数 | PearsonΔ | 基线 | 复孔上界 | NR | rank | 符号对 | 输出条数 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['label']} | {r['n_cells']} | {r['pearson']:+.3f} | {r['baseline']:+.3f} | "
                     f"{r['upper']:.3f} | {r['nr']:+.3f} | {r['target_rank']} | "
                     f"{'✓' if r['sign_ok'] else '✗'} | {r['n_out']} |")
    lines += ["", "> NR = (模型 − 基线) / (复孔上界 − 基线)。上界由「把扰动细胞随机劈两半、各求 delta、算相关性」估计。"]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\n[summary] mean_nr={summary['mean_nr']:+.3f} mean_r={summary['mean_pearson']:+.3f} "
          f"base={summary['mean_baseline']:+.3f} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
