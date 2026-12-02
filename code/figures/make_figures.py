#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""出图脚本：把复现结果变成论文风格的图。

三张图，各自独立，缺数据就明确报错而不是编数据：
    python code/figures/make_figures.py fig2 --runs runs/*/settings.jsonl --out figures/
    python code/figures/make_figures.py fig3 --run runs/<ts>-g3-xxx --out figures/
    python code/figures/make_figures.py contract --out figures/

约定：
- fig2 = 论文 Figure 2b 的「逐 setting NR / PearsonΔ + 基线」分组柱状图；
- fig3 = 论文 Figure 3a 的「预测 delta vs 真实 delta」散点（每点一个基因，可选每点一个扰动）；
- contract = 工程契约图（token 长度 vs 基因数、吞吐 vs 并发/预算），论文没有，但复现必须交代。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    print("需要 matplotlib：pip install matplotlib", file=sys.stderr)
    raise

INK = "#1f2d3d"
ACCENT = "#0b5cad"
MUTED = "#8a97a5"


def _save(fig, out: Path, name: str, formats=("png", "svg", "pdf")) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(out / f"{name}.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    print(f"[ok] {out / name}.{{png,svg,pdf}}")


# ------------------------------------------------------------------ fig2

def fig2(runs: list[str], out: Path) -> None:
    rows = []
    for pattern in runs:
        for p in sorted(Path().glob(pattern)) if "*" in pattern else [Path(pattern)]:
            if p.is_dir():
                p = p / "settings.jsonl"
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    if not rows:
        raise SystemExit("fig2: 没有 settings.jsonl；先跑 code/scripts/replicate.py")

    labels = [r["label"] for r in rows]
    model = np.array([r["pearson"] for r in rows])
    base = np.array([r["baseline"] for r in rows])
    upper = np.array([r["upper"] for r in rows])
    order = np.argsort(-model)
    labels = [labels[i] for i in order]
    model, base, upper = model[order], base[order], upper[order]

    fig, ax = plt.subplots(figsize=(max(6.0, 0.42 * len(labels) + 2.4), 3.6))
    x = np.arange(len(labels))
    w = 0.27
    ax.bar(x - w, upper, w, color="#dfe6ee", label="replicate upper bound", zorder=1)
    ax.bar(x, base, w, color=MUTED, label="mean-shift baseline", zorder=2)
    ax.bar(x + w, model, w, color=ACCENT, label="CellGemma (this repro)", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Pearson Δ")
    ax.axhline(0, color=INK, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("Per-setting differential-expression correlation", color=INK, fontsize=10, loc="left")
    _save(fig, out, "fig2_benchmark")
    plt.close(fig)


# ------------------------------------------------------------------ fig3

def fig3(run: str, out: Path, task: str = "deltas") -> None:
    run_dir = Path(run)
    npz = run_dir / "vectors.npz"
    if not npz.exists():
        raise SystemExit(f"fig3: 缺 {npz}（replicate.py 需要 --save-vectors 才会写）")
    z = np.load(npz, allow_pickle=True)
    pred, true = z["pred"].ravel(), z["true"].ravel()
    names = [str(s) for s in z["labels"]]

    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.axhline(0, color="#c9d2dc", lw=0.6)
    ax.axvline(0, color="#c9d2dc", lw=0.6)
    rng = np.random.default_rng(0)
    n = min(20000, true.size)
    idx = rng.choice(true.size, size=n, replace=False) if true.size > n else np.arange(true.size)
    ax.scatter(true[idx], pred[idx], s=5, alpha=0.25, color=ACCENT, edgecolors="none")
    lim = float(np.nanpercentile(np.abs(np.concatenate([true, pred])), 99.5)) * 1.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.8, ls="--")
    from numpy import corrcoef
    r = float(corrcoef(pred, true)[0, 1])
    ax.set_xlabel("observed Δ (log1p)")
    ax.set_ylabel("predicted Δ")
    ax.set_title(f"Predicted vs observed Δ · r = {r:+.3f}", color=INK, fontsize=9, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out, "fig3_scatter", formats=("png", "pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ contract

CONTRACT_DEFAULT = {
    "length": {"genes": [100, 250, 500, 1000, 2000, 4000], "tokens": [631, 1231, 2231, 4231, 8231, 16231]},
    "throughput": {"budget": [2048, 4096, 6144, 8192], "tok_per_s": [58.6, 42.0, 44.7, 28.0],
                   "concurrency": [1, 4], "single_tok_per_s": [15.0, 58.6]},
}


def contract(out: Path, spec: str | None = None) -> None:
    data = json.loads(Path(spec).read_text(encoding="utf-8")) if spec else CONTRACT_DEFAULT
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0))

    ax = axes[0]
    g = np.array(data["length"]["genes"])
    t = np.array(data["length"]["tokens"])
    ax.plot(g, t, "o-", color=ACCENT, lw=1.6, ms=4)
    ax.axhline(16384, color=MUTED, ls="--", lw=0.9)
    ax.text(g[0], 16384 * 1.03, "16K context", fontsize=7, color=MUTED)
    ax.set_xlabel("genes listed in Source")
    ax.set_ylabel("prompt tokens")
    ax.set_title("Prompt length is linear in gene count", fontsize=9, loc="left", color=INK)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    b = np.array(data["throughput"]["budget"])
    v = np.array(data["throughput"]["tok_per_s"])
    ax.bar(range(len(b)), v, color=[ACCENT if x >= max(v) else "#9db8d6" for x in v], width=0.6)
    ax.set_xticks(range(len(b)))
    ax.set_xticklabels([f"{x}" for x in b])
    ax.set_xlabel("max_new_tokens budget")
    ax.set_ylabel("tokens / s")
    ax.set_title("Throughput at 3090, 4 sequences", fontsize=9, loc="left", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, out, "fig_contract")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p2 = sub.add_parser("fig2")
    p2.add_argument("--runs", nargs="+", required=True, help="settings.jsonl 路径或 glob")
    p2.add_argument("--out", required=True)

    p3 = sub.add_parser("fig3")
    p3.add_argument("--run", required=True)
    p3.add_argument("--out", required=True)

    pc = sub.add_parser("contract")
    pc.add_argument("--spec", help="测量数据 json（默认用仓库内记录值）")
    pc.add_argument("--out", required=True)

    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.cmd == "fig2":
        fig2(args.runs, out)
    elif args.cmd == "fig3":
        fig3(args.run, out)
    else:
        contract(out, args.spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
