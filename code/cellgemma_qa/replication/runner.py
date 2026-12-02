# -*- coding: utf-8 -*-
"""单 setting 的端到端复现：真实细胞 → prompt → 生成 → 解码 → NR。

对外只有两个入口：
    build_setting(ds, label, ...) -> SettingSpec      # 不依赖 torch
    evaluate_setting(spec, generate_fn, decoder)      # generate_fn 可注入，方便离线测试
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .. import metrics as M
from ..prompt import build_gene_text, build_prompt
from .dataset import PerturbationDataset

GeneIndex = dict[str, int]


@dataclass
class SettingSpec:
    """一个「扰动 × 细胞系」的可复现输入。"""

    dataset: str
    label: str
    kind: str                      # "Gene knockdown" / "Gene activation"
    source_genes: list[str]        # prompt 里 Source 段的基因顺序
    source_expr: np.ndarray        # 与 source_genes 对齐的 log1p 表达
    control_mean: np.ndarray       # 全基因 control 均值
    true_delta: np.ndarray         # 全基因真实 delta
    n_pert_cells: int              # 参与求均值的扰动细胞数
    gene_index: GeneIndex          # 数据集基因 → 列号
    prior_expr: np.ndarray | None = None   # 与 source_genes 对齐的先验表达（global/cellline 用）
    task_index: int = 7            # 见 docs/02：7 = mean_global 残差
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------- 构造

def _gene_tokens(ds: PerturbationDataset) -> set[str]:
    return {g for g in ds.genes}


def build_setting(
    ds: PerturbationDataset,
    label: str,
    kind: str = "Gene knockdown",
    k_source: int = 1000,
    max_cells: int | None = 200,
    seed: int = 0,
    task_index: int = 7,
    extra_kg: Sequence[str] = (),
    cell_line_description: str = "",
) -> SettingSpec:
    ctrl = ds.control_mean(max_cells=max_cells, seed=seed)
    pert = ds.perturbed_mean(label, max_cells=max_cells, seed=seed)
    delta = (pert - ctrl).astype(np.float32)

    order = np.argsort(-ctrl)
    order = [int(i) for i in order if ctrl[i] > 0][:k_source]
    genes = [ds.genes[i] for i in order]
    expr = ctrl[order].astype(np.float32)

    return SettingSpec(
        dataset=ds.name,
        label=label,
        kind=kind,
        source_genes=genes,
        source_expr=expr,
        control_mean=ctrl,
        true_delta=delta,
        n_pert_cells=int(ds.cells_for(label).size),
        gene_index={g: i for i, g in enumerate(ds.genes)},
        task_index=task_index,
        meta={"k_source": k_source, "max_cells": max_cells, "seed": seed,
              "kg": list(extra_kg),
              "cell_line": (ds.meta.get("cell_lines") or [None])[0],
              "cell_line_description": cell_line_description},
    )


def make_prompt(spec: SettingSpec, regime: str | None = None) -> str:
    if regime is None:
        regime = "global" if spec.prior_expr is not None else "unconditioned"
    kg = list(spec.meta.get("kg", []))
    pert_text = build_gene_text(
        spec.kind,
        spec.label,
        kg_sentences=kg,
        description="",
        cell_name=str(spec.meta.get("cell_line") or spec.dataset),
        cell_line_description=str(spec.meta.get("cell_line_description", "") or ""),
        strict=bool(kg),
    )
    return build_prompt(pert_text, spec.source_genes, spec.source_expr,
                        prior_expr=spec.prior_expr, regime=regime)


# ---------------------------------------------------------------- 评估

@dataclass
class SettingResult:
    label: str
    kind: str
    n_cells: int
    pearson: float
    baseline_pearson: float
    upper: float
    nr: float
    target_rank: int | None
    target_sign: int
    target_sign_ok: bool
    n_output_genes: int
    meta: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        return {
            "label": self.label, "kind": self.kind, "n_cells": self.n_cells,
            "pearson": self.pearson, "baseline": self.baseline_pearson,
            "upper": self.upper, "nr": self.nr,
            "target_rank": self.target_rank, "target_sign": self.target_sign,
            "sign_ok": self.target_sign_ok, "n_out": self.n_output_genes,
        }


def _decode_to_delta(outputs: Sequence[str], spec: SettingSpec, decoder, gene_index: GeneIndex,
                     decode_mode: str = "standard", baseline_delta: np.ndarray | None = None
                     ) -> tuple[np.ndarray, float]:
    """把生成结果解码成「全基因 delta」，多次采样取平均。

    返回 (delta, 平均输出条目数)。解析用 `output_qa.parse_gene_list`，它返回
    `[(sign, gene), ...]`（保留生成顺序 —— decoder 的 rank 特征依赖顺序）。

    `decode_mode="residual"` 走论文的残差模式：`x_base = max(0, x_ctrl + Δ̄)`，
    即把数据集平均 delta 当先验垫进去，让 decoder 只学「相对这个均值还剩多少」。
    """
    from ..output_qa import parse_gene_list

    x_base = spec.control_mean.astype(np.float32)
    if decode_mode == "residual":
        prior = np.zeros_like(x_base) if baseline_delta is None else np.asarray(baseline_delta, dtype=np.float32)
        x_base = np.clip(x_base + prior, 0.0, None)

    deltas: list[np.ndarray] = []
    counts: list[int] = []
    for text in outputs:
        items_raw, _invalid = parse_gene_list(text) if isinstance(text, str) else (text, [])
        items: list[tuple[int, str]] = [(int(s), str(g).strip().upper()) for s, g in items_raw
                                        if str(g).strip().upper() in gene_index]
        counts.append(len(items))
        if not items:
            continue
        res = decoder.reconstruct(
            items, gene_index, x_base,
            task_index=spec.task_index, rank_scope="sign", clamp_negative_baseline=True,
        )
        deltas.append(np.asarray(res["delta"], dtype=np.float32))
    if not deltas:
        return np.zeros_like(spec.control_mean, dtype=np.float32), float(np.mean(counts)) if counts else 0.0
    return np.mean(deltas, axis=0), float(np.mean(counts))


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """常量向量的相关系数按 0 处理（对应「什么都不预测」的基线）。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(M.pearson_delta(a.astype(np.float32), b.astype(np.float32)))


def evaluate_setting(
    spec: SettingSpec,
    generate_fn: Callable[[str, int], list[str]],
    decoder,
    ds: PerturbationDataset | None = None,
    n_samples: int = 10,
    baseline_delta: np.ndarray | None = None,
    seed: int = 0,
    decode_mode: str = "standard",
) -> SettingResult:
    """跑一个 setting。`generate_fn(prompt, n) -> [str, ...]` 由调用方注入（真模型或 stub）。"""
    prompt = make_prompt(spec)
    outputs = generate_fn(prompt, n_samples)

    pred, avg_items = _decode_to_delta(outputs, spec, decoder, spec.gene_index,
                                       decode_mode=decode_mode, baseline_delta=baseline_delta)
    true = spec.true_delta

    v_model = _safe_pearson(pred, true)

    if baseline_delta is None:
        baseline_delta = np.zeros_like(true)
    v_base = _safe_pearson(np.asarray(baseline_delta, dtype=np.float32), true)

    upper = float("nan")
    if ds is not None:
        upper = ds.replicate_upper(spec.label, M.pearson_delta, seed=seed)

    nr = M.normalized_recovery(v_model, v_base, upper) if np.isfinite(upper) else float("nan")

    # 靶基因：预测里的符号与名次
    target_idx = spec.gene_index.get(spec.label.upper())
    target_rank = None
    target_sign = 0
    sign_ok = False
    if target_idx is not None:
        order = np.argsort(-np.abs(pred))
        pos = np.flatnonzero(order == target_idx)
        target_rank = int(pos[0]) + 1 if pos.size else None
        target_sign = int(np.sign(pred[target_idx]))
        true_sign = int(np.sign(true[target_idx]))
        sign_ok = bool(target_sign != 0 and target_sign == true_sign)

    n_out = int(round(avg_items))

    return SettingResult(
        label=spec.label, kind=spec.kind, n_cells=spec.n_pert_cells,
        pearson=float(v_model), baseline_pearson=float(v_base), upper=float(upper), nr=float(nr),
        target_rank=target_rank, target_sign=target_sign, target_sign_ok=sign_ok,
        n_output_genes=n_out,
        meta={"prompt_tokens_est": len(prompt) // 4, "n_samples": n_samples,
              "task_index": spec.task_index, "_pred": pred, "_true": true},
    )


def summarize(results: Sequence[SettingResult], n_settings_total: int | None = None) -> dict:
    """按论文口径聚合：NR 均值 + bootstrap CI + 与 baseline 的配对差。"""
    nrs = np.asarray([r.nr for r in results], dtype=np.float64)
    ok = np.isfinite(nrs)
    nrs = nrs[ok]
    out: dict = {"n_settings": int(nrs.size), "mean_nr": float(nrs.mean()) if nrs.size else float("nan")}
    if nrs.size >= 2:
        _pt, lo, hi = M.bootstrap_ci(nrs, n_boot=2000, seed=0)
        out["nr_ci95"] = [float(lo), float(hi)]
    if n_settings_total is not None:
        out["benchmark_score"] = float(M.benchmark_score(nrs, n_settings_total))
    pe = np.asarray([r.pearson for r in results], dtype=np.float64)
    bs = np.asarray([r.baseline_pearson for r in results], dtype=np.float64)
    out["mean_pearson"] = float(np.nanmean(pe)) if pe.size else float("nan")
    out["mean_baseline"] = float(np.nanmean(bs)) if bs.size else float("nan")
    if pe.size >= 2:
        d = pe - bs
        out["paired_diff"] = float(np.nanmean(d))
        _pt, lo, hi = M.bootstrap_ci(d, n_boot=2000, seed=0)
        out["paired_diff_ci95"] = [float(lo), float(hi)]
    out["sign_ok_rate"] = float(np.mean([r.target_sign_ok for r in results])) if results else float("nan")
    return out
