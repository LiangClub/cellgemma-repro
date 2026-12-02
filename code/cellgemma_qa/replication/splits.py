# -*- coding: utf-8 -*-
"""32 个 setting 的切分逻辑（论文口径：7 种泛化 regime × 数据集）。

核心约束（来自论文 Fig.2b 与 Minimizing-Leakage 段落）：
- 切分单位是 **扰动条件**，不是细胞；同一扰动的细胞不能同时进 train 与 test。
- 组合扰动（Norman 的 A+B）必须保证 A、B 各自都未在训练中出现，才算「双侧未见过」。
- 细胞系留出时，目标细胞系的所有扰动都不能进 prompt 的背景统计。

这里只做「给定标签集合，产出可复现的 train/test 划分」，不决定用哪个模型。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class Split:
    name: str
    train: tuple[str, ...]
    test: tuple[str, ...]
    meta: dict


def _sorted(labels: Iterable[str]) -> list[str]:
    return sorted({str(x) for x in labels})


def split_unseen_perturbation(labels: Sequence[str], test_frac: float = 0.2, seed: int = 0) -> Split:
    """随机留出一部分扰动（按扰动整组留出）。"""
    labs = _sorted(labels)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(labs))
    n_test = max(1, int(round(len(labs) * test_frac)))
    test = tuple(labs[i] for i in sorted(perm[:n_test]))
    train = tuple(labs[i] for i in sorted(perm[n_test:]))
    return Split("unseen_perturbation", train, test, {"test_frac": test_frac, "seed": seed})


def split_combinatorial(pairs: Sequence[tuple[str, str]], singles: Sequence[str], test_frac: float = 0.2,
                        seed: int = 0) -> Split:
    """留出组合扰动，并保证组合里的两个基因都没有作为单基因扰动出现在训练集。"""
    single_set = set(_sorted(singles))
    combos = [tuple(sorted((a.upper(), b.upper()))) for a, b in pairs]
    combos = sorted(set(combos))
    rng = np.random.default_rng(seed)
    n_test = max(1, int(round(len(combos) * test_frac)))
    perm = rng.permutation(len(combos))
    test_combos = [combos[i] for i in perm[:n_test]]
    test_genes = {g for c in test_combos for g in c}
    train_singles = tuple(sorted(g for g in single_set if g not in test_genes))
    test = tuple("+".join(c) for c in test_combos)
    train = tuple("+".join(c) for c in combos if "+".join(c) not in test)
    return Split(
        "combinatorial",
        tuple(list(train_singles) + list(train)),
        test,
        {"seed": seed, "n_train_singles": len(train_singles), "held_out_genes": sorted(test_genes)},
    )


def split_unseen_cell_line(labels_by_cell_line: dict[str, Sequence[str]], holdout_line: str) -> Split:
    """按细胞系整体留出（该细胞系的所有扰动进 test）。"""
    holdout = _sorted(labels_by_cell_line.get(holdout_line, []))
    train = []
    for line, labs in labels_by_cell_line.items():
        if line != holdout_line:
            train.extend(_sorted(labs))
    return Split("unseen_cell_line", tuple(sorted(set(train))), tuple(holdout),
                 {"holdout_cell_line": holdout_line})


def make_regimes(labels: Sequence[str], pairs: Sequence[tuple[str, str]] = (),
                 singles: Sequence[str] = (), holdout_line: str | None = None,
                 labels_by_cell_line: dict[str, Sequence[str]] | None = None,
                 seed: int = 0) -> list[Split]:
    """一次产出某个数据集能支持的所有 regime（论文 7 种里可落到数据上的那几种）。"""
    out = [split_unseen_perturbation(labels, seed=seed)]
    if pairs and singles:
        out.append(split_combinatorial(pairs, singles, seed=seed))
    if holdout_line and labels_by_cell_line:
        out.append(split_unseen_cell_line(labels_by_cell_line, holdout_line))
    return out
