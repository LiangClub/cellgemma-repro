"""VerifiedMonotoneDecoder：在 ExpressionDecoder 的 delta 上做「符号安全 + 单调」投影。

动机
----
CellGemma 的 ``Decoder.reconstruct`` 把「排序残差基因列表」解码成逐基因 delta。
它有两类可观察的失效模式：

1. **符号反转**：生成列表写 ``+GENE``，decoder 却给出负 delta（社区报告
   Norman 上 50.8% 的 ``+GENE`` 解成负值，HF discussion #9）。``Decoder`` 本身
   已有 ``sign_clamp`` 开关，本模块把「符号修正」做成更明确的 ``sign_floor``
   参数，并额外提供 ``flip``（保留幅值、反向）与 ``zero``（置 0）两种策略。
2. **顺序不自洽**：生成列表是按重要性排序的（rank 1 = 最可信），
   同符号内 rank 越大，|delta| 理应越小（默认 ``direction="decreasing"``）。
   MLP 逐基因独立打分，不保证这个序关系，尾部基因可能给出比头部更大的幅值。

做法
----
对每个符号组（``+`` / ``-``）内部，按生成顺序（即 rank 顺序）对 ``|delta|``
做保序回归（PAVA, pool-adjacent-violators）投影，得到单调不增（或不减）的
幅值，再乘回列表给定的符号。PAVA 是 L2 意义下距离原幅值最近的单调序列，
因此投影只做「必要的合并」，不会凭空改变整体量级。

符号安全：先按 ``sign_floor`` 处理与列表符号相反的 delta，再对**保留下来的**
命中基因做 PAVA，最后用列表符号写回。于是对任意 ``items``，命中基因的输出
delta 要么为 0，要么符号与列表一致——不会反转。

注意：``sign_floor="zero"`` 置 0 的基因不参与投影，0 会打断全域的序关系；
因此「单调」保证的是**保留基因按 rank 的子序列**，而不是含 0 的全序列。
这是刻意的取舍：符号安全是硬约束，置 0 表示该基因被判定为不可信。

接口与 ``Decoder.reconstruct`` 对齐：同样的 items / gene_index / x_base /
task_index / rank_scope，返回同样形状的全基因 ``delta``（G,）与
``y_pred`` 等字段；未命中基因的 delta 与原始 decoder 逐元素相同。
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from .decoder import Decoder

__all__ = [
    "VerifiedMonotoneDecoder",
    "isotonic_increasing",
    "isotonic_decreasing",
]

_SIGN_FLOOR_MODES = ("zero", "flip", "none")


def _pava_increasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """加权保序回归（单调不减），返回与输入等长的拟合序列。

    经典 pool-adjacent-violators：遇到 ``block[-2] > block[-1]`` 就合并两个块，
    合并后值为加权均值。块的加权均值即该块的最优常数，因此结果在 L2 下最优。
    """
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if v.size == 0:
        return v.copy()
    if v.size != w.size:
        raise ValueError("values / weights 长度不一致")
    if np.any(w < 0):
        raise ValueError("weights 不能为负")

    blk_val: list[float] = []
    blk_w: list[float] = []
    blk_n: list[int] = []
    for val, wt in zip(v, w):
        blk_val.append(float(val))
        blk_w.append(float(wt))
        blk_n.append(1)
        while len(blk_val) >= 2 and blk_val[-2] > blk_val[-1]:
            w2 = blk_w[-2] + blk_w[-1]
            v2 = (blk_val[-2] * blk_w[-2] + blk_val[-1] * blk_w[-1]) / w2 if w2 > 0 else blk_val[-1]
            n2 = blk_n[-2] + blk_n[-1]
            blk_val[-2:] = [v2]
            blk_w[-2:] = [w2]
            blk_n[-2:] = [n2]
    out = np.empty(v.size, dtype=np.float64)
    pos = 0
    for val, n in zip(blk_val, blk_n):
        out[pos : pos + n] = val
        pos += n
    return out


def isotonic_increasing(values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """单调不减的 L2 保序投影（公开给单测 / 复用）。"""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    return _pava_increasing(v, w)


def isotonic_decreasing(values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """单调不增的 L2 保序投影：反转 → 不减 PAVA → 反转。"""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    return _pava_increasing(v[::-1], w[::-1])[::-1]


class VerifiedMonotoneDecoder:
    """给任意 ``Decoder`` 套一层「符号修正 + 组内单调」的包装。

    Parameters
    ----------
    decoder:
        已加载的 :class:`cellgemma_qa.decoder.Decoder`（或 duck-type 兼容对象）。
    direction:
        ``"decreasing"``（默认）＝ 同符号内 rank 越大 |delta| 越小；
        ``"increasing"`` ＝ rank 越大 |delta| 越大。
    sign_floor:
        与列表符号相反的 delta 如何处理：

        * ``"zero"``（默认）：置 0，最保守，保证符号不反转；
        * ``"flip"``：保留幅值、反向修正（``delta → -delta``）；
        * ``"none"`` / ``None`` / ``False``：不修正（仅做单调投影，允许反转）。

        也接受 ``True``，等价于 ``"zero"``，便于沿用 ``sign_clamp`` 的习惯。
    min_magnitude:
        通过符号检查的命中基因在投影后的最小幅值（默认 0.0）。设成 ``>0`` 时，
        投影到 0 的基因会被抬到该值——用于避免「整组被压成 0」；符号仍由列表决定。
        被 ``sign_floor="zero"`` 判为不可信的基因不受此下限影响，保持 0。
    """

    def __init__(
        self,
        decoder: Decoder,
        direction: str = "decreasing",
        sign_floor: str | bool | None = "zero",
        min_magnitude: float = 0.0,
    ):
        if direction not in ("decreasing", "increasing"):
            raise ValueError("direction 只能是 'decreasing' 或 'increasing'")
        mode = self._normalise_floor(sign_floor)
        if mode not in _SIGN_FLOOR_MODES:
            raise ValueError(f"sign_floor 只能是 {_SIGN_FLOOR_MODES}，收到 {sign_floor!r}")
        if min_magnitude < 0:
            raise ValueError("min_magnitude 不能为负")
        self.decoder = decoder
        self.direction = direction
        self.sign_floor = mode
        self.min_magnitude = float(min_magnitude)

    # ------------------------------------------------------------------ 加载
    @classmethod
    def from_dir(cls, directory: str | Path, **kwargs) -> "VerifiedMonotoneDecoder":
        return cls(Decoder.from_dir(directory), **kwargs)

    # ------------------------------------------------------------------ 工具
    @staticmethod
    def _normalise_floor(sign_floor: str | bool | None) -> str:
        if sign_floor is True:
            return "zero"
        if sign_floor is False or sign_floor is None:
            return "none"
        return str(sign_floor).lower()

    def _project(self, mags: np.ndarray, signs: np.ndarray, keep: np.ndarray, direction: str) -> np.ndarray:
        """对 keep 为真的命中基因按符号组做保序投影；未保留位置保持 0。"""
        out = np.zeros_like(mags, dtype=np.float64)
        for s in (1.0, -1.0):
            idx = np.nonzero((signs == s) & keep)[0]
            if idx.size == 0:
                continue
            seg = mags[idx]
            out[idx] = isotonic_decreasing(seg) if direction == "decreasing" else isotonic_increasing(seg)
        return out

    # ------------------------------------------------------------------ 复原
    def reconstruct(
        self,
        items: Iterable[tuple[int, str]],
        gene_index: dict[str, int],
        x_base: np.ndarray,
        task_index: int,
        rank_scope: str = "sign",
        clamp_negative_baseline: bool = True,
        sign_clamp: bool = False,
        direction: str | None = None,
        sign_floor: str | bool | None = None,
        return_diagnostics: bool = False,
    ) -> dict:
        """先跑原始 decoder，再对命中基因的 delta 做符号修正 + 单调投影。

        参数含义与 :meth:`Decoder.reconstruct` 相同；``sign_clamp`` 保留只为
        接口兼容，内部固定传 ``False`` 给原始 decoder（由 ``sign_floor`` 接管）。
        """
        items = list(items)
        x_base_arr = np.asarray(x_base, dtype=np.float32)

        base = self.decoder.reconstruct(
            items,
            gene_index,
            x_base_arr,
            task_index=task_index,
            rank_scope=rank_scope,
            clamp_negative_baseline=clamp_negative_baseline,
            sign_clamp=False,
        )
        delta = np.asarray(base["delta"], dtype=np.float32).copy()

        # 与 Decoder.reconstruct 完全一致的「覆盖 + 排序」语义：
        # 重复基因后出现者覆盖先出现者；ordered 保留首次出现顺序（rank 顺序）。
        pos: dict[str, int] = {}
        sign_of: dict[str, int] = {}
        for sign, gene in items:
            gi = gene_index.get(gene)
            if gi is None:
                continue
            pos[gene] = gi
            sign_of[gene] = sign
        ordered = [g for g in dict.fromkeys(g for _, g in items) if g in pos]
        if not ordered:
            base["delta"] = delta
            base["y_pred"] = (x_base_arr + delta).astype(np.float32)
            if return_diagnostics:
                base["monotone"] = {"n_hits": 0, "n_sign_wrong": 0, "n_changed": 0}
            return base

        cols = np.array([pos[g] for g in ordered], dtype=np.int64)
        signs = np.array([1.0 if sign_of[g] > 0 else -1.0 for g in ordered], dtype=np.float64)
        hit = delta[cols].astype(np.float64)
        mode = self._normalise_floor(self.sign_floor if sign_floor is None else sign_floor)
        wrong = hit * signs < 0
        keep = ~wrong if mode == "zero" else np.ones(hit.shape, dtype=bool)
        mags = np.abs(hit)

        eff_direction = direction or self.direction
        if eff_direction not in ("decreasing", "increasing"):
            raise ValueError("direction 只能是 'decreasing' 或 'increasing'")
        proj = self._project(mags, signs, keep, eff_direction)
        if self.min_magnitude > 0:
            proj = np.where(keep, np.maximum(proj, self.min_magnitude), proj)
        proj = np.maximum(proj, 0.0)

        if mode == "none":
            # 消融口径：保留原 delta 的符号，允许反转（用于量化 sign_floor 的作用）
            orig_sign = np.where(hit > 0, 1.0, np.where(hit < 0, -1.0, 0.0))
            delta_hit = (proj * orig_sign).astype(np.float32)
        else:
            delta_hit = (proj * signs).astype(np.float32)
        # 硬保证：命中基因的符号只能等于列表符号或 0。
        if mode != "none" and np.any(delta_hit * signs < -1e-7):
            raise AssertionError("符号修正后仍出现反转，实现有 bug")
        delta[cols] = delta_hit

        y_pred = (x_base_arr + delta).astype(np.float32)
        base["delta"] = delta
        base["y_pred"] = y_pred
        if return_diagnostics:
            changed = ~np.isclose(delta_hit.astype(np.float64), hit, atol=1e-7, rtol=0)
            base["monotone"] = {
                "direction": eff_direction,
                "sign_floor": mode,
                "n_hits": int(len(ordered)),
                "n_sign_wrong": int(wrong.sum()),
                "n_changed": int(changed.sum()),
                "max_abs_change": float(np.max(np.abs(delta_hit.astype(np.float64) - hit))) if hit.size else 0.0,
            }
        return base
