"""输出契约测试：专门抓 CellGemma 已知的几类翻车模式。

背景（来自 2026-12-01 发布后 24h 内的独立复现）
------------------------------------------------
1. 约 50% 的生成会撞到 max_new_tokens=8192 上限，之后开始重复基因
   （第 3000 个条目之后 43%–57% 是重复）。→ 测 repetition / termination。
2. 用模型卡自带的 decode 逻辑，任何 up/down 列表的「后 1/4」基因，方向全部反了；
   同一基因重复出现时，后出现的覆盖先出现的。→ 测 direction_consistency。
3. 20 个敲低里只有 7 个把靶基因列进了 down 列表，解码后只有 3 个真的下降。
   → 测 target_recall。
4. T=0.7 采样，单次结果噪声大，论文用 M=10 次重复取均值。→ 测 self_consistency。

这些检查不需要模型权重就能在「已有输出文本」上跑，因此可以做成离线回归测试。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "parse_gene_list",
    "repetition_rate",
    "effective_length",
    "gene_validity",
    "target_recall",
    "direction_consistency",
    "self_consistency",
    "truncation_sensitivity",
    "OutputQAResult",
    "evaluate_outputs",
]

# 形如 +CDKN1A / -MYC；容忍前面有空格、逗号，以及大写小写混写
_GENE_TOKEN = re.compile(r"([+-])\s*([A-Za-z0-9][A-Za-z0-9\-\.@]{0,24})")


@dataclass
class GeneList:
    """解析后的有序基因列表（保留模型输出顺序，rank 对 decoder 是有效特征）。"""

    items: list[tuple[int, str]] = field(default_factory=list)

    @property
    def up(self) -> list[str]:
        return [g for s, g in self.items if s > 0]

    @property
    def down(self) -> list[str]:
        return [g for s, g in self.items if s < 0]

    @property
    def n_up(self) -> int:
        return len(self.up)

    @property
    def n_down(self) -> int:
        return len(self.down)

    @property
    def total(self) -> int:
        return len(self.items)

    @classmethod
    def from_text(cls, text: str) -> "GeneList":
        return cls(parse_gene_list(text)[0])


def parse_gene_list(text: str) -> tuple[list[tuple[int, str]], list[str]]:
    """解析模型输出，返回 (有序条目, 非法 token)。

    保留原始顺序，因为 decoder 用「rank」作为特征；顺序错了指标就全错。
    """
    if text is None:
        return [], []
    items: list[tuple[int, str]] = []
    invalid: list[str] = []
    for m in _GENE_TOKEN.finditer(text):
        sign_s, gene = m.group(1), m.group(2)
        gene = gene.upper()
        if not re.fullmatch(r"[A-Z][A-Z0-9\-\.@]{0,24}", gene):
            invalid.append(gene)
            continue
        items.append((1 if sign_s == "+" else -1, gene))
    return items, invalid


def _split(items: list[tuple[int, str]]) -> tuple[list[str], list[str]]:
    return ([g for s, g in items if s > 0], [g for s, g in items if s < 0])


def repetition_rate(items: list[tuple[int, str]], after: int = 3000) -> float:
    """第 after 个条目之后，重复基因（含跨方向）占该段的比例。

    返回值高 = 模型在"凑字数"，这批预测不可信。
    """
    if len(items) <= after:
        return 0.0
    tail = items[after:]
    seen: set[str] = set()
    dup = 0
    for _, g in tail:
        if g in seen:
            dup += 1
        seen.add(g)
    return dup / len(tail)


def effective_length(items: list[tuple[int, str]]) -> int:
    """去重后的唯一条目数（区分 up/down 视为不同条目）。"""
    return len({(s, g) for s, g in items})


def gene_validity(items: list[tuple[int, str]], vocab: set[str]) -> float:
    """落在数据集基因词表内的比例。低于 0.95 说明 prompt/词表不匹配。"""
    if not items:
        return 0.0
    return sum(1 for _, g in items if g in vocab) / len(items)


def target_recall(items: list[tuple[int, str]], target: str) -> dict:
    """靶基因是否被列出、方向是否正确。"""
    target = target.upper()
    hits = [(s, g) for s, g in items if g == target]
    if not hits:
        return {"listed": False, "n_hits": 0, "first_sign": 0, "rank": -1}
    sign, _ = hits[0]
    rank = next(i for i, (_, g) in enumerate(items) if g == target)
    return {"listed": True, "n_hits": len(hits), "first_sign": sign, "rank": rank}


def direction_consistency(
    items: list[tuple[int, str]],
    decoded_residual: dict[str, float],
    tail_fraction: float = 0.25,
) -> dict:
    """校验「列表方向」与「解码后实际位移方向」是否一致。

    decoded_residual : {gene: 解码器给出的残差位移}（后出现的覆盖先出现的，
                       与模型卡的 reconstruct 实现一致）

    独立复现发现列表尾部方向系统性反转，这个检查就是用来量化的。
    """
    n = len(items)
    if n < 4:
        return {"overall": float("nan"), "tail": float("nan"), "n": n}

    tail_start = int(np.floor(n * (1 - tail_fraction)))
    ok_all, ok_tail = [], []

    for i, (sign, gene) in enumerate(items):
        d = decoded_residual.get(gene, 0.0)
        # 残差为 0 表示该基因未被解码器移动，不计入
        if d == 0.0:
            continue
        agree = (sign > 0 and d > 0) or (sign < 0 and d < 0)
        ok_all.append(agree)
        if i >= tail_start:
            ok_tail.append(agree)

    return {
        "overall": float(np.mean(ok_all)) if ok_all else float("nan"),
        "tail": float(np.mean(ok_tail)) if ok_tail else float("nan"),
        "n": n,
    }


def self_consistency(runs: list[list[tuple[int, str]]], top_k: int = 100) -> dict:
    """M 次重复采样的自一致性：up/down 集合两两 Jaccard（只看 top-k）。

    论文用 M=10 平均。如果 M=10 的 Jaccard 低于 ~0.3，说明单次结果不可用，
    必须走"多次采样取平均"的推理路径，且成本要按 M 倍算。
    """
    if len(runs) < 2:
        return {"jaccard_up": float("nan"), "jaccard_down": float("nan"), "m": len(runs)}

    sets_up, sets_down = [], []
    for items in runs:
        up, down = _split(items)
        sets_up.append(set(up[:top_k]))
        sets_down.append(set(down[:top_k]))

    def mean_jaccard(sets: list[set[str]]) -> float:
        vals = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                a, b = sets[i], sets[j]
                union = len(a | b)
                if union == 0:
                    continue
                vals.append(len(a & b) / union)
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "jaccard_up": mean_jaccard(sets_up),
        "jaccard_down": mean_jaccard(sets_down),
        "m": len(runs),
    }


def truncation_sensitivity(
    items: list[tuple[int, str]],
    scorers: dict[str, callable],
    ks: tuple[int, ...] = (100, 200, 500, 1000),
) -> dict:
    """把输出截断到前 k 条后重新打分，看结论是否被长尾拖累。

    scorers : {name: fn(items) -> float}
    """
    out: dict[str, dict[int, float]] = {name: {} for name in scorers}
    for k in ks:
        sub = items[:k]
        for name, fn in scorers.items():
            out[name][k] = float(fn(sub))
    return out


@dataclass
class OutputQAResult:
    n_entries: int
    n_up: int
    n_down: int
    unique_entries: int
    repetition_after_3000: float
    validity: float
    target: dict | None = None
    direction: dict | None = None
    self_consistency: dict | None = None

    def verdict(self, *, min_validity: float = 0.95, max_repetition: float = 0.05) -> list[str]:
        """返回失败原因列表；空列表 = 通过。"""
        problems = []
        if self.validity < min_validity:
            problems.append(f"基因合法率 {self.validity:.3f} < {min_validity}")
        if self.repetition_after_3000 > max_repetition:
            problems.append(
                f"长尾重复率 {self.repetition_after_3000:.3f} > {max_repetition}（疑似撞上限凑字数）"
            )
        if self.n_entries == 0:
            problems.append("输出为空，无法解析任何 +GENE/-GENE")
        if self.target and not self.target.get("listed"):
            problems.append("靶基因未被列出")
        if self.direction and self.direction.get("tail") is not None:
            t = self.direction["tail"]
            if not np.isnan(t) and t < 0.6:
                problems.append(f"列表尾部方向一致性 {t:.2f} < 0.60（疑似解码器反向）")
        if self.self_consistency and not np.isnan(self.self_consistency.get("jaccard_up", float("nan"))):
            if self.self_consistency["jaccard_up"] < 0.30:
                problems.append(
                    f"M 次采样 up 集 Jaccard {self.self_consistency['jaccard_up']:.2f} < 0.30（需增采样或降温度）"
                )
        return problems


def evaluate_outputs(
    text: str,
    vocab: set[str],
    target: str | None = None,
    decoded_residual: dict[str, float] | None = None,
    repeats: list[str] | None = None,
) -> OutputQAResult:
    """一次跑完全部离线契约检查。"""
    items, invalid = parse_gene_list(text)
    up, down = _split(items)
    parsed_repeats = [parse_gene_list(t)[0] for t in repeats] if repeats else None
    return OutputQAResult(
        n_entries=len(items),
        n_up=len(up),
        n_down=len(down),
        unique_entries=effective_length(items),
        repetition_after_3000=repetition_rate(items, 3000),
        validity=gene_validity(items, vocab),
        target=target_recall(items, target) if target else None,
        direction=direction_consistency(items, decoded_residual) if decoded_residual else None,
        self_consistency=self_consistency(parsed_repeats) if parsed_repeats else None,
    )
