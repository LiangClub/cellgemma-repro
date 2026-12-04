"""Prompt 契约：按论文 Table M.1/M.2/M.3 逐字复刻。

⚠️ 重要：CellGemma 不是"一套 prompt"，而是 **4 种条件化 regime + 1 种组合扰动**，
   每种 regime 的**指令文本和先验字段名都不一样**（论文 Table M.2）。用错 regime
   等于让模型去解一个它没被训练过的任务。

   regime              指令开头                         先验字段
   ------------------  -------------------------------  -----------------------------
   unconditioned       给定参数，估计转录适应            无（零样本回退）
   perturbation        Infer the transcriptional...      Mean Perturbation prediction:
   cellline            同上                              Mean Cell Line prediction:
   global              Using the details below...        Mean Global prediction:
   additive            同 perturbation                   Mean Additive prediction:（推断）

   模型卡 Getting Started 里给的例子是 **global**（Tahoe 数据集），这也是最常被
   抄错的一处：很多人只抄了 global 的模板，然后拿去跑 K562/Norman。

三条硬约束（任何改动都会掉点）：
  1. 段落顺序：指令 → 扰动元数据（药名/SMILES/浓度/描述/细胞系名/描述）→ Source →
     先验 → Target
  2. 必须包在 Gemma 4 turn 格式里，且 tokenize 时 add_special_tokens=False
  3. 不能加 system prompt，不能加 <|think|>
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "REGIMES",
    "PREAMBLE",
    "TURN_TEMPLATE",
    "top_genes_sentence",
    "build_prompt",
    "wrap_turns",
    "build_drug_text",
    "build_gene_text",
    "build_cytokine_text",
    "check_prompt_contract",
]

TURN_TEMPLATE = "<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"

# 论文 Table M.2 的四种条件化 regime。指令文本逐字照抄。
REGIMES: dict[str, dict] = {
    "unconditioned": {
        "instruction": (
            "Given the stated experimental parameters, estimate the transcriptional "
            "adaptation of the single-cell sample, as represented by the cell sentence "
            "in 'Source:', in response to the perturbation."
        ),
        "prior_label": None,
        "description": "无先验（Δ̄=0），用于未见扰动的零样本回退",
    },
    "perturbation": {
        "instruction": (
            "Infer the transcriptional shifts in the single-cell sample, using 'Source:' as a "
            "reference, upon treatment with the given perturbation under the defined conditions. "
            "You are given the mean perturbation prediction in 'Mean Perturbation prediction:' "
            "and you need to predict the residual."
        ),
        "prior_label": "Mean Perturbation prediction:",
        "description": "扰动专属先验 Δ̄_pert，用于未见情境组合",
    },
    "cellline": {
        "instruction": (
            "Infer the transcriptional shifts in the single-cell sample, using 'Source:' as a "
            "reference, upon treatment with the given perturbation under the defined conditions. "
            "You are given the mean cell line reactivity prediction in 'Mean Cell Line prediction:' "
            "and you need to predict the residual from that mean to the true final expression."
        ),
        "prior_label": "Mean Cell Line prediction:",
        "description": "细胞系专属先验 Δ̄_cell，用于未见扰动/MoA",
    },
    "global": {
        "instruction": (
            "Using the details below, predict the gene expression changes in the single-cell "
            "sample, as represented by the cell sentence in 'Source:', following treatment with "
            "the specified perturbation. You are given the dataset-wide average prediction in "
            "'Mean Global prediction:' and you need to predict the residual from that mean to "
            "the true final expression."
        ),
        "prior_label": "Mean Global prediction:",
        "description": "数据集全局先验 Δ̄_global，用于未见细胞系（模型卡默认例子）",
    },
    "additive": {
        # 论文原文只说「follows the same schema with the label Mean Additive prediction:」，
        # 指令文本未逐字给出，这里按 perturbation 模板套用，属于推断。
        "instruction": (
            "Infer the transcriptional shifts in the single-cell sample, using 'Source:' as a "
            "reference, upon treatment with the given perturbation under the defined conditions. "
            "You are given the mean additive prediction in 'Mean Additive prediction:' "
            "and you need to predict the residual."
        ),
        "prior_label": "Mean Additive prediction:",
        "description": "组合扰动线性加性先验（指令文本为推断，非原文逐字）",
    },
}

# 向后兼容：模型卡里 global regime 的指令就是它
PREAMBLE = REGIMES["global"]["instruction"]


def top_genes_sentence(values: np.ndarray, genes: list[str], k: int = 1000) -> str:
    """取表达量最高的 k 个（>0），降序拼成空格分隔的基因句。

    k 固定 1000 是训练分布；改成别的值属于分布外。
    """
    values = np.asarray(values, dtype=np.float32)
    if values.shape[0] != len(genes):
        raise ValueError(f"values/genes 长度不一致: {values.shape[0]} vs {len(genes)}")
    order = np.argsort(values)[::-1]
    picked = [genes[i] for i in order if values[i] > 0][:k]
    return " ".join(picked)


def build_drug_text(
    name: str,
    smiles: str,
    concentration: str,
    description: str | None = None,
    cell_name: str | None = None,
    cell_line_description: str | None = None,
) -> str:
    """小分子扰动块。字段顺序照 Table M.1；浓度必须带单位。"""
    if not concentration.strip():
        raise ValueError("浓度不能为空，且必须带单位（例如 0.5 uM）")
    lines = [f"Drug name: {name}", f"Drug SMILES: {smiles}", f"Concentration: {concentration}"]
    if description:
        lines.append(f"Drug description: {description.strip()}")
    lines.extend(_cell_lines(cell_name, cell_line_description))
    return "\n".join(lines)


def build_gene_text(
    kind: str,
    gene: str,
    kg_sentences: str | list[str],
    description: str | None = None,
    cell_name: str | None = None,
    cell_line_description: str | None = None,
    strict: bool = True,
) -> str:
    """基因扰动块。kind 如 'Gene knockdown' / 'Gene activation'。

    kg_sentences 必须来自 kg_sentences.json（STRING PPI 三元组，形如
    'BCL2L11 functional MCL1'）；只给裸基因名会明显掉点。论文取 top-20 邻居、
    500 词预算。

    strict=True（默认）时缺 KG 直接报错；strict=False 时退化成「裸基因名」输入
    （契约仍合法，但质量会下降，调用方应在结果里标注）。
    """
    if isinstance(kg_sentences, str):
        sentences = [s for s in kg_sentences.splitlines() if s.strip()]
    else:
        sentences = [s.strip() for s in kg_sentences if s and s.strip()]
    if not sentences and strict:
        raise ValueError("缺少知识图谱句：裸基因名的预测质量会显著下降")

    lines = [f"{kind}: {gene}", *sentences]
    if description:
        lines.append(f"Gene description: {description.strip()}")
    lines.extend(_cell_lines(cell_name, cell_line_description))
    return "\n".join(lines)


def build_cytokine_text(
    gene: str,
    kg_sentences: str | list[str],
    description: str | None = None,
    cell_name: str | None = None,
    cell_line_description: str | None = None,
) -> str:
    """细胞因子扰动：写成该基因的扰动（如 IFN-γ → IFNG），并带 KG 句。"""
    return build_gene_text(
        "Cytokine stimulation",
        gene,
        kg_sentences,
        description=description,
        cell_name=cell_name,
        cell_line_description=cell_line_description,
    )


def build_combo_text(
    kind: str,
    genes: list[str],
    kg_sentences: str | list[str],
    description: str | None = None,
    cell_name: str | None = None,
    cell_line_description: str | None = None,
    strict: bool = False,
) -> str:
    """组合扰动：`Gene activation: A, B`（Norman/Tahoe 里有成对组合）。

    KG 句取两个基因邻居的并集，预算不变。
    """
    if not genes:
        raise ValueError("组合扰动至少要一个基因")
    if isinstance(kg_sentences, str):
        sentences = [s for s in kg_sentences.splitlines() if s.strip()]
    else:
        sentences = [s.strip() for s in kg_sentences if s and s.strip()]
    if not sentences and strict:
        raise ValueError("缺少知识图谱句")
    lines = [f"{kind}: {', '.join(genes)}", *sentences]
    if description:
        lines.append(f"Gene description: {description.strip()}")
    lines.extend(_cell_lines(cell_name, cell_line_description))
    return "\n".join(lines)

def _cell_lines(cell_name: str | None, cell_line_description: str | None) -> list[str]:
    out = []
    if cell_name:
        # 论文里可能是 CVCL 编号或 K562 这类名字，两种都接受
        out.append(f"Cell name: {cell_name}")
    if cell_line_description:
        out.append(f"Cell line description: {cell_line_description.strip()}")
    return out


def build_prompt(
    perturbation_text: str,
    genes: list[str],
    source_expr: np.ndarray,
    prior_expr: np.ndarray | None = None,
    regime: str = "global",
    k_source: int = 1000,
) -> str:
    """按 regime 拼完整 prompt。

    source_expr : 对照细胞（或伪批）的表达，用于 Source:
    prior_expr  : 先验基线 max(0, x_ctrl + Δ̄)；regime='unconditioned' 时传 None
    """
    if regime not in REGIMES:
        raise ValueError(f"未知 regime: {regime}，可选 {list(REGIMES)}")
    spec = REGIMES[regime]
    label = spec["prior_label"]
    if label is None and prior_expr is not None:
        raise ValueError("regime='unconditioned' 不应提供先验表达")
    if label is not None and prior_expr is None:
        raise ValueError(f"regime='{regime}' 需要提供先验表达（{label}）")

    parts = [
        spec["instruction"],
        "",
        perturbation_text,
        "",
        f"Source: {top_genes_sentence(source_expr, genes, k_source)}",
        "",
    ]
    if label is not None:
        parts.append(f"{label} {top_genes_sentence(prior_expr, genes, k_source)}")
        parts.append("")
    parts.append("Target: ")
    return "\n".join(parts)


def wrap_turns(prompt: str) -> str:
    """包成 Gemma 4 对话格式。tokenize 时必须 add_special_tokens=False。"""
    return TURN_TEMPLATE.format(prompt=prompt)


def check_prompt_contract(prompt: str, regime: str = "global") -> list[str]:
    """检查 prompt 是否满足硬约束，返回问题列表（空 = 通过）。"""
    problems: list[str] = []
    spec = REGIMES.get(regime)
    if spec is None:
        return [f"未知 regime: {regime}"]

    if not prompt.startswith(spec["instruction"]):
        problems.append(f"指令文本与论文 Table M.2 的 '{regime}' 不一致（被改写或用了别的 regime）")

    # 先验字段必须且只能出现一次，且不能混入其它 regime 的标签
    for name, other in REGIMES.items():
        if other["prior_label"] is None:
            continue
        count = prompt.count("\n" + other["prior_label"])
        if name == regime and count != 1:
            problems.append(f"'{other['prior_label']}' 出现 {count} 次，应恰好 1 次")
        elif name != regime and count:
            problems.append(f"混入了 '{name}' regime 的字段 {other['prior_label']}")

    src = prompt.find("\nSource:")
    if src < 0:
        problems.append("缺少 'Source:' 段")
    if prompt.count("\nSource:") > 1:
        problems.append("出现多个 'Source:' 段")

    if spec["prior_label"] is None:
        if "prediction:" in prompt:
            problems.append("unconditioned regime 不应带任何先验字段")
    else:
        prior = prompt.find("\n" + spec["prior_label"])
        target = prompt.find("\nTarget:")
        if prior < 0:
            problems.append(f"缺少先验字段 {spec['prior_label']}")
        if target < 0:
            problems.append("缺少 'Target:' 段")
        if src >= 0 and prior >= 0 and target >= 0 and not (src < prior < target):
            problems.append("段落顺序错误，应为 Source: → 先验 → Target:")

    if not prompt.rstrip().endswith("Target:"):
        problems.append("prompt 未以 'Target: ' 结尾")
    if "<|think|>" in prompt:
        problems.append("包含 <|think|>，该模型不支持思考模式")

    return problems


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(2000)]
    ctrl = rng.lognormal(0, 1, 2000)
    prior = np.maximum(0, ctrl + rng.normal(0, 0.2, 2000))
    pert = build_drug_text(
        "Panobinostat",
        "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        "0.5 uM",
        description="A hydroxamic acid and an anilide.",
        cell_name="CVCL_0399",
        cell_line_description="LoVo: human colorectal adenocarcinoma.",
    )
    for regime in REGIMES:
        p = build_prompt(
            pert,
            genes,
            ctrl,
            None if regime == "unconditioned" else prior,
            regime=regime,
        )
        problems = check_prompt_contract(p, regime)
        print(f"{regime:14s} len={len(p):6d}  契约: {problems or '无'}")

