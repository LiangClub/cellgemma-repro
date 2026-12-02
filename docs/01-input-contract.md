# 01 · 输入契约（tokenizer / 长度 / prompt）

核验对象：`google/cellgemma-e4b` 的 tokenizer 与官方 prompt 构造（论文附录 M.1、模型卡）。
复现脚本：`code/cellgemma_qa/prompt.py`、`code/scripts/infer.py`。

## 1. 词表

| 项 | 值 |
|---|---|
| vocab_size | 282,240 |
| base | 262,144 |
| added tokens | 20,279（含 18,238 个蛋白编码基因 + 少量 tahoe 基因） |
| 特殊 token | `bos=2`、`eos=1`、`pad=0`、`unk=3` |
| chat 模板 | `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n` |

tokenize 时必须 `add_special_tokens=False`（否则会多出 `bos`），模板由 `wrap_turns()` 负责。

## 2. 基因的 token 形态

| 写法 | token 数 | 说明 |
|---|---|---|
| `TP53` | 1 | 18,238/18,238 全部单 token |
| ` TP53` | 2 | 前导空格 |
| `+TP53` | 2 | `+` 与基因分离 |
| `-TP53` | 2 | `-` 与基因分离 |
| ` +TP53` | 3 | 空格 + `+` + 基因 |

**所以**：输出里的符号是独立 token，解析必须「看到 `+`/`-` 后紧跟一个基因 token」成对读取；`output_qa.parse_gene_list` 就是按这个规则写的。

## 3. 长度契约

拟合结果（1,000 与 8,000 两个点 + 逐段实测）：

```
tokens ≈ 231 + 4.0 × n      (n = Source 基因数)
```

| n | token | 备注 |
|---|---|---|
| 1,000 | 4,110 | 官方默认 |
| 4,036 | ≈ 16,384 | 上下文上限对应值 |
| 8,000 | 4,231 | **被闸门截断**，不是 32,000 |

- 每个基因占 4 token（`基因 + 数值` 的成对编码）。
- `build_prompt(k_source=...)` 有 **1,000 硬闸门**：传更大的 k 不会报错，只会静默截断到 1,000。
- 16K 上下文 ≈ 4,036 基因，不是「全转录组」。

## 4. Prompt 的五种 regime

| regime | 先验段标签 | 用途 | 置信度 |
|---|---|---|---|
| `unconditioned` | 无先验 | 纯生成，最稳的基线 | 官方 |
| `perturbation` | `Mean Perturbation prediction:` | 扰动均值残差 | 低（task 0/1/2 未完全确认） |
| `cellline` | `Mean Cell Line prediction:` | 细胞系反应均值残差 | 低 |
| `global` | `Mean Global prediction:` | 数据集全局均值残差 | **官方默认，task 7** |
| `additive` | `Mean Additive prediction:` | 加性基线残差 | 低 |

`global` 的官方指令（逐字）：

```
Using the details below, predict the gene expression changes in the single-cell sample,
as represented by the cell sentence in 'Source:', following treatment with the specified
perturbation. You are given the dataset-wide average prediction in 'Mean Global prediction:'
and you need to predict the residual from that mean to the true final expression.
```

字段顺序（不可调换）：指令 → 扰动描述 → `Source:` → 先验（可选）→ `Target:`。

扰动描述按类型：
- 药物：Drug name / SMILES / Concentration（**必须带单位**）/ description / Cell name / Cell line description
- 基因：`Gene activation|Gene knockdown: GENE` + STRING KG 三元组（如 `BCL2L11 functional MCL1`）+ Gene description
- 细胞因子：cytokine 名称 + 浓度 + 细胞背景

`check_prompt_contract()` 会检查字段顺序、`Source:`/`Target:` 存在性、浓度单位、regime 与先验段是否匹配。

## 5. 生成参数

```python
do_sample=True, temperature=0.7, max_new_tokens=8192, num_return_sequences=M
```

- 论文所有结果用 M=10 平均；我们的吞吐测试用 M=1。
- 必须 bf16（fp16 会 NaN）；必须 `USE_HUB_KERNELS=NO`（transformers 5.25 默认去拉 `kernels-community/activation` 并校验发布者信任，国内必失败）。
- 模型会在约 922 token 处自然收尾（≈460 条 = 230 对 `+A -B`），强制更长只会增加重复（见 `docs/04-output-contract.md`）。

## 6. 预处理（若要自己造输入）

`pseudobulk(k 邻域) → 蛋白编码过滤 → library-size 归一 → log1p → 大写 HGNC → 取表达 > 0 的 top-1,000`。
各数据集的 k 与目标深度见论文 Table M.4（Tahoe 20/1,543；SciPlex 3 10/1,063；Norman 3/12,441；Nadig 3/12,142；VCC 3/52,343；Parse 3/52,998 等）。
