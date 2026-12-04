# 不微调，直接做扰动：六种扰动方式与分析流程

> 结论先说：CellGemma 不微调就能接六类扰动（小分子、基因敲低、基因激活、细胞因子、双基因组合、对照），
> 但**能信的是"排序 + 符号"，不是"幅度"**。下面每一类都给了必需字段、推荐 decoder 和验证过的命令。
> 本文所有结论来自本项目在 212 容器内的实测（Norman / Replogle / Tahoe 子集），不是论文转述。

---

## 1. 六种扰动方式

| type | 扰动族 | prompt 块（论文 Table M.1 格式） | 推荐 decoder | 典型来源 |
|---|---|---|---|---|
| `drug` | 小分子 | `Drug name:` / `Drug SMILES:` / `Concentration:`（必带单位）/ `Drug description:` | `tahoe`、`sciplex`、`l1000`、`emeraldbay` | Tahoe-100M、SciPlex、LINCS |
| `kd` | 基因敲低 | `Gene knockdown: GENE` + STRING 邻居句 | `k562`、`norman`、`nadig`、`jurkat` | Replogle、Norman、Nadig |
| `oe` | 基因激活/过表达 | `Gene activation: GENE` + STRING 邻居句 | `norman`、`tahoe` | Norman CRISPRa |
| `cytokine` | 细胞因子刺激 | `Cytokine stimulation: GENE`（如 IFNG、IL4、TGFB1） | `parse`、`dong` | Parse PBMC、Dong PBMC |
| `combo` | 双基因组合 | `Gene activation: A, B`（或 `Gene knockdown: A, B`） | `norman`、`tahoe` | Norman 组合、Tahoe 组合 |
| `vehicle` | 对照/溶剂 | `Vehicle control: no perturbation` | 任意 | 自建基线、阴性对照 |

补充说明：

- **浓度梯度**不是新类型，同一 `drug` 写不同 `concentration` 即可（如 `0.1 uM` / `1 uM` / `10 uM`）；论文里浓度必须带单位。
- **时间序列**模型没有显式 token，靠 description 里写处理时长（如 `48 h treatment`），属于弱条件化，别当定量依据。
- **基因族**（如 `CDKN1A` vs `TP53` 通路）没有"通路扰动"接口，只能逐个基因或做组合。
- **STRING 邻居句**（`BCL2L11 functional MCL1`）不是必需，但缺了会明显掉点；`annotations.py` 可自动拉取并缓存。

## 2. 输入只需要三样

```text
control.tsv      基因<TAB>log1p 平均表达（决定 Source 的 top-1000）
perturbations.csv  扰动表（见下）
decoder 目录     model/decoders/<dataset>
```

`perturbations.csv` 表头（空单元可留空）：

```csv
name,type,gene,drug,smiles,concentration,description,kg,cell_name,cell_line_description,kind
KLF1_kd,kd,KLF1,,,,,,K562,K562 is a chronic myeloid leukemia cell line.,Gene knockdown
CEBPA_oe,oe,CEBPA,,,,,,K562,K562 is a chronic myeloid leukemia cell line.,Gene activation
CEBPA_KLF1,combo,CEBPA;KLF1,,,,,,K562,K562 is a chronic myeloid leukemia cell line.,Gene activation
Dexamethasone,drug,,Dexamethasone,CC1(C)C2CCC1(CS(O)(=O)=O)C(=O)C2,1 uM,synthetic glucocorticoid,,A549,A549 is a lung adenocarcinoma cell line.,
DMSO,vehicle,,,,,,,K562,K562 is a chronic myeloid leukemia cell line.,
```

## 3. 一条命令跑完

```bash
# 只看支持哪些扰动（不加载模型）
python code/scripts/predict_perturbation.py --catalog

# 只生成 prompt，检查契约
python code/scripts/predict_perturbation.py --control-tsv ctrl.tsv \
  --decoder model/decoders/norman --csv perturbations.csv --dry-run --out /tmp/dry

# 真跑：每个扰动 3 条样本，2048 token
python code/scripts/predict_perturbation.py --control-tsv ctrl.tsv \
  --decoder model/decoders/norman --csv perturbations.csv \
  --samples 3 --max-new-tokens 2048 --out projects/repro/runs/20261204-pert
```

产出（每个扰动一个目录）：

```text
<name>/prompt.txt       实际 prompt（含 Source 与先验）
<name>/gen_0.txt ...    原始生成（已做空格/换行归一）
<name>/predicted.csv    gene, control, prior_delta, model_delta, predicted（按 |δ| 前 5000）
<name>/top_up.csv       预测上调前 50
<name>/top_down.csv     预测下调前 50
<name>/qc.json          条数/唯一率/重复率/截断/样本数
summary.csv             横向对照表
```

## 4. 分析流程（无微调，八步）

1. **定对照与背景**：选与数据同源的 control（伪 bulk 或单细胞均值），确认表达矩阵是 log1p 且无负值；Source 只取表达 top-1000，基因在 1000 名之外模型看不见。
2. **选 decoder**：按模态选（表 1）；跨模态不要硬套，跨细胞系优先 `tahoe`/`norman`，血液 PBMC 用 `dong`/`parse`。
3. **建扰动块**：按表 1 写字段；基因名用 HGNC 大写，药物用规范 SMILES（RDKit canonical）。
4. **定 regime 与先验**：默认 `cellline`（`Mean Cell Line prediction`）；没有同背景先验时退 `global`；两者都会把先验写进 prompt，模型只预测**残差**。
5. **生成**：`--samples 3`（要置信区间就 5–10），`temperature 0.7`（固定 seed），`max_new_tokens 2048`（要跑满 4,000 条才用 8192，吞吐会掉到 28 tok/s）。
6. **QC（先看再信）**：条数 ~450–950、唯一率 >0.9、长尾重复 <0.2、截断数=0 才算合格；不合格的样本整条丢弃，**不要截断后硬解**（decoder 的 N_up/N_down 是特征）。
7. **解码**：`task_index=0`、`rank_scope="sign"`、`sign_clamp=True`、幅度乘 `calibration.json` 的 α（Norman 0.10，K562 0.75）。这一步的输出才是"表达级预测"。
8. **评估（三把尺子）**：
   - **符号一致率**：生成列表里基因的 ± 与真实 Δ 符号一致的比例；≥0.8 可用。
   - **top-100 DE 召回**：生成的前 100 个基因命中真实显著基因的比例；≥0.6 可用。
   - **对先验的增益**：`r_model − r_prior` 的配对 bootstrap 下界 > 0；不显著就只能交付先验 + 排序。
   DEG 掩码用 Wilcoxon（Norman ≥4.2、Replogle ≥3.7、Tahoe ≥4.2），Pearson 只在掩码内算。

## 5. 什么情况下不要用模型幅度

本项目的实测边界（四组独立实验一致）：

- 生成列表的**符号**很强（CEBPA/TP73/HES7 的 sign_acc 0.95–1.00），**名次**中等（靶基因 median rank ≈8,000/33,694）；
- **幅度**不可靠：δ 的有效信息约为先验的 1–8%，最优收缩 α 只有 0.07–0.12（Norman）或 0.5–1.0（K562）；
- 打乱靶基因后相关性**不下降**（0.249 vs 0.278）→ 模型对"扰动是哪个基因"缺乏特异性，这是 cellgemma-brain 与 HF 讨论区一致的失败模式。

因此无微调的正确用法：

```text
检索/排序  ← 模型的生成列表（符号 + 名次）
幅度/表达  ← 先验 Δ̄（同背景），必要时再加 α·δ 做微调（α 由 calibration 定）
```

## 6. 已知坑

| 坑 | 现象 | 处理 |
|---|---|---|
| 单行输出 | 模型把整个列表写成一行空格分隔 | 解析时 `replace("\n"," ").split()`，只取以 +/- 开头的 token |
| 未结束的答案 | 一直列到上下文上限 | `max_new_tokens` 给足 + QC 判截断；截断样本丢弃 |
| 未列基因 | 仍会给"数据集平均变化" | 报告里必须标 `listed` 与否，否则会把默认值当预测 |
| 同一基因两边都列 | 16 条里 6 上 9 下 | 分别统计 up/down，不要相加；符号不一致就判"无方向" |
| 大小写 | h5ad 是 `C19orf26`，输入 `C19ORF26` | 统一 `.upper()` 后再查表 |
| 基因不在词表 | 生成 `OCC` 这类非基因 token | QC 里记 invalid，别静默当基因 |

## 7. 复现命令（本项目验证过的）

```bash
# Norman CRISPRa 12 靶（真实数据，M=3，2048 token）
python code/scripts/replicate.py --data data/curated/norman_sub.npz \
  --labels KLF1,BAK1,CEBPE,UBASH3B,ETS2,OSR2,SLC4A1,SET,ELMSAN1,MAP2K6,FOXF1,CEBPB \
  --decoder model/decoders/norman --kind "Gene activation" --samples 3 \
  --max-new-tokens 2048 --save-vectors --out projects/reproduction/runs/<ts>-norman

# 解码后按 DEG 掩码复算
python code/scripts/analyze_vectors.py --run <run>
```

指标口径、基线与结论见 `docs/13-paper-protocol.md` 与 `docs/09-first-replication.md`。
