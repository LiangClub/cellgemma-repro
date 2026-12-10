# CellGemma 用了哪些单细胞图谱、细胞类型标签怎么定、我们要不要对齐

> 结论先说：**CellGemma 没有任何统一的细胞类型本体，标签是各数据集自带的自由文本，跨数据集并不一致**（Parse 用 `CD4 Naive / CD4 Memory / Treg`，Dong 用 `CD4 T`）。
> 所以我们的图谱**不需要为了「喂给模型」而重标注**；需要对齐的是另外三件事：跨队列分析用的映射表、prompt 里的细胞描述文本、以及自训 decoder 的「域」定义。

## 1. 预训练用了哪些图谱

| 语料 | 占比 | 规模与内容 | 出处 |
|---|---|---|---|
| CZ CELLxGENE & HCA | 45% | **717 个**公开 scRNA-seq 数据集，覆盖多组织、原代细胞类型、发育阶段 | 论文 M.2.1 |
| scBaseCount | 45% | **24 个物种**、10 类单细胞任务分布的人与模式生物图谱 | 论文 M.2.1 |
| WikiCrow | 10% | 文献来源的蛋白编码基因功能摘要（知识库，不是表达数据） | 论文 M.2.1 |

- CPT 规模：**445M cell sentences / 500B tokens**（摘要处写 564M cells，含 SFT 侧）。
- CPT 的输入就是**基因 token 序列**（式 M.1：表达>0 的基因按表达降序取 top-1,000），**不带任何细胞类型文本**。
- 也就是说：细胞类型在预训练阶段**只通过表达谱本身**进入模型。

## 2. 微调（SFT）用了哪些数据集

10 个数据集、**118M profiles**、**15,905 个扰动**、**235 个细胞系**、**20 个组织谱系**、13,000 steps：

- 小分子：Tahoe-100M（50 个细胞系）、LINCS L1000（bulk）、EmeraldBay（iPSC）、SciPlex（A549/K562/MCF7）
- 遗传：Norman（K562）、Nadig & Replogle（K562/Jurkat/HepG2/RPE1）、VCC
- 免疫与临床：Parse 10M PBMC、Dong PBMC、TISCH2（20 个临床 cohort）

细胞类型/细胞系在这里才第一次以**文本**形式出现。

## 3. 标签规则：没有本体，只有自由文本

论文里细胞背景由两个字段承载（Table M.1/M.3）：

```
Cell name: CVCL_0399
Cell line description: LoVo (CVCL_0399): A human colorectal adenocarcinoma cell line derived from a ...
```

```
Cell name: K562
Cell line description: The K562 cell line is a non-adherent, immortalized human chronic myeloid leukemia ...
```

对原代细胞，`Cell name` 填的是**各数据集自己的注释名**，论文原文就是这么写的：

- Parse 10M PBMC：「Profiles are annotated by cell type, donor, and cytokine condition」，其 unseen-cell-type 留出用的是 **`CD4 Naive`、`CD4 Memory`、`Treg`**；
- Dong PBMC：同一留出用的是 **`CD4 T`**（更粗的一档）；
- TISCH2：20 个临床 cohort 各自的注释。

三条可直接引用的事实：

1. **没有 Cell Ontology（CL）ID、没有 CELLxGENE `cell_type_ontology_term_id` 的映射表**；论文全文没有出现 CL 编号。
2. **同一篇论文里两个数据集的 T 细胞标签粒度不同**（`CD4 Naive/CD4 Memory/Treg` vs `CD4 T`）——说明作者没有做跨数据集标签统一。
3. **训练时元数据以 p=0.5 独立丢弃**（compound name、mechanism、**cell line**、disease context），另有 p=0.5 把所有辅助元数据整体抹掉（M.1.1「Stochastic Metadata Dropout」）。模型被显式训练成**不依赖标签也能预测**。

补充：`unseen cell type` 是**数据集内部**定义的留出（PBMC 两个数据集都把 CD4 区室留出），不是跨数据集的本体级留出。

## 4. 第三方证据：细胞身份对预测的贡献很小

- `alex00010/CellGemma-measured`（Zenodo 24933554，32 条免 GPU 实测）：**名次（rank）解释 85–91% 的方差，细胞身份只占约 1%**；把基因从头移到尾对 delta 的影响是基线 p10→p90 的 17–23 倍。
- `cwlachap/CellGemma-ranking-ood`：OOD 下模型静默不终止，**决定性因素是 `Source:` 的构造约定，而不是细胞身份**。
- `antoine-olivier/ai-safety-CellGemma-xray`：13/13 decoder 尾部符号翻转；只有 k562/tahoe 带真实对照细胞，其余 11 个 decoder 用的是模型内存储的 stand-in baseline。

→ 模型对「细胞类型标签」的依赖，远小于对**表达谱本身**和**列表名次**的依赖。

## 5. 我们图谱的现状

- 两层注释：`celltype`（5 大群：Bcell / Myeloid / Tcell / Epithelial / Stromal）+ `Anno`（**47 个亚群**）。
- 命名风格是「簇号 + 粗类型 + 标志基因」，例如 `C0_CD4T_naive_IL7R`、`C3_TAM_SPP1`、`C2_Treg_FOXP3`、`C1_iCAF_CFD`。
- 这是**数据集内自洽、跨数据集不可比**的命名，和 CellGemma 训练时的标签形态其实同构（都是自由文本 + 粒度不一）。

## 6. 要不要对齐？分三件事看

### 6.1 为了「喂给模型」——不需要

模型只吃两样东西：`Source:` 的 top-1,000 基因序列 + 一段细胞描述文本。它没有类型通道、没有本体查询、训练时还把标签以 50% 概率丢掉。把 47 个亚群重标成 CL 标准名，对预测结果不会有可测的影响（按 measured 的 1% 方差估计）。

### 6.2 为了「我们自己分析」——需要一张映射表，但不必改原始注释

必须做的三件小事（成本以小时计，不是以周计）：

1. **建三级映射表** `datasets/atlas-zuominglei/qc/celltype_map.csv`：
   `Anno`（47）→ `celltype_coarse`（5）→ `CL term`（如 `CL:0000624 CD4-positive, alpha-beta T cell`）+ `is_immune` + `is_tumor`。
   用途：病人级聚合权重、细胞类型归因（我们已有 T 0.827 / 上皮 0.577 那张表）、跨队列比较、外部队列对齐。
2. **prompt 文本改用粗粒度名**。我们现在写的是 `Cell name: patient tissue`——这是**训练分布外的措辞**（论文里这个字段要么是细胞系名、要么是数据集自带的细胞类型名）。改成按条件填，例如：
   - 上皮条件：`Cell name: NSCLC tumor epithelial cell` + `Cell line description: Primary human lung adenocarcinoma epithelial cells from a treatment-naive biopsy.`
   - T 细胞条件：`Cell name: CD8+ tumor-infiltrating T cell` + 对应描述。
   这一条是**唯一可能改变模型输出的动作**，且方向明确（更接近训练分布）。
3. **跨队列/外部验证时对齐到粗粒度**。GSE343205（bulk）没有单细胞标签，只能按 signature 比；GSE207422 的单细胞标签体系与我们的不同，必须靠映射表落到 5 大群才能比。

### 6.3 为了「按细胞类型建模」——不建议，且已有反证

- decoder 的 13 维输入**没有类型通道**，类型只能通过 `x_base`（该条件的基线表达）间接进入；拆开单训只是把样本切小。
- 我们自己的 A/B 轨就是证据：A（5 大群混训）`sign_acc 0.671 / overlap100 0.182`；B（47 亚群）`0.716 / 0.239`，但两者**都打平先验、且打乱靶基因后相关系数更高**——说明瓶颈不在类型粒度。
- 论文的架构选择也印证：它用**数据集级 decoder**（13 个），而不是细胞类型级 decoder。

如果将来要做「类型条件化生成」，正确做法是像 CPA（[MSB 2023](https://link.springer.com/article/10.15252/msb.202211517)）那样把 `cell_type` 作为**协变量键**进模型结构，或像 OCOO-T 那样做双条件 CFG——那是改架构，不是改标签。

## 7. 落地清单

| 动作 | 是否必须 | 成本 | 影响 |
|---|---|---|---|
| 建 `celltype_map.csv`（Anno → 5 群 → CL） | 必须 | 2–3 h | 分析/归因/外部对齐 |
| prompt 的 `Cell name` 按条件写具体类型 | 建议 | 1 h + 1 次生成对照（3 条件） | 可能改善输出（未验证） |
| 把 47 亚群重标成 CL 标准名 | 不必 | 数天 | 预计无可测影响 |
| 按细胞类型单训 decoder | 不建议 | 数天 | 已证更差（数据变小） |
| 类型条件化生成（CPA/CFG 式） | 未来选项 | 改架构 + 重训 | 需要 ≥30–50 例/类型 |

## 8. 复跑与出处

- 论文全文：`D:\虚拟细胞\research\cellgemma-report.txt`（CPT/SFT 在 §M.2.1–M.2.2；prompt 在 §M.1.1 与 Table M.1–M.3；元数据 dropout 在 §M.1.1）
- 我们的注释分布：`datasets/atlas-zuominglei/pseudobulk/anno/groups.csv`（47 个 `Anno`，含 `n_cells`）
- 细胞类型归因：`repro-repo/docs/53`、`reports/celltype_attribution.json`
- 第三方：`alex00010/CellGemma-measured`（Zenodo 24933554）、`cwlachap/CellGemma-ranking-ood`、`antoine-olivier/ai-safety-CellGemma-xray`
