# 07 · 论文图表产物清单（Figure / Table 索引与复现状态）

来源：`D:\虚拟细胞\research\cellgemma-report.txt`（92 页，`===== PAGE n =====` 标记，正文 22,567 行）。
方法：先按 `^(Figure|Fig\.|Table|Extended Data)[ ]?[0-9]` 抓标题行，再逐段读标题后的完整 caption；附录图按 `^Figure A\.\d+ \|` 抓。
**结论先说**：主文 **6 张 Figure（Figure 1–6）、0 张编号 Table**；附录 **Figure A.1–A.18（18 张）**、**Table A.1–A.21 及以上（正文引用到的最小编号是 A.1、最大是 A.21）**。主文所有定量对比都放在图上，表只出现在附录（`Supplementary Tables A.17 to A.20`、`Supplementary Table A.21` 等被正文直接引用）。

"我们的复现状态"三档定义：
- **可复现**：输入数据我们已有（或可从 HuggingFace 公开资产拿到），跑我们 `code/scripts/*` 就能出图。
- **需数据**：方法与代码能做，但缺论文用的那份输入（32 settings 清单、基线模型预测、各数据集体量级数据等）。
- **不可得**：需要重训模型（GPU 集群）或湿实验（流式、CAR-T 共培养），本仓库不具备条件。

---

## 一、主文 Figure 1–6

### Figure 1 | 架构总览 + 32 settings 评测 + 前瞻验证
**caption 原文**（`cellgemma-report.txt:356-371`）：

> Figure 1 | Overview of CellGemma. (a) CellGemma receives a baseline cell sentence, a perturbation descriptor (a SMILES string for small molecules or a textual interactome sequence for genetic and cytokine targets), and biological priors. The model generates a signed residual response sequence of differentially expressed genes (DEGs) encoding deviations from the population mean effect. Dedicated gene-native tokens eliminate sub-word fragmentation, and an expression reconstruction decoder maps generated token sequences back to continuous expression profiles. Training on 564 million cells (500 billion tokens) combines pretraining on unperturbed single-cell atlases with fine-tuning across 10 perturbation datasets spanning small-molecule, genetic, cytokine, and clinical tumor microenvironment (TME) cohorts covering 235 cell lines. (b) Evaluation across 32 settings spanning small-molecule, genetic, cytokine, and clinical TME cohorts. Gray indicators mark settings unsupported by baseline models due to architectural or modality constraints. The rightmost columns show Benchmark Score (raw Pearson Δ averaged across all settings, with missing settings scored as zero) and Normalized Recovery (fraction of achievable signal recovered between control and empirical replicate agreement, averaged across applicable settings). (c) Prospective validation in GPNMB-low or -negative thyroid carcinoma (Section 3): target–drug concordance across virtual genetic and small-molecule screens prioritizes candidate antigen modulators led by EPHA2–NVP-BHG712, inducing cell-surface GPNMB expression and sensitizing select tumor cells to GPNMB CAR T cell killing.

| 需要的数据 | 我们的复现状态 |
|---|---|
| (a) 架构示意图：纯图形，无数据；可用 model card 的两阶段流程重画 | **可复现**（重画，无需数据） |
| (b) 32 个 setting 的完整清单（数据集 × regime × modality）+ 每个 setting 上 9 个方法的 Pearson Δ + Benchmark Score / Normalized Recovery 聚合口径 | **需数据**：缺 settings 清单与基线预测；聚合口径可从论文正文 §2.2 复刻 |
| (c) 甲状腺虚拟筛选：4 个细胞系基线表达 + 19,880 基因 kg_sentences + 15,000 化合物 SMILES + 10 repeats | **需数据**：`controls_sample.json` 只有 k562/tahoe 两个 key（见 06 §1.4 引用的 kit 验证记录），甲状腺细胞基线需自备伪 bulk |

### Figure 2 | 评测框架 + 聚合表现（原始分数矩阵与七个泛化 regime）
**caption 原文**（`:1017-1028`）：

> Figure 2 | Benchmark framework and aggregated performance. (a) Raw scores across primary metrics DEG 𝑅2 at 𝑘=20, 100 and ROC-AUC; Pearson Δ in Figure 1, with Benchmark Score and Normalized Recovery at right; gray or hatched tiles indicate architectural or modality incompatibility. On DEG 𝑅2 (𝑘=20), all deep-learning and foundation models except GEARS average below the unperturbed control (worse than predicting no change), whereas the summary-statistic baseline Rhaister is restricted to 13 seen-perturbation settings (where CellGemma outperforms it head-to-head: 0.563 vs. 0.516 at 𝑘= 20, and 0.501 vs. 0.448 at 𝑘= 100). Ranking-based methods partially recover on ROC-AUC, reflecting an advantage in gene-set discrimination over magnitude prediction, whereas CellGemma is the only broad-coverage model that surpasses the mean-shift baseline across all four primary metrics. (b) Seven generalization regimes ordered by test-time withholding (teal: observed in training; coral: withheld), progressing left to right from unseen perturbation–cell line pairs to dual-gene perturbations with both targets unseen. Labels denote modalities (D: small-molecule, CY: cytokine, G: genetic, CL: clinical) and each regime's share of the 32 settings.

| 需要的数据 | 我们的复现状态 |
|---|---|
| (a) 4 个指标 × 32 settings × 9 方法的分数矩阵（每格一个数）+ 缺失格标记 | **需数据**：等价于"拿到别人的 benchmark 结果表"。我们只能自算 CellGemma 列 + mean-shift 列 |
| (b) 7 个 regime 的定义、模态标签、各 regime 占 32 settings 的比例 | **可复现**：纯元数据，一张 YAML/CSV 就能画；这是全文**最便宜的一张图** |

### Figure 3 | 只有 CellGemma 恢复出真实生物信号（Normalized Recovery + Parse UMAP）
**caption 原文**（`:1165-1179`）：

> Figure 3 | CellGemma recovers biological signal that other methods do not resolve. (a) Each dot indicates a method's Normalized Recovery averaged across applicable settings, scaled from zero (unperturbed control; predicting no change) to one (empirical upper bound). The dashed vertical line marks the mean-shift baseline, and open circles denote non-learned references. Shading distinguishes predictions worse than no change (below control), no value beyond lookup (between control and mean shift), and genuine cell-specific signal recovery (above mean shift). On magnitude metrics (Pearson Δ, DEG 𝑅2), all seven published deep-learning and foundation models fall below the mean-shift baseline; only CellGemma (across all 32 settings) and the seen-perturbation summary-statistic baseline Rhaister (restricted to 13 seen-perturbation settings) surpass the mean-shift reference. On ranking metrics such as ROC-AUC, the ordering partially inverts, reflecting an advantage in gene-set discrimination over magnitude prediction (Section 2.2). (b) Uniform Manifold Approximation and Projection (UMAP) embeddings of predicted versus observed perturbation responses on the Parse cytokine dataset, the only perturbation modality compatible with all benchmarked architectures. Each panel plots unperturbed control cells (gray), observed perturbed cells (yellow), and model-predicted cells (colored). CellGemma produces clear separation between perturbed and control populations, whereas other methods show partial or negligible separation.

配套正文数字（`:1180-1187`）：Rhaister 42.9%（13 settings）、mean shift 37.5%、CellGemma 50.5%（同 subset）；32 settings 的 Benchmark Score：CellGemma 0.426 / mean shift 0.285 / TxPert 0.250 / Rhaister 0.148；Pearson Δ 逐 setting 超越 mean-shift 的比例：CellGemma 32/32（100%）、Rhaister 12/13（92%）、TxPert 10/30（33%）、GEARS 0/16（0%）。

| 需要的数据 | 我们的复现状态 |
|---|---|
| (a) 每方法 × 可用 settings 的 Normalized Recovery 均值 + "empirical upper bound"（重复实验一致性）定义 | **需数据**：需要基线方法的 NR 值；上界需要每个数据集的重复测量 |
| (b) Parse cytokine 数据集（control + 观测扰动 + 每模型预测的细胞级表达）+ UMAP 参数 | **需数据**：Parse 数据公开，但"每模型预测"要重跑 7 个架构 |

### Figure 4 | 数据广度 > 数据体量（5/10/25/100% × 三种抽样）
**caption 原文**（`:1343-1352`）：

> Figure 4 | Breadth of training data matters more than its volume. CellGemma trained on 5%, 10%, 25% or 100% of the training mixture, subsampled at random (blue; fewer observations of every perturbation and context), by perturbation (red; fewer distinct perturbations) or by cell line (green; fewer cellular contexts). Models evaluated at each data fraction were trained with identical optimization steps and compute budgets, with the full 100% model shared across all three subsampling regimes. (top) Benchmark Score, and (bottom) Normalized Recovery, across all 32 held-out settings and by modality. Solid gray line: the strongest published baseline in each panel, trained on 100% of the data. Dashed yellow line: the mean-shift reference. The cytokine panel shows Parse only, the one cytokine dataset that both breadth studies subsampled as intended (Dong was subsampled uniformly in both). Dashed curves (perturbation study, clinical; cell-line study, genetic) contain only uniformly subsampled datasets.

| 需要的数据 | 我们的复现状态 |
|---|---|
| 3 种抽样 × 4 个比例 = 12 个重训模型（100% 共用，实际 10 次新训）+ 每次训练的 compute/loss 记录 + 32 settings 复评 | **不可得**：需要论文级训练算力（500B tokens 预训练 + 微调） |

### Figure 5 | 虚拟遗传/药理筛选提名 GPNMB 表面调节剂
**caption 原文**（`:1549-1564`）：

> Figure 5 | Virtual genetic and pharmacological screens nominate GPNMB surface modulators in thyroid carcinoma. (a) Schematic illustrating the proposed rationale to use CellGemma-guided perturbations to increase cell-surface GPNMB expression and enhance susceptibility to GPNMB CAR T cell killing. (b) Baseline cell-surface GPNMB expression in FTC-133 (GPNMBPositive), B-CPAP (GPNMBLow), IHH-4 (GPNMBNegative), and TPC-1 (GPNMBNegative) thyroid carcinoma cell lines, assessed by non-permeabilized flow cytometry using the CR011 anti-GPNMB antibody compared to secondary-only controls. Two replicates are shown per condition. (c) Integrated virtual genome-wide knockdown (19,880 genes) and small-molecule (15,000 compounds) screens across B-CPAP, IHH-4, and TPC-1 cells, with ten prediction repeats per perturbation. Target–drug concordance, together with viability, druggability, and toxicity considerations, prioritized candidate interventions predicted to increase GPNMB expression. (d) Representative flow cytometry of cell-surface GPNMB following 48 h treatment with NVP-BHG712 (2.5 𝜇M), marimastat (20 𝜇M), or DMH-1 (10 𝜇M) in B-CPAP, IHH-4, and TPC-1 cells. Vehicle-treated controls are shown in gray. Two replicates are shown per condition. (e) Concentration-dependent changes in cell-surface GPNMB expression following 48 h treatment with NVP-BHG712 (0.31–5 𝜇M), DMH-1 (1–20 𝜇M), or marimastat (20–50 𝜇M) across B-CPAP, IHH-4, and TPC-1 cells. Bars show GPNMB median fluorescence intensity (MFI) across two replicates (open circles).

正文规模（`:1569-1572`）：19,880 基因 + 15,000 化合物 × 3 细胞 × 10 repeats = "more than one million predicted perturbation profiles"。

| 需要的数据 | 我们的复现状态 |
|---|---|
| (a) 示意图 | **可复现**（重画） |
| (b)(d)(e) 流式细胞术（CR011 抗体、MFI、两复孔） | **不可得**（湿实验） |
| (c) 三个甲状腺细胞系基线表达 + 19,880 基因句 + 15,000 SMILES + 10 repeats 的预测与 Z-score 一致性过滤 | **需数据**；规模上我们只能做"抽样版"（例：200 基因 × 300 化合物 × 3 细胞 × 5 repeats ≈ 9,000 次生成，8-bit 单卡约需数天） |

### Figure 6 | 药理诱导 GPNMB 增强 CAR-T 杀伤
**caption 原文**（`:1811-1822`）：

> Figure 6 | Pharmacological GPNMB induction enhances GPNMB CAR T cell killing in select thyroid carcinoma models. (a) Workflow schematic illustrating 48 h single-agent pretreatment of B-CPAP, IHH-4, and TPC-1 cells, drug removal, co-culture with matched untransduced (UTD) control or GPNMB CAR T cells, and real-time GFP+ imaging. (b) Real-time co-culture trajectories (0–72 h normalized tumor area, %; mean ± s.d. across human Donors 578 and 675) in cells pretreated for 48 h with vehicle, NVP-BHG712 (2.5 𝜇M), marimastat (20 𝜇M), or DMH-1 (10 𝜇M) and co-cultured with GPNMB CAR T cells at 2 × 104 viable CAR-positive cells per well (solid lines) or matched UTD controls (dashed lines; vertical dotted line marks ∼49 h representative imaging). (c) Representative GFP fluorescence microscopy (2 × 2 per line: ND578 UTD [top] vs. GPNMB CAR [bottom]; vehicle [left] vs. NVP-BHG712 [right]) at 48.7 h in B-CPAP, 48.5 h in IHH-4, and 49.2 h in TPC-1. (d) Quantification of tumor area ∼49 h following T cell addition. UTD (light gray) and GPNMB CAR (colored) (% of baseline; bars show two-donor mean ± s.d., with individual values for Donor 578 [circles] and Donor 675 [squares]).

| 需要的数据 | 我们的复现状态 |
|---|---|
| 全部为湿实验（共培养、活细胞成像、双供者） | **不可得** |

---

## 二、附录 Figure A.1–A.18

说明：附录图我只读到 caption 的**首行**（截断），下表"caption 首行"为原文逐字摘录；完整 caption 需要按行号去 `cellgemma-report.txt` 展开。

| 编号 | caption 首行（原文，截断） | 需要的数据 | 我们的复现状态 |
|---|---|---|---|
| A.1 `:3712` | Figure A.1 \| Overview and composition of the CellGemma training corpus. Hierarchical radial | 语料清单（10 个扰动数据集 × 细胞数/token 数的层级统计） | **需数据**（数据集清单公开可查，精确 cell/token 数需作者口径） |
| A.2 `:3877` | Figure A.2 \| Breadth and multi-modal diversity of the CellGemma perturbation corpus. Structured | 同上 + 模态/细胞系覆盖矩阵 | **需数据** |
| A.3 `:3935` | Figure A.3 \| Token length distributions for input prompts and output targets with base vs. | tokenizer + 若干 prompt 的长度分布（base vs. 新 tokenizer） | **可复现**：tokenizer 公开，长度统计只花 CPU |
| A.4 `:4164` | Figure A.4 \| Expression reconstruction decoder performance on held-out unseen perturbations | 每个 decoder 在 unseen 扰动上的表达重建指标 | **需数据**（需 predictions + 真值；decoder 公开） |
| A.5 `:4399` | Figure A.5 \| Predictive accuracy is not explained by inference cost. Each panel shows one evaluation | 各方法的推理成本（token 数/秒/显存）+ 精度 | **需数据**（成本可自测，精度需基线） |
| A.6 `:4443` | Figure A.6 \| Training loss against cumulative training compute across data-scaling regimes. | 训练日志（loss vs FLOPs，12 个 run） | **不可得**（需重训） |
| A.7 `:4692` | Figure A.7 \| Data scaling of CellGemma for each subsampling strategy. CellGemma trained on 5%, | 同 Figure 4 的逐 setting 版本 | **不可得** |
| A.8 `:5211` | Figure A.8 \| Ablation of residual formulation across all 32 benchmark settings. Setting-level scores, | 残差形式消融的重训模型 + 32 settings 复评 | **不可得** |
| A.9 `:5465` | Figure A.9 \| Ablation of STRING knowledge-graph conditioning. Setting-level scores, Benchmark | STRING 条件消融的重训 | **不可得** |
| A.10 `:5698` | Figure A.10 \| Ablation of the expression reconstruction decoder objective across all 32 benchmark | decoder 目标消融的重训 | **不可得** |
| A.11 `:8095` | Figure A.11 \| CellGemma's performance measured by distribution-level distances. (top) MMD | 细胞级预测分布 + MMD / 1-Wasserstein（正文 `:8104` 提到 "1-Wasserstein distance across differentially expressed genes"） | **需数据** |
| A.12 `:22132` | Figure A.12 \| Single-dose 48 h surface GPNMB flow cytometry screen across B-CPAP, IHH-4, | 流式（湿实验） | **不可得** |
| A.13 `:22183` | Figure A.13 \| Multi-line 48 h concentration–response flow cytometry titration of NVP-BHG712. | 流式（湿实验） | **不可得** |
| A.14 `:22232` | Figure A.14 \| Multi-line 48 h concentration–response flow cytometry titration of DMH-1. | 流式（湿实验） | **不可得** |
| A.15 `:22269` | Figure A.15 \| Multi-line 48 h concentration–response flow cytometry titration of marimastat. | 流式（湿实验） | **不可得** |
| A.16 `:22364` | Figure A.16 \| Real-time co-culture kinetics, untransduced T cell controls, and GFP fluorescence | 共培养成像（湿实验） | **不可得** |
| A.17 `:22456` | Figure A.17 \| Real-time co-culture kinetics, untransduced T cell controls, and GFP fluorescence | 共培养成像（湿实验） | **不可得** |
| A.18 `:22556` | Figure A.18 \| Real-time co-culture kinetics, untransduced T cell controls, and microscopy for | 共培养成像（湿实验） | **不可得** |

---

## 三、附录 Table A.x

正文正式引用的编号表（**未获取到 caption 原文**，只有被引用处的上下文）：

| 编号 | 正文引用处 | 我们从上下文能推断的内容 | 状态 |
|---|---|---|---|
| Table A.4 | `:1233` "reconstruction decoder are reported in Supplementary Section A.3.2 (Figures A.8 to A.10; Tables A.4 …" | 表达重建 decoder 的指标表 | **未获取到**（引用被打断，caption 未读到） |
| Tables A.17–A.20 | `:8101` "with s.e.m. are given in Supplementary Tables A.17 to A.20" | 各方法分布距离（MMD/1-Wasserstein）的均值 ± s.e.m. | **未获取到** |
| Table A.21 | `:1580`、`:3218` "post-filter compound ranks (higher score = stronger concordance; Supplementary Table A.21)" | 15,000 化合物过滤后的排名与 target–drug concordance 分数 | **未获取到** |

主文**没有 Table 1..M**：全文 `^Table [0-9]` 零命中，所有定量对比都在 Figure 1–6 的面板里。这对我们有利——"复现论文的表格"实际是"复现 6 张图的每个面板 + 附录 18 张图"。

---

## 四、按"我们能不能做"重排：一张施工优先级表

| 优先级 | 图/面板 | 理由 |
|---|---|---|
| P0 | **Figure 2b**（7 个 regime 的示意与占比） | 纯元数据，零新数据即可复现；是全文评测框架的"地图"，先画它才能定义我们的 setting 清单 |
| P0 | **Figure 3a**（Normalized Recovery 点图） | 只需"每方法每 setting 一个分数"，我们先能填 CellGemma 与 mean-shift 两条线，基线留空并标注"待补"，图依然成立且信息量最大 |
| P1 | **Figure 1b / 2a**（32 settings 分数矩阵） | 与 P0 同源数据；但要 9 个基线，需先解决"别人的预测从哪来" |
| P1 | **Figure A.3**（token 长度分布） | CPU 可做，且直接服务我们的 max_new_tokens 长度取舍（G2） |
| P2 | **Figure 5c** 的抽样版（200 基因 × 300 化合物 × 3 细胞 × 5 repeats） | 唯一能由我们单卡完成的"前瞻验证"风格图；规模缩小必须在图注里明写 |
| — | Figure 4、A.6–A.10（训练/消融）、Figure 5b/d/e、6、A.12–A.18（湿实验） | 明确写出"本仓库不复现"，并在 report 里引用先行工作的数字（如 imm 的 n=10 配对表）作为替代证据 |

---

## 五、复现状态汇总

- 主文 6 图：**可复现 2 个面板**（1a 纯示意图、2b regime 元数据）+ 附录 A.3 归下一条；**需数据 8 个面板**（1b/1c、2a、3a、3b、4、5、6 里的量化面板）；**不可得 4 类**（训练/消融、流式湿实验、共培养成像、CAR-T 杀伤实验）。
- 附录 18 图：**可复现 1**（A.3）、**需数据 5**（A.1、A.2、A.4、A.5、A.11）、**不可得 12**（A.6–A.10 的 5 张训练/消融 + A.12–A.18 的 7 张湿实验）。
- 附录表 3 组（A.4、A.17–A.20、A.21）：**全部未获取到 caption**，需在拿到补充材料 PDF 后补，届时可并入本表第四节。
