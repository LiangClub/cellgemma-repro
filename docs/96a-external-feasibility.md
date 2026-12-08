# 96a 外部队列可验证性（CPU 阶段盘点）

日期：2026-12-08　作者：external-agent　状态：**CPU 盘点完成；GPU 生成/解码待 gen-runner 让出 GPU**

配套：`docs/94-two-route-eval.md`（任务规格）、`docs/96-external-results.md`（GPU 阶段结果，待写）。

## 0. 一句话结论

两个外部 NSCLC 新辅助免疫化疗队列**可以做"列表层 + 解码层 + 签名位移"三类指标**，但**五项配对指标（r_listed / r_all / sign_acc / overlap100 / NR）在两个队列上都不可计算**——因为它们全部需要"同一病人的治疗后表达谱"作为真值 δ，而 GSE343205 只有治疗前活检（0 例治疗后样本），GSE207422 的 bulk 也全部是治疗前（0 例配对），scRNA 虽有 12 例治疗后标本但**每个病人只取了一个时间点**（P01–P15 各 1 例，0 对配对），且治疗前样本只剩 3 例、其中 MPR 阳性 0 例。

因此外部评估的定位调整为：**"管线可跑通 + 数值可复现 + 双路线一致"的外部压力测试**，外加一项**有标签支撑的描述性指标**（4 免疫签名位移对 MPR 的 AUC，L0 口径，不进 R1/R2 比较），并如实标注五项指标为 not-computable。

---

## 1. 队列清单与实测属性

数据位置：容器 `cellgemma:/work/datasets/external/{GSE343205,GSE207422}`（本地 `D:\虚拟细胞\datasets\external\...` 同名同内容）。

| 项 | GSE343205 | GSE207422 (bulk) | GSE207422 (scRNA) |
|---|---|---|---|
| 平台 | bulk RNA-seq（TPM 矩阵） | bulk RNA-seq（log2TPM） | 10x scRNA（UMI 矩阵） |
| 矩阵文件 | `Training68_TPM.tsv.gz` + `Validation61_TPM.tsv.gz` | `GSE207422_NSCLC_bulk_RNAseq_log2TPM.txt.gz` | `GSE207422_NSCLC_scRNAseq_UMI_matrix.txt.gz`（184 MB） |
| 维度 | 18,684 基因 × 68 / 61 列 | 58,387 行 × 24 列 | 24,293 基因 × 92,330 细胞 |
| 基因 ID | **symbol**（ENSG 命中 0） | **symbol**（含 5S_rRNA 等非编码） | symbol |
| 数值尺度 | **TPM**，列和 9.959e5–9.989e5（100% 在 ±1%） | **log2(TPM+1)**，0–17.381，零占比 0.547 | 原始 UMI 计数 |
| 样本 | **129 例**（68 + 61） | **24 例**（24 个病人，每病人 1 例） | **15 例**（P01–P15，每人 1 例；metadata 19 行 = 15 数据 + 4 行注释脚注） |
| 取材时点 | 全部 `pretreatment tumor biopsy` | 全部 Pre-treatment（`Pre-treatment biopsy` 21 + `Pre_biopsy` 3） | Pre-treatment biopsy **3** / Post-treatment surgery **12** |
| 组织学 | squamous 99 / adenocarcinoma 28 / other NSCLC 1 / NOS 1 | 表内有 Pathology 列 | — |
| 治疗 | Chemo+IO 64 + "chemotherapy plus immunotherapy" 59 + Chemo then IO 2 + 其他 4 | 特瑞普利/卡瑞利珠/信迪利/替雷利珠 + 铂类双药 | 同左（PD1 抗体：Toripalimab/Camrelizumab/Sintilimab） |
| 结局标签 | `MPR` 0/1 → **MPR 20 / non-MPR 109**（train 15/53，val 5/56） | 原文 `NMPR 15 / MPR 4 / MPR (pCR) 5` | `NMPR 10 / MPR 3 / pCR 1 / NE 1 + 空 4` |

### 1.1 与既有文档的口径冲突及裁定

| 冲突点 | 旧文档说法 | 实测 | 裁定 |
|---|---|---|---|
| GSE343205 样本量 | docs/51「128 例」 | **129 例**（68+61，metadata 129 行，矩阵列名 129 个，`library_name` 100% 对齐） | 以 129 为准；128 疑为早前单队列（Training68+Validation60）笔误 |
| GSE343205 MPR 数 | docs/51「MPR 20 / non-MPR 108」 | **MPR 20 / non-MPR 109**（20+109=129） | 以 20/109 为准 |
| GSE207422 MPR 数 | README、docs/52 表「24 例 MPR 4」；docs/52 §6「MPR 9/NMPR 15」 | 字面 `MPR` 4、`MPR (pCR)` 5、`NMPR` 15 | **主口径 = 临床 MPR = MPR ∪ pCR = 9/24（37.5%）**，因 pCR 是 MPR 的子集（≤10% 活肿瘤细胞包含 0%）；字面 4 作为敏感性口径并列报告 |
| GSE207422 scRNA 样本 | README「20 样本」 | metadata 15 例真实样本（19 行含 4 行定义脚注） | 以 15 为准 |

---

## 2. 基因空间覆盖率（18,238 词表）

词表：`data/samples/k562_vocab_tokens.txt`（18,238 个裸 symbol，与 `model/weights/controls_sample.json["k562"]["genes"]` 集合完全相同）。匹配规则：symbol 大写化后精确匹配（734 个 symbol 原始大小写不规范，大写化多救回 193 个）。

| 队列 | 队列基因数 | 命中空间 | 占队列 | 占空间 | 空间内 1,810 基因该队列测不到 | 每样本空间内实测基因数 |
|---|---|---|---|---|---|---|
| GSE343205 | 18,684 | **16,428** | 87.93% | **90.08%** | 1,810 | 2,755 / 13,602 / 14,893（min/med/max） |
| GSE207422 bulk | 58,387 | **16,969** | 29.06% | **93.04%** | 1,269 | 14,170 / 14,892 / 15,323 |
| 两队列并集 | — | **16,979** | — | **93.10%** | 1,259 | — |

- 仅 GSE343205 测到 10 个、仅 GSE207422 测到 551 个、两者共有 16,418 个。
- 两队列都测不到的词表基因 **1,259 个**（6.90%）：其来源是 HGNC 新旧命名差异（例如 AARS1/ABHD18/ABITRAM/ABRAXAS1/ACOD1 这类 2020 年后重命名），旧 symbol 在外部矩阵里存在但不在词表内。生成 prompt 时按词表空间取 top-1000，因此这 1,259 个基因**不会进入 Source 列表**，也不影响可编码性。
- **每样本覆盖率差异大**（GSE343205 最小 2,755/18,238 = 15.1%），但 top-1000 Source 由该样本自身表达排序决定，低覆盖样本仍能凑满 1,000 个非零基因（实测 129/129 样本均满 1,000，`n_distinct_source_genes` 5,683）。
- 对照内部：内部 36,129 空间里只有 17,676（48.9%）在词表内，但**每个条件 top-1000 平均 90.5% 在词表内**（单条件实测 878/1000）——即内部 Source 有 ~9.5% 的词表外基因被编码成 OOV，而外部按词表空间取 top-1000 是 100% 在词表内。这是外部与内部的**一处结构性差异**，已记录在 §6。
- **tokenizer 词表 ≠ 数据集基因表**（2026-12-08 实测，只加载 tokenizer，未占 GPU）：tokenizer 共 282,240 token，`B2M`→[279622]、`HLA-A`→[278168]、`TAP1`→[267590]、`PSMB8`→[279871] 均为**单 token**；但它们在 18,238 数据集基因表里**不存在**（`B2M` 只匹配到 `TFB2M`，`HLA-*` 只有 `HLA-DMA/DMB/DQA2/DQB2` 等 II 类）。后果：Stage-1 **能生成** `B2M`/`HLA-A` 这类名字，但外部队列映射不到、Decoder 记为 unknown（δ=0），因此 `antigen_presentation`（8 基因：HLA-A/B/C、B2M、TAP1/2、PSMB8/9）在外部**不可算（0/8）**；生成列表里若出现只能按符号计数、不能还原幅度。端到端评估必须报 `n_hits` 与 `n_unknown`。

---

## 3. 五项配对指标的逐项裁定

符号：真值 δ = x(post) − x(pre)；prior = 队列内 mean-shift（训练病人仅用，或 decoder 目录自带的 `mean_delta_global.json`）。

| 指标 | 定义（docs/94 §3） | 需要什么 | GSE343205 | GSE207422 bulk | GSE207422 scRNA |
|---|---|---|---|---|---|
| `r_listed` | 列表基因上 pred 与 true δ 的 Pearson | 同一病人 pre+post 配对 | ❌ 无 post | ❌ 无 post | ❌ 无配对 |
| `r_all` | 空间内全部命中基因上的 Pearson | 同上 | ❌ | ❌ | ❌ |
| `sign_acc` | 列表基因上 sign(pred)==sign(true) 的比例 | 同上 | ❌ | ❌ | ❌ |
| `overlap100` | top100(\|pred\|) ∩ top100(\|true\|) / 100 | 同上 | ❌ | ❌ | ❌ |
| `NR` | RMSE(pred)/RMSE(prior)，相对 mean-shift | 同上 | ❌ | ❌ | ❌ |

**不可计算的根本原因（一句话）**：五项全部是"配对位移"型指标，而两个队列的 bulk 数据都只有治疗前取样；GSE207422 的 12 例治疗后标本虽然存在，但**与治疗前样本没有病人重叠**（见 §5），跨病人拼凑不出 δ。

配套的次级问题：即使有配对，GSE343205 的 129 例也没有"治疗后"字段，GSE207422 bulk 的 24 例全是 `Pre-treatment`——两队列在设计上都是**治疗前预测**队列，不是治疗前后配对队列。这正是它们适合做"预测"而非"位移回归"的原因，也是 docs/94 §4「疗效指标走 L0」的前提。

---

## 4. 可计算的部分（外部评估的实际内容）

外部评估报告 **四类可算量 + 一类描述性标签指标**，全部与真值无关或明确标注为 L0：

### 4.1 列表层（无需 GPU，CPU 即可）
- 每样本 Source 列表：长度（应恒为 1,000）、唯一基因数、up/down 数（实测 129 例全为 1000 up / 0 down，因为只取表达正的 top-1000）、列表两两 Jaccard（GSE343205 均值 **0.422**，范围 0.222–0.705；GSE207422 均值 **0.487**）、跨样本高频基因（GSE343205 有 **690** 个基因出现在 ≥50% 样本；GSE207422 **828** 个）。
- 与内部 15 个留出条件 top-1000 的 Jaccard：GSE343205 **0.223**（共享 ~362 基因）、GSE207422 **0.289**（共享 ~446）→ 域偏移显著但非零交集。

### 4.2 解码层（需 GPU 生成 → decoder.reconstruct）
- 命中数 `n_hits`：生成列表里落在空间内的基因数（未列出者 δ=0，不计入）。
- 预测符号与列表符号一致率（**注意：不是与真值一致率**，命名 `sign_agreement_decoder_vs_list`，避免与 `sign_acc` 混淆）：官方 decoder 理论上应接近 1.0（列表给正号），实际 <1 说明 decoder 的 clamp / task embedding 在外部输入上把部分基因翻负 —— 这本身就是一项诊断量。
- 位移幅度：mean / p95 / max |δ|、负向 δ 占比、δ 与 x_base 的相关（外部 bulk 的 x_base 比内部大 ~2 倍，负向 δ 会被 M.9 的乘法式放大，见 §6）。

### 4.3 程序层（签名位移，docs/94 §4 的"主可算指标"）
10 组签名（`code/scripts/pipeline/signatures.json`：免疫/微环境 6 组 —— `ifng_18`(18) / `cytolytic`(5) / `exhaustion`(7) / `antigen_presentation`(8) / `t_cell_inflamed`(9) / `tgfb_exclusion`(8)；肿瘤与药效程序 4 组 —— `proliferation`(6) / `chemotherapy_damage`(7) / `apoptosis`(7) / `emt`(7)）的 `support`（定义同 `arms_eval.py:59-66`：`Σ sign/rank`），对照三个参照：
1. 零位移（δ=0）→ support=0；
2. 队列 mean-shift prior（训练病人重算）→ 给出"无信息基线"；
3. 内部留出条件的签名位移 → 检查外部是否复现同样的程序方向。
并报每签名在外部空间内的可用基因数（GSE343205 的 4 免疫签名可用基因数需逐项列出，见 §5 的 `docs/96` 表）。

### 4.4 双路线一致性（R1 vs R2）
同一批外部 prompt → R1（官方 decoder：k562 / tahoe / 13 个里最优）与 R2（`model/decoders_local/final_a`）的预测 δ 做：
- Pearson / Spearman（全部命中基因）、
- top100(\|δ_R1\|) 与 top100(\|δ_R2\|) 的 overlap、
- 符号一致率、
- 每签名 support 的差值。
这一项是外部评估里**最有信息量**的，因为不依赖真值：两条路线若在同一批外部样本上给出高度一致的位移，说明 R2 的队列微调没有把更广泛的结构带偏；若分歧集中在少数程序/基因上，就是 docs/94 §7 要追的"路线差异来源"。

### 4.5 描述性标签指标（L0，明确不进 R1/R2 比较）
- 基线 4 免疫签名等权复合分对 MPR 的 AUC（复现 docs/52 的表，GSE343205 0.667/0.746，GSE207422 0.850@MPR4 口径）。
- 预测位移的 4 免疫签名复合分对 MPR 的 AUC（external_decoder_validate.py 的原型）。
- 两者的 DeLong/bootstrap CI（n=129 / n=24，1,000 次）。
- 报告时必须并列 `n_pos`：GSE343205 20/129、GSE207422 9/24（或 4/24 敏感性口径）。

#### 4.5.1 先验零信息基线（CPU 已算，产物 `reports/prior_baseline_external.json`）

定义：`score_i = mean_{g∈sig}(X_i,g) + mean(Δ̄_g)`，即"预测后表达 = x_base + 先验"，样本间差异只来自基线——**这是 decoder 必须超过的那条线**（对应 lead 裁决 4 的 B-signature 基线）。

| 签名 | 可用基因 | GSE343205 AUC [95%CI]（20/129） | GSE207422 AUC（临床 9/24） | GSE207422 AUC（strict 4/24） |
|---|---|---|---|---|
| ifng_18 | 16/18 | 0.675 [0.546, 0.799] | 0.770 | 0.825 |
| cytolytic | 5/5 | 0.731 [0.626, 0.829] | 0.756 | 0.775 |
| exhaustion | 6/7 | 0.707 [0.586, 0.823] | 0.681 | 0.800 |
| t_cell_inflamed | 8/9 | 0.631 [0.507, 0.749] | 0.763 | 0.825 |
| tgfb_exclusion | 8/8 | 0.751 [0.620, 0.870] | 0.407 | 0.388 |
| proliferation | 6/6 | 0.300 [0.178, 0.432] | 0.230 | 0.400 |
| chemotherapy_damage | 7/7 | 0.583 [0.436, 0.714] | 0.459 | 0.500 |
| apoptosis | 7/7 | 0.550 [0.429, 0.675] | 0.444 | 0.800 |
| emt | 7/7 | 0.755 [0.633, 0.861] | 0.444 | 0.525 |
| **复合（4 免疫）** | — | **0.702 [0.576, 0.810]** | **0.830 [0.644, 0.971]** | **0.900** |

复合分的分队列：GSE343205 Training68 0.629 / Validation61 0.671。注意 `proliferation` 在两个队列都 < 0.5（方向相反），说明"增殖低=预后好"在这两个队列里不成立，签名方向不能无条件套用。

---

## 5. GSE207422 scRNA 不可验证的证据链（重核）

1. **样本数**：`GSE207422_NSCLC_scRNAseq_metadata.xlsx` 共 19 行，其中 15 行是样本（`BD_immune01`–`BD_immune15`）、4 行是表尾注释（RECIST/MPR/NMPR/pCR 定义）。→ 真实样本 **15**，不是 20。
2. **病人唯一性**：15 个样本对应 **P01–P15 各 1 例**，没有任何病人同时出现在 pre 与 post。→ **配对数为 0**，无法构造 δ。
3. **时间点分布**：`Pre-treatment biopsy` 3（P01/P05/P08）、`Post-treatment surgery` 12。
4. **治疗前标签**：P01 = `NE`（未评估）、P05 = `NMPR`、P08 = `NMPR` → **治疗前且带 MPR/NMPR 标签 = 2 例，其中 MPR 阳性 = 0 例**（阳性类为空，AUC 无定义）。
5. **细胞数**：UMI 矩阵 24,293 基因 × **92,330 细胞**（列名 `BD_immune01_612637` 形式）。单细胞信息量充足，但**病人级配对的缺失不是靠细胞数能补的**——同病人不同时间点才是 δ 的前提。

结论：scRNA 部分**不可用于任何配对指标**；仅有的用途是"3 例治疗前样本的列表层域偏移观察"，样本量 3 且 0 阳性，价值低于成本，建议**不跑 GPU**，在 docs/96 里列为不可验证并写明理由。

---

## 6. 粒度差异与已知偏差（必须在 docs/96 里声明）

| 维度 | 内部（cohort_hold15） | 外部 GSE343205 | 外部 GSE207422 bulk |
|---|---|---|---|
| 分析单元 | 病人 × 细胞类型（15 个留出条件，每个 = 病人 P12/P13/P16 的某种细胞类型 micro-pseudobulk，取 3 个细胞） | 病人级 bulk（129 例） | 病人级 bulk（24 例） |
| 表达尺度 | CP10K（在 36,129 空间内归一到 1e4）→ log1p | TPM/100（CP10K 近似，空间内和 ≈ 8.6e3）→ log1p | 2^x−1 还原 TPM → /100 → log1p |
| log1p 均值 | pre_pb 0.0836，x_ctrl 0.0834 | **0.192** | **0.152** |
| log1p p99 | 1.061 | **1.475** | **1.775** |
| 零占比（空间内） | pre_pb 0.3081 | 0.291 | 0.184 |
| Source 词表覆盖 | 平均 90.5% | 100%（按词表取 top-1000） | 100% |

三条推论：

1. **Source 列表可比**：log1p 严格单调，取 top-1000 等价于按 TPM/CP10K 排序，归一化方式（TPM/100 还是空间内归一到 1e4）**不改变 Source 列表，也不改变 prompt 文本**（prompt 只写基因名，不写数值）——已在 6 例上实测：两种归一化的 `source_genes` 与 `prompt` 100% 相同。归一化只影响 decoder 的 `x_base`（`--norm renormalize` 时空间内列和为 1e4、log1p 均值 0.271；`cp10k` 时列和 ≈8.6e3、均值 0.192）。
2. **x_base 不可比**：外部 bulk 的 log1p 水平约为内部的 2 倍（均值 0.15–0.19 vs 0.08），p99 更重。decoder 的边界式 M.9 对负向 δ 是乘性的（δ = ctrl_safe·(e^{r/ctrl_safe}−1)），x_base 变大会**系统性放大负向 δ**。因此：
   - **不要跨域比较** r_all / NR / mean\|δ\| 的绝对值；
   - 签名 support 是 `Σ sign/rank` 型的**秩**统计量，跨域可比性较好（仍受"哪些基因在名单里"影响，需同时报可用基因数）；
   - 外部与内部之间只做**方向/排序**的一致性比较。
3. **粒度不可补**：内部是"病人×细胞类型"，外部是"病人级 bulk"。bulk 是细胞类型的加权混合，Source top-1000 实际上被肿瘤细胞与免疫细胞的常见高表达基因（CD74/RPL18A/MT-ND1/GPX4/HLA-E/FTH1…）主导，这正是外部 top-1000 Jaccard 只有 0.42–0.49 内部互相比、与内部只有 0.22–0.29 的原因。任何"外部复现内部条件级结论"的期待都要打折。

---

## 7. 口径与技术风险（GPU 阶段前必须盯住）

1. **生成退化率**：内部 gen_a_hold 已见多个退化文件（575 B / 79 B / 290 B / 600 B / 3,056 B，集中在 Tcell 与 P13 条件）→ 外部 129 例必须逐文件记录 `n_items`，把 `<100` 的样本单列为退化（不静默剔除，报数）。`external_eval.py` 已实现 `degenerate` 计数与 `n_items_min/median`。
2. **GPU 排队**：gen_a_hold 已完成（46 文件、15/15 条件，16:05 北京时间）；gen_b_hold 尚未起、无 `_DONE`。外部 129 例 M=1 预估 **45 s/文件 ≈ 1.6 h**（docs/94 §7 的 "128 例 2.3 h" 是按 65 s/文件估的保守值）；GSE207422 24 例 ≈ 18 min。
3. **prompt 差异**：外部用 `Cell name: NSCLC tumor` + "NSCLC patient; pre-treatment tumor biopsy; bulk RNA-seq; ..." 描述，内部用 `patient tissue` + 单细胞描述；药物字段两边一致（`chemotherapy + tislelizumab`，浓度 `clinical standard dose`，SMILES `None`）。这一差异是刻意的（外部就是 bulk 队列），需在结果里声明"不是同一 prompt 分布"，因此**外部结论不能反向用于否定内部条件级结论**。
4. **标签口径**：GSE207422 主口径 MPR 9/24，字面 4/24 并列；AUC 必须两口径都报。
5. **统计**：n=129 与 n=24，只报点估计 + bootstrap CI，**不做显著性结论**（docs/94 §6）；n=24 的 CI 宽度预计 >0.2，不能用来区分 decoder 优劣。
6. **x_base 口径不一致（已发现 → 已修复 → 已重算；v1 的 R2 数字作废）**：`train_decoder.py:101-113` 在 `--x-base prior` 下用 `x_base = clip(pre + Δ̄, 0)`（Δ̄ = 训练条件 `pert_pb - pre_pb` 的均值），而 `eval_cohort_decoder.py:99` 推理时直接传 `pre[ci]`、**没有加 Δ̄**。`model/decoders_local/final_a` 的 `config.json` 是 `x_base: "prior"`，所以内部 R2 的既有数字是在"训练用 pre+Δ̄、评估用 pre"的错配下得到的。已按 lead 裁决修复：脚本新增 `--xbase {prior,control}`（默认 `prior`），Δ̄ 用 `--prior-from <cohort_pairs.npz> --exclude-patients P12,P13,P16` 训练条件均值估计（与 `train_decoder.py` 同式，67 条件），predicted post−pre = Δ̄ + residual。重算结果见 §7.1——**差异是质变级（final_a r_model 0.031 → 0.318）**，不是"幅度轻微"。外部评估对应地以 `prior_add` 为**主口径**、`sample`（复刻旧 `eval_cohort_decoder.py`）为敏感性口径。
7. **`sign_agreement` 是自证指标**：`sign_clamp=True` 强制 `sign(δ)=sign(列表项)`，因此"解码方向与列表方向一致率"恒为 1.0（实测 confirm）；同理 R1↔R2 的 δ 符号一致率在 clamp 下也恒为 1.0。所有一致性/符号指标一律在 **`sign_clamp=False`** 下取，`external_eval.py` 会把该块的 `route_comparison.basis` 标为 `"unclamped"`，零分布用**打乱病人配对（derangement）**而非打乱基因名（后者会低估零分布方差、虚高 z）。冒烟参考值：final_a r=0.210 [0.054,0.339]、sign=0.313 vs null 0.439（z=−7.64）；final_a_cap0 r=0.321、sign=0.551 vs null 0.517（z=+4.48）。

### 7.1 x_base 口径修正对 R2 的影响（已重算，v1 数字作废）

条件：`datasets/atlas-zuominglei/pairs/cohort_hold15.npz` × `runs/final/gen_a_hold`（15/15 条件、46 文件），Δ̄ 来自 67 个训练条件（排除 P12/P13/P16）。产物 `reports/decoder_a_diag_priorfix.json`（主口径）与 `reports/decoder_a_diag_control.json`（旧行为回归）。

| decoder | r_dbar（共享 mean-shift） | r_model（修正后） | r_model_only | r_resid | sign_acc（clamp 下，仅自证） | overlap100 | r_model（旧 control 口径） |
|---|---|---|---|---|---|---|---|
| k562 | 0.389 | 0.292 | 0.044 | 0.048 | 0.643 | 0.173 | 0.051 |
| tahoe | 0.389 | 0.295 | 0.041 | 0.045 | 0.667 | 0.194 | 0.049 |
| **final_a（R2）** | 0.389 | **0.318** | 0.024 | 0.025 | 0.671 | 0.151 | **0.031** |

三条读数（对 docs/96 与既有 R2 结论都关键）：

1. **旧 control 口径把 R2 的 `r_model` 压低约 10 倍**（0.031 → 0.318），把 overlap100 从 0.151 压到 0.009。v1 的"R2 解码近乎无效"结论主要由口径 bug 造成，必须作废重算。
2. **修正后三条 decoder 的 `r_model`（0.29–0.32）仍全部低于共享 mean-shift 基线 0.389**，且残差本身几乎无信息（`r_model_only` 0.02–0.04）。对 final_a 而言，把残差加到 Δ̄ 上反而**降低**拟合（0.389 → 0.318）。这与 docs/46「prior 全胜、Stage-1 列表无药物特异增量」在修正口径后**再次独立复现**。
3. `sign_acc` 在 `sign_clamp=True` 下是"列表符号 vs 真值符号"的自证量（见风险 7），**不能用来论证 decoder 学到了方向**；G3 判定必须用 `sign_clamp=False` 的 `sign_acc_unclamped`。

> 这条修正会影响 docs/91、docs/92 里任何引用"R2 解码有效/无效"的表述；是否重跑其它 hold 集由 lead 与 decoder-eval 决定。

---

## 8. 复现命令

```bash
# 容器内（cd /work）
export PYTHONPATH=/work/code
python code/scripts/pipeline/external_prompts.py --cohort gse343205 --regime global   # 129 例 → reports/external_prompts/gse343205/
python code/scripts/pipeline/external_prompts.py --cohort gse207422 --regime global   # 24 例 → reports/external_prompts/gse207422/
python code/scripts/pipeline/external_prompts.py --cohort gse207422-scrna             # 只出 inventory.json（不可验证，见 §5）

# GPU 阶段（等 gen_b_hold/_DONE，先报备）：生成 + 双路线解码
python code/scripts/pipeline/external_gen.py --cohort gse343205 --dry-run          # 预算核对（只读 jsonl）
python code/scripts/pipeline/external_gen.py --cohort gse343205                    # 129 例 M=1 → reports/external_gen/gse343205/
# R1：官方 13 个里选优（默认扫 model/decoders/*，主 decoder k562/tahoe），R2：队列微调
python code/scripts/pipeline/external_eval.py --cohort gse343205 \
    --n-shuffle 200 --xbase-modes prior_add,sample \
    --r2-dirs model/decoders_local/final_a \
    --out-r1 reports/route1_external.json --out-r2 reports/route2_external.json
# GSE207422 bulk 24 例（加测，不跳过）
python code/scripts/pipeline/external_gen.py --cohort gse207422
python code/scripts/pipeline/external_eval.py --cohort gse207422 \
    --r2-dirs model/decoders_local/final_a \
    --out-r1 reports/route1_external_gse207422.json --out-r2 reports/route2_external_gse207422.json

# 内部 R2 口径修正后的重算（CPU；v1 数字作废）
python code/scripts/pipeline/eval_cohort_decoder.py \
    --pairs datasets/atlas-zuominglei/pairs/cohort_hold15.npz --gen-dir runs/final/gen_a_hold \
    --decoders k562,tahoe --finetuned model/decoders_local/final_a \
    --prior-from datasets/atlas-zuominglei/pairs/cohort_pairs.npz \
    --exclude-patients P12,P13,P16 --xbase prior \
    --out reports/decoder_a_diag_priorfix.json
```

产物：`prompts.jsonl`（每行：sample/split/y/prompt/prompt_sha256/prompt_len/source_genes/source_values/source_ranks 等）、`baseline.npz`（`X` float32 n×18,238 + `genes` + `samples` + `y`）、`stats.json`（覆盖率、列表统计、prompt 长度、与内部 Jaccard）、`inventory.json`（仅 scRNA）。

### 8.1 生成 regime 改为 `global`（2026-12-08，按 lead 裁决）

早期版本的 `external_prompts.py` 用 `regime="unconditioned"`（**无先验块**），与内部 A 轨当时被硬编码的写法一致；但 docs/90 §327 已把那个硬编码判定为对论文 Table M.2 的实质偏离并修掉，容器里的 `gen_pairs_bulk.py` 现在是 `--regime` 默认 `global`。因此外部生成必须同步改成 `global`，否则外部列表与内部 A 轨**不是同一个 Stage-1 分布**，R1/R2 的解码差异无法归因。

现在的口径（`external_prompts.py --regime global`，默认）：

| 项 | 内部（`gen_pairs_bulk.py`） | 外部（`external_prompts.py`） |
|---|---|---|
| 指令文本 | `REGIMES["global"]`（"Using the details below…"） | 同一份 `prompt.py`，逐字相同 |
| 先验块 | `Mean Global prediction: <top-1000>` | 同 |
| Δ̄ 来源 | `cohort_pairs.npz` 的 67 个训练条件（全部 − P12/P13/P16） | 同（外部病人本来就不在内部队列里，没有可排除项） |
| Δ̄ 定义 | `mean_c(mean_i pert_pb − mean_i pre_pb)` | 同 |
| 基因空间 | 36,129（npz 原生，含 Ensembl 无 symbol 的基因） | 18,238（模型词表；Δ̄ 按 symbol 映射，17,676/18,238 命中） |
| 先验块基因 | top-1000 正值 | top-1000 正值，**与内部重合 902/1000（Jaccard 0.821）**；差的 98 个是 `AC002451.1` 这类 Ensembl-only ID，不在模型词表里 |
| Source 表达 | 单细胞 pseudobulk `pre_pb` | bulk TPM → CP10K → log1p |
| Cell name / 描述 | `patient tissue` + 单细胞描述 | `NSCLC tumor` + bulk 描述 |

已核实：129 + 24 条 prompt 全部通过 `check_prompt_contract(prompt, "global")`，`Mean Global prediction:` 恰好出现一次，无其它 regime 的字段；`prompt_len` 为 13,055 字符（GSE343205）/ 13,011 字符（GSE207422），每条 `source_genes` 恰 1000 个；`stats.json` 的 `prior` 块记录 `n_conditions=67`、`excluded_patients=[P12,P13,P16]`、`n_genes_mapped=17,676`、`mean|Δ̄|=0.0194`、正值基因 7,587。旧 `unconditioned` prompt 若需要，可用 `--regime unconditioned` 重跑（仅作敏感性，不与内部主结果混用）。

---

## 9. 结论与下一步

- **可验证**：列表层、解码层、签名位移、双路线一致性、L0 描述性 AUC —— 都能在 129 + 24 例上算，且 CPU 部分（列表 + 签名可用基因数 + 基线 AUC）不依赖 GPU。
- **不可验证**：r_listed / r_all / sign_acc / overlap100 / NR —— 五项全部缺"治疗后配对真值"，理由已在 §3、§5 写死，docs/96 里逐项标 `not_computable` 并附理由字符串。
- **scRNA**：不可验证（0 配对、0 阳性），不跑 GPU。
- **口径已修（lead 裁决 1）**：内部 R2 的 x_base 错配已修复并重算（§7.1），v1 数字作废；外部两口径都跑，**主表用 `prior_add`**。
- **外部结果必须并列三基线**（lead 裁决 4）：B-clinical / B-signature / B-random-list；另加**先验零信息基线**（§4.5 的 prior mean-shift，已算出 GSE343205 AUC 0.702、GSE207422 0.830）——decoder 不显著超过这条线就不得写"有效"。
- **执行顺序（lead 裁决，2026-12-08 17:05 更新）**：外部排到 **B 轨之后**，不降 token（保持 8192，与内部一致）。B-hold `_DONE` 后先跑 **GSE207422（24 条）**出「双路线 + 三基线」完整小队列结果，再跑 **GSE343205（129 条）**。实测吞吐 **2.5 min/条**（8192 token，批 4），故 24 条 ≈1 h、129 条 ≈5.4 h；早期估算的 45 s/条（≈1.6 h）偏乐观，已作废。产物：`reports/route{1,2}_external_<cohort>.json` + **`docs/96b-external-results.md`**（`docs/96-external-results.md` 为早期骨架，保留数据/指标表，判定以 96b 为准）。
