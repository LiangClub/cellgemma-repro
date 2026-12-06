# 25 · 疗效预测方案：把 ExpressionDecoder 当「扰动特征提取器」

> 场景：肿瘤 scRNA 图谱，治疗前 + 治疗后配对（`obs.P_num = 3` 表示该病人有配对样本），疗效标签 `obs.PEffect2`，
> 方案为「化疗 + 替雷利珠单抗（tislelizumab，anti-PD-1）」。
> 工具：CellGemma `ExpressionDecoder`（13 维输入、约 2.5k 参数的 MLP，每个数据集一个，13 个共 < 160 KB）。
> 目标：(A) 治疗前表达 + 药物扰动 → 预测治疗后表达 → 预测 responder / non-responder；
> (B) 在该图谱上微调（decoder 重训 / LoRA）后同流程验证。
>
> 本文是**方案 + 预注册**，不是结果报告。凡是「预期」「应」都指执行前的判断；凡是数字都标明来源
> （`docs/14`、`docs/19`、`docs/23`、`PREREGISTRATION.md` 或外部文献）。
> 检索日期：2026-12-06。合规口径：**研究用途、假设生成，不做临床诊断或用药决策**（`docs/00` R3）。

---

## 0. 一页结论（TL;DR）

1. **Stage A 是主战场，Stage B 在本队列上只能做「1 个标量的校准」，不能叫微调。** 3 对配对 = 3 个独立条件；
   论文用 ≥200 个条件训 decoder（`docs/14` §2），我们仓库自己的门槛是「≥200 条件值得训、<50 条件不要训」。
   3 个条件连 BatchNorm 的方差都估不出来（自由度 ≈ 2）。
2. **主特征只用「方向 / 签名相关 / 跨 decoder 一致性」，不用幅度。** 仓库实测：生成列表符号正确率 0.95、
   corr(sign, Δ) 0.75，但 decoder 复原后残差相关只有 0.15；最优幅度收缩 α 在 Norman 上是 0.10
   （`docs/19` §7.2–7.3、`docs/23`）。**幅度这条线已经用两套公开数据判过「不可信」。**
3. **每张结果表必须带 6 个基线**，其中 2 个是「无 decoder」对照（δ≡0、打乱基因身份的 δ）。
   没有这两个对照，任何 AUC 提升都无法归因给 decoder。
4. **抗 PD-1 不是肿瘤细胞自身的转录扰动。** 药作用于 T 细胞，肿瘤细胞的 post 表达是**间接**结果。
   本方案把联合方案拆成两条腿：化疗腿（LINCS/小分子 decoder，直接转录效应）+ 免疫腿（IFN-γ 代理，
   cytokine decoder），只在**加性**层面组合（`docs/20`：组合协同「不具备」）。
5. **判定只有两种写法：`PASS` / `NOT SHOWN`**（沿用 `cellgemma-brain` 的 64 判据风格，`docs/19` §七）。
   失败判据在 §5.2 预先写死，跑完不许改。
6. **预期（执行前的诚实估计）**：n < 60 时，ΔAUC 的 95% CI 半宽 ≥ 0.13，任何 < 0.12 的「增益」都不可宣称；
   最可能的产出是「校准后的方向特征 ≈ TIDE，不更差」+ 一份边界/阴性结果 + 一份可复用的特征字典。

---

## 1. 文献与开源现状

### 1.1 三条主线（先分清「预测什么」，再谈模型）

| 主线 | 预测对象 | 代表工作 | 输入 | 可跑实现 | 对本项目的角色 |
|---|---|---|---|---|---|
| **Bulk 签名 / 评分** | 疗效（R/NR） | TIDE、IMPRES、IFN-γ TIG、IPS、CYT、TIS | bulk 或 pseudobulk 表达 | [TIDE 官网](http://tide.dfci.harvard.edu)、[IOBR](https://github.com/IOBR/IOBR)、[immunedeconv](https://github.com/icbi-lab/immunedeconv)、[UCell](https://github.com/carmonalab/UCell) | **外部基线**，必须逐例算 |
| **scRNA 细胞状态** | 疗效 | Sade-Feldman 2018、Jerby-Arnon 2018、Riaz 2017（配对） | 单细胞分群 + 状态比例 | scanpy + 签名打分 | 特征来源之一（组成/状态） |
| **扰动模型（虚拟扰动）** | 扰动后表达谱 | CellGemma、GEARS、scGPT、CPA/chemCPA、PRESCRIBE | 基线表达 + 扰动 | [CellGemma](https://deepmind.google/models/gemma/cellgemma/)、[GEARS](https://github.com/snap-stanford/GEARS)、[scGPT](https://github.com/bowang-lab/scGPT)、[CPA](https://github.com/theislab/CPA)、[PRESCRIBE](https://github.com/Bonniebeibei/PRESCRIBE) | **本项目主工具**：只借它产出的 δ 谱做特征 |

> 关键区分：**这三条线预测的不是同一个量。** 签名预测「临床结局」，扰动模型预测「表达谱」。
> 把后者接到前者，中间那一步（表达谱 → 结局）必须自己建、自己验。本方案 §2 就是这个中间层。

### 1.2 扰动模型的真实战绩（含负结果，必须写进方案，否则会被审稿人拿来打）

| 工作 | 结论 | 关键数字 | 证据级 |
|---|---|---|---|
| CellGemma（2026-11/12） | 唯一在 32/32 setting 打赢群体均值基线的广覆盖模型 | NR **48.9% vs 32.7%**；TxPert 31%；PearsonΔ 上 GEARS **0/16** 胜均值；[证据简报](https://ai4s.fyi/briefs/cellgemma-perturbation-model) | B（单次，未独立复现） |
| 我们自己的换算 | 论文 49% 是 32 个 setting 的算术平均；换到我们要的设置只剩 18–31% | Tahoe 未见组合 0.561 vs 0.265；L1000 未见细胞系仅 3%（`docs/00` §3） | A（本项目实测） |
| Ahlmann-Eltze, Huber & Anders, *Nat Methods* 22:1657–1661 (2025) | 5 个 foundation model + GEARS/CPA **全部打不赢** additiv / no-change / mean / bilinear 基线；多数基因预测几乎不随扰动变化 | [原文](https://www.nature.com/articles/s41592-025-02772-6)、[PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12328236) | A（同行评议 + 独立） |
| ICML 2026「Where Simple Baselines Fail」 | 争论本身是错问题：~**40%** 评估被基线近解、**30%** 仍抗解；DL 只在抗解扰动上赢，且只赢「哪些基因/方向」不赢幅度 | [摘要](https://icml.cc/virtual/2026/70787) | C（会议摘要） |
| *Science Advances* 2026 系统比较 13 方法 | 任务跨度大，无单一赢家 | [原文](https://www.science.org/doi/10.1126/sciadv.aed3414)（仅摘要可读） | B |
| bioRxiv 2026 分布外基准 | PRESAGE / GEARS / scGPT / Geneformer 对分布偏移**均无保护**，是整类结构性缺陷 | [原文](https://www.biorxiv.org/content/10.64898/2026.10.16.759604v1.full) | C（预印本） |
| scGPT 零样本 | 不做 cell embedding 条件化时，预测退化为「bin 均值」 | [Genome Biology 2025](https://link.springer.com/article/10.1186/s13059-025-03574-x) | A |
| Tahoe-100M（数据，非方法） | 1 亿细胞、6 万 drug-cell 条件、50 细胞系，比公开药物扰动单细胞数据总和大 50× | [Tahoe](https://www.tahoelabs.ai/news/open-sourcing-tahoe-100m)、[Arc Vevo](https://arcinstitute.org/news/arc-vevo) | A（资源） |

**「虚拟扰动 → 疗效」有没有人做过？** 截至 2026-12，我们**没有检索到**以 CellGemma / GEARS 做 ICB 疗效预测的
同行评议论文。公开链条止步于两处：
- 细胞系药物响应（不是临床疗效）：CODE-AE（细胞系→患者去混杂迁移，[Nat Mach Intell 2022](https://www.nature.com/articles/s42256-022-00541-0)）、
  chemCPA / CPA（组合扰动）、PRESCRIBE（贝叶斯不确定性）；
- 靶点/标志物排序（不是个体疗效）：本项目 `docs/20` 的 TISCH2 尝试——队列内 NR 48%，**跨研究 NR 28% 且对 27B 的 C2S 不显著**。

> 结论：**这条路是空白，既是机会也是风险。** 空白意味着没有「别人验证过」的先例可借；风险意味着
> 审稿人默认假设「你只是把噪声包装成了 AUC」。§4 的纪律就是为了对抗这个默认假设。

### 1.3 外部基线：ICB 标志物的真实（不高）战绩

[Cancers 2023 的 ICB-Portal 基准](https://pmc.ncbi.nlm.nih.gov/articles/PMC10452274/)是目前最系统的第三方裁判：

| 事实 | 数字 |
|---|---|
| 数据集 | 29 个 ICB 队列、**1492** 例（黑色素瘤 535 / NSCLC 381 / UC 374 / ccRCC 157 / GC 45） |
| 总 ORR | **34.2%**（即 n≈1500 时事件数 ~510，仍不够训高维模型） |
| 评分系统 | 39 组标志物 → **48** 个评分 |
| 可评估「纯治疗前」的数据集 | 15 个（n=1337） |
| 最好的两个 | **TIDE、CYT 各在 5/15 个数据集显著** |
| 次好 | 13 个评分在 4/15 显著；10 个在 3/15 |
| **全军覆没** | CXCL1、ESCS、**IMPRES**、CD8T_xCell：**15/15 全不显著** |
| 全指标失败的数据集 | 4 个（ccRCC_124_Braun、ccRCC_32_Miao、Melanoma_19_MGH_PRE、Melanoma_19_Nathanson_PRE），原因写明是异质性 + 小样本 |
| 癌种迁移 | TIDE 只在构建它的癌种（Melanoma/NSCLC）有效；CYT 跨癌种更稳 |

**IMPRES 的教训**（[Carter et al., *Nat Med* 2019;25:1833–1835](https://www.nature.com/articles/s41591-019-0671-4)）：
按原作者的特征选择算法**无法可重复**选出有信息量的特征；IMPRES 在训练集自评 AUC 0.90，无偏算法特征集 0.98；
换 Kallisto 定量后**完全失效**。→ **「换个定量流程就翻车」是这个领域的标准死法**，我们的方案必须包含
「换 pseudobulk 参数 / 换归一化」的稳健性检验（§4.5 第 7 条）。

单个标志物的来源与规模：

| 标志物 | 定义 | 原始证据 | 备注 |
|---|---|---|---|
| TIDE | CTL 高→T 细胞功能障碍；CTL 低→T 细胞排斥；两套 genome-wide 签名 | Jiang et al., [*Nat Med* 2018;24:1550–1558](https://www.nature.com/articles/s41591-018-0136-1)：整合 189 项研究 33,197 样本 | 需 bulk/pseudobulk；[官网](http://tide.dfci.harvard.edu)可下载签名与脚本 |
| CYT | mean(GZMA, PRF1) | Rooney 2015 | 跨癌种最稳 |
| IFN-γ TIG（18 基因） | T cell–inflamed GEP | Ayers et al., [*JCI* 2017;127:2930–2940](https://www.jci.org/articles/view/91190)：KEYNOTE-012/028 **216** 例可评估肿瘤 | 与 ORR 关联；单基因 PD-L1 不够 |
| IPS（162 基因） | 四象限加权（MHC、CP、EC、SC） | Charoentong 2017 | 实现见 IOBR |
| IMPRES（15 对） | 15 个 pairwise 免疫检查点表达比值 | Auslander et al., [*Nat Med* 2018;24:1545–1549](https://www.nature.com/articles/s41591-018-0157-9) | **已翻车**，仅作阴性对照 |
| 耗竭签名 | CXCL13 / PDCD1 / HAVCR2 / TOX / LAG3 / TIGIT / CTLA4 | Sade-Feldman 2018（[GSE120575](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE120575)：48 个肿瘤、**16,291** 个免疫细胞）；CD8_G/CD8_B 比值在 responder 更高 | scRNA 原生，最贴我们的数据 |

### 1.4 小样本（n < 100）的验证纪律：文献锚点

| 议题 | 规定 | 出处 |
|---|---|---|
| 最小样本量 | 不用「10 EPV」拍脑袋，用 p（预测参数数）、R²、shrinkage、MAPE 反算 | Riley et al., [*BMJ* 2020;368:m441](https://www.bmj.com/content/368/bmj.m441)；二分类/生存版 [Stat Med 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6519266/)；R 包 [pmsampsize](https://cran.r-project.org/package=pmsampsize) |
| 报告规范 | 区分度 + **校准** + 样本量 + 缺失 + 代码 + 亚组 | TRIPOD+AI（BMJ 2024；[中文解读](https://www.bmjchina.com.cn/News/Companynews/2025/1231/2135.html)） |
| 嵌套 CV | 特征选择/调参必须在训练折内，否则 AUC 乐观偏 0.1–0.2 | Varma & Simon, [*BMC Bioinformatics* 2006;7:91](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-7-91) |
| AUC 置信区间 | 固定模型用 DeLong；**整条流水线**用病人级 bootstrap | DeLong 1988（*Biometrics* 44:837）；Steyerberg《Clinical Prediction Models》2nd ed. 第 15 章 |
| 置换检验 | 打乱标签后**重跑全流程**（含特征选择），p = (1+#{≥obs})/(B+1) | Ojala & Garriga, [*JMLR* 2010;11:1833–1863](https://www.jmlr.org/papers/v11/ojala10a.html) |
| 校准 | 校准斜率/截距、Brier、校准曲线、DCA；「校准是预测分析的阿喀琉斯之踵」 | Van Calster et al., [*BMC Med* 2019;17:230](https://bmcmedicine.biomedcentral.com/articles/10.1186/s12916-019-1466-7) |
| 乐观度校正 | bootstrap .632+ 或重复 CV，报告校正后 AUC，不报表观 AUC | Steyerberg 同上；`rms::validate` |

> **一句话纪律**：本项目的样本量**不足以发展**一个新模型，只够做**外部模型的验证 + 极简规则（≤3 特征）的检验**。
> 方案里所有「分类器」都按这个定位写。

### 1.5 与我们仓库已有结论的对接（这决定了方案长什么样）

| 已有结论 | 出处 | 对方案的含义 |
|---|---|---|
| 生成列表有真信号、**无靶基因特异性**（Norman 真实 r 0.249 vs 打乱 0.278） | `docs/19` 结论 1 | 所有「打乱基因身份」的对照必须进主表（基线 B6） |
| **decoder 只决定幅度，不决定选谁**（往返标定 k=500 r=0.5、slope≈1；喂模型列表幅值偏大 8×） | `docs/19` 结论 2 | 特征优先用「方向/相关」，幅度要乘 α 且只用排序 |
| 论文幅度优势未复现（Norman 0.19 vs mean-shift 0.38；K562 +0.009；1/40 赢） | `docs/19` 结论 3 | 期望值下调：不指望 δ 幅度带来 AUC |
| 社区唯一系统微调是负结果（352k 细胞、LoRA r16、96 updates，64 判据败 30） | `docs/19` 结论 4 | Stage B 的默认结论是 `NOT SHOWN`，除非过闸门 |
| 幅度校准 α：Norman 0.10（r 0.6206→0.6210）、K562 0.75（0.5370→**0.5807**，+8.2%，10/10 折 α∈[0.5,1.0]） | `docs/19` §7.2 | α 逐 decoder 读 `calibration.json`，**绝不在本队列上拟合** |
| 检索口径：先验 AUROC **0.844** / 模型列表 **0.468** / 融合 0.836 | `docs/19` §7.3 | 基因检索类特征只许用先验；decoder 只进「幅度/方向」类特征 |
| 有效信息 ≈ 先验的 1–8% | `docs/23` | 单特征效应量预期 ~0.02–0.05 AUC，n<60 检不出 |

---

## 2. 我们的两阶段方案

### 2.0 数据契约（跑之前必须钉死的三件事）

先把 `obs` 里这几个字段的语义写成机器可校验的契约，**语义不清就不许开跑**：

| 字段 | 我们认为的含义 | 校验方式 | 若不符 |
|---|---|---|---|
| `P_num` | =3 表示该病人有治疗前+治疗后配对；其他值表示无配对 | `groupby(patient_id).P_num.nunique()==1`；有配对的病人 `timepoint` 必须出现 pre 与 post 各 ≥1 层 | 若 P_num 是「配对样本数」而非标志位，改判「有配对 = P_num≥2」 |
| `PEffect2` | 疗效二分类（R / NR） | `value_counts()`；两类的 `patient_id` 不相交；缺失单独一类 | 若有三类（如 PR/SD/PD），先合并为 R vs NR 并**预注册合并规则** |
| `patient_id` | 病人主键 | 全局唯一；一个病人可多样本 | 若按样本而非病人切分 → **立即停止**（这是最常见的泄漏） |
| `timepoint` | pre / post（或 on-treatment） | 与 `P_num` 一致 | — |
| `cell_type` | 主成分（肿瘤上皮 / CD8 T / 髓系 / 其他） | 每病人每 compartment ≥10 细胞（`docs/14` 门槛） | 不足的 compartment 降级为「不分析」 |

**三个必须由数据方确认的问题**（写进周报，不要自己猜）：
1. `P_num=3` 是「3 对」还是「标志位取值 3」？全队列到底有几对？
2. `PEffect2` 的判定时点与标准（RECIST？irRECIST？几个月 PFS？）——**标签定义不清 = 标签有噪**。
3. 治疗后采样时点（周期数）是否一致？不一致则「治疗后表达」这个目标本身是混合物。

### 2.1 预处理（决定成败的一半）

```
h5ad
 ├─ ① QC：基因≥200、UMI≥500、mt%<20（沿用干实验口径，写进 config）
 ├─ ② 分 compartment：肿瘤上皮（epithelial/CNV 推断）、CD8 T、髓系、其他
 ├─ ③ pseudobulk：per patient × per compartment × per timepoint 求和（**不用** mean of log）
 ├─ ④ 基因空间对齐：∩ CellGemma 词表（18,238 个单 token 基因）
 ├─ ⑤ 定深 + log1p：**按目标 decoder 的 target_depth 重定深**（见下方警告）
 ├─ ⑥ x_base：治疗前 pseudobulk 的 log1p 向量（患者特异，唯一进入 decoder 的个体信息）
 └─ ⑦ δ_true（仅 3 对可用）：post − pre（log1p 空间），用于域内 sanity gate
```

> ⚠️ **定深必须对齐到 decoder 的训练尺度。** 每个 decoder 是在自己的 `target_depth` 上训的
> （tahoe 1,543 / sciplex 1,063 / l1000 无 pseudobulk / dong 2,856 / parse 52,998 / norman 12,441 / k562 12,142，
> 见 `configs/datasets.json`）。`x_base` 的均值是硬指纹：k562 0.773、l1000 7.725、tahoe 0.220、norman 0.894
> （`docs/02` §3）。**开跑前先算「我们 pseudobulk 的 mean(x_base)」与目标 decoder 训练均值的比值，
> 落在 [0.5, 2] 之外就报警**——这是最便宜、最容易漏的域偏移检查。

### 2.2 Stage A：zero-shot decoder → 预测谱 → 特征 → 分类器

#### 2.2.1 「列表」从哪来（这是整个方案最关键的自由度）

decoder 不吃药名，只吃**有符号基因列表**。列表来源不同，δ 完全不同。四种来源 + 一个对照：

| 代号 | 来源 | 构造 | 适用腿 | 风险 |
|---|---|---|---|---|
| **L-A** | CellGemma 生成 | prompt：药名 + 机制 + 细胞背景；`M=5`、`T=0.7`、`seed=0`；共识 = 多数符号 + 中位名次；两向冲突基因丢弃 | 化疗 + 免疫 | 靶基因 27/28 不出现（`docs/00`）；输出 ~460 条（922 token） |
| **L-B** | LINCS L1000 | 化疗药（铂类/培美曲塞/吉西他滨）的 up/down 基因集，`|LFC|≥2` | 化疗腿 | **tislelizumab 不在 LINCS**；bulk 细胞系 |
| **L-C** | IFN-γ 代理 | 把 anti-PD-1 的**近端介质**当扰动：`IFNG`（±`TNF`）列表，喂 **parse**（cytokine）decoder | 免疫腿 | 机制跳跃：药物 ≠ 细胞因子（需在 §5 明写为假设 H3） |
| **L-D** | 本队列 LOO-DEG | 用「其他病人」的 post−pre DEG 当列表（留一病人） | 敏感性分析 | **泄漏风险最高**，只许放附录，不进主表 |
| **L-E** | responder 签名本身 | 直接把 TIDE/IFN-γ/耗竭基因集当列表 | 对照 | 用来证明「decoder 不是在复述签名」 |

**两条腿的组合规则**（只允许加性，`docs/20` 明确「组合协同不具备」）：

```
δ_total(p) = α_chemo · δ_chemo(p; L-B/L-A, decoder∈{tahoe,l1000,sciplex})
           + α_immune · δ_immune(p; L-C, decoder=parse)
```

`α_*` 一律读 `model/decoders/<d>/calibration.json`，**不许在本队列上重拟合**（除 §2.3.2 的敏感性分析）。

#### 2.2.2 decoder 怎么用（13 维装配的确定性步骤）

对每个 `(患者 p, compartment c, decoder d, task t, 列表 L)`：

1. `sign_i = 1 if gene_i 在 L 的 up 侧 else 0`（官方是 0/1，不是 ±1）；
2. `rank_i` = **方向内 1-based**（写进 `Decoder.encode`，内部减 1；**不要**自己手搓 0-based，见 §4.6）；
3. `N_up / N_down` = 该列表的原始计数（不截断）；
4. `task_onehot[t] = 1`，`t ∈ {0,1,2,7}`（d3 只 tisch、d6 只 norman/emeraldbay、d4/d5 从未训练，`docs/02` §6）；
5. `x_base = x_p[c]`（该基因的 log1p 基线表达）；
6. `δ_raw = decoder._forward_raw(X)` → `δ̂ = bounded_shift(δ_raw, x_base)` → `sign_clamp=True` →
   `δ = α_d · δ̂`（α 来自 calibration.json）→ `ŷ = max(0, x_base + δ)`；
7. 未出现在 L 里的基因 `δ = 0`（官方覆盖语义，`docs/02` §5）。

单次调用成本：13 维矩阵乘法，**微秒级**。所以「9 个 decoder × 4 个 task × 5 种列表 × n 个病人」的计算量
可以忽略，真正的成本在 CellGemma 生成列表（14–16 tok/s，单样本 65 s，`docs/00`）。

#### 2.2.3 特征字典（预注册候选 12 个；n<100 时**实际入模 ≤ 3**）

| ID | 特征 | 公式 | 维度 | 预期方向 | 泄漏风险 |
|---|---|---|---|---|---|
| **F1.1** | 有效扰动比例 | `#{|δ|>τ}/|L|`，τ=0.1（log1p 单位，预注册） | 1 | ↓ 更可能 R（扰动小 = 耐药/无反应） | 无 |
| **F1.2** | 上下调对比 | `mean(δ_up) − mean(δ_down)` | 1 | 方向性指标，符号无先验 | 无 |
| **F1.3** | 上调占比 | `Σδ⁺ / Σ|δ|` | 1 | 与 IFN-γ 轴正相关 | 无 |
| **F2.1** | 与 TIDE 功能障碍签名相关 | `Pearson(δ, s_TIDE)`（签名向量从 TIDE 官网下载） | 1 | ↓ 更可能 R（功能障碍被逆转） | 无（外部签名） |
| **F2.2** | 与 IFN-γ 签名相关 | `Pearson(δ, s_IFNγ18)` | 1 | ↑ 更可能 R | 无 |
| **F2.3** | 与耗竭签名相关 | `Pearson(δ, s_exh)`（CXCL13/PDCD1/HAVCR2/TOX/LAG3/TIGIT/CTLA4） | 1 | ↓ 更可能 R | 无 |
| **F3.1** | 预测的 IFN-γ 增益 | `score_IFNγ(ŷ) − score_IFNγ(x_base)`（ssGSEA 或 z-mean） | 1 | ↑ 更可能 R | 无 |
| **F3.2** | 预测的 CYT 增益 | `score_CYT(ŷ) − score_CYT(x_base)`（GZMA/PRF1） | 1 | ↑ 更可能 R | 无 |
| **F3.3** | 预测的抗原呈递增益 | `score_APM(ŷ) − score_APM(x_base)`（HLA-A/B/C、B2M、TAP1/2、PSMB8/9） | 1 | ↑ 更可能 R（IFN-γ 下游） | 无 |
| **F4.1** | 分布距离差 | `JS(ŷ‖ref_R) − JS(ŷ‖ref_NR)`，ref 来自**外部队列** | 1 | ↑ 更可能 R | 中（ref 必须外部） |
| **F4.2** | 预测变化量 | `KL(x_base‖ŷ)` | 1 | 双向 | 无 |
| **F5.1** | 跨 decoder 一致性 | `mean_{d≠d'} Pearson(δ_d, δ_{d'})` | 1 | 可靠性权重，**不作独立预测** | 无 |
| **F5.2** | 相对离散度 | `1 − sd_d(δ_d)/mean_d|δ_d|` | 1 | 同上 | 无 |

**入模规则**：从 F1/F2/F3 里按预注册顺序取 **前 3 个**（顺序：F2.2 → F2.1 → F1.1），其余只做单变量描述。
F4/F5 只在敏感性分析里出现——它们是「可靠性诊断」，不是预测器。

#### 2.2.4 分类器与必须有的 6 个基线

| ID | 模型 | 说明 |
|---|---|---|
| **M1（主）** | 逻辑回归，L2，C∈{0.1,1} 内层选，标准化在折内拟合 | ≤3 特征，n<60 时这是唯一能讲清不确定性的模型 |
| **M2（次）** | GBDT（max_depth=2, n_estimators=100, lr=0.05） | 仅 n≥60 且仅作「非线性有没有额外信息」的诊断 |
| **M3（规则）** | 单特征阈值（F2.2 中位数切分） | 最鲁棒，作「复杂模型是否值得」的对照 |
| **B0** | 患病率（AUC=0.5） | 底线 |
| **B1** | TIDE（pseudobulk） | 最强外部基线 |
| **B2** | IFN-γ 18 基因评分 | 单签名基线 |
| **B3** | 耗竭评分 | 单签名基线 |
| **B4** | 细胞组成（CD8 T%、髓系%，2 维 LR） | 「不用表达谱，只看组成」 |
| **B5** | **δ≡0**：把 F1–F4 用 `δ=0` 重算（F1=0、F3 增量=0、F4.2=0） | **无 decoder 对照** |
| **B6** | **打乱基因身份**：δ 向量内基因标签随机置换后重算 F2 | **decoder 特异性对照**（对标 `docs/19` 的「打乱靶基因」审计） |

> 判定「decoder 有用」的唯一合法形式：**M1 > max(B1..B4) 且 M1 > B5 且 M1 > B6**，三者同时成立且 CI 下界 > 0。

#### 2.2.5 数据流

```
                         ┌──────────── 外部 ────────────┐
                         │ TIDE/IFN-γ/耗竭签名向量      │
                         │ 外部 responder ref pseudobulk│
                         └──────────┬───────────────────┘
                                    │ (F2/F4)
pre pseudobulk x_p ──┬──> [13维装配] ──> decoder_d,t ──> δ ──> ŷ=x_p+αδ
                     │        ▲                                   │
                     │        └── 列表 L（L-A…L-E）              ├──> F1/F3/F4 特征
                     └───────────────────────────────────────────┘
                                    │
                          [≤3 维特征] ──> LR(M1) ──> P(responder)
                                    │
                    B0–B6 基线同折重算 ──> ΔAUC + bootstrap CI + 置换 p
```

### 2.3 Stage B：微调（先算清能不能做，再谈怎么做）

#### 2.3.1 decoder 重训的输入 / 输出 / 损失 / 切分

| 项 | 规定 |
|---|---|
| 输入行 | `build_rows`：列表里每个基因一行，13 维（`train_decoder.py` 现有实现） |
| 目标 | `inverse_shift(true_delta − x_base)`，`x_base = clip(LOO 先验均值, 0, ∞)` |
| 损失 | **非对称 MSE，α=50**：`w = 50 if |pred| > |y| else 1`，`loss = mean(w·(pred−y)²)` —— 过冲罚 50×（`train_decoder.py:170`） |
| 优化 | Adam 1e-3、batch 4096、**1 epoch**（论文口径） |
| 结构 | `BN(13) → BN(13) → Linear(13→32) → ReLU ×3 → Linear(→1)`（保留官方双 BN 结构） |
| 切分 | **必须按条件（病人）切**；现有脚本的行级随机切 `val_frac=0.15` 会泄漏（同列表基因跨折）→ 见 §4.6 |
| 样本量下限 | 行数 ≥1,000（脚本硬闸门）；**有效条件数 ≥200**（`docs/14` §2）；<50 条件不要训 |
| 产物 | `model.safetensors` + `config.json` + `train_summary.json` + `calibration.json` |

#### 2.3.2 本队列能做的是什么：算术账

| 量 | 数值 | 含义 |
|---|---|---|
| 配对数 | **3** | 3 个独立条件 |
| 每条件列表长度 | ~460 条（模型自然收尾） | — |
| 训练行数 | 3 × 460 ≈ **1,380** | 过脚本 1,000 行闸门，但**独立单元仍是 3** |
| BatchNorm 的 batch 数 | ≤3（`batch=4096` 时 1,380 行只构成 **1** 个 batch） | running_var 的自由度 ≈ 1–2 → 方差估计不可用 |
| 可估参数 | **≤1（α）** | 任何 >1 参数的拟合都是过拟合 |
| α 的 LOO 置信区间 | 预期宽度 **> 0.5** | 3 折取中位数毫无稳定性 |

**结论：3 对配对只支撑「1 个标量的校准 + 域内 sanity gate」，不支撑 decoder 重训，更不支撑 LoRA。**
如果老板坚持要「微调」，只能用公共配对/扰动数据训、本队列只做留出验证（§2.3.3）。

#### 2.3.3 LoRA / 全参的门槛与替代方案

| 路线 | 参数 | 数据门槛 | 24 GB 可行性 | 本队列是否适用 |
|---|---|---|---|---|
| A. decoder 重训 | ~2.5k | ≥200 条件 | <2 GiB，分钟级 | ❌（3 条件） |
| B. LoRA attn q/o | ~8–10M | ≥1,000 条件 | 12–16 GiB，12–18 h | ❌（差 300×） |
| C. LoRA all-linear | ~37M | ≥2,000 条件 | 14–20 GiB，20–30 h | ❌ |

替代：在 Tahoe 药物子集（1,200 条件量级，`docs/19` §四第 2 步）+ SciPlex/Norman 上训，
**把本队列当 external validation**。这样 Stage B 的问题从「能不能微调出增益」变成
「公共数据训的 adapter 在临床队列上是否负迁移」——后者才是可回答的。

#### 2.3.4 微调的评估口径（与 Stage A 分开报）

| 指标 | 定义 | 判据 |
|---|---|---|
| 域内谱精度 | 3 对上 `Pearson(ŷ, y_post)`，**只在 DEG 掩码内**（Wilcoxon，FDR<0.1） | 报告逐病人 + 合并（病人为随机效应） |
| 符号一致率 | `sign(δ_pred)` vs `sign(δ_true)` 在 DEG 上 | ≥0.8（`docs/23` 尺子 1） |
| top-100 召回 | 预测 top-100 与观测 DEG 的交集 | ≥0.6（尺子 2） |
| 下游 AUC 增益 | Stage A 同一分类器，把 F2/F3 换成微调后 decoder 的特征 | ΔAUC>0 且 CI 下界>0，否则 `NOT SHOWN` |
| 能力保留 | 原生 prompt 上 KL ≤0.05 nats/token、贪心一致率 ≥85% | `docs/19` H5 |
| 靶基因特异性 | `r_real − r_shuffled ≥ +0.05` | `docs/19` 第 0 步闸门（最重要） |

---

## 3. 实验矩阵（可直接落成 config）

### 3.1 因子与水平

| 因子 | 水平 | 数量 | 说明 |
|---|---|---|---|
| `decoder` | tahoe, sciplex, l1000, dong, tisch, emeraldbay, **parse**, norman\*, k562\* | 9 | 前 6 个小分子/临床 TME；parse = 细胞因子（免疫腿）；\* 遗传扰动 = **阴性对照**（不该有药效信号） |
| `task_index` | 0, 1, 2, 7 | 4 | d4/d5 从未训练、d6 只 norman/emeraldbay；**主配置固定 task=7**（官方唯一使用） |
| `prior` | `global`（task7 的 mean_global）、`cohort_loo`（3 对留一）、`zero`（δ≡0）、`lincs`（药物类均值） | 4 | `cohort_loo` **只进敏感性分析** |
| `list_source` | L-A（LLM 生成）、L-B（LINCS）、L-C（IFN-γ 代理）、L-D（本队列 LOO-DEG）、L-E（responder 签名） | 5 | L-D 只进附录 |
| `feature_set` | F1、F2、F3、F1+F2、F1+F2+F3、F1+F2+F3+F5 | 6 | 主配置 = F1+F2+F3 |
| **全因子** | 9 × 4 × 4 × 5 × 6 = **4,320** | | **绝不跑全因子**（多重比较必死），按 §3.2 分阶段筛 |

> ⚠️ **task 不是生物学自由度。** `docs/02` §3：8 个槽的 δ 两两相关 `|r|<0.05`（n=3000），即各槽学到的是近正交映射，
> **没有「哪个 task 更对」的依据**。所以 task 只能当超参数，主配置预注册 `task=7`，其余 task 仅作敏感性分析，
> 且敏感性分析不做「取最好」的挑选。

### 3.2 分阶段筛选（共 **37** 个展开 run，按顺序执行，不许跳）

> 表中「模板→展开」：config 里写模板（`decoder: TBD`），阶段通过后回填候选，再展开成实际 run 数。

| 阶段 | 模板→展开 | 内容 | 通过条件（进入下一阶段） |
|---|---|---|---|
| **S0 基线** | 5→5 | B0 患病率、B1 TIDE、B2 IFN-γ、B4 组成、B5（δ≡0 特征） | 无（这是分母） |
| **S1 主效应** | 9→9 | 6 个化疗类 decoder × L-B × task7 × F1+F2+F3；parse × L-C；norman/k562 × L-B（阴性对照） | 至少 1 个 decoder 的 ΔAUC(vs B5) > 0 且 CI 下界 > −0.05（宽松闸门，只为筛） |
| **S2 task 扫描** | 3→9 | S1 前 3 名 × task {0,1,2}（task7 已在 S1） | 无通过条件；**用于估计 task 引起的方差**，不用于选优 |
| **S3 列表来源** | 3→6 | S1 前 2 名 × {L-A, L-C, L-E}（L-B 已在 S1） | L-A 与 L-B 的 ΔAUC 差异 < 0.05 → 说明列表来源不敏感（好事） |
| **S4 特征消融** | 4→4 | 最佳配置 × {F1, F2, F3, F1+F2}（F1+F2+F3 已在 S1） | 找出「哪一类特征在扛」（预期 F2 扛） |
| **S5 稳健性** | 3→3 | 最佳配置 × {`cohort_loo` 先验、L-D 列表、+F5 特征} 各 1 组；另在报告附录给 3×3×3 的抽样网格 | H2 的 ΔAUC 符号不变、幅度变化 <50% |
| **S6 外部验证** | 1→1 | 公共 ICB 队列训练 → 本队列 test（不训练） | **唯一可对外讲的数字** |

合计：5 + 9 + 9 + 6 + 4 + 3 + 1 = **37 个 run**（与 config 模板展开一致；S5 的 3×3×3=27 组网格只做附录敏感性，不计入主口径）。

计算预算（3090 单卡）：

| 部分 | 成本 |
|---|---|
| CellGemma 生成列表（L-A：2 药 × 4 背景 × M=5） | 40 条 × 65 s ≈ **45 min**（可 4 并发 → 12 min） |
| decoder 推理（37 run × n 病人 × 9 decoder） | **< 1 min**（纯 numpy） |
| 统计（LOOCV + 1000 置换 × 37 run） | 2–6 h（纯 CPU，可并行） |
| 公共数据 Stage B（decoder 重训） | 生成训练集 2–4 h + 训练 <10 min |
| 公共数据 LoRA（可选） | 12–18 h |

### 3.3 config（`configs/efficacy-matrix.json`，可直接落盘）

```json
{
  "_doc": "疗效预测实验矩阵。每个 run 由 (decoder, task, prior, list, feature_set) 唯一确定；S0 为无 decoder 基线。",
  "version": "2026-12-06",
  "cohort": {
    "h5ad": "data/raw/ours_paired.h5ad",
    "patient_col": "patient_id",
    "timepoint_col": "timepoint",
    "pre_value": "pre",
    "post_value": "post",
    "label_col": "PEffect2",
    "label_map": {"R": 1, "NR": 0},
    "paired_flag_col": "P_num",
    "compartments": ["tumor", "cd8t", "myeloid"],
    "min_cells_per_group": 10,
    "max_cells_per_group": 500
  },
  "normalize": {
    "mode": "target_depth",
    "target_depth_from_decoder": true,
    "log1p": true,
    "uppercase_genes": true,
    "gene_space": "cellgemma_vocab_single_token"
  },
  "decoders": {
    "tahoe":      {"dir": "model/decoders/tahoe",      "target_depth": 1543,  "role": "chemo"},
    "sciplex":    {"dir": "model/decoders/sciplex",    "target_depth": 1063,  "role": "chemo"},
    "l1000":      {"dir": "model/decoders/l1000",      "target_depth": null,  "role": "chemo_bulk"},
    "dong":       {"dir": "model/decoders/dong",       "target_depth": 2856,  "role": "chemo_tme"},
    "tisch":      {"dir": "model/decoders/tisch",      "target_depth": null,  "role": "chemo_tme"},
    "emeraldbay": {"dir": "model/decoders/emeraldbay", "target_depth": 1988,  "role": "chemo"},
    "parse":      {"dir": "model/decoders/parse",      "target_depth": 52998, "role": "immune_cytokine"},
    "norman":     {"dir": "model/decoders/norman",     "target_depth": 12441, "role": "genetic_control"},
    "k562":       {"dir": "model/decoders/k562",       "target_depth": 12142, "role": "genetic_control"}
  },
  "decoder_apply": {
    "sign_clamp": true,
    "alpha_source": "calibration.json",
    "alpha_fit_on": "public_data_only",
    "rank_basis": "1_based_within_sign",
    "task_index_primary": 7,
    "task_index_sensitivity": [0, 1, 2],
    "cover_missing_genes": "delta_zero"
  },
  "lists": {
    "L-A": {"source": "cellgemma_generate", "prompt": "drug+mechanism+context", "M": 5, "temperature": 0.7, "seed": 0, "consensus": "majority_sign_median_rank"},
    "L-B": {"source": "lincs_l1000", "metric": "abs_log2fc>=2.0", "drugs": ["cisplatin", "carboplatin", "pemetrexed", "gemcitabine"]},
    "L-C": {"source": "ifng_proxy", "genes": ["IFNG", "TNF"], "note": "anti-PD-1 的近端介质代理，见 H3"},
    "L-D": {"source": "cohort_loo_deg", "fdr": 0.1, "note": "高泄漏风险，仅附录"},
    "L-E": {"source": "responder_signature", "genes": "TIDE_dysfunction|IFNg18|exhaustion"}
  },
  "features": {
    "F1": ["f1_1_frac_shift", "f1_2_updown_contrast", "f1_3_up_ratio"],
    "F2": ["f2_1_corr_tide", "f2_2_corr_ifng", "f2_3_corr_exh"],
    "F3": ["f3_1_d_ifng", "f3_2_d_cyt", "f3_3_d_apm"],
    "F4": ["f4_1_js_diff", "f4_2_kl"],
    "F5": ["f5_1_cross_decoder_r", "f5_2_rel_dispersion"],
    "tau_shift": 0.1,
    "max_features_in_model": 3
  },
  "model": {
    "primary": {"type": "logreg", "penalty": "l2", "C_grid": [0.1, 1.0], "standardize": "in_fold"},
    "secondary": {"type": "gbdt", "max_depth": 2, "n_estimators": 100, "lr": 0.05, "min_n": 60},
    "rule": {"type": "threshold", "feature": "f2_2_corr_ifng", "split": "median_in_fold"}
  },
  "baselines": ["B0_prevalence", "B1_TIDE", "B2_IFNg18", "B3_exhaustion", "B4_composition", "B5_delta_zero", "B6_gene_shuffle"],
  "cv": {
    "unit": "patient",
    "scheme": "loo_if_n_lt_40_else_repeated_stratified_5x10",
    "inner": "5x5_nested",
    "seed": 0,
    "repeats": 10
  },
  "stats": {
    "auc_ci": "patient_bootstrap_2000",
    "delta_auc_ci": "paired_bootstrap_2000",
    "permutation": 1000,
    "permutation_refits_pipeline": true,
    "calibration": ["slope", "intercept", "brier", "brier_skill", "curve_loess", "dca"],
    "multiplicity": "bh_fdr_0.05_within_stage"
  },
  "runs": [
    {"id": "S0-01", "stage": "S0", "baseline": "B0_prevalence"},
    {"id": "S0-02", "stage": "S0", "baseline": "B1_TIDE"},
    {"id": "S0-03", "stage": "S0", "baseline": "B2_IFNg18"},
    {"id": "S0-04", "stage": "S0", "baseline": "B4_composition"},
    {"id": "S0-05", "stage": "S0", "baseline": "B5_delta_zero"},

    {"id": "S1-01", "stage": "S1", "decoder": "tahoe",      "task": 7, "prior": "global", "list": "L-B", "features": "F1+F2+F3"},
    {"id": "S1-02", "stage": "S1", "decoder": "sciplex",    "task": 7, "prior": "global", "list": "L-B", "features": "F1+F2+F3"},
    {"id": "S1-03", "stage": "S1", "decoder": "l1000",      "task": 7, "prior": "global", "list": "L-B", "features": "F1+F2+F3"},
    {"id": "S1-04", "stage": "S1", "decoder": "dong",       "task": 7, "prior": "global", "list": "L-B", "features": "F1+F2+F3"},
    {"id": "S1-05", "stage": "S1", "decoder": "tisch",      "task": 7, "prior": "global", "list": "L-B", "features": "F1+F2+F3"},
    {"id": "S1-06", "stage": "S1", "decoder": "emeraldbay", "task": 7, "prior": "global", "list": "L-B", "features": "F1+F2+F3"},
    {"id": "S1-07", "stage": "S1", "decoder": "parse",      "task": 7, "prior": "global", "list": "L-C", "features": "F1+F2+F3"},
    {"id": "S1-08", "stage": "S1", "decoder": "norman",     "task": 7, "prior": "global", "list": "L-B", "features": "F1+F2+F3", "control": true},
    {"id": "S1-09", "stage": "S1", "decoder": "k562",       "task": 7, "prior": "global", "list": "L-B", "features": "F1+F2+F3", "control": true},

    {"id": "S2-01", "stage": "S2", "decoder": "TBD", "task": 0, "prior": "global", "list": "L-B", "features": "F1+F2+F3"},
    {"id": "S2-02", "stage": "S2", "decoder": "TBD", "task": 1, "prior": "global", "list": "L-B", "features": "F1+F2+F3"},
    {"id": "S2-03", "stage": "S2", "decoder": "TBD", "task": 2, "prior": "global", "list": "L-B", "features": "F1+F2+F3"},

    {"id": "S3-01", "stage": "S3", "decoder": "TBD", "task": 7, "prior": "global", "list": "L-A", "features": "F1+F2+F3"},
    {"id": "S3-02", "stage": "S3", "decoder": "TBD", "task": 7, "prior": "global", "list": "L-C", "features": "F1+F2+F3"},
    {"id": "S3-03", "stage": "S3", "decoder": "TBD", "task": 7, "prior": "global", "list": "L-E", "features": "F1+F2+F3"},

    {"id": "S4-01", "stage": "S4", "decoder": "TBD", "task": 7, "prior": "global", "list": "L-B", "features": "F1"},
    {"id": "S4-02", "stage": "S4", "decoder": "TBD", "task": 7, "prior": "global", "list": "L-B", "features": "F2"},
    {"id": "S4-03", "stage": "S4", "decoder": "TBD", "task": 7, "prior": "global", "list": "L-B", "features": "F3"},
    {"id": "S4-04", "stage": "S4", "decoder": "TBD", "task": 7, "prior": "global", "list": "L-B", "features": "F1+F2"},

    {"id": "S5-01", "stage": "S5", "decoder": "TBD", "task": 7, "prior": "cohort_loo", "list": "L-B", "features": "F1+F2+F3"},
    {"id": "S5-02", "stage": "S5", "decoder": "TBD", "task": 7, "prior": "global", "list": "L-D", "features": "F1+F2+F3"},
    {"id": "S5-03", "stage": "S5", "decoder": "TBD", "task": 7, "prior": "global", "list": "L-B", "features": "F1+F2+F3+F5"},

    {"id": "S6-01", "stage": "S6", "train_on": "public_icb_cohorts", "test_on": "ours", "decoder": "tahoe", "task": 7, "list": "L-B", "features": "F2"}
  ]
}
```

> `TBD` 由上一阶段的通过者回填；`runs` 数组**一旦锁定就不再增删**，新增只能开新版本号（预注册纪律）。

### 3.4 产物目录与命名

```
projects/efficacy/
 ├─ lists/<drug>/gen_<drug>_s{0..4}.txt          # L-A 生成
 ├─ lists/lincs/<drug>_up.txt / _down.txt        # L-B
 ├─ spectra/<run_id>/<patient>/<compartment>.npz # delta, y_pred, x_base
 ├─ features/<run_id>.parquet                    # 一行一病人，F1–F5 + 基线
 ├─ stats/<run_id>/{auc.json, calib.json, perm.npy}
 └─ REPORT.md                                    # 只放 PASS / NOT SHOWN
```

---

## 4. 评估与统计纪律

### 4.1 切分

| 规则 | 具体做法 | 反面 |
|---|---|---|
| 单位 = 病人 | 同一病人的 pre/post/多病灶**必须同折** | 按样本切 → AUC 虚高 0.15–0.3 |
| 外层 | n<40 用 LOOCV；n≥40 用重复分层 5 折 ×10 次 | 单次 5 折 → 方差吞掉效应 |
| 内层 | 5×5 嵌套 CV 选 C / 阈值 | 用全数据选 C → 乐观偏 |
| 特征选择 | 只在训练折内做（含 τ、mask、签名方向） | 全数据选特征 → 泄漏 |
| 置换 | 打乱 `PEffect2` 后**重跑整条流水线** | 只打乱最后一次预测 → p 值虚小 |
| 报告 | 每次 CV 都报「逐折 AUC 的均值±sd」和「合并 OOF AUC」 | 只报最好的那折 |

### 4.2 指标与口径

| 指标 | 定义 | 报告要求 |
|---|---|---|
| AUC | OOF 预测 | DeLong CI（固定模型）+ 病人 bootstrap CI（整条流水线） |
| ΔAUC | M1 − 最佳基线，**同一折配对** | 配对 bootstrap 2000，报点估计 + 95% CI + 单侧 p |
| 校准 | 斜率、截距、Brier、Brier skill vs 患病率 | 斜率 ∈[0.7,1.3] 才算可用；曲线用 loess + 95% CI |
| 决策 | DCA 净收益 @ 阈值 0.3–0.7 | 只在「概率可用」时报告 |
| 域内 | 3 对上 pred vs obs 的 Pearson（DEG 掩码）+ 符号一致率 | 描述性，n=3 不做检验 |
| NR（可选） | `(r_model − r_baseline)/(r_upper − r_baseline)` | 报 NR 必须同时报先验强度（`docs/19` 风险 5） |

### 4.3 预注册假设（写死，跑前锁定）

```
H1（域内有效性，闸门）：在 3 对配对病人上，DEC 掩码内 Pearson(δ_pred, δ_true) ≥ 0.3 且符号一致率 ≥ 0.6。
    不满足 → Stage A 的疗效结论一律作废（记为 INVALID，不是 NOT SHOWN）。

H2（主假设）：M1 的 LOOCV/OOF AUC 比 max(B1..B4) 高 ≥ 0.05，
    且病人级 paired bootstrap 95% CI 下界 > 0，且 M1 > B5（δ≡0）且 M1 > B6（打乱基因）。

H3（机制）：免疫腿（parse × L-C）对 ΔAUC 的贡献 ≥ 化疗腿（tahoe × L-B）。
    若反之 → 必须改写解释为「化疗主导」，不得再讲 anti-PD-1 虚拟扰动。

H4（微调）：公共数据训的 decoder 在本队列上 r_real − r_shuffled ≥ +0.05，且 pred-obs Pearson > mean-shift 基线。
    否则记 NOT SHOWN。

H5（稳健）：换定深 / pseudobulk k / τ 后，H2 的 ΔAUC 符号不变且幅度变化 < 50%。
```

结论只允许 `PASS` / `NOT SHOWN` / `INVALID`（H1 未过）三种，不允许「接近显著」「趋势向好」。

### 4.4 功效与样本量下限（规划用近似，非精确）

Hanley–McNeil 近似下的 AUC 标准误与 95% CI 半宽（假设 AUC≈0.70、R/NR 均衡）：

| n（R/NR） | SE(AUC) | 95% CI 半宽 | 可检出 ΔAUC（80% power，ρ=0.5） | （ρ=0.8） |
|---:|---:|---:|---:|---:|
| 20（10/10） | 0.119 | ±0.23 | 0.33 | 0.21 |
| 40（20/20） | 0.083 | ±0.16 | 0.23 | 0.15 |
| 60（30/30） | 0.068 | ±0.13 | 0.19 | 0.12 |
| 100（50/50） | 0.052 | ±0.10 | 0.15 | 0.09 |

**读法**：n=40 时只有 ≥0.15–0.23 的增益可检出；n<60 时「ΔAUC=0.08」这种量级的结论**在统计上不可能成立**，
无论 p 值写成什么。这是本方案最重要的一张表——它提前否掉了 90% 的「我们提升了」叙事。

**样本量下限（三条硬线）**：

| 目的 | 下限 | 依据 |
|---|---|---|
| 做「外部模型验证」（只算 AUC，不训） | **n ≥ 20，且两类各 ≥ 8** | CI 半宽 ≤0.25，只够说「不更差」 |
| 拟合 ≤3 特征的新模型 | **n ≥ 40（事件 ≥20）**，理想 n ≥ 100 | Riley 2020；EPV≥10 |
| decoder 重训 | **≥200 条件**，绝对下限 50 | `docs/14` §2；BN 需要多 batch |
| LoRA | **≥1,000 条件** | `docs/19` §三 |

### 4.5 泄漏检查清单（每条都要在代码里有断言）

1. 同一 `patient_id` 的样本是否跨折？（`assert not (train_ids & test_ids)`）
2. 签名方向/阈值是否在训练折内确定？
3. `cohort_loo` 先验是否真的留一了**当前病人**（不是留一细胞）？
4. L-D 列表是否只用了「其他病人」的 post 数据？
5. 外部 ref pseudobulk（F4.1）是否来自**不含本研究样本**的队列？
6. 是否用 `PEffect2` 做过任何预处理筛选（比如「去掉标签缺失」改变了两类比例）？
7. 换归一化（target_depth / CPM / scran）后结论是否稳定？（IMPRES 就死在这条）
8. 是否在**同一折**里既选 decoder 又选特征？（必须嵌套）
9. 置换检验是否重跑了特征选择？（否则 p 值虚小 2–5 倍）
10. 报告的 AUC 是 OOF 还是表观？（表观 AUC 一律标 `apparent`，不进结论）

### 4.6 现有脚本的 4 个必须先修的点（不修则 Stage B 结论无效）

| # | 位置 | 问题 | 修法 |
|---|---|---|---|
| 1 | `code/scripts/train_decoder.py:92-99` | 手工装配特征时 `feat[1] = float(rank)`，`rank` 从 1 开始；而 `Decoder.encode` 期望 **1-based 传入、内部减 1**（`decoder.py:183`）。手搓路径没减 1 → **全体 rank 偏 +1**（0-based 槽里放了 1-based） | 改为 `feat[1] = float(rank) - 1.0`，或直接调 `Decoder.encode` |
| 2 | `train_decoder.py:132-134` | `val_frac` 按**行**随机切 → 同一列表的基因跨 train/val，BN 统计量也用到了验证行 | 加 `--split-by condition`，按条件/病人切；BN 的 running stats 只用训练折 |
| 3 | `train_decoder.py:181` | 写 `config.json: {"input_dim": 12}`，而模型吃 13 维 | 保持与官方一致（官方就是 12+1），但在 loader 里**不要**用 `input_dim` 切输入；加断言 `X.shape[1]==13` |
| 4 | `train_decoder.py:61` | `deltas = pert_pb.mean(1) - x_ctrl`：若 `pert_pb` 已是 log1p 空间，`mean(1)` 是「log 空间均值」，与 `x_ctrl`（pseudobulk 后 log1p）口径需一致 | 断言 `pert_pb` 与 `x_ctrl` 同空间；不一致则在 pseudobulk 阶段统一，**不要**在训练脚本里隐式转换 |

> 这 4 条不影响 Stage A（Stage A 只用官方 decoder 推理），但**任何 Stage B 的数字在修完之前都不许写进报告**。

---

## 5. 预期结果与失败判据

### 5.1 预期（执行前的诚实估计，按证据给）

| 情景 | 预期 M1 AUC | 预期 ΔAUC vs TIDE | 预期结论 |
|---|---|---|---|
| n=3 对（只有 sanity） | **不可估** | — | 只能报 H1 的域内相关性 |
| n=20 | 0.55–0.65 | −0.05 ~ +0.05 | 多半 `NOT SHOWN` |
| n=40 | 0.60–0.70 | −0.02 ~ +0.08 | 边界；只有 ≥0.15 才可能 PASS |
| n=80 | 0.62–0.72 | 0 ~ +0.10 | 可能 PASS H2（若 F2 真有信号） |
| 外部合并 n≥150 | 0.65–0.75 | +0.05 ~ +0.12 | 唯一能对外讲的量级 |

**特征层面的先验**（来自 `docs/19`/`docs/23`）：
- F2（与签名相关）最可能扛住，预期单特征 AUC 0.58–0.66；**与 B2（IFN-γ 直接打分）高度共线（预期 r>0.7）**，
  所以「打败 TIDE/IFN-γ」比「打败 B5」难得多；
- F1（幅度类）预期接近噪声（残差相关 0.15、Norman α≈0.1）；
- F5（跨 decoder 一致性）预期偏低（不同数据集 decoder 的近正交性，`docs/02` §3），
  若实测 mean pairwise r < 0.2，则 δ 主要是 decoder 噪声 —— 直接触发 F4 判据；
- 阴性对照（norman/k562）若与化疗 decoder 给出同等 ΔAUC → **说明信号来自 x_base 而非扰动**，触发 F3。

### 5.2 失败判据（预先写死，命中即停，不许「再调调看」）

| ID | 判据 | 阈值 | 判定与动作 |
|---|---|---|---|
| **F1** | H2 不成立（ΔAUC CI 跨 0 或点估计 ≤0） | — | `NOT SHOWN`；不解释为「接近成功」 |
| **F2** | M1 打不赢 B1（TIDE）且打不赢 B2（IFN-γ） | ΔAUC ≤ 0 且 CI 上界 < 0.05 | 「decoder 特征不优于现成签名」→ 项目价值转向「校准/不确定性」而非「更强预测」 |
| **F3** | M1 ≈ B5（δ≡0） | ΔAUC < 0.03 | **decoder 无贡献**：所有增益来自 x_base；Stage A 降级为「表达谱基线模型」 |
| **F4** | 跨 decoder 一致性过低 | mean pairwise r(δ) < 0.2 | δ 是噪声；停止 Stage A 的 decoder 分支 |
| **F5** | 域内 H1 失败 | Pearson < 0.3 或符号一致率 < 0.6 | `INVALID`：模型在本队列不成立，任何疗效数字作废 |
| **F6** | 校准不可用 | 斜率 ∉[0.7,1.3] 或 Brier ≥ 患病率 Brier | 不许输出概率；只能输出排序 |
| **F7** | 阴性对照同效 | 化疗 decoder 与 norman/k562 的 ΔAUC 差 < 0.03 | 信号非药物特异；判「模型无用」 |

**判定「模型无用」的充分条件**（写进结题报告的原话）：
> `F3 ∧ F4`（decoder 无贡献 + δ 不可重复）**或** `F2 ∧ F6`（打不赢现成签名 + 概率不可用）**或** `F7`（阴性对照同效）。
> 三者任一成立，即判定「以 CellGemma decoder 做疗效预测在当前数据规模下不成立」，不再追加配置。

### 5.3 三种结局对应的对外话术（合规，`docs/00` R3）

| 结局 | 可以说 | 不可以说 |
|---|---|---|
| PASS H2 | 「在 n=XX 的回顾性队列中，扰动特征在预注册口径下优于/不劣于 TIDE，ΔAUC=0.XX（95% CI）」 | 「可预测疗效」「可指导用药」 |
| NOT SHOWN | 「在本样本量下未能证明增益；CI 上限为 0.XX，与 0.10 的效应不矛盾」 | 「趋势向好」「接近显著」 |
| INVALID | 「模型在本队列的域内一致性检验未通过，方法不适用」 | 任何 AUC 数字 |

### 5.4 决策树

```
                 ┌─ H1 域内 (3 对) 过? ──否──> INVALID（停止，写方法学阴性报告）
                 │是
pre → decoder ──>├─ F4 跨 decoder r ≥ 0.2? ──否──> δ 是噪声，停 decoder 分支，转 B1/B2 基线
                 │是
                 ├─ F3 ΔAUC(vs B5) ≥ 0.03? ──否──> decoder 无贡献，Stage A 降级为表达谱基线
                 │是
                 ├─ F2 ΔAUC(vs TIDE/IFN-γ) > 0? ──否──> 价值转向「校准+不确定性」，不宣称更强
                 │是
                 ├─ F7 阴性对照不同效? ──否──> 信号非特异，判「无用」
                 │是
                 └─ H2 全过 ──> PASS（并立刻做 H5 稳健性 + S6 外部验证，二者缺一不得对外）
```

---

## 6. 一页总结（≤200 字）

**最可能奏效的两条路线**
1. **δ 方向特征 + 外部签名的浅模型**：化疗腿用 tahoe/l1000 的 δ，免疫腿用 parse×IFN-γ 代理；只取 F2（δ 与 TIDE/IFN-γ/耗竭签名相关）与 F1.1，拼 TIDE 做逻辑回归，病人级 LOOCV + 置换。依据：符号可靠（0.95）、幅度不可靠（残差 0.15、α≈0.1）。
2. **公共队列训练、本队列只验证**：decoder 退为反事实谱生成器，主模型在公共 ICB 队列训，n=3 对只做域内 gate。

**最易被质疑**
① n=3 对只能拟 1 个标量，微调增益必被判过拟合；② 抗 PD-1 作用于 T 细胞非肿瘤细胞，机制错位；③ 13 维无病人输入，个体化只经 x_base，是叙事非能力；④ n<60 时 CI 半宽 ≥0.13，ΔAUC<0.12 不可宣称，4,320 组配置多重比较必被追问；⑤ 合规：限研究用途，话术只能是「假设生成」。
