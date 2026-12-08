# 70 · 交接文档：CellGemma 虚拟细胞项目（2026-12-02 → 2026-12-08）

> **读者**：接手本项目的下一个 agent（用于审核既有结论、判断哪些路线已证伪、选择新方向）。
> **范围**：2026-12-02 至 2026-12-08 的全部工作，覆盖仓库 `repro-repo` 与远端 212 容器 `cellgemma`（`/work` 为挂载点）上已落盘的结果。
> **事实口径**：本文只写本地仓库文档/代码/产物里能查到的事实。每个数字后括号给出源文件。凡父级任务转述但本地文档查不到的数字，一律标「**未验证**」并说明缺口，不补猜。
> **生成方式**：纯文档整理，未连接服务器、未重跑任何实验。

---

## 0. 一句话结论

**项目现在处于「链路全通、评测口径已纠偏、Stage-1 预测路线集体证伪、唯一站得住的产出是疗效分层签名」的状态**：从官方 decoder 到微伪 bulk 配对、到 5 折患者级 CV 的全链路都跑通了（`docs/62-micro-pseudobulk-protocol.md`、`docs/65-meanreversion-confound.md`），但每一个「让 CellGemma 预测扰动/疗效」的尝试（微调 decoder、LoRA、先验注入、检索口径、Wiener 收缩、v2 pair 级 CV）在留出病人上都**没有超过免训练基线**；而疗效预测本身（治疗前表达签名 → MPR）内部 0.692–0.827、外部 0.725–0.850 方向一致。

三个最重要的数字：

| # | 数字 | 含义 | 来源 |
|---|---|---|---|
| 1 | **0.907** | oracle：把「真值列表」喂给同一套 decoder，留出病人 r = 0.907。证明 **decoder 表达力不是瓶颈，列表才是** | `docs/44-stage1-list-quality.md` |
| 2 | **0.472 → 0.019** | v2 五折 CV 的 r_model 0.472 一度像首个正结果；消融后 no_xbase 只剩 **0.019**，only_xbase 0.473，免训练 meanrev **0.573** → 0.472 是 **x_base 的「回均值」伪信号**，不是列表信息 | `docs/65-meanreversion-confound.md` |
| 3 | **0.692 / 0.827** | 疗效分层：23 维签名 logreg 病人级 CV **0.692±0.082**；4 免疫签名等权复合分单指标 **0.827（p=0.031，CI [0.583,1.000]，n=17）** | `docs/28-efficacy-baseline.md`、`docs/56-atlas-delivery.md` |

---

## 1. 背景与目的

### 1.1 用户目标（产品视角）

做**虚拟细胞**产品：给一个扰动（药物/基因/治疗方案），预测细胞转录组的响应，最终服务于自有 NSCLC 队列的**疗效预测**（谁更可能 MPR）。技术路线是用 Google 2026-12-01 发布的 **CellGemma**（`google/cellgemma-e4b`）做扰动/疗效预测，并期望**微调后在自有队列上拿到比基线更好的结果**（`docs/24-thirdparty-finetune-2026-12.md`、`docs/57-product-strategy-and-public-signals.md`）。

最终形态（`docs/57-product-strategy-and-public-signals.md`）不是「预测表达量的模型」，而是三件可交付物：

1. **队列疗效分层**（P1）——治疗前签名 → MPR 概率/排序；
2. **假设排序**（P2）——「这几个基因值得先做实验」，只声明排序与覆盖度，不声明幅度；
3. **私有 decoder 校准**（P3）——用小样本校准一个 2,619 参数的输出头（oracle 0.907 说明上限在那里）。

明确不做：临床诊断、全转录组精确幅度预测（`docs/57-product-strategy-and-public-signals.md`）。

### 1.2 数据来源

| 资产 | 规模 | 来源 |
|---|---|---|
| zuominglei 图谱 `all_cluster.qs` | **502,208 细胞 × 36,137 基因**，42 病人 / 88 样本；celltype 5 大群 + Anno 47 亚群；Group = Pre/Post/Normal；`P_num=3` 标记前后配对 | `docs/56-atlas-delivery.md`、`docs/27-cohort-results.md` |
| 文件指纹 | 14,964,369,454 B，md5 `0d5825ec38bc2e0cb013cdfc53bd3d8f` | `docs/WORKLOG.md`（12-07 21:00） |
| 细胞分布 | Pre 168,910 / Post 155,500 / Normal 177,798；Myeloid 199,946 / Tcell 117,486 / Epithelial 101,258 / Bcell 54,249 / Stromal 29,269 | `docs/27-cohort-results.md` |
| Pre+Post 配对病人 | **18 人**（`P_num=3`） | `docs/27-cohort-results.md` |
| 疗效标签 `PEffect2` | **只有 27 人有**（MPR 18 / non-MPR 9）；其中**只有 17 人同时有 Pre 伪 bulk**（13 MPR / 4 non-MPR） | `docs/47-efficacy-model-v2.md`、`docs/56-atlas-delivery.md` |
| 伪 bulk | `qs_export.R`：k=3 balanced k-means + 50-d PCA + 定深 12,441 + log1p → 428 组保留 **396** 组（min_cells 20）→ **81 对** Pre/Post，mean\|Δ\| 0.033 | `docs/27-cohort-results.md` |
| 亚群伪 bulk | 2,986 组 / 47 亚群；333 对覆盖 18 配对病人 | `docs/WORKLOG.md`、`docs/58-plan-v2.md` |
| 外部 bulk 队列 | GSE343205（Training 68 / Validation 61，MPR 20）、GSE207422（24 例，MPR 4） | `docs/51-external-gse343205.md`、`docs/52-external-composite.md` |
| 外部 scRNA | GSE207422 scRNA 92,330 细胞/20 样本，但「治疗前+有标签」只剩 **2 样本、0 MPR** → 不可用 | `docs/53-scrna-limits-and-celltype.md` |
| 公共扰动基准 | NormanWeissman2019（CRISPRa K562）、ReplogleWeissman2022_K562_essential（CRISPRi） | `PREREGISTRATION.md`、`docs/13-paper-protocol.md` |

### 1.3 预注册（不可事后改口径的部分）

`PREREGISTRATION.md`（v1 2026-12-02 + §5 疗效模型 2026-12-07 追加）钉死了：复现主张（论文 32 个 held-out setting 上 NR 49% vs mean-shift 33%）、H1–H3 假设、切分单位=扰动条件（`split_unseen_perturbation(seed=0)`，test 20%）、每条件 ≤200 细胞、control ≤500、M=3、T=0.7、2000 次 bootstrap、停止规则（连续 3 个 setting NR<0 停下写诊断）。§5 疗效预注册规定 LOOCV n=17、15 签名×5 细胞类型 + 5 占比 + 3 全局量、折内选 top-k、判据 **AUC≥0.65 且 p<0.05**、样本量门槛（≥30 有标签且 non-MPR≥10 才可对外称「可预测」）、§5.5 外部固定「4 免疫签名等权复合分」。

> 交接注意：**§5 目前只到「未定」（AUC 0.673、p 0.15）**，受样本量门槛约束，当前任何「可预测」表述都违反预注册。

---

## 2. 方法演进（时间线，8 个阶段）

### 阶段 1｜复现论文（12-02 → 12-03）

**做了什么**：按论文协议在 Norman / Replogle 上端到端复现，含 token 契约、decoder 语义、吞吐、输出契约四层。修好官方 decoder 的双 BatchNorm bug（`k=23,489`），修 `pseudobulk.balanced_kmeans_groups` 把 k 与簇大小写反的 bug。

**为什么**：先确认「模型能不能用」再谈产品；契约层错了，后面所有数字都是假的（`docs/09-first-replication.md`、`docs/13-paper-protocol.md` §9）。

**关键数字**：
- 基因单 token 18,238/18,238；`tokens ≈ 231+4n`；16K ≈ 4,036 基因；**Source 硬闸门 1,000**（`docs/10-experiments-log.md` E1）
- decoder 修复后与官方差 **3.3e-07**，跨细胞 r 从 −0.96 修正为 **+0.30**（`docs/10-experiments-log.md` E2）
- 吞吐：单条 14–16 tok/s，batch 8 达 **72.2 tok/s**（`docs/10-experiments-log.md` E3/E10）
- Norman 首轮 12 靶：r_model **0.167** vs 基线 **0.412**，NR **−3.00**（`docs/09-first-replication.md`）
- 论文协议修正后（control 360、k=3、深度 12,441）：r 0.485，α=0.09 时 0.712，Δ̄_cell 0.688，Δ̄_global 0.709，split-half 上界 0.983，**NR −1.08**（`docs/13-paper-protocol.md` §10）
- Replogle K562：先验 0.469，最优 0.478，δ 只贡献 **+0.009**（`docs/13-paper-protocol.md` §16）

**结论（负）**：论文「显著优于 mean-shift」未复现。能复现的是输入契约、吞吐、decoder 语义；列表层有信号（文本符号正确率 **0.946**、corr(sign,trueΔ) 0.746、top-100 强 DE 召回 **0.658**，`docs/13-paper-protocol.md` §11），幅度层弱（decoder δ 与真实残差相关仅 **0.145**，同文件）。预注册判定：NOT SHOWN（`docs/09-first-replication.md`）。

### 阶段 2｜疗效预测（12-06）

**做了什么**：把队列做成伪 bulk + 配对，先用**现成 13 个 decoder** + 细胞系先验生成扰动列表，再从中抽 13 维特征做疗效分类；同时建「治疗前表达签名」基线。

**为什么**：用户最终要的是疗效预测，而不是论文 NR；且疗效标签只有 27 人，先看最便宜的一路能不能出信号（`docs/27-cohort-results.md`、`docs/29-mlp-and-finetune-methods.md`）。

**关键数字**：
- 现成 decoder 生成的 13 维特征 → 疗效 AUROC **0.534**；而 15 维签名 logreg **0.692**（`docs/27-cohort-results.md`、`docs/29-mlp-and-finetune-methods.md`）
- 病人级 10 次×4 折 CV：**0.692±0.082**，bootstrap 95% CI **[0.400, 1.000]**，Brier 0.189，校准斜率 0.74（`docs/28-efficacy-baseline.md`）
- 单变量 in-sample：cytolytic 0.769、proliferation 0.769、EMT 0.712、stromal 0.712（`docs/27-cohort-results.md`）

**结论（正/未定）**：疗效侧有信号但 CI 极宽（只有 4 个 non-MPR）；decoder 特征没有增值。

### 阶段 3｜微调 decoder（12-06 → 12-07）

**做了什么**：按论文 decoder 协议（13 维输入、3×32 ReLU、非对称 MSE α=50、Adam 1e-3/batch 4096/1 epoch）在 81 对队列数据上重训 decoder，逐条核对 11 项论文细节。

**为什么**：模型侧唯一「便宜且可控」的改法；也是生态里 4 家都在试的路线（`docs/30-finetune-strategy-review.md` §2、`docs/31-paper-faithful-finetune.md`）。

**关键数字**（每一次「变好」都被下一轮修正打掉）：
- 首版「留出 −0.021」被查出**评估泄漏**（默认评全部 81 对含训练病人，`docs/35-splits-and-verdict.md`）
- 再查出**配对模式 target 把基线扣了两次**（`target=true_delta−x_base`，应为 `true_delta`，`docs/30-finetune-strategy-review.md` §2.1）
- 修正后（留出 P06/P11/P13/P15）：论文口径 **−0.021**、brain 口径（1,000 步/batch 256/wd 1e-4）**+0.002**、`x_base=prior` 版本 **+0.010 vs 先验 0.393**（`docs/36-finetune-correctness-and-limits.md` §12）
- 四组对照（82 对）：从零+control 0.088 / 从零+prior **0.069** / tahoe init 末层 0.051 / 仅 drug-blind 先验 **0.248** → **「隐层不可迁移」**（`docs/31-paper-faithful-finetune.md` §4）
- 13 维特征全量重训 4 个变体（noun_cap_up1000 / noun_cap_up200 / cap_up1000 / lr1e4_up1000）：留出 r 0.2979–0.2991，δ̂ std 0.0019–0.0030，纯先验 0.296 → 全部只值 **+0.001~+0.003**（`docs/WORKLOG.md` E-N6）

**结论（负）**：decoder 能训、能对齐论文、能被检验，但在 18 病人规模上没有增量。

### 阶段 4｜微伪 bulk + OT 配对（12-07 夜）

**做了什么**：把「病人之间细胞组成不同」这个混杂压掉，用单细胞级**微伪 bulk**（条件内 50-PC + balanced k-means，每簇 3 细胞求和）造 macro-pair；同时用方差 top-2000 基因的**最优传输（OT）贪心配对**做对照。

**为什么**：粗伪 bulk 每条件只有 1 个样本，pair 数上不去；微伪 bulk 把 3,011 对「同病人同细胞类型内的 pre/post」摊出来（`docs/WORKLOG.md` E-N7/E-N8、`docs/62-micro-pseudobulk-protocol.md`）。

**关键数字**：
- 规模：**3,011 对**、36,129 基因、`micro_pairs.npz`（3,011×36,129）；训练行 535,477（2,891 列表）；`pairs_pre.bin`/`pairs_delta.bin` 各 435 MB（`docs/WORKLOG.md` E-N8、`docs/62-micro-pseudobulk-protocol.md`）
- 训练/验证：val r 从 82 对时的 0.098 抬到 **0.438**（NN 配对）/ **0.456**（OT 配对）（`docs/WORKLOG.md` E-N8/E-N9）
- 留出 P12/P13/P16 共 565 对：**NN 配对 r_model 0.085 / r_prior_loo 0.201 / r_shuffled 0.081 / sign 0.574**（`docs/62-micro-pseudobulk-protocol.md`）
- **OT 配对同样口径：0.0813 / 0.2250 / 0.0744 / sign 0.592**（`docs/62-micro-pseudobulk-protocol.md`）
- 换真 Wilcoxon DEG 掩码（15 条件，中位 1,362 DEG）：**0.1153 vs mean-shift 0.1523 → NR −0.0437**（`docs/62-micro-pseudobulk-protocol.md`）

**结论（负）**：把样本量抬了 37 倍、换了两种配对、换了掩码，**NR 稳定落在 −0.02 ~ −0.04**；训练 r 0.44 而留出 0.09，说明模型记的是病人身份不是扰动。

### 阶段 5｜四种 regime（12-07 傍晚）

**做了什么**：把 prompt 输入方式正式参数化并四路全跑：`unconditioned+cellline`、`perturbation`（真实扰动句）、`cellline`（细胞系先验句）、`global`（全局均值残差）。同时做头截断、符号口径、α 缩放三条诊断。

**为什么**：生态里 regime 是最大的口径分歧源（`docs/43-public-progress-2026-12-07.md`），必须先证明「不是 prompt 选错」再下结论。

**关键数字**（留出 15 条件，`docs/62-micro-pseudobulk-protocol.md` §3）：

| regime | r_model | r_prior_loo | NR | 结论 |
|---|---|---|---|---|
| unconditioned + cellline 先验 | 0.115 | 0.152 | −0.044 | 负 |
| perturbation（真实扰动句） | **−0.087** | 0.358 | −0.694 | 强负，赢 2/15 |
| cellline（细胞系 regime） | 0.250 | 0.382 | −0.35 | 负 |
| global（均值残差） | 0.298 | 0.296 | **+0.003** | 仅持平 |

配套诊断：头截断全列表 0.0832 / 前 167 0.0771 / 前 100 0.0713 / 前 50 0.0707 / 前 20 0.0758，赢全列表 16–20/43–47（`docs/61-optimization-log-2026-12-07.md` E-N1）→ **截断无收益，患者队列尾部并不更差**。缩放扫描 `prior + s·δ̂`：0.296/0.298/0.293/0.273/0.230/0.184/0.148（s=0…32）→ 加 δ̂ 只值 **+0.002**，是信息量而不是尺度问题，α 保持 1（`docs/WORKLOG.md` E-N5）。

**结论（负）**：四种 regime 全负或仅持平，「prompt 选错」被排除。

### 阶段 6｜LoRA（12-07 16:00 → 12-08 09:10）

**做了什么**：LoRA r16/α32/dropout 0.05 只挂 `q_proj`/`o_proj`（可训 6,651,904 = 0.086%）；先在 K562 200 个强效应条件上跑通（5 epoch×200/累积 4 = 250 步，7.4 s/步 ≈ 31 min，loss 13.5→3.58，`docs/36-finetune-correctness-and-limits.md` §11）；再按 brain 配方重建 SFT 集 `zuominglei_sft_v3.jsonl`（2,446 条：Source=Pre top-700、reply=δ 列表 cap150/侧、留出 P12/P13/P16），`train_lora`（r16/α32 q,o、lr1e-4、96 步×累积 16、max_seq 4096，`docs/WORKLOG.md` 09:10）。

**为什么**：生态里唯一有预注册的 LoRA（brain）结论明确 FAIL，但仍是「模型侧最后一招」；且用户拍板「B+C」并行（C=重训 LoRA，B=写产品脚本，`docs/WORKLOG.md` 09:10）。

**关键数字**：
- 82 条件文本层：LoRA 符号 **0.538** vs 先验 **0.610**，Spearman **0.068** vs 0.278，top-100 25.8%（随机 1.6%）（`docs/36-finetune-correctness-and-limits.md` §13）
- 泄漏修正后 pair 级（brain 口径、留出 15 对）：**LoRA 0.090 / 先验 0.393 / r_shuffled 0.002 / sign 0.560 / overlap100 0.135 / 赢 3/15**（`docs/36-finetune-correctness-and-limits.md` §12）
- v3 SFT 复跑的留出 r **0.0307**：**本地文档未落盘（未验证）**——父级任务把它列为 LoRA 主结果，但 `docs/` 与 `docs/WORKLOG.md` 中检索不到 0.0307 或对应 run 记录；落盘可引用的最近数字是上述 0.090 / 0.015（`docs/36-finetune-correctness-and-limits.md` §12）

**结论（负）**：「格式适配器不是药效学习器」（`docs/36-finetune-correctness-and-limits.md` §13）——LoRA 学到了输出格式与细胞类型先验，没学到药物/扰动特异的方向。

### 阶段 7｜Wiener 收缩（12-08 10:04）

**做了什么**：照抄 12-08 凌晨公开的 `TimeLordRaps/cellgemma-plus` 的零拟合 Empirical-Bayes 收缩（`w_i = μ_i²/(μ_i² + τσ_i² + ε)`，`r̂=μ·w`，`Δ̂=max(−x_ctrl, Δ̄_global+0.5·r̂)`，默认 τ=1.0/ε=1e-8）在 15 个留出条件上评估（`docs/64-ecosystem-watch.md` §1、`code/scripts/pipeline/wiener_eval.py`）。

**为什么**：它是窗口内**唯一公开声称 K562 打赢 mean-shift 的零拟合方法**（0.2965 vs 0.2282，41/50），值得花 30 分钟验证可迁移性（`docs/64-ecosystem-watch.md`）。

**关键数字**：**15 个留出条件全部为负，最好 +0.0004**（`docs/WORKLOG.md` 12-08 10:04）。

**结论（负，且**有解释**）**：它的增益来自「截断后的列表（effective_len_floor 550）用 SNR 加权」，我们的生成列表**未经截断**（中位 512，`docs/62-micro-pseudobulk-protocol.md`），只应吃到收缩那一半；而收缩那一半在我们这里的症结是 δ̂ 幅值塌缩（`cellline_ho` 平均 \|δ̂\| **0.00065** vs 官方 0.01–0.1，`docs/61-optimization-log-2026-12-07.md` E-N3），不是噪声方差。

### 阶段 8｜v2 pair 级 CV 及其证伪（12-08 10:04 → 10:38）

**做了什么**：把评价单位从「条件级」改成「pair 级」，冻结 CellGemma、只训 Stage-2 decoder（13 维输入、目标 = post−pre、非对称 MSE α=50、batch 256、1,000 updates），做**5 折患者级 CV**（17 病人 4/4/3/3/3）；同时报两把基线：`r_prior_loo`（免训练先验）与 A-B AUC。

**为什么**：pair 级样本量是条件级的数十倍（1,848,793 行），是「在现有数据上还能不能榨出信号」的最后一次正面对撞（`docs/65-meanreversion-confound.md`）。

**关键数字**：
- 5 折：0.430 / 0.479 / 0.501 / 0.406 / 0.547；n=2,891 → **r_model 0.472、r_prior 0.287、A/B AUC 0.920**（`docs/65-meanreversion-confound.md`）
- **消融（决定性）**：full 0.472 / **no_xbase 0.019** / **only_xbase 0.473** / **免训练 meanrev 0.573**（`docs/65-meanreversion-confound.md`）
- pair 级对撞（`meanrev_vs_model.py`）：k562 模型 0.074 vs meanrev **0.525**（赢 22/1,957）；micro_ho 0.267 vs meanrev 0.528（赢 83/2,013）（`docs/65-meanreversion-confound.md`）
- 条件级对撞（`meanrev_cond.py`）：prior 全基因 0.307 / top-5% 0.433 vs meanrev 0.289 / 0.349，prior 赢 48/82 条件（同上）

**结论（负，且是方法学级别的重要发现）**：**0.472 不是模型的胜利，是输入里 `x_base`（病人自己的基础表达）在「回均值」——任何不做预测的常数模型都能拿到 0.573（更高）**。这条发现回溯性地质疑了论文 decoder 自身「赢 mean-shift」的一部分（它的输入同样含 `x_base`），以及我们此前所有含 `x_base` 的 pair 级结论（`docs/65-meanreversion-confound.md`）。

---

## 3. 关键结果总表

> 说明：`r_model` 一律为**留出病人**上的 Pearson；`r_prior`/`r_prior_loo` 为同口径免训练先验基线；NR = (r_model − r_baseline)/(r_upper − r_baseline)。不同表之间的 r 不可直接横向比大小（基因集、掩码、配对方式不同），只可比**同表内相对基线的方向**。

### 3.1 复现层（论文基准）

| 指标 | 配置 | 数字 | 结论 | 来源 |
|---|---|---|---|---|
| 基因单 token | tokenizer 审计 | 18,238 / 18,238 | 通过 | `docs/10-experiments-log.md` E1 |
| Source 窗口 | `tokens≈231+4n` | 16K ≈ 4,036 基因；硬闸门 1,000 | 通过 | `docs/10-experiments-log.md` E1 |
| 吞吐 | 单条 / batch 8 | 14–16 tok/s / **72.2 tok/s** | 通过 | `docs/10-experiments-log.md` E3/E10 |
| decoder BN bug | 双 BatchNorm(k=23,489) | 修复后与官方差 **3.3e-07**；跨细胞 r −0.96 → **+0.30** | 通过 | `docs/10-experiments-log.md` E2 |
| Norman 首轮 | 12 靶、M=2、2048 token | r_model **0.167** vs 基线 **0.412**，NR **−3.00**，赢 2/12 | 负 | `docs/09-first-replication.md` |
| Norman 深版 | control 3,000、M=10 | 0.189 vs 0.379，NR −1.10，赢 1/12 | 负 | `docs/09-first-replication.md`、`docs/10-experiments-log.md` E8 |
| 混合 α 扫描 | α=0.4 峰值 | r 0.305 vs 纯基线 0.269 vs 纯模型 0.206；配对 +0.036，CI [−0.037,+0.126]，p 0.43 | 不显著 | `docs/10-experiments-log.md` E13 |
| 论文协议 Norman | control 360、k=3、深度 12,441 | r 0.485；α=0.09 **0.712**；Δ̄_cell 0.688；Δ̄_global 0.709；split-half **0.983**；**NR −1.08** | 负（论文 NR +0.49） | `docs/13-paper-protocol.md` §10 |
| 文本层 | 10 靶 | 符号 **0.946**、corr(sign,Δ) **0.746**、top-100 强 DE 召回 **0.658** | 正（仅列表层） | `docs/13-paper-protocol.md` §11 |
| decoder 幅度 | δ vs 真实残差 | corr **0.145** | 负 | `docs/13-paper-protocol.md` §11 |
| Replogle K562 | 10 个最大效应条件 | 先验 0.469；最优 0.478（task 2、α=0.1）；δ 贡献 **+0.009**；论文 NR +0.45 | 负 | `docs/13-paper-protocol.md` §16 |
| 预注册判定 | NR 全负 | **NOT SHOWN** | 负 | `docs/09-first-replication.md`、`PREREGISTRATION.md` |

### 3.2 队列层：Stage-1 列表与 decoder

| 指标 | 配置 | 数字 | 结论 | 来源 |
|---|---|---|---|---|
| 图谱规模 | `all_cluster.qs` | 502,208 细胞 × 36,137 基因；42 病人 / 88 样本 | — | `docs/56-atlas-delivery.md` |
| 粗伪 bulk | 396 组 | 81 对，mean\|Δ\| 0.033 | — | `docs/27-cohort-results.md` |
| 现成 decoder（留出） | tahoe、15 对 | r_model **−0.032** vs prior 0.054 | 负 | `docs/27-cohort-results.md` |
| 现成 decoder（泄漏修正后） | tahoe、留出 15 | 0.010 / prior 0.393 | 负 | `docs/36-finetune-correctness-and-limits.md` §12 |
| 微调 decoder（有泄漏） | 留出 4 病人 | −0.021 | 作废 | `docs/27-cohort-results.md`、`docs/35-splits-and-verdict.md` |
| 微调 decoder（修正后） | 82 对、brain 口径 | **+0.010**（论文口径 −0.021） | 负 | `docs/36-finetune-correctness-and-limits.md` §12 |
| 四组对照 | 82 对 | 0.088 / 0.069 / 0.051 / **先验 0.248** | 负 | `docs/31-paper-faithful-finetune.md` §4 |
| LoRA（brain 口径） | 82 对、留出 15 | **0.090** vs 先验 0.393；wins 3/15 | 负 | `docs/36-finetune-correctness-and-limits.md` §12 |
| LoRA 文本层 | 82 条件 | 符号 0.538 vs 0.610；Spearman 0.068 vs 0.278 | 负 | 同上 §13 |
| LoRA v3 SFT | 2,446 条 brain 配方 | **0.0307** | **未验证**（本地无落盘） | 父任务转述；`docs/WORKLOG.md` 09:10 只有训练过程 |
| 列表质量 | 1,024 token、15 留出条件 | sign **0.4664**、AUROC **0.4868**、overlap@100 **0.0333**（抛硬币 0.003） | ≈随机 | `docs/44-stage1-list-quality.md` |
| 截断影响 | cap 100 / 50 | sign 0.4645 / 0.4516；AUROC 0.4732 / 0.4546 | 负向 | `docs/44-stage1-list-quality.md` |
| **oracle** | 真值列表 → 同结构 decoder（1,000 updates） | **r 0.907** | **decoder 不是瓶颈** | `docs/44-stage1-list-quality.md` |
| cellline 先验 regime | 79 条件、15 留出 | r_model 0.2507、**r_prior(α=0) 0.3820**、AUROC 0.639、打乱 0.2019 | 先验 > 模型 | `docs/45-cellline-prior-regime.md` |
| cellline 先验（另一口径） | 见注 | **0.442** | 需同口径重比 | `docs/65-meanreversion-confound.md`（`docs/45` 同义实验为 0.382，差异未验证） |
| α 混合扫描 | α=0…4 | 0.3820 → 0.3595 → 0.3060 → 0.2723 → 0.2507 → 0.2100 → 0.1849 | 单调下降 | `docs/45-cellline-prior-regime.md` |
| 检索口径 | 前 5% \|Δ\| 基因 | AUROC prior **0.686** / list 0.502 / decoder 0.513 / blend 0.680 | 负 | `docs/46-retrieval-eval.md` |
| 检索 p@100 | 同上 | prior 0.247 / list 0.033 / decoder 0.002 / blend 0.233 | 负 | `docs/46-retrieval-eval.md` |
| 头截断 | 全 / 167 / 100 / 50 / 20 | 0.0832 / 0.0771 / 0.0713 / 0.0707 / 0.0758 | 无收益 | `docs/61-optimization-log-2026-12-07.md` E-N1 |
| 符号口径 | `+` 列表 vs `−` 列表 | `+` 只有 **16.7%** 真上调；`−` 61.8% 真下调；整体取反后 0.597（>先验 0.540） | **极性未定论** | `docs/63-product-package.md` §6.1 |
| 符号相对先验 | 79 条件 | r vs 总 Δ 0.083、vs 残差 0.100、符号 0.006 | 负 | `docs/61-optimization-log-2026-12-07.md` E-N2 |
| δ̂ 幅值塌缩 | `cellline_ho` | 平均 \|δ̂\| **0.00065** vs 官方 0.01–0.1；P01__Bcell std 0.0047 vs 真实 0.085（≈18×） | 负 | `docs/61-optimization-log-2026-12-07.md` E-N3 |

### 3.3 微伪 bulk / OT / 四种 regime

| 指标 | 配置 | 数字 | 结论 | 来源 |
|---|---|---|---|---|
| 微伪 bulk 规模 | 条件内 50-PC + balanced k-means（每簇 3 细胞） | **3,011 对**、36,129 基因、训练行 535,477 | — | `docs/62-micro-pseudobulk-protocol.md` |
| 训练/验证 | 2,891 列表 | val r **0.438**（82 对时 0.098） | — | `docs/62-micro-pseudobulk-protocol.md` |
| 留出 NN 配对 | P12/P13/P16、565 对 | r_model **0.085** / r_prior 0.201 / r_shuffled 0.081 / sign 0.574 / wins 111 | 负，NR −0.034 | `docs/62-micro-pseudobulk-protocol.md` |
| 留出 OT 配对 | 方差 top-2000 全局最小边贪心 | **0.0813** / 0.2250 / 0.0744 / sign 0.592 | 负 | `docs/62-micro-pseudobulk-protocol.md` |
| 全基因复核 | 558 对 | 0.0525 vs mean-shift 0.0742 → NR **−0.023**（赢 45.7%） | 负 | `docs/WORKLOG.md` E-N8 |
| **Wilcoxon DEG 掩码** | `qs_deg_holdout.R`，15 条件中位 1,362 DEG | 0.1153 vs 0.1523 → **NR −0.0437（−0.044）**，赢 172/405 | 负 | `docs/62-micro-pseudobulk-protocol.md` |
| 留出 top-5%\|Δ\| | 同上 | 45.6% 赢 | 负 | `docs/62-micro-pseudobulk-protocol.md` |
| **perturbation regime** | 真实扰动句 | **r_model −0.087** / r_prior 0.358 / NR −0.694 / wins 2/15 | 强负 | `docs/62-micro-pseudobulk-protocol.md` |
| cellline regime | 细胞系先验句 | 0.250 / 0.382 / NR −0.35 | 负 | `docs/62-micro-pseudobulk-protocol.md` |
| global regime | 均值残差 | 0.298 / 0.296 / NR **+0.003** | 持平 | `docs/62-micro-pseudobulk-protocol.md` |
| 残差层诊断 | 只在模型列出的基因上 | r **0.349**、符号 **0.636**；全基因 0.069；列表覆盖仅 5–10% 基因 | 弱正 | `docs/WORKLOG.md` 07:20 |
| 缩放扫描 | `prior + s·δ̂`，s=0…32 | 0.296 / 0.298 / 0.293 / 0.273 / 0.230 / 0.184 / 0.148 | 负 | `docs/WORKLOG.md` E-N5 |
| **Wiener 收缩** | TimeLordRaps 公式，15 留出条件 | **全部为负，最好 +0.0004** | 负 | `docs/WORKLOG.md` 12-08 10:04 |
| 单调 decoder + conformal | Norman 10 靶 × 2 sample | flip: sign_hits **0.885**、r_deg **0.327**、反转数 0；conformal LOO α=0.1 pooled 覆盖 **0.9450**、DEG 条目覆盖 **0.7575**、42.1% 基因宽度为 0 | 工程可用 | `docs/60-monotone-conformal-results.md` |

### 3.4 v2 pair 级 CV 及其证伪（**最重要的一张表**）

| 指标 | 配置 | 数字 | 结论 | 来源 |
|---|---|---|---|---|
| v2 五折 CV | 1,848,793 行、1,000 updates、batch 256 | **r_model 0.472** / r_prior 0.287 / A-B AUC 0.920 | 看似首个正结果 | `docs/65-meanreversion-confound.md` |
| 各折 r_model | P04,P05,P13,P15 / P01,P06,P08,P10 / P16,P17,P20 / P09,P12,P18 / P03,P11,P19 | 0.430 / 0.479 / 0.501 / 0.406 / 0.547 | 一致 | 同上 |
| **消融 full** | 全部 13 维输入 | **0.472** | — | 同上 |
| **消融 no_xbase** | 去掉 x_base | **0.019** | **列表几乎零信息** | 同上 |
| **消融 only_xbase** | 只用 x_base | **0.473** | 与 full 同量级 | 同上 |
| **免训练 meanrev** | `−(pre − 同病人平均 pre)` | **0.573** | **比 full 还高** | 同上 |
| pair 级对撞 k562 | n≈1,957 | 模型 0.074 vs meanrev **0.525**（赢 22） | 负 | 同上 |
| pair 级对撞 micro_ho | n≈2,013 | 0.267 vs **0.528**（赢 83） | 负 | 同上 |
| 条件级对撞 | 82 条件平均后 | prior 0.307 / top-5% 0.433 vs meanrev 0.289 / 0.349；prior 赢 48/82 | 先验仍领先 | 同上 |

> **必须在任何对外表述中带上的注解**：v2 的 **0.472 已被 `code/scripts/pipeline/v2_ablate.py` 证明是 `x_base` 的「回均值」伪信号**——no_xbase **0.019**、only_xbase **0.473**、免训练 meanrev **0.573**（`docs/65-meanreversion-confound.md`）。任何引用 0.472 却不带这三个数字的表述都属于误导。

### 3.5 疗效层（唯一站得住的产出）

| 指标 | 配置 | 数字 | 结论 | 来源 |
|---|---|---|---|---|
| 签名 only | 15 维、LOOCV n=17 | 0.635（p 0.28） | 未定 | `docs/47-efficacy-model-v2.md` |
| 折内选 2 特征 | L2=0.3、23 维池 | **0.673**，置换 p **0.15**，bootstrap CI [0.24,1.00] | 未定 | `docs/47-efficacy-model-v2.md` |
| 占比 only / 全局 only | 5 维 / 3 维 | 0.385 / 0.096 | 负 | `docs/47-efficacy-model-v2.md` |
| 全部 23 维 | 不筛选 | 0.356 | 负（过拟合） | `docs/47-efficacy-model-v2.md` |
| 可部署基线 | 14 签名 + 5 占比、固定超参、10×4 折病人级 CV | **0.692±0.082**，CI **[0.400,1.000]**，Brier 0.189，校准斜率 0.74 | 排序可用 | `docs/28-efficacy-baseline.md` |
| 13 个 decoder 特征 | 16 病人、LOOCV、折内选 2 | 0.062–0.667 乱跳（我们自训 0.062、最高 l1000 0.667） | 负（选型不是瓶颈） | `docs/48-decoder-efficacy-compare.md` |
| 13 维 v1 特征 | 全 27 人 | 0.534 | 负 | `docs/27-cohort-results.md` |
| **4 免疫签名等权复合分** | M_T、单指标 | **AUC 0.827**，置换 p **0.031**，CI [0.583,1.000] | 正（n=17 未定） | `docs/56-atlas-delivery.md` |
| 细胞类型归因 | 单细胞类型签名 | Tcell **0.827** / Bcell 0.731 / Myeloid 0.692 / Stromal 0.604 / Epithelial 0.577 | 方向一致 | `docs/53-scrna-limits-and-celltype.md` |
| 外部 GSE343205 | Training 68 / Validation 61 | 复合分训练 0.667 / **验证 0.746**；5 签名迁移 **0.725**，CI [0.464,0.932] | 方向支持 | `docs/52-external-composite.md`、`docs/51-external-gse343205.md` |
| 外部 GSE207422 | 24 例、MPR 4 | 复合分 **0.850**；5 签名 LOOCV 0.575，CI [0.333,0.810] | 方向支持 | `docs/52-external-composite.md` |
| 外部增量 | 临床 22 维 vs +复合分 | 0.633 → 0.677，**+0.044，p 0.166** | 不显著 | `docs/52-external-composite.md` §6 |
| 7:3 部署模拟 | 13 训练 / 5 测试病人 | r_model 0.039 vs prior 0.409（复用）；现场重生成 0.020 vs 0.426 | 负 | `docs/56-atlas-delivery.md` |
| 亚群 regime | Anno 47、110 对 | 0.259 vs prior 0.443，**打乱 0.241** → model−shuffled **+0.019** | 负 | `docs/58-plan-v2.md` |

---

## 4. 方法学发现（**本项目最值钱的部分**）

> 这一节是给审核者看的：任何依赖这些数字的新方向，必须先接受这七条约束，否则会重复我们已经踩过的坑。

### 4.1 mean-reversion 伪信号：`x_base` 让任何模型都能「赢先验」

- **现象**：v2 pair 级 CV 拿到 0.472（vs 先验 0.287），看似首个正结果；但 `only_xbase` 单独就有 **0.473**，免训练的 `−(pre − 同病人平均 pre)` 有 **0.573**，去掉 x_base 后模型只剩 **0.019**（`docs/65-meanreversion-confound.md`）。
- **机制**：目标 δ = post − pre 而输入含 pre（`x_base`），模型只要学「向同病人均值回归」就能同时压低高表达基因、抬高低表达基因，这在 Pearson 上与真实 Δ 高度同向——**这是病人/base 表达的自相关，不是扰动信息**。
- **后果 1**：所有含 `x_base` 的 pair 级 Pearson **必须并列 meanrev 基线**，否则数字无意义。
- **后果 2**：论文 decoder 的输入同样含 `x_base`（`docs/29-mlp-and-finetune-methods.md` §1），其「赢 mean-shift」可能有一部分来自同一机制 → 我们此前的 `cellline` 先验 0.442、留出 r 0.17 都需要同口径重比（`docs/65-meanreversion-confound.md` §5）。
- **后果 3**：条件级平均后回均值效应减弱（meanrev 0.573 → 0.289），先验重新领先（0.307 全基因 / 0.433 top-5%）——**评价单位的选择本身会改变结论方向**。

### 4.2 pair 级 Pearson 在我们的数据上不可用

- **依据**：微伪 bulk 每对只有 3 个细胞，pair 级 Δ 的噪声量级与信号同阶（`true delta std 0.22–0.30 → 0.043–0.083` 的修正史见 `docs/13-paper-protocol.md` §9）；同一模型在 pair 级与条件级给出相反排序（`docs/65-meanreversion-confound.md` §4）。
- **结论**：pair 级只能用来查「是否学到病人身份/回均值」，**结论必须在条件级（≥30–80 条件平均）复算**；否则会把 mean-reversion 当成预测能力。
- **已废弃口径**：`docs/44` 的 rank-direct、`docs/45` 的 α>0 混合、`docs/36` §11 的 pair 级 LoRA 增益，都在 pair 级算过，需按此规则重述。

### 4.3 decoder 的 `x_base` 输入使「赢先验」成为廉价指标

- **依据**：`x_base=prior` 与 `x_base=control` 是同一条流水线的两个口径，结果差一个量级（0.010 vs −0.021，`docs/36-finetune-correctness-and-limits.md` §12）；`only_xbase` 0.473（`docs/65-meanreversion-confound.md`）。
- **含义**：报告 `r_model > r_prior` 时必须同时给 `r(only_xbase)`；这是第三方 `subho004` 的「修好 decoder 仍只追平 mean-shift」在我们数据上的同构证据（`docs/43-public-progress-2026-12-07.md`）。
- **操作**：`eval_custom` 应把 `only_xbase` 与 `meanrev` 做成**默认并报的两列**（目前 `v2_ablate.py` 有，主评测脚本没有）。

### 4.4 符号极性问题：−0.025 级别的「轻微反转」（**本地未落盘，未验证**）

- **已落盘的部分**：以 `truth = pert_pb − pre_pb` 为真值时，`+GENE` 只有 **16.7%** 真上调、`−GENE` **61.8%** 真下调；整体取反后符号一致率反而升到 **0.597**（>先验 0.540）（`docs/63-product-package.md` §6.1）。
- **另一种已落盘的解释**：生成用的是 cellline 先验，`+/-` 是**相对先验的残差方向**，不是相对对照；必须 `pred = prior + δ̂` 再比（`docs/61-optimization-log-2026-12-07.md` E-N2）。
- **未验证**：父级任务提到的「符号极性 −0.025 的轻微反转」在本地 `docs/` 检索不到来源；`code/scripts/pipeline/polarity_check.py`（12-08 10:13）与 `polarity_eval.py`（10:34）**结果未落盘**。任何引用此数字的地方都必须重跑或标注未验证。
- **风险**：若 `pre/pert` 的方向定义与 `docs/62` 相反，则 3.2 表中所有 sign 类数字需要整体翻转。

### 4.5 「42% 短列表」（**本地查不到该比例的计算出处**）

- **已落盘**：`docs/64-ecosystem-watch.md` 提到「我们的『42% 短列表』与它的 non-termination 是同一现象的两端」，但**未给该比例的来源与算法**；`docs/04-output-contract.md` 记录的是**早停现象**（s1 在 6K/8K 都自然停在 1,174 token ≈ 587 条）与退化重复（V2 s3 `+ OCC` 重复 **427** 次、唯一率 0.457）。
- **已落盘的相关事实**：列表长度中位 512（`docs/62-micro-pseudobulk-protocol.md`）；`docs/63` 实跑一个新列表 1,024 条/去重 962 基因/只覆盖 Source 的 21.5%。
- **待办**：`generate_batch` 加 `min_new_tokens` 并统计短列表比例（`docs/WORKLOG.md` 待做项）。**在当前文档里引用「42%」必须标未验证。**

### 4.6 Wiener / SNR 收缩不适用于我们（有明确机制解释）

- **依据**：15 个留出条件全部为负，最好 **+0.0004**（`docs/WORKLOG.md` 12-08 10:04）；对方增益来自「截断列表（effective_len_floor 550）用 SNR 加权」，我们列表未截断（中位 512），且我们的 δ̂ 是**幅值塌缩**（平均 0.00065）而不是**噪声大**（`docs/61-optimization-log-2026-12-07.md` E-N3）。
- **含义**：收缩类方法（Wiener、ridge shrink、conformal 缩放到均值）只能压方差，不能补信息；在我们这里**先修幅值/信息，再谈收缩**。

### 4.7 oracle 0.907：瓶颈在 Stage-1 列表，不在 decoder

- **依据**：把真值列表喂给同一套 decoder（1,000 updates）→ 留出 **r 0.907**；而我们模型生成的列表训出 decoder 只有 0.17（`docs/44-stage1-list-quality.md`）。
- **含义**：decoder 侧的最优投入方向是**校准**（`docs/60-monotone-conformal-results.md` 的 flip sign 0.885、conformal 覆盖 0.945），不是「更强的 decoder」；任何「decoder 不够强」的假设都已被这条否掉。
- **边界**：oracle 用的是真值列表（信息完备），因此它只证明「有信息时能拟合」，不证明「真值列表可从 prompt 得到」。

### 4.8 附：生态侧的四条同构证据（用于说服审核者「这不是我们实现差」）

| 证据 | 数字 | 来源 |
|---|---|---|
| 我们四 regime 全负 | −0.087 ~ +0.003 | `docs/62-micro-pseudobulk-protocol.md` |
| brain（唯一预注册 LoRA） | 64 项判据失败 30 项，四 arm 全在 0.068–0.069 基线 | `docs/34-thirdparty-scan-2026-12-07.md` |
| subho004（13 decoder 修复后） | Adamson 0.219 vs MS 0.215；Replogle 0.129 vs 0.133；Norman single 0.348 vs 0.356 | `docs/43-public-progress-2026-12-07.md` |
| Dgalaxy（QLoRA） | top-100 30.0% 但输给 drug-blind 频率查表 35.7% | `docs/43-public-progress-2026-12-07.md` |
| alex00010 | emitted sign 86.4% vs 恒答 up 88.0%（p 0.27） | `docs/43-public-progress-2026-12-07.md` |
| PPR1386021（预印本） | 输出 = 42% 共享基线 + 31% 输入特异 + 27% 不可复现；input echo 68–87%（chance 5.5%） | `docs/43-public-progress-2026-12-07.md` |

---

## 5. 现有资产清单

### 5.1 代码（`code/scripts/pipeline/`，按用途）

| 脚本 | 一句话用途 | 状态 |
|---|---|---|
| `qs_inspect.R` / `qs_export.R` / `qs_group_means.R` | 图谱检查 / 伪 bulk 导出（k=3、50-d PCA、定深 12,441、log1p）/ 组均值 | 可用 |
| `qs_micro_pseudobulk.R` | 单细胞级微伪 bulk（条件内 PCA(50)+balanced k-means 每簇 3 细胞+计数求和+定深 6,210） | 可用（P01 3,446 条 / 2.6 min） |
| `qs_deg_holdout.R` | 留出条件真 Wilcoxon DEG（p_adj<0.05 且 \|log2FC\|>0.25）→ `degs_holdout.csv` | 可用 |
| `cohort.py` / `build_labels.py` / `cohort_qc.R` | 队列元数据、疗效标签、QC | 可用 |
| `build_cohort_pairs.py` / `build_paired_npz.py` / `make_rep_npz.py` | 粗配对、配对 npz、rep 级 npz | 可用 |
| `build_v2_sets.py` | 生成 v2 训练集（pair 级，1,848,793 行） | 可用 |
| **`v2_decoder_cv.py`** | v2 主实验：5 折患者级 CV，报 r_model / r_prior_loo / A-B AUC | 可用（0.472/0.287/0.920） |
| **`v2_ablate.py`** | v2 四路消融（full / no_xbase / only_xbase / meanrev） | 可用（证伪 0.472） |
| **`meanrev_vs_model.py`** | pair 级「模型 vs 免训练回均值」对撞 | 可用 |
| **`meanrev_cond.py`** | 条件级（82 条件平均）同口径对撞 | 可用 |
| `wiener_eval.py` | TimeLordRaps Wiener SNR 收缩在留出条件的评估 | 可用（全负） |
| `polarity_check.py` / `polarity_eval.py` | 列表符号极性核验 | **结果未落盘** |
| `train_decoder.py`（`code/scripts/`） | 论文 decoder 训练（`--x-base`/`--min-delta`/`--cap`/`--holdout-patients`/`--freeze-bn`） | 可用 |
| `eval_cohort_decoder.py` / `eval_custom`（`cellgemma_qa`） | 队列/自定义评测（`--task`/`--scope`/`--x-base`） | 可用（需注意 has 泄漏默认值，已修） |
| `head_eval.py` / `rank_direct_eval.py` / `list_quality.py` / `sign_by_delta.py` | 头截断扫描 / 名次直读 / 列表质量 / 按 \|Δ\| 分层符号 | 可用 |
| `tail_flip_audit.py` | 尾部符号翻转审计（Q1 0.67% / Q4 0.25%，无尾部聚集） | 可用 |
| `retrieval_eval.py` | 检索口径 AUROC/AUPRC/p@k | 可用 |
| `efficacy_baseline.py` / `efficacy_patient_model.py` / `efficacy_patient_model_v2.py` / `efficacy_v2.py` / `efficacy_decoder_compare.py` | 疗效签名/病人模型 v1/v2/decoder 对比 | 可用 |
| `external_validate.py` / `external_transfer.py` / `external_gse207422.py` / `external_gse207422_scrna.py` / `external_decoder_validate.py` / `incremental_gse343205.py` | 外部 bulk/scRNA 验证与增量检验 | 可用 |
| `deploy_eval.py` / `cellgemma_native_efficacy.py` / `celltype_attribution.py` / `internal_M_T.py` | 7:3 部署模拟 / 原生疗效 / 细胞类型归因 / M_T 单指标 | 可用 |
| `conformal_calibrate.py` + `code/cellgemma_qa/decoder_monotone.py` + `code/tests/test_monotone_conformal.py` | PAVA 单调 decoder + split-conformal | 可用（20/20 tests） |
| `gen_pairs_prior.py` / `gen_pairs_bulk.py` / `generate_batch`（`cellgemma_qa`） | 生成：cellline 先验 regime / bulk / 批量（`--samples/--max-new-tokens/--batch-size`） | 可用 |
| `quick_rank.py` | 两次 forward logit 差读出（≈10 s/条件，6× 加速） | 可用 |
| `code/scripts/product/rank_report.py` | 产品口径：一个生成列表里哪几个基因值得先看（排序+覆盖度+不确定性） | 可用（3.5–3.7 s） |
| `code/scripts/product/efficacy_report.py` | 产品口径：一批 Pre 病人谁更可能 MPR（复合分+logistic 分层） | 可用（1.4 s） |
| `code/scripts/replicate_lora.py` | 用 adapter/merged 权重跑同一评测管道 | 可用（未跑出正结果） |

### 5.2 数据文件（容器内路径 / 形状）

| 路径 | 形状 / 大小 | 来源 |
|---|---|---|
| `datasets/atlas-zuominglei/all_cluster.qs` | 36,137 × 502,208；14,964,369,454 B；md5 `0d5825ec…d8f` | `docs/WORKLOG.md` |
| `datasets/atlas-zuominglei/pseudobulk/pseudobulk_mean.mtx` | 36,129 × 396 | `docs/27-cohort-results.md` |
| `pairs/cohort_pairs.npz`（81 对） | 81 × 36,129 × 2 | 同上 |
| `pairs/micro_pairs.npz` | **3,011 × 36,129** | `docs/62-micro-pseudobulk-protocol.md` |
| `pairs/pairs_pre.bin` / `pairs_delta.bin` | 各 435 MB float32 | `docs/WORKLOG.md` E-N8 |
| `runs/zuominglei/pairs/gen_cellline` / `gen_cellline_m3` / `gen_micro` | 79 / 237 / 2,891 个条件目录（`gen_micro` 为 `gen_cellline_m3` 的软链） | `docs/63-product-package.md`、`docs/WORKLOG.md` |
| `degs_holdout.csv` | 10.5 MB，15 条件 DEG | `docs/WORKLOG.md` E-N10 |
| `datasets/atlas-zuominglei/sft/zuominglei_sft_v3.jsonl` | 2,446 条（Source=Pre top-700、reply=δ 列表 cap150/侧） | `docs/WORKLOG.md` 09:10 |
| `data/zuominglei/labels.csv` | 1,283 B（本地仓库内仅有此标签文件） | 本地仓库 |
| `data/samples/k562_source_top1000.tsv` / `prior_k562.tsv` | 样本 | 本地仓库 |
| `projects/zuominglei/efficacy_baseline.json` | scaler + coef + intercept + median_fill | `docs/28-efficacy-baseline.md` |
| `datasets/external/GSE343205` / `GSE207422` | bulk 表达 + 标签（128 / 24 例） | `docs/51`/`docs/52` |

> **仓库现状提醒**：本地 `D:\虚拟细胞\repro-repo` **不含** `model/` 目录、不含大体量数据与 adapter；`datasets/` 只有 `demo_drug.csv`、`demo_norman.csv`、`_template.json`、`_template_paired.json`。所有 GVCF 级产物都在 212 容器。本地可读的只有文档、代码、`data/`（labels + samples）与 5 个 `runs/20261202-*` 小 run。

### 5.3 decoder 与 adapter

| 类别 | 路径 | 说明 |
|---|---|---|
| 官方 13 个 decoder | `model/decoders/{tahoe,sciplex,l1000,emeraldbay,norman,k562,hepg2,jurkat,rpe1,vcc,parse,dong,tisch}` | 官方 HF 资产，2,619 参数/个（`docs/29-mlp-and-finetune-methods.md`） |
| 自训 decoder（本队列） | `model/decoders_local/zuominglei/{cellline_ho, micro_ho, ot_ho}` | cellline 先验 / 微伪 bulk NN / OT 三个变体（`docs/45`/`docs/46`/`docs/61`/`docs/65`） |
| LoRA adapter（v1） | `projects/zuominglei/runs/gen_lora_ct`（生成产物） | r16/α32 q,o；`gen_pairs_bulk.py --adapter` + `merge_and_unload()`（`docs/36-finetune-correctness-and-limits.md` §11） |
| LoRA adapter（v3 SFT） | **未验证**：`docs/WORKLOG.md` 只记训练启动（`train_lora`，96 步×累积 16），未记落盘路径 | 本地无此目录 |
| 单体 tokenizer/decoder 修复版 | 仓库内 `docs/21` 记录 | 单 token 18,238/18,238 |

### 5.4 文档编号索引（`docs/`，实际存在的编号）

| 编号 | 文件 | 内容 | 状态 |
|---|---|---|---|
| 01–06 | `01-input-contract` … `06-prior-work` | 输入契约、decoder 语义、吞吐、输出契约、先行工作 | 有效 |
| 07–11 | `07-paper-figures`、`08-replication-matrix`、`09-first-replication`、`10-experiments-log`、`11-gates` | 论文图表、复现矩阵、首轮、E1–E20 实验日志、门禁 G0–G6 | 有效（09/10 是复现层主证据） |
| 12–14 | `12-ecosystem-prelim`、`13-paper-protocol`、`14-drug-response` | 生态预实验、论文协议、药物反应 | 有效 |
| 17–20 | `17-finetune-progress`、`18-finetune-playbook`、`19-finetune-plan`、`20-generic-interface` | 微调进展/手册/方案、3 场景×5 能力 | 有效（18 是环境坑主文档） |
| 23–30 | `23-perturbation-modes`、`24-thirdparty-finetune`、`25-efficacy-prediction-plan`、`26-cohort-pipeline`、`27-cohort-results`、`28-efficacy-baseline`、`29-mlp-and-finetune-methods`、`30-finetune-strategy-review` | regime 定义、179 仓库扫描、疗效方案 9×4×4、队列管线、v1 结果、0.692 基线、MLP 结构、策略复盘 | 有效 |
| 31–36 | `31-paper-faithful-finetune`、`32-…`、`33-…`、`34-thirdparty-scan`、`35-splits-and-verdict`、`36-finetune-correctness-and-limits` | 论文 11 项核对、扫描、切分与判决、微调正确性（漏洩/双重扣基/口径） | **36 是微调线最终结论** |
| 43–48 | `43-public-progress`、`44-stage1-list-quality`、`45-cellline-prior-regime`、`46-retrieval-eval`、`47-efficacy-model-v2`、`48-decoder-efficacy-compare` | 48h 生态、列表质量+oracle、先验 regime、检索口径、疗效 v2、decoder 特征对比 | **44/45/46 是 Stage-1 判决** |
| 50–53 | `50-…`、`51-external-gse343205`、`52-external-composite`、`53-scrna-limits-and-celltype` | 外部验证三连 + scRNA 限制 | 有效 |
| 56–58 | `56-atlas-delivery`、`57-product-strategy-and-public-signals`、`58-plan-v2` | 交付总账、产品战略、v2 方案 | 有效 |
| 60–65 | `60-monotone-conformal-results`、`61-optimization-log-2026-12-07`、`62-micro-pseudobulk-protocol`、`63-product-package`、`64-ecosystem-watch`、`65-meanreversion-confound` | 校准层、优化日志、微伪 bulk 协议+四 regime、产品脚本包、生态巡检、**mean-reversion 证伪** | **62/65 是本周期最重要两篇** |
| 缺号 | 37–42、49、54、55 | 不存在 | 父级任务提到的「42 号」实为 `43-public-progress`（编号有断层） |
| 本文件 | `70-handoff-summary.md` | 交接文档 | — |

另：`docs/README.md` 的索引**只登记到 30 号且与文件名不符**（它把 30 号写成「目录规范」，实际是 `30-finetune-strategy-review.md`）→ 索引需重建；`docs/WORKLOG.md` 只从 12-07 起记，12-02 至 12-06 的过程在 09–29 号文档里；`docs/history/` 与 `docs/_scan2/`（47 个第三方 README）是归档。

---

## 6. 未解决问题与开放问题（供其他 agent 选方向）

1. **如何控制 mean-reversion 后做公平比较？** 现有每个 pair 级数字都要补 `meanrev` / `only_xbase` 两列；更进一步，目标函数是否该改成 `Δ − meanrev`（残差化）或把 `x_base` 换成「同病人均值」？（`docs/65-meanreversion-confound.md` §5 提出，未做）
2. **是否需要官方 eval？** 我们的 NR 定义是自造的（`docs/09-first-replication.md` 已声明），论文用 Wilcoxon Score≥4.2 掩码；`docs/13` §18 列出三种未排除解释（先验构造、掩码定义、`x_base` 未重标定），没有一项被定量排除。
3. **Stage-1 列表的符号极性到底是什么？** `+GENE` 只有 16.7% 真上调、整体取反 0.597（`docs/63` §6.1）与「相对先验的残差方向」解释（`docs/61` E-N2）互斥，必须先定论——否则 3.2 表所有 sign 数字都要翻。
4. **短列表 / 早停要不要修？** `min_new_tokens` 待加（`docs/WORKLOG.md` 待做），「42% 短列表」的比例来源不明（§4.5）；早停在 4K/6K/8K 都出现（`docs/04-output-contract.md`），修完能否提高头 100/200 的 r 未知。
5. **疗效模型样本量**：只有 17 人（13/4）可用，预注册门槛要求 ≥30 有标签 + non-MPR≥10；补 10 例 Pre（P02/P07/P21–P28 中只有 Post/Normal）是唯一合法扩容路径（`docs/47-efficacy-model-v2.md`）。
6. **外部队列可用性**：GSE343205 与 GSE207422 阳性只有 5/4 例，CI 跨 0.5；scRNA 侧 GSE207422 只剩 2 例 0 MPR（`docs/53-scrna-limits-and-celltype.md`）。是否有第三套 NSCLC 新辅助免疫化疗公开数据（有 MPR + 治疗前 bulk）未检索完。
7. **`cellline` 先验 0.442 与 0.382 的口径差**：`docs/65` 引 0.442，`docs/45` 同义实验 0.382，差异未验证（可能来自细胞类型/亚群口径或基因集）。任何「先验天花板」结论依赖这个数。
8. **list-only 评测能否成为主口径？** 第三方 `Mateooo93` 的写法（只在被列基因上算分、报表并排两口径）在 `docs/43` 被列为「可抄」，但我们的 `eval_custom` 尚未默认并报（`docs/58-plan-v2.md` 铁律第 5 条）。
9. **药名 → SMILES 的杠杆要不要用？** `auditcell` 报告 SMILES vs Name **12/12 `SMILES_WINS`**、随机合法 SMILES 致 73.3% 符号翻转（`docs/64-ecosystem-watch.md`），而我们只传药名。这条从未验证，但成本极低。
10. **组合扰动（doubles）**：`subho004` 的 Norman doubles 0.440→0.496 > MS 0.395（但 additivity 0.851，`docs/43`）；`radutanasa` 的 Tier1 训练内 2.09× 也是双扰动。**本队列是单药（化疗+免疫固定方案），做不了组合扰动**——这是数据结构级限制，需要明确写进下一版预注册。
11. **`datasets/atlas-zuominglei/sft/` 为空、`build_sft_v2.py` 不在仓库**（`docs/WORKLOG.md` 遗留项）：v3 SFT 若要在别处复现，必须先提交构建脚本 + 落盘 jsonl 指纹。
12. **产品脚本的证据边界**：`rank_report` 的 `frac_of_source` 依赖 `--source-k`（默认 1000），`efficacy_report` 的 `fitted_in_sample` 校准斜率 0.18 明显过拟合（`docs/63-product-package.md`）。对外交付前必须固定 `--source-k` 并做外部校准。

---

## 7. 给下一个 agent 的建议（可立即执行）

> 每条都写成「假设 — 实验 — 判据 — 预计耗时 — 风险」。**判据必须是事先写死的**，判据不过就停手写诊断，这是我们这一周唯一有效的纪律（`PREREGISTRATION.md` 停止规则）。

### 方向 A｜把 mean-reversion 变成受控基线，重判所有历史数字（**最高优先**）

- **假设**：修正 `x_base` 定义（用同病人均值/去除病人自相关）后，仍有某个 regime 的 `r_model − meanrev > 0` 且 bootstrap CI 下界 > 0。
- **实验**：在 `v2_ablate.py` 基础上加第三种基线 `meanrev_cond`（条件内回均值）与 `x_base = 同病人平均 pre`；对 `cellline`、`global`、`micro_ho`、`ot_ho` 四个已训 decoder 全部重算（每次 < 20 min，数据已在 `micro_pairs.npz`）。
- **判据**：`r_model − max(meanrev, only_xbase) ≥ +0.03` 且配对 bootstrap 2000 次 CI 下界 > 0；否则四条线全部关停并写进 `docs/70` 增补。
- **预计耗时**：0.5–1 天（含写脚本与结果落盘）。
- **风险**：低。即使全负也是**净收益**——它把「我们没赢」从模糊怀疑变成受控事实，且能直接回答开放问题 1/3。

### 方向 B｜定论符号极性并重建 sign 口径（**最快见效，也最容易翻车**）

- **假设**：当前 `+/-` 与上调/下调相反，或 `pre/pert` 方向定义与 `docs/62` 相反；修正后列表符号应显著 > 0.55。
- **实验**：①读 `gen_pairs_prior.py` / `generate_batch` 的 prompt 构造，对照 `docs/62` §2 的 `pre_pb`/`pert_pb` 定义逐行确认；②用 `polarity_check.py` + `polarity_eval.py`（已有脚本，结果未落盘）在 82 条件上跑三种真值定义（`pert−pre`、`pre−pert`、`pert−同病人均值`），报 sign_acc 与 `sign_acc_flipped`；③对 `docs/61` E-N2 的 79 条件复算。
- **判据**：三种定义中至少一种给出 `sign_acc ≥ 0.55` 且与 `docs/63` §6.1 的 0.597 一致 → 定论并在 `docs/70` 写勘误；否则说明列表符号本身无信息，应停止 sign 类产品声明。
- **预计耗时**：2–4 小时（纯 CPU，脚本已有）。
- **风险**：**中**。若定论为「极性反了」，则 `docs/04/09/13/27/36/44/45/61` 的 sign 数字全部需要加脚注，工作量大但必须做；若定论为「无信息」，则产品 P2 的「符号+排序」承诺要降级为「仅排序」。

### 方向 C｜把 Stage-1 的评价换成 list-only + 检索口径，看能否救回 AUC 0.639 的一半

- **假设**：`docs/45` 的 AUROC 0.639 在被列基因子集上成立，`docs/46` 的全基因 0.502 是「未列基因被填默认值」稀释所致；限制到「被列 ∪ 先验 top-k」后 list 仍 > prior。
- **实验**：按 `docs/43` 的 `Mateooo93` 口径重写评分：`delta = treated − max(0, control + mean_delta)`，只在 `n_listed` 个基因上算 AUROC/AUPRC，并与 prior 在同基因集上比（同集合比较，避免 `docs/46` 的集合不匹配）；用 15 留出条件 + 5,000 bootstrap。
- **判据**：`AUROC_list − AUROC_prior ≥ +0.03` 且 CI 下界 > 0，同时 `p@100` 不劣于 prior 的 80%；否则接受「列表命中率来自先验覆盖」的结论。
- **预计耗时**：1 天。
- **风险**：中低。最大风险是**又造出一个只在子集上成立的口径**（`docs/46` 已经犯过一次），所以判据里必须写死「同集合比较」与「全基因并报」。

### 方向 D｜把疗效线做成可交付（补样本 + 外部校准 + 预注册对齐）

- **假设**：4 免疫签名复合分（内部 0.827）在补到 ≥30 例后仍 ≥0.70，且在 GSE343205/GSE207422 上方向一致。
- **实验**：①列出 P02/P07/P21–P28 中仅缺 Pre 的 10 人，评估是否可从 Normal/Post 或外部补 Pre（**先做可行性，不承诺**）；②用 `efficacy_report.py --calib-json` 在 GSE343205 训练/验证上做**外部拟合 + 内部留出**，报 AUC/Brier/校准斜率；③按 `PREREGISTRATION.md` §5 补记「4 签名等权复合分」为**预注册固定流程**（当前 §5.5 已写，§5 主体未写）。
- **判据**：外部验证 AUC ≥ 0.65 且 Brier ≤ 0.22 且校准斜率 ∈ [0.6, 1.5]；内部补样本后 AUC ≥ 0.70 且 p < 0.05。任一不满足，产品只保留「排序 + 不确定性」表述。
- **预计耗时**：2–3 天（外部拟合 0.5 天，补样本可行性 1 天）。
- **风险**：中。**不能为了数字好看去改特征集**（预注册已锁）；补样本可能失败，失败就写「样本量不足，不对外称可预测」。

### 方向 E（可选，探索性）｜药名 → SMILES，验证被独立证明的杠杆

- **假设**：把 prompt 里的药名替换为 canonical SMILES，能提升符号/排序（`auditcell` 报 SMILES 12/12 胜、随机 SMILES 致 73.3% 符号翻转，`docs/64-ecosystem-watch.md`）。
- **实验**：在 15 留出条件上跑 `chemotherapy + tislelizumab` 的 name 版 vs SMILES 版（同一 seed、同一 token 预算），比 sign_acc / AUROC / overlap@100。
- **判据**：三项中至少两项显著改善（bootstrap CI 下界 > 0），否则记录为「不适用于本队列」。
- **预计耗时**：0.5 天（生成 ~16 s/条件）。
- **风险**：低（成本低），但**收益上限受限于列表本身无信息**（方向 A/B 的结论会直接决定它值不值得做）。

---

## 8. 附：复跑命令（容器内）

> 前置：`docker exec -it cellgemma bash`；`cd /work`；`export PYTHONPATH=/work/code`；`export USE_HUB_KERNELS=NO`；`export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（否则 22.7 GB 级 OOM，`docs/WORKLOG.md` 22:10）。GPU：单卡 RTX 3090 24 GB。**参数名以各脚本 `--help` 为准**（部分脚本 CLI 在 12-07/12-08 有过改名）。

```bash
# 0) 环境自检
python -c "import torch, transformers, peft; print(torch.__version__, torch.cuda.is_available())"
python code/cellgemma_qa/decoder_monotone.py --selftest      # 或 pytest code/tests/test_monotone_conformal.py

# 1) v2 主实验：5 折患者级 CV（pair 级）
python code/scripts/pipeline/v2_decoder_cv.py \
  --pairs  runs/zuominglei/pairs/micro_pairs.npz \
  --gen    runs/zuominglei/pairs/gen_micro \
  --decoder model/decoders_local/zuominglei/micro_ho \
  --updates 1000 --batch 256 --folds 5

# 2) v2 消融（必跑，用于给 0.472 配 0.019/0.473/0.573）
python code/scripts/pipeline/v2_ablate.py \
  --pairs runs/zuominglei/pairs/micro_pairs.npz \
  --gen   runs/zuominglei/pairs/gen_micro

# 3) 免训练回均值 vs 模型（pair 级 + 条件级）
python code/scripts/pipeline/meanrev_vs_model.py --pairs runs/zuominglei/pairs/micro_pairs.npz
python code/scripts/pipeline/meanrev_cond.py     --pairs runs/zuominglei/pairs/cohort_pairs.npz

# 4) Wiener 收缩（复验「全负」）
python code/scripts/pipeline/wiener_eval.py --pairs runs/zuominglei/pairs/micro_pairs.npz --tau 1.0 --residual-weight 0.5

# 5) 符号极性（结果未落盘，优先补）
python code/scripts/pipeline/polarity_check.py --pairs runs/zuominglei/pairs/micro_pairs.npz --gen runs/zuominglei/pairs/gen_cellline
python code/scripts/pipeline/polarity_eval.py  --pairs runs/zuominglei/pairs/micro_pairs.npz --gen runs/zuominglei/pairs/gen_cellline --truth pert_minus_pre

# 6) 微伪 bulk 重建（R，最慢，约 2.6 min/条件）
Rscript code/scripts/pipeline/qs_micro_pseudobulk.R --condition P01__Bcell --out runs/zuominglei/micro_pb

# 7) 真 Wilcoxon DEG 掩码留出
Rscript code/scripts/pipeline/qs_deg_holdout.R   # → degs_holdout.csv

# 8) decoder 训练（论文口径 + 先验 x_base + 留出病人）
python code/scripts/train_decoder.py \
  --pairs runs/zuominglei/pairs/cohort_pairs.npz \
  --gen   runs/zuominglei/pairs/gen_cellline \
  --x-base prior --updates 1000 --batch 256 --weight-decay 1e-4 \
  --min-delta 0.05 --cap 150 --holdout-patients P06,P11,P13,P15 \
  --out model/decoders_local/zuominglei/cellline_ho

# 9) 评测（注意：默认会评全部条件，必须显式给 --patients 留出集）
python -m cellgemma_qa.eval_custom \
  --gen-dir runs/zuominglei/pairs/gen_cellline \
  --pairs   runs/zuominglei/pairs/cohort_pairs.npz \
  --decoder model/decoders_local/zuominglei/cellline_ho \
  --patients P12,P13,P16 --task 7 --scope sign

# 10) 生成（cellline 先验 regime，~45 s/文件，237 文件 ≈ 3 h）
python -m cellgemma_qa.generate_batch --regime cellline --samples 3 --batch-size 2 \
  --max-new-tokens 1024 --temperature 0.7 --seed 0 \
  --out runs/zuominglei/pairs/gen_cellline_m3

# 11) 疗效（产品口径）
python code/scripts/product/efficacy_report.py --out-md runs/zuominglei/eff_report.md
python code/scripts/product/rank_report.py --gen-dir runs/zuominglei/pairs/gen_micro \
  --pairs runs/zuominglei/pairs/micro_pairs.npz --topn 50 --boot 100 --source-k 1000 \
  --out-md runs/zuominglei/rank_report.md
```

**Caveats（必读）**：
1. `gen_micro` 里每个条件只有 1 个 sample，`--boot` 估不出不确定性（`docs/63-product-package.md`）→ 要报 CI 必须先 `--samples ≥ 3` 重生成。
2. `eval_custom` 的默认病人集合是全部（历史泄漏源），**永远显式传 `--patients`**。
3. `--prior cellline` 需要 `mean_delta_global.json` 存在，否则报错退出（`docs/WORKLOG.md`）；`--prior` 与 `--x-base` 必须同源。
4. 中文路径与 Windows CRLF 会污染 shell 脚本（`set: -\r: invalid option`，`docs/WORKLOG.md` E-N6）→ 在容器内跑，不要从 Windows 侧调用 `bash -c`。

---

## 9. 未验证清单（引用前必须先补）

| # | 说法 | 本地证据状态 | 处理建议 |
|---|---|---|---|
| 1 | LoRA v3 SFT 留出 r **0.0307** | `docs/`、`docs/WORKLOG.md` 均无此数（只有训练启动记录） | 从容器 `train_lora` 日志/`runs/` 取回并落盘；在此之前引用 0.090 / 0.015 |
| 2 | 「符号极性 **−0.025** 的轻微反转」 | 无任何文档或结果文件 | `polarity_check.py`/`polarity_eval.py` 结果未落盘 → 重跑 |
| 3 | 「**42%** 短列表」 | 只有 `docs/64` 的一句转述，无计算出处；`42%` 在 `docs/43` 是 PPR 的「共享基线」比例 | 加 `min_new_tokens` 后统计并落盘 |
| 4 | `cellline` 先验 **0.442** | `docs/65` 引 0.442，`docs/45` 同义实验 0.382 | 统一口径后重算 |
| 5 | 父任务提到的 `docs/42` | 文件不存在（37–42、49、54、55 缺号） | 对应内容见 `docs/43-public-progress-2026-12-07.md` |
| 6 | LoRA adapter（v3）落盘路径 | 未记录 | 训练后补 `run_config.json` + 路径进 WORKLOG |
| 7 | `docs/README.md` 索引 | 只到 30 号且与文件名不符 | 按 §5.4 重建 |
| 8 | 7:3 部署模拟的外部泛化 | 只有 5 个测试病人 | 不作为结论，只作可行性 |

---

## 10. 本周期工作记录（12-07 → 12-08，按时间倒序，便于审核者抽查）

| 时间 | 事件 | 结果 | 来源 |
|---|---|---|---|
| 12-08 10:38 | `v2_ablate.py` 完成四路消融 | full 0.472 / no_xbase 0.019 / only_xbase 0.473 / meanrev 0.573 | `docs/65`、`docs/WORKLOG.md` |
| 12-08 10:35 | `meanrev_vs_model.py` 完成 | k562 0.074 vs 0.525；micro_ho 0.267 vs 0.528 | 同上 |
| 12-08 10:34 | `polarity_eval.py`、`wiener_eval.py` 建/跑 | Wiener 15 条件全负（最好 +0.0004） | `docs/WORKLOG.md` |
| 12-08 10:13 | `polarity_check.py` 建 | 结果未落盘 | 同上 |
| 12-08 10:04 | v2 五折 CV 出数 | 0.472 / 0.287 / AUC 0.920 | `docs/65` |
| 12-08 09:55 | 生态巡检 `docs/64` | TimeLordRaps Wiener 0.2965 vs 0.2282（K562） | `docs/64` |
| 12-08 09:10 | 用户拍板 B+C；`train_lora` v3 SFT 启动（缺 `peft` 后 `pip install peft` 重启） | 训练中 | `docs/WORKLOG.md` |
| 12-08 07:20–07:55 | 残差层诊断 + 缩放扫描 | 列表内 r 0.349、符号 0.636；全基因 0.069；缩放 −0.36→−0.27 | 同上 |
| 12-07 22:58 | `qs_micro_pseudobulk.R` 建；P01 试跑 | 3,446 条 / 10 条件 / 2.6 min | 同上 E-N7 |
| 12-07 22:10 | `gen_cellline_m3` 重跑（`--samples 3 --batch 2`） | ~45 s/文件，ETA 3 h；两次失败（缺 prior json、OOM） | 同上 |
| 12-07 21:43 | 目录四域重组 | model 15G / datasets 35G / runs 53M / projects 231M；修 3 处遗留 | 同上 |
| 12-07 21:00 | `all_cluster.qs` 落地校验 | 14,964,369,454 B，md5 一致；396 + 2,986 组伪 bulk | 同上 |
| 12-07 20:11 | `deploy_eval.py` / 外部验证一批 | 见 §3.5 | `docs/56` |

---

**（文档结束）最后提醒审核者：本项目这一周产出的不是「一个能预测的模型」，而是「一套能证伪的评测体系 + 七个方法学坑 + 一条站得住的疗效线」。新方向的价值取决于它是否先通过 §4 的七条约束。**
