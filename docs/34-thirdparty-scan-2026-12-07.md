# 34 · CellGemma 第三方内容扫描（窗口 2026-12-05 → 2026-12-07）

> 任务：在公网（GitHub / HuggingFace / 预印本）检索 2026-12-05 之后新增或更新的 `google/cellgemma-e4b` 相关内容，重点是**微调、校准、评测方法**，用于「取长补短」。
> 扫描时间：2026-12-07 10:20–10:35（UTC+8）。本文件只做调研记录，未修改任何仓库文件。

## 0. 摘要（TL;DR）

| 项 | 数量 | 说明 |
|---|---|---|
| GitHub 仓库（`q=cellgemma` 共 105 个） | **40** 个在 2026-12-05 之后 updated | 另有 2 个窗口内新增/推送但 search 索引滞后，单独列出 |
| HuggingFace 新模型 | **0** | 最新一批 cellgemma 衍生模型集中在 12-01～12-04，窗口内无新增 |
| HuggingFace 新数据集 | **2** | `re-cep/vitiligo-cellgemma-benchmark`（12-05 更新）、`abhimanyu12/cellgemma-pairing-qc-data`（12-06 更新） |
| 预印本 | **1** | EuropePMC `PPR1386021` / DOI `10.64898/2026.12.04.771352`，2026-12-05 |
| **正结果（微调后统计显著超过基线）** | **0** | 见 §4；唯一带 LoRA adapter 权重的一例是明确负结果 |

**一句话结论：窗口内整个生态在做"审计 / 失败模式解剖 / 评测口径纠偏"，没有一例报告微调或校准后真正超过 mean-shift 基线；反而有三项独立工作把"看起来的增益"拆解掉了（compound-centering 后 +0.121 → +0.027；target-shuffle 置换下 49% 的置换不劣于真实预测；同一输入换阈值 0.312/0.743/0.528）。**

**最值得抄的 3 条（详见 §3）：**

1. **用 signed-logit 两段式读出取代自回归采样**：Pass1 在 prompt 末尾追加 `+` 绕过 `final_logit_softcapping`，Pass2 接 top1 上调基因再追加 `-`，得到闭式 `q_g = w₊P₊ + w₋P₋`，配 Mondrian 全基因 conformal 把 90% 名义覆盖率从 12.50%（AR 高斯区间）拉到 **98.39% / 95.82%**（`jonugos/flash-cellgemma`）。
2. **评测只统计"自行结束"的 draw，并把"阈值 + 可评测基因数 + ≥3 个负对照"作为必报项**：预印本实测同一输入三个阈值下得分 0.312 / 0.743 / 0.528，可评测基因只有 13–27 个（`PPR1386021`；配套读数协议见 `ZhaojieC/cellgemma-bench`）。
3. **按"该扰动的基因对是否出现在 CellGemma 微调语料中"分层审计**：T1（语料内）AUROC **0.701** vs T2（语料外）**0.416**，Δ=0.285 [0.063–0.496]，置换 p=0.0033，而 input-only 基线没有这个分层模式——即性能由**微调覆盖率**而非泛化驱动（`longswordinhand/cellgemma-audit`）。

---

## 1. 新仓库清单

### 1.1 口径与统计

- 检索：`GET https://api.github.com/search/repositories?q=cellgemma&sort=updated&order=desc&per_page=100`（page 1–2，`total_count=105`，未触发 403）。
- 筛选：`updated_at > 2026-12-04T23:59:59Z` → **40 个**。
- 「定位」列含义：`方法·已读` = description/topics 命中 lora/finetune/train/calibrat/eval/benchmark/audit 且已读 README 或论文；`工程·已读` = 移植/量化/推理封装；`叙事·已读` = 药物重定位类叙述仓库（方法学价值低）；`未复核` = 仅元数据，未读内容。
- 生态画像：40 个里 **20 个是方法/审计类**，9 个是工程移植/量化，10 个是疾病叙事，1 个仅元数据未复核。**真正涉及训练/微调的只有 2 个**（`Mateooo93/NeuroCellGemma-Finetune` 自述"尚未训练任何模型"；`Obed-Ababio/calibrated-virtual-cell` 训了校准器与 pair 级 delta adapter），真正产出 LoRA adapter 权重的只有 1 个 HF 仓库（`priyamthakar55/cellgemma-op3-checkpoints`，窗口外创建）。

### 1.2 清单表（40 个，按 updated 倒序）

| # | 仓库 | 定位 | created | updated | ★ | 一句话内容 | topics |
|---|---|---|---|---|---|---|---|
| 1 | [robert-mcdermott/cellgemma-mlx](https://github.com/robert-mcdermott/cellgemma-mlx) | 工程·已读 | 12-06 | 12-07 10:23 | 3 | Run Google DeepMind's CellGemma on an Apple silicon Mac with MLX: one-command setup, a local we… | apple-silicon,bioinformatics,cellgemma,comput… |
| 2 | [SlipstreamAI/uncrackedcures-open](https://github.com/SlipstreamAI/uncrackedcures-open) | 叙事·已读 | 12-05 | 12-07 09:56 | 0 | Open-source Apache-2.0 Boltz-2 / CellGemma physics verifier, Ed25519 receipt signing, and BYOC … | ai-agents,apache-2-0,biotech,boltz2,computati… |
| 3 | [jmbailey-bio/PIK3CA](https://github.com/jmbailey-bio/PIK3CA) | 叙事·已读 | 12-07 | 12-07 09:32 | 0 | Verified AI Target-Triage for PIK3CA (p110alpha) in HR+/HER2- Breast Cancer: CellGemma audit, B… | alpelisib,breast-cancer,capivasertib,cellgemm… |
| 4 | [cwlachap/cellgemma-ranking-ood](https://github.com/cwlachap/cellgemma-ranking-ood) | 方法·已读 | 12-07 | 12-07 08:04 | 0 | Independent evaluation of CellGemma e4b: silent non-termination off the fine-tuning Source dist… |  |
| 5 | [jmbailey-bio/MEN1](https://github.com/jmbailey-bio/MEN1) | 叙事·已读 | 12-07 | 12-07 07:34 | 0 | Verified AI Target-Triage for MEN1 (Menin-KMT2A) in AML: CellGemma audit, Broad DepMap, 129-sam… | aml,cellgemma,faers,kmt2a,men1,menin,pharmaco… |
| 6 | [Mateooo93/NeuroCellGemma-Finetune](https://github.com/Mateooo93/NeuroCellGemma-Finetune) | 方法·已读 | 12-07 | 12-07 06:04 | 0 | CellGemma neuroscience finetune |  |
| 7 | [jonugos/flash-cellgemma](https://github.com/jonugos/flash-cellgemma) | 方法·已读 | 12-07 | 12-07 02:15 | 0 | FlashCellGemma: Single-pass logit readout, covariate-conditioned cross-assay decoding, and full… |  |
| 8 | [jonugos/virtual-cell-audit](https://github.com/jonugos/virtual-cell-audit) | 方法·已读 | 12-06 | 12-07 02:15 | 0 | Benchmark shortcuts, literature bias, and clinical confounding in virtual-cell foundation model… |  |
| 9 | [recepsirin/vitiligo-initiative](https://github.com/recepsirin/vitiligo-initiative) | 方法·已读 | 05-26 | 12-07 01:03 | 0 | Open, verifiable evidence engine, knowledge graph, GNN discovery, sealed trial forecasting, and… | autoimmune-disease,benchmark,bioinformatics,c… |
| 10 | [pasamsairam25-beep/cellgemma-hfpef-pilot](https://github.com/pasamsairam25-beep/cellgemma-hfpef-pilot) | 叙事·已读 | 12-06 | 12-07 00:00 | 0 | Virtual drug screening for HFpEF with Google's CellGemma — predicting transcriptomic responses … |  |
| 11 | [bespokeontology/as-uveitis-kolmogorov-concordance](https://github.com/bespokeontology/as-uveitis-kolmogorov-concordance) | 方法·已读 | 12-04 | 12-06 23:32 | 1 | Pure-C++17 4-Quadrant Ocular-Axial Kolmogorov Concordance (GSE178833 x CellGemma-E4B) & FP64 Ba… |  |
| 12 | [Obed-Ababio/calibrated-virtual-cell](https://github.com/Obed-Ababio/calibrated-virtual-cell) | 方法·已读 | 12-04 | 12-06 23:19 | 0 | Cross-tissue calibration & biological noise-ceiling audit for CellGemma-E4B on primary human PB… |  |
| 13 | [Dhinakarg/cellgemma-pbmc-native-k200](https://github.com/Dhinakarg/cellgemma-pbmc-native-k200) | 方法·已读 | 12-06 | 12-06 22:09 | 1 | (无描述) |  |
| 14 | [antoine-olivier/ai-safety-cellgemma-xray](https://github.com/antoine-olivier/ai-safety-cellgemma-xray) | 方法·已读 | 12-02 | 12-06 21:01 | 0 | Audit of google/cellgemma-e4b: 13 of 13 decoders flip signs in the list tail. Two drop-in patch… | ai-safety,gemma,interpretability,model-audit,… |
| 15 | [mendi80/als-apilimod-analysis](https://github.com/mendi80/als-apilimod-analysis) | 叙事·已读 | 12-06 | 12-06 19:02 | 0 | Reproducible ALS transcriptomics analysis of apilimod and a standalone local CellGemma server. |  |
| 16 | [phamlam25/CellGemma-OOD-Audit](https://github.com/phamlam25/CellGemma-OOD-Audit) | 方法·已读 | 12-06 | 12-06 19:00 | 0 | Preregistered out-of-distribution audit and three-tier post-hoc calibration of CellGemma |  |
| 17 | [Fazmin/cellgemma-workbench](https://github.com/Fazmin/cellgemma-workbench) | 工程·已读 | 12-02 | 12-06 15:05 | 3 | Run Google DeepMind's CellGemma on your own GPU: predict how human cells respond to drugs, gene… | bioinformatics,cellgemma,computational-biolog… |
| 18 | [TheMemeticist/cellgemma-open-repurposing](https://github.com/TheMemeticist/cellgemma-open-repurposing) | 叙事·已读 | 12-02 | 12-06 15:05 | 15 | Data from various CellGemma expirements. |  |
| 19 | [moritztng/tt-bio](https://github.com/moritztng/tt-bio) | 工程·已读 | 03-24 | 12-06 15:04 | 140 | Protein structure prediction, binding affinity, protein design, protein language models, and vi… | binding-affinity,computational-biology,drug-d… |
| 20 | [Enyawhong/cilostazol-pad-cellgemma](https://github.com/Enyawhong/cilostazol-pad-cellgemma) | 叙事·已读 | 12-02 | 12-06 12:20 | 0 | Cell gemma work on cilostazol and PAD | drug-design,drug-discovery,drug-interactions,… |
| 21 | [longswordinhand/cellgemma-audit](https://github.com/longswordinhand/cellgemma-audit) | 方法·已读 | 12-06 | 12-06 12:20 | 0 | (无描述) |  |
| 22 | [1-CellBio/astra-cellgemma](https://github.com/1-CellBio/astra-cellgemma) | 工程·已读 | 12-06 | 12-06 11:20 | 0 | ASTRA CellGemma (ASTRA 虚拟细胞实验台) is a macOS app that runs virtual-cell perturbation predictions … |  |
| 23 | [ghchinoy/cellgemma](https://github.com/ghchinoy/cellgemma) | 工程·已读 | 12-04 | 12-06 08:39 | 1 | Hands-on companion for Google DeepMind's CellGemma (google/cellgemma-e4b): local Apple Silicon … | agent-skills,apple-silicon,bioinformatics,cel… |
| 24 | [shamsburki/organtox-nam](https://github.com/shamsburki/organtox-nam) | 方法·已读 | 12-06 | 12-06 05:55 | 0 | OrganTox-NAM: Failure modes and regulatory readiness of virtual cell foundation models (CellGem… |  |
| 25 | [ppvm79/brafstudy](https://github.com/ppvm79/brafstudy) | 叙事·已读 | 12-03 | 12-06 03:58 | 0 | cellgemma code to evaluate BRAF V600E mutation for cancer drugs research | braf-v600e,cancer-research |
| 26 | [ifeigen/hlth-20515-cellgemma](https://github.com/ifeigen/hlth-20515-cellgemma) | 方法·已读 | 12-02 | 12-06 02:12 | 0 | (无描述) |  |
| 27 | [samyama-ai/cell-kg](https://github.com/samyama-ai/cell-kg) | 方法·已读 | 12-02 | 12-06 00:17 | 1 | Single-cell transcriptomic perturbation & closed-loop drug combination Knowledge Graph pairing … |  |
| 28 | [yimeng2026/flora-vcell-audit](https://github.com/yimeng2026/flora-vcell-audit) | 方法·已读 | 12-05 | 12-05 23:39 | 0 | VCIA: falsifiable third-party audit of virtual-cell models (CellGemma/State/scGPT/...) using ma… |  |
| 29 | [petadimensionlab/cellGemma](https://github.com/petadimensionlab/cellGemma) | 工程·已读 | 12-05 | 12-05 22:10 | 0 | CellGemma E4B analysis pipeline mirroring the Geneformer workflow |  |
| 30 | [jwtiyar/CellGemma](https://github.com/jwtiyar/CellGemma) | 工程·已读 | 12-05 | 12-05 20:18 | 0 | (无描述) |  |
| 31 | [jerryyao46-ux/cellgemma-desktop](https://github.com/jerryyao46-ux/cellgemma-desktop) | 工程·已读 | 12-05 | 12-05 16:21 | 1 | Local-first CellGemma perturbation research workbench for Windows, with original light/dark UI … |  |
| 32 | [mineunsilver0714-coder/cellgemma-mobile](https://github.com/mineunsilver0714-coder/cellgemma-mobile) | 工程·已读 | 12-05 | 12-05 16:10 | 0 | (无描述) |  |
| 33 | [shamsburki/cisprotect](https://github.com/shamsburki/cisprotect) | 方法·已读 | 12-05 | 12-05 15:58 | 0 | CellGemma operating envelope audit and multi-modal onconephrology drug repurposing (Vorinostat … |  |
| 34 | [ayushgml/cellscreen](https://github.com/ayushgml/cellscreen) | 未复核 | 12-02 | 12-05 15:29 | 1 | Run in silico perturbation screens with CellGemma E4B on Apple MLX or any NVIDIA GPU (vLLM) | apple-silicon,bioinformatics,cellgemma,mlx,pe… |
| 35 | [difflabai/osteoporosis-perturb-gan](https://github.com/difflabai/osteoporosis-perturb-gan) | 叙事·已读 | 12-03 | 12-05 14:55 | 0 | Osteoporosis drug-repurposing research using human osteoclast expression, ParticleGAN and CellG… |  |
| 36 | [pranay7863/oncobench-v2r](https://github.com/pranay7863/oncobench-v2r) | 方法·已读 | 12-05 | 12-05 14:06 | 1 | OncoBench-V2R: Virtual-to-Real wet-lab perturbation audit of CellGemma-E4B (1,155 Tahoe-100M lu… | bioinformatics,cellgemma,immunotherapy,lung-a… |
| 37 | [DrCiroSmith/OralCell-Perturb-Bench](https://github.com/DrCiroSmith/OralCell-Perturb-Bench) | 方法·已读 | 12-05 | 12-05 12:40 | 0 | Zero-shot out-of-distribution clinical falsification benchmark for CellGemma E4B on OSCC (GSE10… | benchmark,cellgemma,computational-biology,hea… |
| 38 | [jagritvats/ag2-cellgemma-mechanistic-audit](https://github.com/jagritvats/ag2-cellgemma-mechanistic-audit) | 方法·已读 | 12-05 | 12-05 11:38 | 0 | Mechanistic audits of AlphaGenome 2 cell_conditioning and CellGemma (google/cellgemma-e4b): ToS… |  |
| 39 | [wren-open/gbm-drug-combos](https://github.com/wren-open/gbm-drug-combos) | 叙事·已读 | 12-05 | 12-05 09:40 | 0 | Open computational drug-combination screen in resistant glioblastoma (CellGemma + WREN, CC BY 4… |  |
| 40 | [irshad0819/cellgemma-name-vs-structure](https://github.com/irshad0819/cellgemma-name-vs-structure) | 方法·已读 | 12-05 | 12-05 09:37 | 0 | Does CellGemma read a drug's name or its chemical structure? A behavioural audit run four days … |  |


### 1.3 search 索引未覆盖、但经仓库 API 核实落在窗口内的 2 个

| 仓库 | created | updated | pushed | 内容 | 窗口判定 |
|---|---|---|---|---|---|
| [nminusonee/cellgemma-diagnostics](https://github.com/nminusonee/cellgemma-diagnostics) | 12-05 03:24 | 12-05 03:39 | 12-07 06:01 | 25 次运行 / 7,561 次 GPU 生成 / 3 个 decoder 的失败模式清单（`DIAGNOSTICS_REPORT.md`、`audit_calibration.py`） | 窗口内（search 未返回） |
| [scasella/neural-mri](https://github.com/scasella/neural-mri) | 12-01 10:17 | 12-05 07:45 | 12-05 08:00 | Wave 6 的 CellGemma de-texting 对照臂（去除文本线索后仍保留 84.0% DEG 方差） | 窗口内（search 未返回） |

### 1.4 窗口外但方法学上必须对照的 4 个（2026-12-02～12-04，已核实时间戳）

| 仓库 | updated | 为什么仍要引 |
|---|---|---|
| [raphaelhauser/cellgemma-brain](https://github.com/raphaelhauser/cellgemma-brain) | 12-04 15:18 | **唯一一份完整 LoRA 微调 + 预注册门槛评测**（`docs/gate2_writeup.md`），负结果但方法论最完整 |
| [ZhaojieC/cellgemma-bench](https://github.com/ZhaojieC/cellgemma-bench) | 12-04 20:21（pushed 12-05 01:37） | **读数协议**（complete draws、both-ways 规则、dataset average 并排）的标准范本 |
| [sunpunggi1/auditcell](https://github.com/sunpunggi1/auditcell) | 12-04 18:25 | bf16 vs 4-bit NF4 首个正式对比 + prompt 序列化脆弱性 |
| [di-omics/cellgemma-knockdown-check](https://github.com/di-omics/cellgemma-knockdown-check) / [luffy-2606/cellshift-drug-response](https://github.com/luffy-2606/cellshift-drug-response) | 12-03 | 独立的"未超过简单平均"复现 |

> ⚠ 下文所有"证据路径"均为仓库内相对路径；`raw.githubusercontent.com/<repo>/HEAD/<path>` 可直接取。注意 `recepsirin/vitiligo-initiative` 默认分支是 **master**，raw 路径 404，需走 contents API。

---

## 2. 方法拆解（a–d 四问）

### a) 训练 / 验证切分：别人怎么切

| 切分策略 | 具体实现（可复制的粒度） | 证据路径 |
|---|---|---|
| **按 study / accession 留出**（最硬） | 每种细胞类型留出**整篇 study**：Split A = GSE311359 microglia / GSE182308 iAstrocyte / GSE289235 iNeuron（110 个 target pair，45 个 active）；Split B = 独立 microglia GSE289721（3 基因/5 pair）。held-out target 不出现在任何训练池 | `raphaelhauser/cellgemma-brain` → `docs/gate2_design.md`、`docs/gate2_writeup.md` |
| **按 donor 留出 + 排除 pilot donor** | 至少留出 20% 扰动 + **每个数据集留一个 donor**；并把 base-model pilot 用过的 donor（4396 / RL1612 / RL2122 / RL2128 / RL2105）从训练池剔除；`splits.json` 入库 | `Mateooo93/NeuroCellGemma-Finetune` → `AGENTS.md` |
| **训练不相交的"校准/测试"四象限预算** | 200 个条件严格不相交：72 校准（24 化学 active + 12 化学 inert + 24 遗传 active + 12 遗传 inert）+ 128 测试（48 化学 active / 16 化学 inert / 48 遗传 active / 16 遗传 inert）；**并审计 calibration/test/released-SFT 三者之间 SMILES 与基因重叠为 0** | `jonugos/flash-cellgemma` → `src/prepare_real_eval_splits.py`（含 `max_inert_n_sig_fdr05=0`、`max_inert_wilcoxon=1.2328` 断言） |
| **按化学骨架（Bemis-Murcko）5 折** | 用骨架而不是随机划分做 CV，避免同骨架近邻泄漏；19 折 LOLO-CV 用于塌缩闸门 | `shamsburki/organtox-nam` |
| **按"扰动基因对是否在微调语料内"分层** | T1 = 该 gene-pair 出现在 CellGemma 微调语料 / T2 = 不在；同一批预测在两层上分别算 AUROC 再作差 | `longswordinhand/cellgemma-audit` → `README.md` |
| **按 assay / 模态留一域（LODO）** | 7 个物理协变量驱动的 FiLM 解码器做 leave-one-dataset-out 蒸馏，11/13 域取得正 R² | `jonugos/flash-cellgemma` → `manuscript/main.md` §UnifiedAssayDecoder |
| **网络药理学"2 折 OOD 边界"** | 2 折切分 + 10 donor KPMP 外部复现；强制线性/mean-shift 基线并暴露 | `shamsburki/cisprotect` |
| **scaffold / activity-cliff 切分** | 独立模块 `src/splits/scaffold_cliffs.py` | `Obed-Ababio/calibrated-virtual-cell` |
| **交叉拟合（cross-fitting）** | 设计上是"训练 accession 内部两折 cross-fitting + 每 target 一次 held-out 分"，因预估 >1.5 h/fit 改为**预注册 fallback 单次 70/30**，并在 writeup 里明写降级理由 | `raphaelhauser/cellgemma-brain` → `docs/gate2_writeup.md` §Deviations |
| **按细胞随机**（被普遍视为泄漏） | 没有任何一个方法学仓库用纯细胞随机切分；`shamsburki` 与 `flash-cellgemma` 都显式把"同板/同 well 重采样"列为伪重复 | `nminusonee/cellgemma-diagnostics` → `DIAGNOSTICS_REPORT.md` §对照伪重复 |

### b) 训练目标构造：别人怎么造 label

| 做法 | 具体实现 | 证据路径 |
|---|---|---|
| **残差目标（扣 mean-shift）** | `delta = treated − max(0, control + mean_delta)`；按 `|delta|` 排序取 top 200–1000；`+GENE`/`-GENE` 交错输出；`mean_delta` **只用训练 split 估计**；单条件数据集改用 unconditional prompt（不喂 prior 字段） | `Mateooo93/NeuroCellGemma-Finetune` → `AGENTS.md` |
| **残差阈值化 + 多数尾（HF 实做）** | `target_format = eq_m8_interleaved_top_abs_with_majority_tail`，`min_abs_res = 0.05`，`max_target_genes = 256`，`use_logits_to_keep = true`，`max_seq_len = 8192`（实测 prompt 4104–4198 tok、target 117–513 tok） | `priyamthakar55/cellgemma-op3-checkpoints` → `results_raw_pc/donor1_qlora_factorial/adapter/qlora_train_metrics.json` |
| **transfer prior 当输入先验** | 输入 = 对照表达 + **同 lineage / 同 modality 训练扰动的平均效应**（剔除该样本自己的 accession 与 target）+ 靶基因文本；输出有序上/下调列表再经 decoder 转连续 delta | `raphaelhauser/cellgemma-brain` → `docs/gate2_design.md`、`scripts/gate2/06_build_examples.py` |
| **不训练、只改读出** | 两段式 signed-logit：`P₊ = P(g|prompt,'+')`、`P₋ = P(g|prompt,g₁⁺,'-')`，`q_g = w₊P₊ + w₋P₋`，`S_g = log(q_g+ε)`；可选 `S_g(β) = (1−β)Z(S_g) + βZ(|Δ̄_g|)`（默认 β=0） | `jonugos/flash-cellgemma` → `src/flash_cellgemma/conformal.py` |
| **基因过滤：去 housekeeping** | 把 `MT-*` / `RP*` 从 `Source:` 去掉后，Top-20 MT 占比 16.1% → 0.4%，ribosomal 7.6% → 1.5%（但做 compound-centering 后降为 −0.047，说明增益来自"少说废话"而非生物学） | `Obed-Ababio/calibrated-virtual-cell` → `docs/FINDINGS_FOR_SCIENTIST_REVIEW.md` |
| **基因过滤：未表达比例闸门** | 要求"预测基因中未在自身对照表达的比例 < 2%"，并单独报 NT 对照预测的基因数中位数（<50） | `raphaelhauser/cellgemma-brain` → `docs/gate2_writeup.md` §NT controls |
| **细胞池化到固定预算（重要负向经验）** | 同条件 3–20 细胞在 50-PC 空间 balanced k-means 池化、raw counts 求和、统一文库、log1p、19,881 大写 HGNC 词表；但 diagnostics 实测 **单细胞 vs 20 细胞 pseudobulk 是 OOD**（tahoe 训练在 2–3 个 DMSO well 重采样上），同一 prompt 会因表示膨胀漂移 | 做法：`Mateooo93` `AGENTS.md`；反证：`nminusonee/cellgemma-diagnostics` → `DIAGNOSTICS_REPORT.md` §PB20 |
| **用论文先验 / KG 文本** | `Gene knockdown:` + STRING KG 句子；SMILES + 剂量（PubChem canonical，100 nM / 1 µM / 5 µM 均显式写进 prompt） | `recepsirin/vitiligo-initiative` → `docs/cellgemma-gate1-result.md`；`phamlam25/CellGemma-OOD-Audit` |
| **不构造目标、只做校准重标定** | Tier1 test-time self-consistency 加权 → Tier2 out-of-fold 非负 L2 assay-scale 重标定 → Tier3 0.10× 重要器官特异性衰减 | `phamlam25/CellGemma-OOD-Audit` → `src/04_calibration.py` |

### c) 评测：别人怎么量

| 维度 | 具体做法 | 证据路径 |
|---|---|---|
| **指标：residual Spearman（扣掉同 cohort 其他 target 的平均）** | `h_t` = 同 cohort 其它所有 target 的平均 log2FC；分数 = `corr_spearman(pred − h_t, obs − h_t)`；按 target 等权再按 accession 等权 | `raphaelhauser/cellgemma-brain` → `docs/gate2_writeup.md` |
| **指标：Top-50 DEG r + donor ceiling 归一化** | 同时报 all-3000-gene Pearson 与 Top-50 DEG r；用 donor 天花板（0.510 高信号切片 / 0.370 全 6 lineage）做上界归一 | `Obed-Ababio/calibrated-virtual-cell` → `docs/FINDINGS_FOR_SCIENTIST_REVIEW.md` |
| **指标：相对"空输出基线"的 per-cell Pearson** | 主指标 = 19,720 基因 log 表达变化的 per-cell Pearson r；**基线 Delta₀ = 不输出任何基因 token 时 decoder 的输出（只有平均训练 shift），不是零变化** | `DrCiroSmith/OralCell-Perturb-Bench` → `README.md` |
| **负对照 1：target-shuffle 置换** | 把每个 target 的预测随机换给同 cohort 另一个 target，1000 次/A accession（B 全 720 次）；实测 **Split A 49%、Split B 23% 的置换不劣于真实预测** | `raphaelhauser/cellgemma-brain` → `scripts/gate2/10_score_gate2.py`、`results/gate2_pass_fail.json` |
| **负对照 2：drug-label 置换 + bootstrap** | `n_perms=20` 药物标签置换 + `n_boot=1000`；对 QLoRA 与 off 两条臂分别出 `causal_control_summary.json`，并做 uniform-reassignment 敏感性复核 | `priyamthakar55/cellgemma-op3-checkpoints` → `causal_eval_4bit_qlora_tahoe/causal_control_summary.json` |
| **负对照 3：matched inert 扰动** | 24 个 cell-line/dose 匹配的**真实零 DEG** 对照（12 A549 SciPlex3 + 12 K562 Replogle KD）；并指出"12 个负对照 ⇒ 有限样本 conformal 最小 p = 1/(n_null+1) = 0.0769"，q=0.10 下 BH 不可能有任何发现 | `jonugos/flash-cellgemma` → `manuscript/main.md` §matched null |
| **负对照 4：无关基因 × 3 重复** | 地塞米松式设计：1 个匹配扰动 + **3 个无关基因各 3 次重复 = 9 个对照 run**，报告匹配扰动相对对照均值的差与 z | 预印本 `PPR1386021`（Dong et al.） |
| **负对照 5：input-only 基线** | 用相同输入、只走 prompt 不做扰动推理，验证"分层差异"是否来自输入本身 | `longswordinhand/cellgemma-audit` |
| **负对照 6：de-texting 对照臂** | 把 DepMap/GEO/HPA 的文本线索去掉后重测，仍保留 84.0% DEG 方差（r=0.915）、77.1% M_ctx → 证明模型不是纯读文本 | `scasella/neural-mri`（Wave 6 部分，窗口内） |
| **基线族必须齐** | Mean-Shift（fold-local）/ Identity / GroupedCV Ridge / Tanimoto kNN（k=64, 结构相似度）/ Morgan Ridge / LightGBM / Geneformer / zero-shot / zero-shot 减 NT / AR M=10 | 见 `Obed-Ababio`、`phamlam25`、`flash-cellgemma`、`cellgemma-brain` 各自 results |
| **读数协议（最容易被忽略）** | ①**只统计自行结束的 draw**（monocyte 上 192 条只有 42 条自然结束；未结束的列表长度会污染 decoder 输入）；②`listed both ways ⇒ 无方向`；③**未被列出的基因仍会得到"数据集平均值"**，必须与预测并排打印；④`cgread shown` 先查目标基因是否在 prompt 可见的 top-1000 内 | `ZhaojieC/cellgemma-bench` → `README.md` |
| **多 seed / 多 decoder 稳定性** | 同一输入三 seed 得分 0.312 / 0.743 / 0.528；**必须双 decoder 配对**（parse+dong），单 draw 会锁进热休克/解离应激吸引子（`+HSPA1A/+HSPA6/+DNAJB1`，IL1B 翻成 −1.80） | 预印本 `PPR1386021`；`recepsirin/vitiligo-initiative` → `docs/cellgemma-immunome-atlas-result.md` |
| **截断必须显式上报** | 64% 的 run（67/104 strata）撞 `max_new_tokens=2048`；`nminusonee` 进一步指出 `max_model_len=8192` 会**静默截断日志**、`repetition_penalty>1.0` 抑制 EOS 导致 79.3% 永不终止 | `priyamthakar55` → `calibrated_fold_local_tahoe/run_summary.json`；`nminusonee` → `DIAGNOSTICS_REPORT.md` |
| **统计** | paired Wilcoxon（双侧）+ BH FDR + 1000× bootstrap CI（+ Holm 校正 96 检验）；置换 p 用 `(k+1)/(n+1)`；细胞级 bootstrap 会低估方差，需 donor 级 | `flash-cellgemma`、`Obed`、`OralCell-Perturb-Bench` |
| **报告规范（预印本正式提议）** | 任何单数字分数都必须同时给：**阈值定义 + 可评测基因数 + ≥3 个负对照** | 预印本 `PPR1386021`（Dong Y, Yin M, Li M, Zhao Z, Zhou J, Zheng B, Cheng CY, Xie C, Li L.） |
| **覆盖率分层对照** | T1 语料内 vs T2 语料外 AUROC 差 Δ=0.285 [0.063–0.496]，permutation p=0.0033 | `longswordinhand/cellgemma-audit` |
| **结构基线必须先跑** | Tanimoto k-NN(k=64) Top-50 r = 0.347、Morgan Ridge 0.351，远高于 CellGemma 的 +0.017～+0.074 | `Obed-Ababio/calibrated-virtual-cell` → `docs/FINDINGS_FOR_SCIENTIST_REVIEW.md` |
| **消融：把"知道用了什么药"扣掉** | 按化合物做 model-centering 后，Stage1+2 Residual-Only 的 +0.121 塌到 **+0.027** → ~80% 增益来自 compound-invariant lineage shift | 同上 |
| **推理前塌缩闸门** | 血管/间充质谱系在 60.0% pilot run 中塌缩；Tahoe top-1000 核/间充质重叠越高越塌缩（19 折 LOLO-CV AUROC 0.949），可前瞻预测 1,830 药的塌缩（r=+0.95, P=0.014） | `shamsburki/organtox-nam` |

### d) 有没有人报告正结果

**没有。** 逐条核对如下（"正结果"口径 = 微调/校准后在 held-out 上统计显著优于 mean-shift 或其自述基线）：

| # | 工作 | 自述/实测结果 | 判定 |
|---|---|---|---|
| 1 | `priyamthakar55/cellgemma-op3-checkpoints`（QLoRA r=16 / α=32 / lr 2e-4 / 2 epoch / 781 例 / 22.09 GB） | `causal_eval_4bit_qlora_tahoe` 与 `..._off_tahoe` **verdict 完全一致 = `NO_DRUG_SPECIFIC_STAGE1_SIGNAL`**；ridge 相对 mean-shift 的 residual lift Pearson +0.0134，CI [−0.0081, 0.0353] 跨 0 | 负（微调未产生药物特异信号） |
| 2 | `raphaelhauser/cellgemma-brain`（LoRA rank16 / 96 updates / 67,225 例） | 64 项检查**失败 30 项 → FAIL**；active held-out residual Spearman：Mean-Shift 0.069 / Ridge 0.068 / zero-shot 0.068 / decoder-only 0.069 / LoRA-only 0.068 / **joint 0.069**（Split A），全部贴住基线；置换检验 49%/23% 不劣 | 负（且是"跑得干净"的负结果） |
| 3 | `jonugos/flash-cellgemma`（training-free 解码） | 84 个 strictly-unseen 扰动：Flash-2P ROC-AUC 0.667 vs **Mean-Shift 先验 0.661**（Δ=+0.006，p=0.880 打平）；AR M=10 **0.448（低于随机）**；真实 held-out .h5ad（N=240, 6 数据集）mean R²_DEG = **−0.372** | 负（但工程/不确定性方法有正贡献） |
| 4 | `recepsirin/vitiligo-initiative` | Gate1：Crisaborole r=+0.0509(p=0.42)、PF-07038124 r=−0.0960(p=0.067)、阴性对照 Haloperidol r=+0.0928 更高；JAKi vs 干扰药 AUROC 0.354–0.562 → **FAIL，预注册 STOP**。免疫学 PASS 项（双 decoder r=0.751、95.2% sign agreement）是**模型内部一致性**，不是"超过基线" | 负（药物）；部分正（模态匹配下的跨 decoder 一致性） |
| 5 | `DrCiroSmith/OralCell-Perturb-Bench` | r = 0.0117–0.1343；**parse 上基线 0.1868 > 模型 0.1343**；方向仅 53%/51% 正确；置换 p=0.0099 为**负向** | 负 |
| 6 | 预印本 `PPR1386021` | 匹配扰动在三个阈值定义下均**低于**对照均值（−0.053 / −0.094 / −0.049），z = −0.38 / −1.45 / −1.39 均不显著；机制为 input echo（预测下调基因 68–87% 本就是输入 top 表达，chance 5.5%） | 负 |
| 7 | `ZhaojieC/cellgemma-bench`（窗口外，pushed 12-05） | 单核细胞 12 pair：CellGemma 6 一致 vs **dataset average 6/11（打平）**；胎儿珠蛋白 8 pair：5 vs 2（唯一局部赢） | 打平 |
| 8 | `di-omics/cellgemma-knockdown-check`、`luffy-2606/cellshift-drug-response` | 均自述"未超过简单平均" | 负 |
| 9 | `shamsburki/cisprotect` | 自述 zero-shot IFNG 对 2,771 个 donor 级 AKI DEG 方向准确率 88.9%（CI 85.6–92.1, P=6.68e-10）；**但无匹配的 mean-shift 基线数字、且为叙述型仓库**，不能据此判正 | 待复核 / 不计入 |
| 10 | `Obed-Ababio/calibrated-virtual-cell` | 表面正增益 +0.121 → 按化合物 centering 后 **+0.027**；且三个单细胞肿瘤 decoder zero-shot 在 primary blood 上**符号反转**（−0.151/−0.156/−0.165） | 负（增益是伪的） |

**唯一可以称为"部分正"的三处，都不是"微调超过基线"：**

- **模态匹配 + 免疫谱系**：`jurkat` decoder 上的 CRISPR 敲低方向自洽（KD:JAK1 → −CD69/−IL2RB/−GZMB/−PRF1；KD:PDE4B 近似 null），且 `parse` 在 IL7R-low NK 上把 IL7 压到 IL15 的 8%，忠实反映受体表达（`recepsirin` `docs/cellgemma-gate1-result.md` §2.3、`docs/cellgemma-immunome-atlas-result.md` Finding 2）。
- **不确定性量化**：90% 名义覆盖率 AR 10-rollout 高斯区间 12.50% → Mondrian-Obs predicted Top-100 **98.39%** / true Top-100 66.27% → Mondrian-CRC true Top-100 **95.82%**（`jonugos/flash-cellgemma`）。这是**覆盖率**的胜利，不是排序准确度的胜利。
- **in-distribution sanity**：官方 tahoe Panobinostat on A549 命中 7/8 canonical marker（`recepsirin` Gate1 Track 1C）。

---

## 3. 「我们缺什么 / 值得抄什么」清单

按优先级；每条一句话 + 证据路径。

### P0（不做就会得出错误结论）

1. **必须把「阈值定义 + 可评测基因数 + ≥3 个负对照」写进评测表**——同一输入三个阈值下得分 0.312/0.743/0.528，可评测基因只有 13–27 个，结论由阈值决定而非模型（`PPR1386021`）。
2. **必须做 target-shuffle 置换并报告"置换不劣于真实"的比例**——我们的对照若只跑 mean-shift，会漏掉这个更严格的零假设；别人实测 49%/23%（`raphaelhauser/cellgemma-brain` → `scripts/gate2/10_score_gate2.py`）。
3. **必须把"未列出基因 = 数据集平均值"作为显式基线并排显示**，否则 residual 指标会自动被 mean-shift 灌满（`ZhaojieC/cellgemma-bench` README；`priyamthakar55` 实测 95.9% 基因落在该默认值上）。
4. **必须用 residual 指标（扣掉同 cohort 其它 target 的平均）而不是裸 Pearson**——裸 Pearson 会让"预测先验"看起来很强（`raphaelhauser` `docs/gate2_writeup.md`）。
5. **必须做 compound-centering / "扣掉知道用了什么药"的消融**——不做的话 +0.121 会被误读成生物学增益，实际只剩 +0.027（`Obed-Ababio`）。
6. **必须跑结构基线（Tanimoto kNN / Morgan Ridge）**——它们 0.347/0.351，比 CellGemma 高一个量级，不跑就无法判断"模型是否值得用"（`Obed-Ababio`）。
7. **必须报告截断率与"是否自行结束"**——64%（67/104）撞上限；`max_model_len=8192` 会静默截断日志；`repetition_penalty>1` 会 79.3% 永不终止（`priyamthakar55/run_summary.json`；`nminusonee` `DIAGNOSTICS_REPORT.md`）。
8. **必须双 decoder 配对**（parse + dong 或 tahoe + dong）——单 draw 会锁进热休克吸引子并翻转结论（`recepsirin` Finding 4）。
9. **必须做"微调语料覆盖率分层"**（T1/T2）——否则无法区分"泛化"与"记住了"（`longswordinhand/cellgemma-audit`）。

### P1（能显著提升方法质量 / 我们目前没有）

10. **用两段式 signed-logit 读出替代 AR 采样**：`logits_to_keep=1` + 追加 `+`/`-` 强制走基因槽，得到全基因闭式分布，prefill 快 1.89–2.90×（去掉 spacer token 236743），8 GB 卡可跑（`jonugos/flash-cellgemma` → `src/flash_cellgemma/conformal.py`）。
11. **把解码当成 conformal 风险控制问题**：Mondrian 分箱（12 个可观测量 × 48 个 SFT-clean 校准条件）+ 固定先验单调分箱乘子（1.35→0.85）解 CRC，目标函数直接是"Top-100 真 DEG 未覆盖率"（同上）。
12. **输出不确定性要给"可检验的负对照预算"**：只有 12 个 inert 对照 ⇒ 最小 p=0.0769，q=0.10 下不可能有发现；要么扩对照预算，要么改用 parametric null（同上，作者自己把这个当局限写出）。
13. **校准要分层做**（Tier1 self-consistency 加权 → Tier2 out-of-fold 非负 L2 assay 重标定 → Tier3 器官特异性衰减），而不是单一温度缩放（`phamlam25/CellGemma-OOD-Audit` → `src/04_calibration.py`）。
14. **切分预算要四象限化并断言零重叠**：24 化学 active / 12 化学 inert / 24 遗传 active / 12 遗传 inert 做校准，48/16/48/16 做测试，且断言与 released-SFT 的 SMILES/基因重叠为 0（`jonugos/flash-cellgemma` → `src/prepare_real_eval_splits.py`）。
15. **按 study 而不是按 target 留出**（`raphaelhauser`），并显式排除 pilot 用过的 donor（`Mateooo93` `AGENTS.md`）。
16. **按 Bemis-Murcko 骨架 5 折 CV** 替代随机划分（`shamsburki/organtox-nam`）。
17. **推理前塌缩闸门**：先用 Tahoe top-1000 核/间充质重叠做一次高精度（AUROC 0.949）预筛，把必然塌缩的 run 拦在推理之前，省 GPU 也省误判（同上）。
18. **de-texting 对照臂**：去掉文本先验后重测，仍保留 84.0% DEG 方差才算"在读生物学"（`scasella/neural-mri`）。
19. **负对照要选"matched inert"**（同 cell-line/同 dose 的真实零 DEG），不是随便挑个无关药（`jonugos/flash-cellgemma`）。
20. **prompt 序列化要做等变测试**：RDKit 芳香 vs PubChem Kekulé 平均 r 只有 0.291，随机合法 SMILES 最多 73.3% sign flip；同时 bf16 vs 4-bit NF4 的 r=0.851、6/6 扰动 0 flip 是可接受的量化损失（`sunpunggi1/auditcell`）。
21. **必须做"尾部符号翻转"自检**：13/13 个 decoder 在列表尾部把 `+GENE` 解成负残差、`-GENE` 解成正残差（parse 达 −1.339 = baseline 的 94%），我们用官方权重时同样中招（`antoine-olivier/ai-safety-cellgemma-xray`）。
22. **预注册 + 一次性封存预测**：打分前用 digest 封存 predictions，事后修订要留 dated protocol 副本（`raphaelhauser`、`cwlachap/cellgemma-ranking-ood` 的 `PROTOCOL_before_*.md`、`recepsirin` 的 23 个 SHA-256）。
23. **统计要做多重比较**：96 个检验用 Holm、置换 p 用 `(k+1)/(n+1)`、bootstrap 要 donor 级而非细胞级（`Obed`、`OralCell-Perturb-Bench`）。

### P2（工程与数据卫生，性价比高）

24. **pooling 目标要匹配训练表示**：单细胞 vs 20 细胞 pseudobulk 是 OOD；同条件 3–20 细胞 50-PC balanced k-means + raw counts 求和 + 统一文库 + log1p 是唯一被写下来的"正确姿势"（`Mateooo93` `AGENTS.md` vs `nminusonee`）。
25. **first-occurrence 去重**可提升 Pearson（5 个 regime 中 4 个）（`nminusonee`）。
26. **去 housekeeping（`MT-/RP`）**做敏感性分析（`Obed`）。
27. **tokenizer 陷阱**：扩展 HGNC token 是 `lstrip:false`，基因间空格插入 spacer token 236743，prompt 2467→4465 tok（`jonugos/flash-cellgemma`）。
28. **decoder 长度特征会混淆**：MLP 输入含 `[is_up, rank, len(up), len(down)]`，`max_new_tokens` 512→1536 使同一预测放大 1.70–2.16×（`nminusonee`）。
29. **零样本移植必须匹配 modality**：cancer-line 小分子 decoder 用在原代皮肤上会幻听出 T 细胞谱系（`+CD8A/+GZMB/+PRF1`）并把 JAKi 预测为上调 IFN/MHC-I（`recepsirin` `docs/cellgemma-gate1-result.md`）。
30. **公开 307 条 bit-exact 预测**即可让别人复现，无需分发 15.5 GB 权重（`shamsburki/cisprotect`）。

---

## 4. 结论：正结果判定

> **本次未发现「微调 / 校准后统计显著超过 mean-shift 基线」的正结果。**
>
> 窗口内唯一带训练权重的微调（`priyamthakar55/cellgemma-op3-checkpoints`，QLoRA r=16、lr 2e-4、2 epoch、781 例）给出的是 `NO_DRUG_SPECIFIC_STAGE1_SIGNAL`，且与**不开 adapter** 的对照 verdict 完全一致；唯一完整的 LoRA 研究（`raphaelhauser/cellgemma-brain`，rank 16、96 updates）在预注册门槛下 64 项检查失败 30 项判 FAIL，四个 arm（decoder-only / LoRA-only / joint / microglia-only）在 active held-out residual Spearman 上全部落在 0.068–0.069 的基线附近。

**"看起来像正结果"的三处，及其成立条件：**

| 现象 | 真实条件 | 证据 |
|---|---|---|
| Residual-Only 微调 +0.121 | 只在"按化合物 model-centering **之前**"成立；centering 后剩 +0.027 → 是 lineage shift，不是药物效应 | `Obed-Ababio` `docs/FINDINGS_FOR_SCIENTIST_REVIEW.md` |
| Top-20 基因重叠提升 / 频率基线 | 是"少输出无关基因"，去 housekeeping 后 MT 16.1%→0.4%，但 centering 后 −0.047 | 同上；`Obed` housekeeping masking 消融 |
| 胎儿珠蛋白 5/8 vs dataset-average 2/8 | 单点、单一靶程序、无重复 seed；单核细胞 12 pair 上打平（6 vs 6/11） | `ZhaojieC/cellgemma-bench` |

**要做出正结果，别人已经指出必须同时满足的门槛（可直接当验收条件）：**

1. 模态/谱系匹配的 decoder（parse / dong / jurkat），不用 cancer-line 的 tahoe 去做原代皮肤或 PBMC 小分子；
2. 按 study + donor 双重留出，且 target 不在训练池；
3. 目标必须是**扣掉 mean-shift 的残差**，且 mean_delta 只用训练 split 估计；
4. 指标是 residual Spearman / Top-50 DEG r，并同时报 donor ceiling；
5. 通过 target-shuffle 置换（需显著优于 95 分位，而非"略高"）；
6. 通过 NT / inert 对照（预测基因未表达比例 <2%、NT 输入不输出长列表）；
7. 在结构基线（Tanimoto kNN 0.347）之下的一切"提升"都不算提升。

---

## 5. 方法与局限

- **网络**：`api.github.com` 可用（unauth，search 10/min、core 60/h）；`raw.githubusercontent.com` 可用；`github.com` 网页不可达（未用到）；**`huggingface.co` 直连不可达，改用 `hf-mirror.com/api/...`**；`export.arxiv.org` 可用但 `all:CellGemma`/`ti+abs` 均返回 0（arXiv 未索引该名称），最终靠 **EuropePMC** 找到唯一预印本；Semantic Scholar 返回 429 未用。
- **索引滞后**：GitHub search 明显滞后（`nminusonee/cellgemma-diagnostics`、`scasella/neural-mri` 都是 12-05 创建/更新但未被 `sort=updated` 返回，靠仓库 API 补回）。**因此 40 这个数字是下界**，不排除还有未发现的窗口内仓库。
- **未复核**：40 个里有 1 个仅元数据（表中标 `未复核`）；`cisprotect` 的 88.9% 未取到其配套基线数字，故不计入正结果。
- **HF**：models 侧窗口内 0 新增（最新 12-04），datasets 侧只有 2 个；`priyamthakar55` 的 adapter 权重是 12-02 创建、12-04 更新，属窗口外但唯一有实做配置的 HF 资产。
- **本报告未做**：未克隆任何仓库（github.com 不可达），全部证据来自 raw / contents API 读取的 README、论文、`results/*.json`；未复跑任何实验。

---

## 6. 证据索引（本轮实际读取的文件）

| 仓库 | 文件 | 用途 |
|---|---|---|
| `raphaelhauser/cellgemma-brain` | `docs/gate2_writeup.md`、`docs/gate2_design.md`、`docs/gate2_independent_audit.md`、`scripts/gate2/{05_lock_data,06_build_examples,07_train_lora,09_fit_decoders_and_ridge,10_score_gate2}.py`、`results/gate2_pass_fail.json` | a/b/c/d：study 留出、transfer prior、residual Spearman、target-shuffle、FAIL 明细 |
| `Mateooo93/NeuroCellGemma-Finetune` | `README.md`、`AGENTS.md`、`prep/example.py` | b/a：残差目标、prompt 结构、池化、LoRA 超参、切分与五项评测 |
| `jonugos/flash-cellgemma` | `manuscript/main.md`、`src/flash_cellgemma/conformal.py`、`src/prepare_real_eval_splits.py`、`results/master_statistical_tables.md` | c：两层 tokenizer、signed-logit 读出、Mondrian conformal、matched null、LODO |
| `Obed-Ababio/calibrated-virtual-cell` | `docs/FINDINGS_FOR_SCIENTIST_REVIEW.md`、`docs/RESEARCH_PLAN.md`、`src/models/{cross_tissue_calibrator,pairwise_delta_adapter}.py`、`src/splits/scaffold_cliffs.py`、`src/conformal/trust_region.py`、`src/active_selection/anchor_selector.py`、`scripts/0{1,4}_*.py` | c：centering 消融、结构基线、Holm、Top-50 DEG r |
| `phamlam25/CellGemma-OOD-Audit` | OSF 预注册 `https://osf.io/cp2zt/overview/`、`src/0{3,4,5}.py` | c：三层校准、GATE3B 文本泄漏、63 个评测单元 |
| `priyamthakar55/cellgemma-op3-checkpoints` (HF) | `results_raw_pc/donor1_qlora_factorial/adapter/{adapter_config,qlora_train_metrics}.json`、`causal_eval_4bit_{qlora,off}_tahoe/causal_control_summary.json`、`donor1_unseen_pinned/calibrated_fold_local_tahoe/run_summary.json` | b/d：QLoRA 超参、NO_DRUG_SPECIFIC_STAGE1_SIGNAL、截断率 |
| `recepsirin/vitiligo-initiative` | `docs/cellgemma-gate1-result.md`、`docs/cellgemma-immunome-atlas-result.md`、`src/vitiligo/cellgemma/*.py` | d：Gate1 FAIL、双 decoder、donor 复制、热休克吸引子 |
| `ZhaojieC/cellgemma-bench` | `README.md`、`reproduce.py`、`cgread/` | c：complete draws、both-ways、dataset average |
| `nminusonee/cellgemma-diagnostics` | `DIAGNOSTICS_REPORT.md`、`audit_calibration.py` | c：伪重复、长度混淆、截断、first-occurrence 去重 |
| `cwlachap/cellgemma-ranking-ood` | `README.md`、`paper/MANUSCRIPT.md`、`two_arm/PROTOCOL.md` | c：预注册留痕、BF16 控制臂 |
| `longswordinhand/cellgemma-audit` | `README.md` | c：T1/T2 覆盖率分层 |
| `DrCiroSmith/OralCell-Perturb-Bench` | `README.md` | c：Delta₀ 基线、置换 p、donor 级 bootstrap |
| `antoine-olivier/ai-safety-cellgemma-xray` | `README.md` | c：尾部符号翻转、两个 drop-in patch |
| `sunpunggi1/auditcell` | `README.md` | c：bf16 vs NF4、prompt 序列化 |
| `shamsburki/organtox-nam`、`shamsburki/cisprotect` | `README.md` | c：骨架 CV、塌缩闸门、Pareto 评分 |
| `scasella/neural-mri` | Wave 6 部分 | c：de-texting 对照 |
| 预印本 | EuropePMC `PPR1386021`，DOI `10.64898/2026.12.04.771352` | c/d：阈值主导、input echo、报告规范 |

---

*生成于 2026-12-07，扫描窗口 2026-12-05 → 2026-12-07。*
