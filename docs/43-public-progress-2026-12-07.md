# 43 · CellGemma 公开进展扫描（2026-12-06 00:00 → 2026-12-07 17:00，48h）

> 调研子智能体 scan4，2026-12-07 17:1x。数据源：GitHub Search API（`q=cellgemma&sort=updated`，50 条）、`raw.githubusercontent.com` 逐仓库 README/脚本、HuggingFace API（经 hf-mirror 镜像，官方域名在本机 45s 超时）、EuropePMC、arXiv。
> **一句话**：48h 内**没有**任何仓库报告「微调/校准后在 held-out 上显著超过 mean-shift」；但出现了**第一个明确的"正结果"声称**（`radutanasa` 在 Tahoe 训练内域 2.09×）和**第一个把 decoder 修好后仍只追平基线**的定量表（`subho004`）。两者的差别恰好解释了"赢基线"这件事卡在哪。

---

## 一、新增 / 更新的 GitHub 仓库

### A. 真的动了权重 / 做了微调（2 个）

| 仓库 | 时间 | 做了什么 | 关键结论 / 数字 | 可借鉴 |
|---|---|---|---|---|
| [Mateooo93/NeuroCellGemma-Finetune](https://github.com/Mateooo93/NeuroCellGemma-Finetune) | 建 12-06 20:35 / 推 12-06 22:04 | 神经系统 LoRA + 自训 brain decoder；数据 NOCAP 类器官 3.6M 细胞 60 个端脑 CRISPR 条件、GSE311173/309354/186301、Velmeshev 709,372 nuclei 继续预训练 | 仓库只有 `prep/` + `AGENTS.md`（10.5KB），**尚未见 loss/评测数字**；`AGENTS.md` 定义了 residual 目标 | ✅ 目标定义（见四-③） |
| [Dhinakarg/cellgemma-pbmc-native-k200](https://github.com/Dhinakarg/cellgemma-pbmc-native-k200) | 建 12-06 09:12 | 4-bit QLoRA（`r=16, α=32, lr=2e-4`，**165 步 / 2.5 epoch**，2×T4）；PBMC 146 化合物 6 细胞型，125 训/21 验药，13,690 基因，prompt 从 K=1000 裁到 K=200 | top-100 重叠 **30.0%** vs 零样本 **3.7%**，sign 60.1%；但**输给 drug-blind 细胞型频率查表 35.7%**（配对差 −5.60%，CI [−10.15, −0.75]，adapter 仅赢 5/20） | ⚠️ 负结果：微调只学到"细胞型条件"，没学到药物特异 |

> 摘录（Dhinakarg README）："scores **30.0%** top-100 gene overlap ... but **does not beat a drug-blind per-cell-type frequency lookup** (**35.7%** overlap; row-level paired difference **−5.60%**, 95% CI `[−10.15%, −0.75%]`)"

### B. 复现 / 评测（本窗口主力，7 个）

| 仓库 | 时间 | 做了什么 | 关键结论 / 数字 | 可借鉴 |
|---|---|---|---|---|
| [radutanasa/cellgemma-lusc-bench](https://github.com/radutanasa/cellgemma-lusc-bench) | 建 12-02 / 推 **12-07 08:36** | 泄露审计的 LUSC 基准 + assay-calibrated Stage-2 decoder；Tier1 Tahoe `SW 900`(训练内) / Tier2 18 个 GEO、35 对比、基线 B1–B5 / Tier3 2,970 行临床 | **Tier1: CellGemma 0.5846 vs mean-shift 0.2793（2.09×，92/100 胜）**，split-half 噪声天花板 0.8492；**Tier2 未见数据反过来：`B2_mean_shift_loso=0.1661` > 最好预训练 decoder 0.1051，默认 tahoe 仅 0.0243–0.0286**；自训 2,619 参数 decoder `lusc_bulk=0.1588`（校准斜率 0.5995，过预测率 0.0198）比 `ground_truth_ranked` 消融 0.1243 高 **+0.0345** | ✅✅ 唯一给出「+0.0345 真实增量」的配方；也是"2.09× 只在内域"的最强证据 |
| [subho004/cellgemma-teardown](https://github.com/subho004/cellgemma-teardown) | 建 12-07 04:35 / 推 04:54 | 预注册拆解（16GB Mac，自转 8-bit MLX）：13 个 decoder 符号审计 + 四个数据集 vs mean-shift / LOO 基线 | **12/13 decoder 尾部符号翻转，15–51% 预测质量符号错**；clamp+cap100 后 Adamson 0.183→**0.219**（MS 0.215）、Replogle 0.094→**0.129**（MS 0.133）、Norman singles 0.287→**0.348**（MS 0.356）：**修好只到基线，不过基线**；Norman doubles 0.440→0.496 > MS 0.395，但**加性模型 0.851**；列表越长分越低 | ✅✅ 现成的 cap/clamp 代码 + 完整对照表 |
| [LiangClub/cellgemma-repro](https://github.com/LiangClub/cellgemma-repro) | 建 12-02 / 推 **12-07 06:16** | 复现 + 微调工作区（`code/cellgemma_qa/{decoder,prompt,metrics}.py`），容器化，run 目录契约 | 六条钉死结论：基因单 token 18,238/18,238；`tokens ≈ 231+4n`（16K≈4,036 基因）；**官方 decoder 双 BatchNorm bug（修复后与官方差 3.3e-07）**；batch8 72 tok/s；**Norman r 0.19 vs 基线 0.38，K562 仅 +0.009；真实 r 0.249 vs 打乱 0.278** | ✅ 与我们同口径，可直接对表（注意：与本仓库 docs/13 同源，非第三方独立） |
| [animesh/cellGemmaEval](https://github.com/animesh/cellGemmaEval) | 建 **12-07 07:16** | 三篇已发表组学研究的独立复现（NTNU），自带 `cellgemmaRun.py` + Apptainer 离线方案 | ①RPMI8226+Melphalan（OOD）Stage-1 与 6h mRNA **反相关 39.8%**（p=4.5e-11），慢性 SILAC 仅 61.1%/MCC +0.223；②A549+Pemetrexed 内域 **MCC +0.429**（p=4.97e-3），Entinostat p≥0.052 不复现；③CVID 单核 **4.83×**（p=1.55e-8）但 TNF 单独与 T 细胞均不显著 | ✅ "内域有效、OOD 反向"的第三份独立证据；``use_kernels=False`` 离线坑 |
| [alex00010/cellgemma-measured](https://github.com/alex00010/cellgemma-measured) | 建 **12-07 03:31** | 32 条 finding，每条一个脚本；含"我们自己 16 条结论怎么倒掉的" | **rank 占 85–91% 方差、baseline 只占 1%**；emitted sign 对 86.4% vs decoder 自带 `mean_delta_global` 88.0%（**p=0.27 不显著**）；20 对金标准里"恒答 up"13/20 > CellGemma 11/20（McNemar p=0.50）；**唯一站得住的正结果：compound 签名识别 0.903**（p=0.0001），结构 ρ=+0.008 | ✅✅ "读数协议"级洞察：**看列表，不看数值** |
| [cwlachap/cellgemma-ranking-ood](https://github.com/cwlachap/cellgemma-ranking-ood) | 建 **12-07 00:00** | Q8_0 GGUF 独立评测：非终止、Kendall τ 构造筛查、BICR6 L1000 二级排序 | **Source 分布外时静默不终止**（`stop_type` 原样记录）；化合物排序信号"thin" | ⚠️ 工程告警：Length 未终止会污染 decoder 输入 |
| [Obed-Ababio/calibrated-virtual-cell](https://github.com/Obed-Ababio/calibrated-virtual-cell) | 建 12-04 / 推 **12-07 07:30** | 三模型族（CellGemma / Arc STATE / ChemCPA）在 OP3 原代 PBMC 上审计，2,607 rollouts + 355 prompt 消融 | 2D Morgan 指纹 **r=0.347/0.351**（达天花板 0.510 的 68–69%），而**重训 CellGemma rank decoder 只有 r=0.074**；最佳路径 Stage1+2 残差 **+0.121 → 中心化后 +0.027**，因 **84.0% 的 LFC 能量是化合物不变签名** | ✅ 噪声天花板 + 正交方差分解工具（`src/audit/diagnostics.py`） |

### C. 工具 / 移植（不进结论，但影响今天的跑法，3 个）

| 仓库 | 时间 | 做了什么 | 备注 |
|---|---|---|---|
| [moritztng/tt-bio](https://github.com/moritztng/tt-bio) | 推 **12-07 08:03**（141★） | Tenstorrent Blackhole/Wormhole 上的 CellGemma 推理 + 蛋白栈 | 硬件移植，无评测 |
| [robert-mcdermott/cellgemma-mlx](https://github.com/robert-mcdermott/cellgemma-mlx) | 建 12-05 23:07 / 推 12-06 03:39 | Apple Silicon MLX 一键装 + 本地 web app + R/Python/Jupyter 例 | 3★，本地跑法 |
| [SlipstreamAI/uncrackedcures-open](https://github.com/SlipstreamAI/uncrackedcures-open) | 建 12-05 / 推 **12-07 07:41** | CellGemma 当"物理验证器"接 Boltz-2 药物发现闭环 | 叙述型，无可核数字 |

**未逐条读的噪音仓库**（本窗口新建、描述即结论、无脚本可核）：`jmbailey-bio/PIK3CA`、`jmbailey-bio/MEN1`、`r3l1c7/cancer-persister-4lock-atlas`、`longswordinhand/cellgemma-audit`、`pasamsairam25-beep/cellgemma-hfpef-pilot`、`advancedsuperintelligence/virtualcellathome`、`1-CellBio/astra-cellgemma`、`Sandeep-Hipparagi/cellgym`、`mendi80/als-apilimod-analysis`、`recepsirin/vitiligo-initiative`。共同特征：一天内建仓、README 很漂亮、无 `results/`。

---

## 二、HuggingFace 新产物（`lastModified` ≥ 2026-12-06 00:00）

| 模型 | 最后更新 | 类型 | 判据 | 下载 |
|---|---|---|---|---|
| [Sandeep4235/cellgemma-e4b-GGUF](https://huggingface.co/Sandeep4235/cellgemma-e4b-GGUF) | 12-07 07:28 | 量化 | `library_name=gguf`，`base_model:quantized` | 2,506 |
| [Dgalaxy/cellgemma-pbmc-native-k200](https://huggingface.co/Dgalaxy/cellgemma-pbmc-native-k200) | 12-07 06:32 | **微调（QLoRA）** | `peft` + `lora` + `qlora`，`base_model:adapter` | 0 |
| [staccs/cellgemma-e4b-Qwencoin](https://huggingface.co/staccs/cellgemma-e4b-Qwencoin) | 12-07 06:15 | 微调（存疑） | tag 混入 `qwencoin/lean4/warrant-shard`，无训练说明 | 0 |
| [Chaiyphop/cellgemma-e4b](https://huggingface.co/Chaiyphop/cellgemma-e4b) | 12-07 03:42 | 权重转存 | `base_model:finetune` 实为整模复制，无 adapter | 0 |
| [Omega-Factory/CellGemma-E4B-Turbo-GGUF](https://huggingface.co/Omega-Factory/CellGemma-E4B-Turbo-GGUF) | 12-06 17:44 | 量化 | `gguf` + `compressed` | 2,675 |
| [abhimanyu12/cellgemma-pairing-qc](https://huggingface.co/abhimanyu12/cellgemma-pairing-qc) | 12-06 10:39 | **微调（LoRA）** | `peft` + `lora`，任务=CITE-seq 配对 QC | 83 |
| [nnopt-dev/cellgemma-e4b-LiteRT](https://huggingface.co/nnopt-dev/cellgemma-e4b-LiteRT) | 12-06 02:15 | 移植 | `litert/tflite`，Android Adreno/NPU int8 | 21 |
| [Hazqeel/CellGemma-Arah-E4B-ZeroTrain-v1](https://huggingface.co/Hazqeel/CellGemma-Arah-E4B-ZeroTrain-v1) | 12-06 00:42 | 无训练（闭式） | `zero-training` + `lean4-certified`，feature-extraction | 30 |

**结论**：**48h 内只有 2 个真 LoRA 产物**（Dgalaxy、abhimanyu12），且都不是"打赢基线"型任务（一个药物留出、一个 QC）；其余全是量化/移植。**无人上传"评测超越 mean-shift"的适配器。**

---

## 三、预印本

EuropePMC `query=cellgemma` → **hitCount = 1**（仅 1 篇，12-05 上线、12-06 索引）。arXiv API 查 `cellgemma` → **无结果**。

| ID | 标题 / 作者 | 日期 | 关键数字 |
|---|---|---|---|
| [PPR1386021](https://doi.org/10.64898/2026.12.04.771352) | *How the ground truth is defined decides the verdict on a cell-perturbation foundation model* / Dong Y, Yin M, … Li L（bioRxiv） | 2026-12-05 | 生殖毒理 OOD，19 次本地推理、**9 个负对照 run（3 基因 × 3 重复）**：匹配扰动在三种阈值定义下**均低于对照均值**（−0.053 / −0.094 / −0.049），z = −0.38 / −1.45 / −1.39 **均不显著**；可评测基因仅 **13–27** 个；同一输入三个 seed 得 **0.312 / 0.743 / 0.528**（阈值主导）；机制是 **input echo**：预测下调基因 68–87% 本就在输入 top 表达里（chance 5.5%）；输出 = 42% 共享基线 + 31% 输入特异 + 27% 不可复现 |

> 摘录："The direction is constant, the magnitude is not, and the worst-scoring run changes with the definition." / "A single number quoted from this design is a statement about a threshold as much as about the model"

另有两篇**未进 EuropePMC**的自发布稿（Zenodo，非同行索引，仅登记）：`FlashCellGemma`（[10.5281/zenodo.24902490](https://doi.org/10.5281/zenodo.24902490)，单遍 logit 读出 + conformal）、`calibrated-virtual-cell` v2（仓库内 `paper/arxiv_v2_submission.tar.gz`）。

---

## 四、对「今天要赢基线」最有用的 3 条（可直接抄）

### ① 先把读出修到基线之上再谈模型：`cap + clamp`，并且**只在被列出的基因上算分**

- 代码：`subho004/cellgemma-teardown` → [`scripts/eval_fix.py`](https://github.com/subho004/cellgemma-teardown/blob/main/scripts/eval_fix.py)
  - `CAPS = (25, 50, 100, 200, 400, 1000, 0)`，`0` = 不截断；正负两侧各自 `list(dict.fromkeys(up))[:cap]` **去重后按生成顺序截断**（不是按 |δ| 排序）。
  - `decode_text_lists(dec, u, d, gidx, baseline, clamp)`：`clamp=True` 时把 `-` 侧解出的正值翻负、`+` 侧解出的负值翻正（符号钳位）。
  - 基线定义 `baseline = np.maximum(0.0, ctrl + load_mean_delta(DECODER_NAME, genes))`；指标同时报 `pearson_delta` 与 `systema`（对 LOO 基线后的残差相关）。
- 为什么必须先做：不 clamp 时 12/13 decoder 的尾部符号是反的（15–51% 质量错号），**cap=100 + clamp 让 Adamson 0.183→0.219 / Replogle 0.094→0.129 / Norman 0.287→0.348，正好贴住 MS 0.215 / 0.133 / 0.356**。
- 配套（**这条最容易让"赢"变假**）：`alex00010` 实测未列出的基因会被填成数据集均值（`priyamthakar55` 实测 95.9% 基因落在该默认值），于是全基因 Pearson 自动被 mean-shift 灌满。→ 报表必须**并排**给「listed-only」与「全基因」两列，否则我们的 decoder 只要输出全基因就等于基线。

### ② 唯一被第三方量出"+真实增量"的配方：2,619 参数 assay-calibrated decoder + 斜率收缩

- 代码/文档：`radutanasa/cellgemma-lusc-bench` → `src/`（Stage-2 decoder）+ `docs/tier2-geo-audit.md`、README「Tier 2 Assay-Calibrated」段。
- 配方三点：
  1. **输入只用 Stage-1 生成的 signed rank 列表**（不用 Stage-1 的数值幅度）——`ground_truth_ranked` 消融（喂真值排序）得 0.1243，喂模型自己排的得 0.1588，说明"排序已够、幅度有害"。
  2. 极小容量：**2,619 参数**，避免在小样本 bulk 上过拟合。
  3. **训练后强制校准斜率收缩**：`calibration slope 0.5995 / 0.5747`（LOSO/LOCO），把过预测率压到 `0.0198 / 0.0216`（对照消融 0.0750，**约 3.8×**）。
- 收益：`+0.0345` Pearson Δ（0.1243 → 0.1588），是本次扫描里**唯一**"改了东西、held-out 上真的涨"的数字。
- 但天花板要一起看：同一 Tier2 上 **`B2_mean_shift_loso = 0.1661` 仍然最高**（0.1588 < 0.1661），所以这条是"缩小差距"，不是"翻越"。真要在我们队列上翻越，必须叠加 ③。

### ③ 要"赢"就去打**双扰动/组合**格：这是唯一稳定 > mean-shift 的格子

- 证据（同一张表，`subho004` README）：Norman doubles (n=125) **CellGemma 0.440 > mean-shift 0.395**（clamp 后 0.496）；而 singles (n=44) 0.287 < 0.356。
- 但同一行也写明：**加性模型 0.851** 远高于两者 → 赢 mean-shift 没意义，必须同时报 `additive` 基线。
- 执行层：`radutanasa` 的 Tier1 也是同一机制（Tahoe `SW 900` 内域 2.09×）——**"赢"出现在组合/内域，输在单基因/OOD**。今天我们若在单基因 Norman 上打，应当预期输；把主战场换成组合或内域，并把 additive 作为并列基线，才有可能拿到站得住的"赢"。
- 目标定义（配合上面用）：`Mateooo93/NeuroCellGemma-Finetune` → `AGENTS.md`：`delta = treated − max(0, control + mean_delta)`，按 `|delta|` 取 signed top-100/200，`+GENE`/`-GENE` 交错；**`mean_delta` 只用训练 split 估计**；单条件数据集不喂 prior 字段。

---

## 五、与既有结论冲突的地方

1. **`radutanasa/cellgemma-lusc-bench` 报告了明确的"正结果"：2.09× 超过 mean-shift。**
   摘录："CellGemma mean Pearson Δ `0.5846` vs Mean-Shift `0.2793` (`2.09×` lift, `92/100` wins), split-half noise ceiling `0.8492`"
   → 这直接与「模型对 mean-shift 只有 +0.01~+0.02 边际增益」冲突。**但**同一 README 的 Tier2（未见 bulk）给出反向结论：`B2_mean_shift_loso=0.1661` > 最好预训练 decoder `0.1051`，默认 tahoe decoder 仅 `0.0243–0.0286`。Tier1 的 `SW 900` 是**训练内**细胞系（CVCL_1731，README 自注 "seen in training"）。**判定：不构成反例，构成"内域记忆 vs 外域失效"的分界证据**——但它提醒我们：如果我们自己的评测也落在这类内域格子上，会把记忆当能力。
2. **`subho004` 的 doubles 正结果**（0.440 > 0.395）与「全面不如基线」冲突；同一行的 additive 0.851 又把它压回去。**判定：口径问题，不是能力问题。**
3. **`animesh/cellGemmaEval` 的三项"显著复现"**（MCC +0.429 / +0.533，Fisher p ~1e-3~1e-5）与「输出契约不可信」冲突。但三项全是**内域/近域**（A549 在 Tahoe 内、IFN-γ 单核在 parse 内），且 OOD 那一项（RPMI8226+Melphalan）Stage-1 与真实 6h mRNA **反相关 39.8%**。**判定：与"内域可用、外域反向"一致，非反例。**
4. **`alex00010` 的 compound 签名正结果**（成功 0.903，p=0.0001，抗 6 种攻击）与「列表无特异性」冲突——但它是**按化合物**聚合，不是按单基因；同一份工作里单基因/结构维度 ρ=+0.008。**判定：粒度问题。**
5. **与我们自己的结论冲突的一条**：`LiangClub/cellgemma-repro` 记录 "Norman r 0.19 vs 基线 0.38"，而 `subho004` 在 Norman singles 上是 0.287 vs 0.356。**两个第三方数字不一致（0.19 vs 0.287），差在 prompt regime 与 pseudobulk 归一**。→ 我们对外引用时必须带 prompt/归一条件，否则不可比。（注：`LiangClub` 与本仓库同源，不算独立第三方。）

**未发现**：48h 内没有任何仓库/模型/预印本报告「微调或校准后，在 held-out 上统计显著优于 mean-shift」。与 `34-thirdparty-scan-2026-12-07.md` 的判定一致，本窗口**新增的仍是负结果与口径纠偏**，唯一例外是 `radutanasa` 的内域 2.09×（已按上面第 1 条降级）。

---

## 附：抓取备注

- HuggingFace 官方域名在本机 45s 超时（`curl` exit 28、`web_fetch` timeout、`domain_search(huggingface)` timeout），改用 `hf-mirror.com/api/models` 成功；官方 `huggingface.co` 链接照原样给出。
- EuropePMC `resultType=core` 可用；`lite` 也返回同一篇，`hitCount` 稳定为 1。
- GitHub Search API 未鉴权，50 条/页足够（`cellgemma` 全量 50 条已覆盖到 12-04）。
