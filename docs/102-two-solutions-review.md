# 两种定制方案技术说明（供外部审核）

> 目的：让不了解本项目的审阅者能在**不读代码**的情况下判断三件事——契约是否自洽、训练是否与论文一致、结论是否被数据支持。
> 所有数字均可在附录 §8 的离线材料中复算；所有偏离论文之处集中在 §4。
> 版本：2026-12-11 · 内部代号 A 轨（大群）/ B 轨（亚群）

---

## 0. 一页摘要

| | 方案一：零样本 + 疗效模型 | 方案二：微调 decoder + 疗效模型 |
|---|---|---|
| 是否训练 | **不训练**（只用官方权重） | 训练 **Stage-2 decoder**（2,619 参数），Stage-1 冻结 |
| 输入 | 治疗前表达谱 + 药物文本 | 同左 + **治疗前后配对**数据 |
| 中间产物 | 有符号基因列表 `+A -B …` | 同左 → 13 维特征 → 残差向量 δ̂ |
| 最终输出 | 病人级 MPR 分层分 + conformal 区间 | 同左（δ̂ 换成自训 decoder 的） |
| 本队列实测 AUC | 0.604（4 签名基线）｜加 6 个 CellGemma 特征 0.688（Δ+0.083，CI 跨 0，p=0.30） | 表达层：r_model 0.396 vs 先验 0.389（NR +0.010，CI 跨 0）；疗效层同方案一 |
| 当前判定 | 基线可用，动态特征**未过门禁** | Stage-1 无增量；decoder 微调**未过门禁** |

**核心待审判断**：在「Stage-1 列表对本队列的留出病人不提供可测增量」（§5 已用 6 组实验排除样本量/配对/掩码/regime/rank 口径）的前提下，方案二是否仍有必要——还是应当把资源转向方案一的疗效模型与外部队列。

---

## 1. 两个方案共享的契约

### 1.1 数据输入（唯一入口）

单细胞对象 `adata`（`.h5ad`，raw counts）：

| 位置 | 字段 | 说明 | 必需 |
|---|---|---|---|
| `X` | 稀疏 counts（int） | **必须是原始计数**；若非整数且 max>30 视为已归一化，拒绝 | ✅ |
| `var_names` | HGNC 基因符号（大写） | 非蛋白编码/无法映射的基因丢弃；与 19,881 词表取交集 | ✅ |
| `obs.patient_id` | 病人 ID | 切分单元（**绝不能按细胞随机切**） | ✅ |
| `obs.celltype` | 细胞类型 | 两层：粗 5 群 + 亚群（本队列 47 个） | ✅ |
| `obs.timepoint` | `Pre` / `Post` | 方案二必需；方案一只用 `Pre` | 方案二 ✅ |
| `obs.regimen_id` | 方案 ID | 字符串，指向 `regimens/<id>.json` | ✅ |
| `obs.split_group` | 可选 | 供外部固定切分 | ❌ |

### 1.2 预处理（与论文 M.2.2 对齐）

对每个「病人 × 细胞类型 × 时点」条件：

1. 取该条件全部细胞（论文：条件内 50-PC 空间做 balanced k-means，k 簇、每簇 ⌊N/k⌋ 个细胞）；
2. 簇内 raw counts **求和**（式 M.11）；
3. 归一到目标深度 **S**（本队列 S = 6,210 = 该队列聚合伪 bulk 的 library size 中位数）；
4. `log1p`。

得到 `x`（长度 G 的向量）。本方案默认 **k=3**（论文 Norman 用 3、SciPlex 用 10、Tahoe 用 20）。

**已知近似**：论文用 optimal transport 配对前后样本，我们用「同病人同细胞类型的 PCA 最近邻贪心」近似（§4 D6）；实测两种配对方式对结论无影响（§5）。

### 1.3 基因空间

- 词表：**19,881** 个蛋白编码基因 token（模型 `+GENE/-GENE` 可生成的范围）；
- 可解码：**18,238**（有 decoder 权重的基因）；
- 本队列可比：**16,275**（表达矩阵 ∩ 可解码）。

> 注意：`B2M`、`HLA-A`、`TAP1` 等在词表内（单 token）但**不在 18,238 可解码表**——能生成、不能解码，MHC-I 通路因此天然覆盖不全。

### 1.4 Stage-1 提示词（逐字，与论文 Table M.2/M.3 一致）

外层（`CellGemma` tokenizer 的 turn 格式）：

```
<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n
```

`global` 指令句（逐字）：

> Using the details below, predict the gene expression changes in the single-cell sample, as represented by the cell sentence in 'Source:', following treatment with the specified perturbation. You are given the dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.

字段顺序：

```
Drug name: pemetrexed + carboplatin + tislelizumab
Drug SMILES: <canonical SMILES；抗体无 SMILES 则省略此行>
Concentration: clinical standard dose (pemetrexed 500 mg/m2 + carboplatin AUC 5 + tislelizumab 200 mg, Q3W)
Drug description: ...
Cell name: NSCLC tumor epithelial cell
Cell line description: Primary human lung adenocarcinoma cells from a treatment-naive biopsy.
Source: GENE1 GENE2 ... GENE1000          ← 该条件 Pre 伪 bulk 按表达降序 top-1000
Mean Global prediction: GENE1 ... GENE1000  ← clip(Pre + Δ̄, 0) 的 top-1000
Target:
```

生成参数：`T=0.7`、`seed=0`、`max_new_tokens=8192`、`min_new_tokens=1000`（见 D3）、`batch=4`、`bf16`。

**先验 Δ̄ 的定义**：训练折内所有「Post − Pre」的逐基因均值，**排除留出病人**（防泄漏）。

### 1.5 列表解析与 QC

Stage-1 输出形如 `+HBZ -MAZ +HBG2 …`（空格分隔单行）。解析规则：按空格切分，保留首字符为 `+`/`-` 的 token。

四项 QC 必须同时报：`n_listed`、`unique_ratio`、`repeat_frac = 1 − uniq/n`、`truncated`（`n_tokens >= max_new_tokens`）。

### 1.6 Stage-2 decoder（官方结构，逐元素复刻）

```
BatchNorm1d(13) → Linear(13→32)+ReLU → Linear(32→32)+ReLU → Linear(32→32)+ReLU → Linear(32→1)
```

**2,619 参数 / 12,100 B**。输入 13 维（按论文式 M.9）：

```
f = [sign, rank, N_up, N_down, onehot8(task), x_base]
```

- `sign`：`+`→1，`-`→0；
- `rank`：**同符号内 1-based 名次**（内部实现减 1）；
- `N_up / N_down`：列表里上调/下调基因总数；
- `task`：只有 0/1/2/6/7 训练过，**7 = global 残差**（本方案用 7）；
- `x_base = clip(x_ctrl + Δ̄, 0)`（逐基因）。

输出到表达的映射（非对称、保非负）：

```
δ̃ = decoder(f)
δ̂ = δ̃                                    , δ̃ > 0
δ̂ = (x_base+ε)·(exp(δ̃/(x_base+ε))−1)      , δ̃ ≤ 0     (ε=1e-6)
y  = x_base + δ̂
```

可选 **sign clamp**：`+` 基因强制 δ̂≥0、`-` 基因强制 δ̂≤0（本方案默认开启，理由见 §5-E3）。

### 1.7 输出定义（对外只出这三样）

| 输出 | 形式 | 含义 |
|---|---|---|
| 候选基因表 | `gene, delta, direction, rank, panel` | 相对基线的**方向 + 名次**，不给绝对 LFC |
| 通路/签名得分 | `panel, score, ci_low, ci_high` | 凋亡/MHC-I/耐药/细胞毒等面板的均值变化 |
| 病人级 MPR 分层 | `patient, score ∈ [0,1], interval, stratum` | 高/中/低三档 + conformal 区间 |

**不输出**：绝对表达值、逐基因 LFC 点估计、临床决策建议。

---

## 2. 方案一：零样本 + 疗效模型

### 2.1 流程（五步）

```
Pre 伪bulk ─┬─→ top-1000 作 Source ─→ Stage-1 生成(M 条) ─→ 解析+QC ─→ decoder 解码 ─→ δ̂
            └─→ 4 个免疫签名 z 分 ────────────────────────────────────────────────→ 特征(10 维)
δ̂ + 基线 ─→ 4 个动态特征（振幅/方向上/下调/协同） ───────────────────────────────→ 特征(10 维)
                                                                                    ↓
                                                          病人级 LOGO CV + 逻辑回归（或单变量复合分）
                                                                                    ↓
                                                          MPR 概率 + 阈值 + conformal 区间 + 分层
```

### 2.2 输入 / 输出文件

| 类型 | 文件 | 必需列 |
|---|---|---|
| 输入 | `samples.csv` | `sample_id, patient_id, celltype, timepoint=Pre, regimen_id, h5ad_path` |
| 输入 | `expression.h5ad` | 见 §1.1 |
| 输入 | `regimens/<id>.json` | `drug_name, smiles, concentration(带单位), description, cell_name, cell_line_description` |
| 中间 | `gen/<sample_id>_s{0..M-1}.txt` | Stage-1 原始列表 |
| 中间 | `decoded/<sample_id>.npz` | `genes, delta, x_base` |
| 输出 | `features.csv` | 10 维特征 + `label` |
| 输出 | `predictions.csv` | `patient_id, score, ci_low, ci_high, stratum` |
| 输出 | `summary.json` | AUC、CI、置换 p、EPV、conformal 覆盖率 |

### 2.3 特征定义（10 维）

| 组 | 特征 | 定义 |
|---|---|---|
| 基线（4） | `pre_ifng` / `pre_cytolytic` / `pre_exhaustion` / `pre_antigen` | 4 个免疫签名基因集的 z 均值（治疗前真实表达） |
| 动态（4） | `d_amp` | `mean(|δ̂|)`（列表整体振幅） |
| | `d_dir` | `Σ sign(δ̂)·1[基因在签名内] / n`（方向一致性） |
| | `d_up` / `d_down` | 上调/下调基因数 |
| 协同（2） | `syn_ifng_cyto` | `pre_ifng × pre_cytolytic`（乘积，不是平方） |
| | `syn_tgfb_cyto` | `pre_tgfb × pre_cytolytic` |

### 2.4 模型与验证

- **单变量复合分（主）**：`score = mean(z_ifng, z_cytolytic, z_exhaustion, z_t_cell_inflamed)`，**等权、预注册、不拟合**——这是唯一在三个队列上稳定的形式（内部 0.827 / GSE343205 0.746 / GSE207422 0.850）。
- **多变量（次）**：`LogisticRegression(L2, C=1)` + 折内 `StandardScaler`，**留一病人（LOGO）**。
- **EPV 门禁**：`EPV = n_events / n_features`；**EPV<10 时只报复合分 + 置换 p，不报多变量 AUC**（本队列 16 人 / 4 事件 / 4 特征 → EPV=1.0 → 触发门禁）。
- **不确定性**：split-conformal，90% 区间；报覆盖率与平均区间宽。

### 2.5 实测（本队列，n=16 有 Pre 且有标签；12 MPR / 4 non-MPR）

| 指标 | 值 |
|---|---|
| 4 签名基线（LOOCV） | **0.604** |
| 基线 + 6 个 CellGemma 特征 | **0.688** |
| 仅 CellGemma 特征 | 0.250 |
| Δ（基线→全模型） | **+0.083，95% CI [−0.107, +0.333]，置换 p=0.30** |
| conformal 90% 区间 | 覆盖率 0.875、平均宽度 0.93 |

→ **未过门禁**（判据：Δ 的 CI 下界 > 0 且 p<0.05）。

### 2.6 何时不可用

- 有 Pre 的病人 < 15，或 non-MPR < 4：只能出排序，不能出概率；
- 方案与训练队列差异大（不同癌种/不同治疗线）：必须重新校准，不能直接套用；
- 需要「个体化用药建议」：本方案明确不提供。

---

## 3. 方案二：微调 decoder + 疗效模型

### 3.1 流程

```
配对数据 (Pre, Post) ─→ 伪bulk ─→ δ_true = Post − Pre
                                    ↓
   Pre + Δ̄ ─→ Source/先验 ─→ Stage-1 生成(M 条) ─→ 13 维特征 ─→ 非对称 MSE 训练 decoder
                                                                      ↓
                                                          留出病人 → r_model_only / r_resid
                                                                      ↓
                                                          接方案一的 10 维特征 → 疗效模型
```

### 3.2 训练样本构造（关键，决定成败）

对每个「配对 × 列表 × 基因」生成一行：

```
y_true = δ_g = Post_g − Pre_g
x_base = clip(Pre_g + Δ̄_g, 0)
target = y_true − x_base        （残差模式；standard 模式下 target = y_true）
feat   = [sign, rank−1(同符号内 1-based), N_up, N_down, onehot8[7]=1, x_base]
```

过滤（对齐 `cellgemma-brain` 的公开实现）：

1. 只保留 `|target| ≥ 0.05` 的基因；
2. 每侧（上/下）**cap 150**；
3. **同一基因重复出现只保留首次**（D4）。

### 3.3 超参（与论文 M.1.3 对齐）

| 项 | 值 | 论文 |
|---|---|---|
| 优化器 | Adam | Adam |
| 学习率 | 1e-3 | 1e-3 |
| batch | 256 条基因记录 | 4096 |
| 步数 | **1,000 updates** | 1 epoch（我们数据约 1,000 步） |
| 损失 | 非对称 MSE，`w = 50 if |δ̂|>|δ| else 1` | α=50 |
| 权重衰减 | 1e-4 | 未提 |
| 初始化 | 从零（`fresh`）；敏感性：官方 `k562` 热启动 | — |
| 输入 | 13 维（含 `x_base`） | 13 维 |

### 3.4 切分（防泄漏）

- **外层**：按病人留出（本队列 15 训练 / 3 留出：P12、P13、P16）；
- **内层**：训练折内再留 15% 病人做早停/诊断；
- **先验 Δ̄ 只在训练折内计算**，留出病人不参与；
- **禁止**：按细胞随机切分（同病人泄漏）、按条件随机切分（同病人泄漏）。

### 3.5 评估指标（必须并排报）

| 指标 | 定义 | 为什么必须 |
|---|---|---|
| `r_listed` | 只在「列表里出现过的基因」上算 Pearson | 避免未列出基因被填成均值带来的虚高 |
| `r_all` | 全基因 | 对照（会被先验灌满） |
| 免训练回均值 `meanrev` | 把 pred 直接设成 `clip(Pre−Δ̄,0)` | 强基线（本队列 0.7424） |
| `r_model_only` | `δ̂` vs 真实残差 | 模型自身信息量 |
| `r_resid` | `δ̂` vs `真δ − 先验` | 相对先验的增量 |
| `NR` | `(r − r_base)/(r_upper − r_base)` | 论文口径 |
| `sign_acc` | 方向命中率 | 与常数/打乱对照 |
| `overlap100` | top-100 与真值 DEG 重合率 | 检索口径 |
| `const_up` | 全部基因取 +1（常数对照） | 证明模型不是「恒答上调」 |
| 基线与零对照 | `cellline` / `mean-shift` / **`shuffled`（打乱靶基因）** / `meanrev` | 没有 shuffled 就不能证明「基因特异」 |

### 3.6 实测

**A 轨（大群，67 训练条件 / 15 留出条件，M=3）**

| 指标 | 值 |
|---|---|
| `r_listed` | 0.3960 |
| `r_prior`（留一先验） | 0.3893 |
| `NR` | +0.0098 [−0.0179, +0.0349] |
| `r_model_only` | 0.0346 |
| `r_resid` | 0.1042 [0.0147, 0.2006] |
| `sign_acc` | 0.5065 |
| `r_shuffled`（打乱靶基因） | **0.3995（高于 r_model 0.3960）** |

**B 轨（亚群，150 训练条件 / 55 留出条件，M=1）**

| 指标 | 值 |
|---|---|
| `r_listed` | 0.4158 |
| `r_prior` | 0.4159 |
| `r_shuffled` | **0.4231（高于 r_model 0.4158）** |
| `sign_acc` | 0.7161 |
| `overlap100` | 0.2387 |

**消融（A 轨，Δr_listed）**：cap 去除 −0.0080、6 epochs −0.0164、15 epochs −0.0091、k562 热启动 −0.0071 → 没有一条把 NR 推过 0。

### 3.7 什么时候不要微调（这是本方案最重要的一条）

| 数据量 | 建议 | 依据 |
|---|---|---|
| ≥10⁴ 条 (列表, 基因) 记录 + ≥200 配对条件 | 训专属 decoder | 论文每数据集量级 |
| 50–200 配对条件 | 只训末层 / 强正则 / 先验模式 | 我们 82 对时全败（r 0.088 vs 先验 0.248） |
| <50 配对条件 | **不要微调 decoder** | 公开版图 7 组微调 0 次赢 mean-shift |
| 疗效分类器 | 每药 ≥30 例才单独报 AUC | EPV≥10；AUC 的 95% CI 在 n=30 时约 ±0.2 |

---

## 4. 偏离论文清单（必须让审阅者看到）

| ID | 偏离 | 论文 | 我们 | 理由 / 影响 |
|---|---|---|---|---|
| D1 | 先验 regime | 4 种可选 | 主用 `global` | 与模型卡默认一致；已实测 `cellline`/`perturbation` 不更优 |
| D2 | 药物文本 | SMILES + 浓度带单位 | 无 SMILES（抗体）、浓度写「临床标准剂量」 | 数据缺口，不编造；已实测补 SMILES 无增益 |
| D3 | 停止条件 | 自然 EOS | `min_new_tokens=1000` | 自然停止下 42% 列表崩塌为 2–176 token（确定性，换 seed 无效） |
| D4 | 重复基因 | 未规定 | 保留首次出现 | 输出有 30% 重复行，去重后有效基因数≈真实信息 |
| D5 | 目标基因过滤 | 未规定 | `|δ|≥0.05`、每侧 cap150 | 对齐公开实现 `cellgemma-brain` |
| D6 | 前后配对 | OT | PCA 最近邻贪心 | 计算成本；实测对结论无影响 |
| D7 | 伪 bulk 深度 S | 各数据集不同（Norman 12,441） | 6,210（本队列中位） | 按队列定深 |
| D8 | 训练步数 | 1 epoch | 1,000 updates（≈1 epoch） | 保持 batch 256 时的等效步数 |
| D9 | 任务 one-hot | 7 = global 残差 | 同 | 已实测 0/1/2/7 差异 <0.02 |

---

## 5. 已知负结果（决定方案取舍的证据）

| 编号 | 实验 | 结果 | 含义 |
|---|---|---|---|
| E1 | 13 个官方 decoder 零样本 | **13/13 低于先验**（0.132–0.344 vs 0.352） | 官方 decoder 直接套用不可行 |
| E2 | 自训 decoder（82 对） | r 0.088 / 0.069，先验 0.248 | 小样本微调无效 |
| E3 | 打乱靶基因 | `r_shuffled` 0.43 > `r_model` 0.40 | 相关性来自共享结构，**不是基因特异** |
| E4 | 免训练「回均值」 | 0.742（`r_all`） | 强基线，任何模型必须越过它 |
| E5 | 外部 GSE343205（129 例） | k562 Δ −0.246、tahoe −0.082、final_a −0.219（三路显著负） | 外部队列上无增量 |
| E6 | 细胞类型单训（B 轨 vs A 轨） | 0.416 vs 0.396，但均打平先验且 shuffled 更高 | 类型拆分不解决瓶颈 |
| E7 | LoRA（脑/本队列） | 本队列 0.249 vs 先验 0.393 | 小样本 LoRA 学风格不学事实 |

---

## 6. 文件与目录约定（便于复核）

```
models/
  registry.json                     # 每个 (tumor, regimen) 指向哪个 decoder / 分类器
  decoders/<domain>/                # 域 = tumor × platform × gene_space × S × 归一化口径
  efficacy/<tumor>|<regimen>/       # 分类器系数、校准曲线、n、CI
  priors/<cohort>/mean_delta.json   # 先验 Δ̄
docs/                               # 方法与结果文档（编号 90–104）
reports/                            # 机器可读 JSON 结果
```

**降级路径**：专属 decoder → 域共享 decoder → 官方 decoder；每降一级，prompt 的先验前缀必须同步切换（`Mean Perturbation` / `Mean Cell Line` / `Mean Global`），不能混用。

---

## 7. 请审阅者回答的问题

| # | 问题 | 我们的现状 |
|---|---|---|
| 1 | 在 shuffled > model 的情况下，`r_resid` 的 CI 下界 0.0147 是否还有解释力？ | 我们判为「无」，但保留了数字 |
| 2 | 用 `min_new_tokens=1000` 强制续写，是否构成对模型行为的实质改变？ | 认为是必要的工程修复，已列为 D3 |
| 3 | cap150 + `|δ|≥0.05` 过滤是否引入选择偏差？ | 消融显示 cap 去除后 +0.008（跨 0） |
| 4 | 16 人 / 4 事件的疗效模型，除 EPV 外还有什么可接受的报告形式？ | 只报复合分 + 置换 p + conformal |
| 5 | 外部队列 AUC 0.746/0.850 与 CellGemma 无关（纯签名），是否应继续投入 CellGemma？ | 待判 |
| 6 | 「每药一个模型」在 decoder 层无药通道的前提下是否成立？ | 我们认为只有疗效分类器能按药分家 |
| 7 | 两种方案的验收判据是否过松/过严？ | NR ≥ 均值+0.05 且 ≥1.3×；ΔAUC 的 CI 下界 >0 |
| 8 | 伪 bulk k=3、S=6,210 的选择对本队列是否合理？ | 按论文量级取，未做敏感性 |

---

## 8. 复算材料

| 材料 | 位置 | 用途 |
|---|---|---|
| 论文全文（带页码） | `research/cellgemma-report.txt` | 逐条核对 M.1–M.3 |
| 方法文档 | `repro-repo/docs/90`–`98`、`101` | 方案、执行、结果、标签 |
| 机器结果 | `repro-repo/reports/{decoder_a,decoder_b_v2,route1_internal,stage2_efficacy}.json` | 所有数字 |
| 两个 notebook | `notebooks/01-*.ipynb`、`02-*.ipynb` | 端到端可执行（DEMO + 真实模式） |
| 数据字典 | `datasets/atlas-zuominglei/qc/{labels.csv,celltype_map.csv}` | 例数、标签映射 |
