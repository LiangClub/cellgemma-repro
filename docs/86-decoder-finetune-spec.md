# 86 · Decoder 微调方案（官方论文为主，第三方为辅）

> 范围：**只训 Stage-2 ExpressionDecoder**；Stage-1 冻结（`docs/85` 顶部口径）。
> 原则：**以论文 M.1.3 / M.2.2 为第一依据**；第三方只在「论文未写、且我们能证明必要」时作为补丁，并单列标注。
> 数据：zuominglei 队列，18 配对病人 → 81 个（P_ID × celltype）配对条件；36,129 基因 → 映射到官方 18,238（k562 表）。

---

## 0. 一句话

用论文的超参数（1 epoch、Adam 1e-3、batch 4,096 gene-level、α=50、13 维 + BN + 3×32）训练一个**队列专属 decoder**；训练目标用「模型生成的 Stage-1 列表 + 真实微伪 bulk 的 δ」；评估用**外层留出病人**，并列 mean-shift / 先验 / 频率 / 打乱四条基线；只有「留出 r > 先验 r」且过闸门才算成功。

---

## 1. 官方协议（原文逐条）

| 项 | 论文原文 | 位置 |
|---|---|---|
| 粒度 | 「a separate reconstruction decoder is trained independently for each dataset (and for each cell line within … Nadig & Replogle)」 | p28 |
| 步数/优化器 | 「optimized over ground-truth differential gene sequences for **1 epoch** using **Adam**, lr **10⁻³**, mini-batch **4,096 gene-level instances**」 | p28 |
| 输入 | 「concatenates scalar reference baseline expression x_base,g with f_g to form a **13-dimensional** input [f_g, x_base,g]」 | p28 |
| 结构 | 「1D Batch Normalization … three FC hidden layers of **32 units** with ReLU … linear output」 | p28 |
| 有界化 | 式 **M.9**：`δ̂ = δ̃ (δ̃>0)`；`δ̂=(x_base+ε)(exp(δ̃/(x_base+ε))−1) (δ̃≤0)`，ε=10⁻⁶ | p28 |
| 损失 | 式 **M.10**：`L = (1/G)Σ w_g(δ̂−δ)²`，`w_g = 50 (|δ̂|>|δ|)` 否则 1；「α=50 is the overprediction penalty」 | p28 |
| 目标 | `δ_res,g = y_pert,g − x_base,g`；**未列基因 δ̂=0**；全 G=19,881 基因组装 `ŷ=x_base+δ̂` | p28 |
| 训练列表 | 「trained and evaluated directly on **ground-truth residual response sequences** paired with their original numerical expression values」（Holdout Reconstruction Evaluation） | p28 |
| 定深 | 每数据集专属 S（Table M.4） | M.2.2 |

**推论**：论文 decoder 的「训练列表」是**真值 DEG 序列**，不是模型生成；模型生成列表只在端到端推理时使用。这决定了我们必须做**双轨训练**（见 §3）。

---

## 2. 我们的数据映射

### 2.1 单元与样本
- 条件 = `(P_ID, celltype)`，Pre/Post 各一份微伪 bulk（k=3，PCA50 balanced k-means，簇内 counts 求和 → 定深 S → log1p）。
- **S**：论文是每数据集中位；我们取**本队列聚合伪 bulk 库大小的中位**（T0 实测；敏感性用 10,000，见 `docs/80` §1.1）。
- 基因空间：官方 **18,238**（k562 表）；36,129 → 18,238 用大小写+别名映射。

### 2.2 行（gene-level instance）
- 每个条件产出若干行：一行 = 一个**出现在列表里的基因**（未列基因不进训练，符合论文「未列 δ=0」）。
- 行数估算：81 条件 × 平均 ~500 列基因 ≈ **4×10⁴ 行**；若用 2,891 对 micro-pair 列表则 ≈ **5.4×10⁵ 行**（`docs/82` 实测口径）。

### 2.3 13 维（逐位，字节级对齐官方）
| idx | 含义 | 取值 |
|---|---|---|
| 0 | `is_up` | 1 = `+GENE`，0 = `−GENE` |
| 1 | `rank` | **同符号内 1-based** 名次（论文 f_g 的 rank；不是全局名次） |
| 2 | `N_up` | 该列表 `+` 基因总数 |
| 3 | `N_down` | 该列表 `−` 基因总数 |
| 4–11 | `task_onehot` | 我们用 **task=7**（global 残差位；论文默认） |
| 12 | `x_base` | `clip(x_pre + Δ̄, 0)`（residual 模式）；`x_pre` 为微伪 bulk log1p |

### 2.4 目标
- `δ = true_post − x_base`（log1p 空间）；未列基因 δ 不参与 loss（只对行计算，天然等价于 δ̂=0）。

---

## 3. 与官方的四处必要偏离（每处给出理由）

| # | 偏离 | 论文 | 我们 | 理由 | 默认 |
|---|---|---|---|---|---|
| D1 | 训练列表来源 | 真值 DEG 序列 | **双轨**：Track-A 模型生成列表（部署口径）；Track-B 真值列表（上限口径） | 论文的 decoder 用于「给定模型输出」时，列表是模型生成的；只训真值会在部署时分布不匹配 | 两轨都跑，报「A/B 差值」= 列表质量代价 |
| D2 | 数据集 | 每数据集一个 | 每队列（zuominglei）一个 | 我们只有一个队列 | 固定 |
| D3 | `S` | 每数据集中位 | 本队列聚合伪 bulk 中位 | 论文未给临床队列值 | 主口径；敏感性 10,000 |
| D4 | 先验 Δ̄ | 数据集内 mean_delta_global | **训练折内**的 Δ̄（fold-local，避免泄漏） | 我们只有 18 病人，全局 Δ̄ 会泄漏留出 | fold-local |

---

## 4. 第三方补丁（论文没写、但值得开）

| # | 补丁 | 来源 | 作用 | 默认 | 备注 |
|---|---|---|---|---|---|
| P1 | **k562 初始化** | `priyamthakar55/cellgemma-op3-checkpoints`（12-04） | 小数据下比 fresh init 稳 | **开** | 我们的实测：fresh −0.02 → k562-init +0.07（留出） |
| P2 | 目标过滤 `|δ|≥0.05` + 每侧 cap 150–256 | `cellgemma-brain`（12-03） | 去掉噪声基因、控制列表长度 | **开（cap 150）** | 对齐 brain 的 `residual_reply_genes`；cap 需在 T0 确认 |
| P3 | Huber（δ=1.0）替代 MSE | 业界常规 | 抗离群 | **敏感性**（默认仍 MSE α=50） | 论文明确 MSE+α=50，Huber 只作为对照 |
| P4 | provenance JSON | op3 | 可复现 | **开** | 抄其字段：`decoder_train_source / loss / overpredict_weight / min_abs_res / max_target_genes / n_train_strata / n_gene_instances / mean_source / revision` |
| P5 | 并排基线（频率 / Tanimoto / mean-shift / 打乱） | `Dgalaxy`（12-05） | 防止「赢零样本但输朴素基线」 | **开** | 报表必须并列 |

> 未采纳：Stage-1 LoRA/QLoRA（见 `docs/85`）、Wiener 收缩（我们复现为负）、PAVA 单调化（+0.013，规则外）、`N_up/N_down` 用训练统计（我们实测无差）。

---

## 5. 训练配方（可直接执行）

```python
# 官方超参 + 我们的一处偏离（fold-local Δ̄）
model = Decoder(input_dim=13, hidden=[32,32,32])      # BN1d(13) + 3×(Linear+ReLU) + Linear
opt   = Adam(lr=1e-3)                                  # 论文
loss  = w_g * (δ̂ - δ)^2 ;  w_g = 50 if |δ̂|>|δ| else 1  # 论文 M.10
batch = 4096 gene-level instances                      # 论文
epochs = 1                                             # 论文（4×10⁴ 行 → ~10 步；5.4×10⁵ 行 → ~132 步）
```

- **数据管线**：`build → gen（Track-A）或 真值（Track-B）→ pairs.npz → train_decoder.py`。
- **资源**：CPU 即可（2,619 参数）；5.4×10⁵ 行 × 1 epoch ≈ 3 分钟（`docs/82` 实测）。
- **随机性**：seed=0；初始化 k562（P1）；BN 用训练统计。
- **保存**：`model.safetensors + config.json（input_dim 13, hidden [32,32,32]）+ baseline.npz（fold-local Δ̄）+ provenance.json`。

---

## 6. 评估协议

### 6.1 切分（冻结，不可改）
- 外层留出：**P12、P13、P16**（3/18 病人）；
- 内层：其余 15 病人 5 折（按病人）；
- 禁止：按细胞随机切分。

### 6.2 指标（条件级，δ 空间）
| 指标 | 定义 | 用途 |
|---|---|---|
| `r_listed` | 列表基因上 `δ̂` vs `δ` 的 Pearson | 主指标（与论文 Pearson Δ 同族） |
| `r_all` | 18,238 全基因 `Δ̂` vs `Δ`（未列 δ=0） | 部署口径 |
| `NR` | `(r_model − r_ms)/(r_upper − r_ms)` | 论文主指标 |
| `sign_acc` | 列表内符号正确率 | 方向 |
| `overlap100` | top-100 \|δ̂\| 与 top-100 \|δ\| 重叠 | 排序 |
| `CI` | 配对 bootstrap（1,000 次） | 显著性 |

### 6.3 并列基线（报表强制并列）
1. **mean-shift**（Δ̄_global）；
2. **先验**（cellline/global，零模型）；
3. **频率基线**（drug-blind：同细胞类型最常出现的基因）；
4. **打乱**（pred_t vs true_s，检验是否只是结构）；
5. **恒 up 常数**（measure 里的金标准对照）。

### 6.4 闸门（预注册，写死）
| 编号 | 判据 | 判定 |
|---|---|---|
| G1 | `r_listed(Track-A) > r_prior` 且配对 bootstrap 下界 > 0 | PASS / NOT SHOWN |
| G2 | `r_listed(Track-A) − r_shuffled ≥ +0.05` | PASS / NOT SHOWN |
| G3 | `NR(Track-A) ≥ mean-shift + 0.05` | PASS / NOT SHOWN |
| G4 | `sign_acc ≥ 0.60`（并列打乱 0.50） | PASS / NOT SHOWN |
| G5 | Track-B − Track-A ≥ 0.10 | 列表质量代价可量化 |

**结论只允许 PASS / NOT SHOWN**；不写「趋势」「接近显著」。

---

## 7. 复跑命令

```bash
# 0) 环境：212 容器 cellgemma（/work）
# 1) 微伪 bulk（已存在：datasets/atlas-zuominglei/pseudobulk/micro_pairs.npz）
# 2) 训练 Track-A（模型生成列表）
python code/scripts/train_decoder.py \
  --pairs datasets/atlas-zuominglei/pairs/micro_pairs.npz \
  --gen-dir  datasets/atlas-zuominglei/gen_micro \
  --init    model/decoders/k562/model.safetensors \
  --epochs 1 --lr 1e-3 --batch 4096 --alpha 50 \
  --min-delta 0.05 --cap 150 --split-by patient \
  --holdout-patients P12,P13,P16 \
  --out model/decoders_local/zuominglei_a --provenance
# 3) 评估
python code/scripts/pipeline/eval_custom.py --decoder model/decoders_local/zuominglei_a \
  --patients P12,P13,P16 --baselines mean_shift,prior,shuffle
```

---

## 8. 未决项与默认（拍板表）

| # | 未决 | 默认 | 备选 |
|---|---|---|---|
| U1 | 训练行用「81 条件级」还是「2,891 pair 级」 | **条件级为主，pair 级为敏感性** | pair 级噪声大（每对 3 细胞） |
| U2 | Track-A 列表用 M=1 还是 M=3 平均 | M=1（budget）；M=3 为敏感性 | M=3 方差小但 GPU 3× |
| U3 | 是否用 `cap 150` | 是 | 无 cap（论文未限） |
| U4 | 是否 Huber | 否（MSE α=50） | Huber 作敏感性 |
| U5 | `task` 用 7 还是 0 | **7**（论文默认） | 0/2（我们实测差异 ≤0.02） |

---

## 9. 结论先行

- 这套方案里**没有任何一项是「创新」**：13 维、BN、3×32、α=50、1 epoch 全部来自论文；只有 D1（双轨列表）、D4（fold-local Δ̄）、P1/P2（初始化与过滤）是必要的工程适配，且都已标注。
- 成功标准不是「比论文高」，而是**G1–G4 四条闸门**；按我们现有数据（82/81 对），最可能的结果是 G1–G3 NOT SHOWN、G4 边缘——这与 brain/Dgalaxy 一致，属于可交代的诚实结果。
