# 第三方微调实现对比（Stage-2 MLP）

> v1.0 · 2026-12-08 · 只读代码做对比，不跑实验。
> 对象：官方（论文 M.1.3）、`raphaelhauser/cellgemma-brain`（09_fit_decoders_and_ridge.py）、`LEEGIYEONG/anndata-cellgemma`（calibrate.py / decoder.py）、`Dhinakarg/cellgemma-pbmc-native-k200`（Stage-1 QLoRA，仅作旁证）、我们现有 `train_decoder.py`、用户提供的 `finetune_mlp.py`。

---

## 1. 一张表看完

| 维度 | 官方（论文） | brain | anndata-cellgemma | 我们（现） | 用户配方 |
|---|---|---|---|---|---|
| 特征维度 | 13（sign, rank, N_up, N_down, task8, x_base） | 同官方 | **12 + baseline 单独输入**（=13） | 13 | **8**（去 N_up/N_down/task） |
| 结构 | `BatchNorm1d(13)` + 3×(Linear+ReLU,32) + Linear | **官方 decoder + BN 重置**（不是从零） | `BatchNorm1d(13)` + 3×32（从零） | 同官方 | Linear+**LayerNorm**+ReLU ×3 |
| x_base | `max(0, x_ctrl+Δ̄)` | 同官方（`base` 逐行传入） | `max(0, ctrl+mean_delta)` | 同官方 | **训练折 cmean**（去个体化） |
| 目标 | `y − x_base` | 同官方 | 同官方 | 同官方 | **`Δ − Δ̄_ct`** |
| 损失 | 非对称 MSE，**α=50** | **HuberLoss δ=0.1** | **纯 MSE** | 非对称 MSE α=50 | 加权 MSE α=10 + cosine |
| 优化器 | Adam 1e-3 | **AdamW 1e-3, wd 1e-4** | **AdamW 5e-3, wd 1e-4** | Adam 1e-3 | AdamW 1e-3, wd 1e-4 |
| 步数 | **1 epoch**，batch 4096 | **1,000 updates × 256** | **40 epochs**，batch 128 | 1 epoch（≈10 步）或 --updates 1000×256 | 30 epochs，batch 16 |
| 训练样本 | 每数据集 ≥10⁴ 条件 | 交叉拟合列表 + 每数据集 1,536 条 | 按扰动分组 K 折（默认 3） | 同病人自生成 | 患者×亚群 |
| 列表来源 | 模型自生成（同数据集） | **交叉拟合**：生成用 inner held-out 半区 | 模型自生成 | 模型自生成 | 模型自生成 |
| 目标过滤 | 无显式阈值（DEG 由数据集定义） | **FDR<0.05、\|r\|≥0.05、每侧 cap150** | 无（全基因） | cap150/min-delta 0.05（可选） | 无 |
| 验证切分 | 数据集级留出 | **外层 accession 留出 + 内层 2 折** | **扰动分组 K 折** | 病人留出（P12/13/16） | 病人 5 折 |
| 评测 | 条件级 PearsonΔ、NR | Spearman/Pearson/sign_acc/置换 z | Pearson/Spearman/top-20 符号 | r_model/r_prior/r_shuffled | r_model vs r_prior |
| 结果 | 论文 NR 0.45–0.49（未能复现） | **无变体赢 mean-shift；正确/打乱同分** | dry-run 0.366→0.529；4 扰动时过拟合 0.366→0.300 | 留出 0.02–0.12，均 < 先验 0.29–0.45 | 未跑 |

---

## 2. 逐个实现的优劣

### 2.1 官方（论文 M.1.3）

**优**：唯一权威口径；参数极少（2,619）、训练极快（1 epoch）；非对称 α=50 明确表达「宁低估不高估」。

**劣**：①每数据集 ≥10⁴ 条件，我们用 82–333，差两个数量级；②1 epoch 在我们 4 万行上只有 ~10 步，明显训练不足；③无泄漏防护（它假设数据量大到不怕）；④论文数字（NR 0.45–0.49）至今无人复现。

### 2.2 brain（最值得抄）

**优**（四条硬货）：
1. **不是从零训**——`dec = k562_decoder(assets)` 然后用 `dec.bn0.reset_running_stats()`，等于「官方预训练权重 + 新数据分布」；
2. **HuberLoss δ=0.1** 替代非对称 MSE：对大幅离群更稳（我们列表里 ±5 的假信号不少）；
3. **1,000 updates × 256**：明确对齐「步数」而不是 epoch；
4. **交叉拟合**：decoder 训练用的列表，由「inner held-out 半区」的模型生成，外区目标被 purge——这是唯一从机制上防「列表偷看答案」的做法；
5. 目标过滤 `FDR<0.05 & |r|≥0.05 & cap150`——把「噪声基因」挡在训练集外。

**劣**：①24 个人脑 cohort、Slurm ≥80 GB，规模我们够不到；②仍然失败（64 条判据失败 30），说明这些改进不足以翻盘；③Huber 对「符号」不敏感，方向错不额外罚。

### 2.3 anndata-cellgemma（工程最完整）

**优**：①**perturbation-grouped K 折**（`GroupKFold` 按扰动分组），防「同一扰动的不同细胞跨折」；②12+baseline 的接口把 x_base 显式化，便于换先验；③评测三件套（Pearson/Spearman/top-20 符号）；④代码可读、有 fixture 与测试。

**劣**：①**纯 MSE**——失去官方「高估重罚」的性质；②lr **5e-3** 偏高、40 epochs 在 82 条件上必然过拟合（作者自己也报了 0.366→0.300）；③从零训，没有用官方 k562 权重；④没有交叉拟合。

### 2.4 Dgalaxy（Stage-1 QLoRA，旁证）

**优**：4-bit + LoRA r16/α32 在 2×T4 上 165 步可跑完；给了「top-100 重叠 3.7%→30%」这种可比的数字。

**劣**：结果输频率基线（35.7%）；符号 60.1% ≈ 基线 59.8%；说明 Stage-1 微调在中等数据量上不产生药物特异性。

### 2.5 我们现有 `train_decoder.py`

**优**：与官方 13 维、α=50、x_base 口径完全一致；已有 `--updates`、`--cap`、`--min-delta`、`--holdout-patients`；CPU 28 s/1,000 步。

**劣**：①默认 1 epoch（≈10 步），等于没训；②同病人自生成列表（无交叉拟合）；③无 Huber 选项；④评测只有 r_model/r_prior，缺 r_shuffled/r_meanrev/β。

### 2.6 用户配方 `finetune_mlp.py`

**优**：工程细节完整（保存 baseline、打印 r_model vs r_prior）；8 维特征在「没有 N_up/N_down」时更抗噪；cosine 项对方向有约束。

**劣**（详见 `docs/81` §3）：LayerNorm 改结构、目标减 Δ̄_ct 引入 β·x 假阳性、输入去个体化杀信号、α=10 偏轻、无打乱/回均值对照。

---

## 3. 结论：取谁的长

| 采纳 | 来自 | 理由 |
|---|---|---|
| **从 k562 官方 decoder 初始化 + BN 重置** | brain | 小样本下唯一现实的「预训练」，我们 5 折各训一次也不会崩 |
| **HuberLoss（δ=0.1）作为主损失备选** | brain | 比 α=50 的 MSE 更抗离群；两者各跑一组对比 |
| **1,000 updates × batch 256** | brain | 步数对齐，替代 1 epoch |
| **交叉拟合（inner held-out 生成）** | brain | 唯一机制级的防泄漏；我们已有 5 折，可复用 |
| **目标过滤 FDR<0.05 / \|r\|≥0.05 / cap150** | brain | 降噪，行数 4.3 万→1.25 万，训练更快 |
| **扰动/病人分组 K 折** | anndata | 我们已按病人分组，保留 |
| **三件套评测（Pearson/Spearman/top-20 符号）** | anndata | 补上我们缺的排序指标 |
| **13 维 + BatchNorm + 精确残差式** | 官方 | 保持可对标 |
| **五列对照（model/prior/shuffled/meanrev/β）** | 我们 | 防自欺的底线 |

**不采纳**：LayerNorm 架构、目标减 Δ̄_ct、输入去个体化、cosine 损失、纯 MSE、lr 5e-3。

---

## 4. 最终方案（三方合流）

```text
数据：微伪 bulk k=3、定深 = 伪 bulk 中位、18,238 基因
列表：Stage-1 冻结生成，min_new_tokens=512、M=3，交叉拟合（inner held-out 生成）
目标：y = x_post − clip(x_pre + Δ̄)，过滤 |y|≥0.05、每侧 cap150
特征：13 维（官方顺序，rank 为同符号 1-based 整数，task=7）
结构：BatchNorm1d(13) + 3×(32) + 1，权重初始化自 model/decoders/k562，BN 重置
损失：主 = HuberLoss(δ=0.1)；对照 = 非对称 MSE α=50
优化：AdamW lr 1e-3、wd 1e-4、1,000 updates × batch 256
切分：外层 P12/P13/P16；内层 5 折（病人分组）；折内重算 cmean/Δ̄/β
评测：r_model / r_prior / r_shuffled / r_meanrev / β·x（五列）+ Spearman + top-20 符号
判据：r_model − r_prior ≥ +0.05 且 CI 下界 >0；同时 > r_shuffled 与 r_meanrev
```

---

## 5. 与公开结果的可比性

| 公开结果 | 我们的对照点 |
|---|---|
| brain：无变体赢 mean-shift | 若我们赢不了，与 brain 一致（可解释） |
| anndata：dry-run 0.366→0.529（合成数据） | 我们只信「真数据 + 留出病人」 |
| Dgalaxy：top-100 3.7%→30% 但输基线 | 我们报 overlap100 与 prior 的 overlap |
| 论文 NR 0.49/0.45 | 我们报 NR，并明确「未复现」 |

---

## 6. 下一步

1. 按 §4 改 `train_decoder.py`：加 `--init-k562`、`--loss huber|asym`、`--crossfit`；
2. 先跑「主口径 Huber + k562 初始化 + 1,000 updates」一组，5 折；
3. 再跑「官方口径（asym α=50，从零，1 epoch）」作对照；
4. 两组都出五列指标，按 §4 判据判定。
