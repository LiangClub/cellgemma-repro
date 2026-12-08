# 87 · Decoder 微调：定稿（按论文口径，五项决定已拍板）

> 依据：论文 M.1.3 / M.2.2（p28）+ `docs/86`（方案）+ 用户 2026-12-08 决定。
> 五项决定：**①训练行=81 条件级（论文口径）；②评估 M=10（论文一致）；③cap150 保留（论文无此规定，按工程默认，另跑无 cap 作敏感性）；④主口径 MSE α=50，Huber 仅敏感性；⑤task=7。**

## 1. 与论文逐条对齐

| 项 | 论文（p28） | 我们（定稿） | 状态 |
|---|---|---|---|
| 训练单元 | 每数据集（每细胞系）独立 decoder | 队列专属一个 | 对齐（D2） |
| 训练样本 | ground-truth 差分序列，**条件级** | **81 个条件级** | **对齐**（①） |
| 优化 | Adam, lr 1e-3, **1 epoch** | 同 | 对齐 |
| batch | 4,096 gene-level instances | 同 | 对齐 |
| 结构 | 13 维 → BN → 3×(32, ReLU) → Linear | 同 | 对齐 |
| 损失 | 非对称 MSE，α=50 | **MSE α=50（主）**；Huber 敏感性 | **对齐**（④） |
| task | 默认 7（global 残差） | **7** | **对齐**（⑤） |
| 列表长度 | 论文无 cap 规定（只在限制里提 truncated representation） | **cap 150/侧 保留**（工程默认）+ 无 cap 敏感性 | 偏离已标注（③） |
| 评估 M | 10 | **10** | **对齐**（②） |
| 定深 S | 数据集表值 | 本队列聚合伪 bulk 中位 | 偏离 D3 |
| 先验 Δ̄ | 数据集全局 | fold-local（防泄漏） | 偏离 D4 |

## 2. 训练数据（定稿）

- 条件：`(P_ID, celltype)`，Pre/Post 微伪 bulk 均值；**81 个可配对条件**（18 病人）。
- `x_pre` = 条件 Pre 微伪 bulk 的均值（log1p，S=队列中位）；`δ = mean(Post) − mean(Pre)`。
- `x_base = clip(x_pre + Δ̄_fold, 0)`（residual 模式）；`Δ̄_fold` 来自**训练折内**其它条件。
- 列表：**Track-A** = Stage-1 生成（M=1 训练用；评估用 M=10）；**Track-B** = 真值 DEG 列表（上限）。
- 行：列表内每个基因一行；cap150/侧（主）；`|δ|≥0.05` 不做硬过滤（论文无），仅作敏感性。

## 3. 训练（定稿命令）

```bash
# 0) 数据（已有）：datasets/atlas-zuominglei/pseudobulk/micro_pairs.npz（3,011 对）
# 1) Track-A 列表（M=1，已存在：datasets/atlas-zuominglei/gen_micro，2,891 条）
# 2) 训练
python code/scripts/train_decoder.py \
  --pairs datasets/atlas-zuominglei/pairs/micro_pairs.npz \
  --gen-dir datasets/atlas-zuominglei/gen_micro \
  --init model/decoders/k562/model.safetensors \
  --epochs 1 --lr 1e-3 --batch 4096 --alpha 50 \
  --cap 150 --split-by patient --holdout-patients P12,P13,P16 \
  --out model/decoders_local/zuominglei_final --provenance
# 3) 敏感性（依次）：--cap 0；--loss huber；--min-delta 0.05
```

## 4. 评估（定稿）

- **M=10**：对 15 个留出条件（P12/P13/P16 × Bcell/Myeloid/Tcell/…）用 decoder 重采样 10 条列表 → 逐条解码 → 取平均 δ̂。
- 指标：`r_listed`（主）、`r_all`、`NR`、`sign_acc`、`overlap100`；配对 bootstrap 1,000 次。
- 并列基线：mean-shift、先验（cellline/global）、频率（drug-blind）、打乱、恒 up。
- 闸门：G1–G5（见 `docs/86` §6.4），只写 PASS / NOT SHOWN。

## 5. 产物（provenance 必带）

```
model/decoders_local/zuominglei_final/
├─ model.safetensors           # 2,619 参数
├─ config.json                 # input_dim 13, hidden [32,32,32]
├─ baseline.npz                # fold-local Δ̄ + 队列 S
└─ provenance.json             # 抄 op3：train_source/loss/overpredict/min_abs/cap/n_rows/n_conditions/seed/revision
```

## 6. 预期与判定

- 主口径（Track-A + cap150 + MSE）目标：G1 `r_model > r_prior`；若 NOT SHOWN，用 Track-B 报 **G5 列表质量代价**（oracle 0.907 vs A 轨 ~0.1）。
- 全部完成后写 `docs/89-decoder-results.md`，把 G1–G5 判定表、四条敏感性、provenance 一起入库。

## 7. 训练量对齐（2026-12-08 补，回答「40,000 行是不是太少」）

### 7.1 论文给的是什么

论文只规定「**1 epoch、batch = 4,096 gene-level instances**」，**没有给任何数据集的 decoder 训练行数**。所以「1 epoch」在不同数据集上对应的更新步数完全不同：步数 = 行数 / 4,096。

按 Table M.4 的 DEG 阈值与数据集规模反推（条件数 × 每条件 DEG 数，量级估计）：

| 数据集 | 条件数（量级） | 每条件 DEG（阈值） | gene instances | @4,096 的更新数 |
|---|---:|---|---:|---:|
| Norman CRISPRa | ~100 | 数百（≥4.2） | 2–5 万 | **5–12 步** |
| Nadig & Replogle K562 | ~2,000（每细胞系） | 数百（≥3.7） | 40–80 万 | 100–200 步 |
| Tahoe-100M | ~1,000 药物×50 系 | 数百（≥4.2） | 数十万–百万 | 100+ 步 |
| **我们（列为 81 条件）** | **81** | **~500（列出的）** | **≈4 万** | **≈10 步** |

结论：**论文的 Norman decoder 量级与我们几乎相同（几万行、约 10 步）**；K562/Tahoe 才是十万级。

### 7.2 第三方给的是什么

| 来源 | 训练对象 | 样本量 | 更新数 |
|---|---|---|---|
| cellgemma-brain | decoder | 1,000 × 256 = **256,000 行** | 1,000 步 |
| op3-checkpoints | decoder（真值列表） | **183,546 行** / 781 strata | 未报（batch 未知） |
| anndata-cellgemma | decoder（分组 K 折） | 未报 | 未报 |
| 我们（当前） | decoder | **≈40,000 行** | **≈10 步**（batch 4,096） |

即：**我们比第三方少 4–6 倍实例、少约 100 倍更新**。

### 7.3 三个「不是问题」与一个「是问题」

- **不是问题**：参数量（2,619 个参数，4 万行 = 每参数 15 个样本，不算欠拟合）；结构；优化器。
- **不是问题**：1 epoch 本身——论文就是 1 epoch，Norman 也只有 10 步左右。
- **不是问题**：行数少 → 训练 1 分钟，可以反复重采样、做敏感性。
- **是问题**：**条件多样性只有 81 个**（brain 781 strata、op3 781 strata、K562 约 2,000 条件）。decoder 要学「不同基因在不同背景下如何被压缩」，需要的是**不同条件**，不是同一条件多几行。

### 7.4 定稿的处置（写进主表）

1. **主口径保持论文式 1 epoch（≈10 步）**，但在报表里**同时写 instances 与 updates**，不只写 epoch —— 避免「看起来只训了 1 轮」的误解。
2. **加一列「实例对齐」敏感性**：`--epochs 6`（≈6 万行 / 60 步）与 `--epochs 15`（≈15 万行 / 150 步，接近 brain 的 256k 与 op3 的 183k），观察 val/留出是否随实例数上升；若上升，则主口径改为「按实例数定 epoch」，并在文档里注明这是**对论文 1 epoch 的显式偏离**。
3. **不加条件**（不可得）：81 是「18 病人 × 可配对细胞类型」的物理上限；把 pair 级（2,891 对）当条件只增加噪声（已实测条件级 r 0.08 vs pair 级不稳定）。
4. **不做**：靠无 cap 把行数从 4 万拉到 4.1 万（无意义）；靠 M=3 列表拉 3 倍（列表质量未提升，只增加重复）。
