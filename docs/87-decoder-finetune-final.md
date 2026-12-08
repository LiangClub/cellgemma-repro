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
