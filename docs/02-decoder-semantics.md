# 02 · ExpressionDecoder 的正确语义（含官方实现的双 BN 缺陷）

核验对象：`google/cellgemma-e4b` 的 `decoders/<dataset>/model.safetensors`（13 个，每个 11.82 KB）+ 论文附录 M.1.3 与式 (M.9)。
复现脚本：`code/cellgemma_qa/decoder.py`，断言：`code/tests/test_decoder_semantics.py`（8 条，全绿）。

## 1. 结构（13 个数据集完全一致）

```
bn0            BatchNorm1d(13)      # 真实存在的那个 BN
mlp.0          BatchNorm1d(13)      # ⚠ 与 bn0 是同一个 BN（五张量逐元素相同）
mlp.1  Linear(13 → 32)
mlp.3  Linear(32 → 32)
mlp.5  Linear(32 → 32)
mlp.7  Linear(32 → 1)
```

`config.json`：`{"input_dim": 12, "hidden_dims": [32, 32, 32]}`（12 维特征 + 1 维 `x_base` = 13）。

参数总量约 2.5k，13 个 decoder 合计 < 160 KB —— 「换 decoder 比换模型便宜两个数量级」。

## 2. 缺陷：双 BatchNorm

**证据**：`bn0.num_batches_tracked == mlp.0.num_batches_tracked == 23489`，且 `weight/bias/running_mean/running_var` 五个张量逐元素相等（13 个数据集都一样）。
**后果**：参考实现按 module 顺序前向，`[f_g, x_base]` 连过两次 BN → rank（量级 10³）被压到 **~9.1e-6**，N_up/N_down 压到 3.0e-6/6.0e-6 → δ 与基因几乎无关：
- 同一 sign 内 δ 近似常数（up ≈ +1.247，down ≈ +1.936）；
- rank 从 1 扫到 2,000，极差只有 **0.0002**。

**修复**（`decoder.py::_forward_raw`）：
1. 输入升 FP32；
2. 第一个 BatchNorm 用 `bn0` 原地算；
3. 其后 traversing linear 链时，**跳过紧跟在 linear 之后、名字同前缀、形状相同的第二个 BN**。

**验收**：
- 与按论文 (M.1.3) 直接写的前向逐元素差 **3.3e-07**；
- 跨细胞替代 PearsonΔ：**−0.96 → +0.30**（K=500；K=200/1000 为 +0.23/+0.32）；
- rank 灵敏度：6e-5 → **9.8e-2**（≈1,630×）。

## 3. 特征布局（由 bn0 的 running stats 反推，已被 13 个数据集交叉验证）

```
x = [sign, rank, N_up, N_down, task_onehot(8), x_base]     # 13 维
```

| 位 | 语义 | 证据（k562） |
|---|---|---|
| 0 | `sign` ∈ **{0, 1}**（1 = 上调） | mean 0.621、var 0.24 —— 只有 Bernoulli(0.5) 才有 var≈0.25；若用 ±1 则 var 应为 0.69 |
| 1 | `rank`，**0-based**、方向内排名 | mean 489.3 / var 194,280（≈1,000 条列表的一半） |
| 2 | `N_up` 原始计数 | mean 1,021.9 / var 353,207 |
| 3 | `N_down` 原始计数 | mean 624.7 / var 187,957 |
| 4–11 | `task_onehot`（8 维） | 实际只用到 **{0,1,2,7}**；`d3` 仅 tisch、`d6` 仅 norman(0.068)/emeraldbay(0.080)；`d4/d5` 全数据集恒 0（从未训练） |
| 12 | `x_base`（该基因的基线表达，**log1p 空间**） | k562 0.773 / l1000 7.725 / tahoe 0.220 / norman 0.894 |

**注意**：`rank` 用 **0-based**（list 里第一个基因 rank=0）；`encode()` 对传入的 1-based rank 做 −1。

## 4. 输出公式（论文 M.9，逐字实现）

```
ctrl_safe = x_base − sign(raw) · ε          # ε = 1e-6，保证分母非负
δ̂ = raw                                      if raw > 0
   = ctrl_safe · (exp(raw / ctrl_safe) − 1)   if raw ≤ 0
δ̂ += ε
y = max(0, x_base + δ̂)
```

- 官方实现里没有 `exp` 的输入钳制，只有 `clamp(raw, max=88)` 防止 e^88 溢出；本仓库实现逐字对齐（对 raw 做 ±1e9 极端输入也稳定）。
- `δ` 作用在 **log1p 表达值本身**，不是标准化后的 z-score：重建后每细胞 `expm1(y)` 的总和恒为 12,142（= 目标 library depth），可用来做单位自检。

## 5. 覆盖语义

- 同一个基因在列表里出现多次时，**后出现者覆盖先出现者**（不是累加）。
- 未出现在列表里的基因 δ = 0，输出保持 baseline。
- `reconstruct(items, gene_index, x_base, task_index, rank_scope="sign")` 返回 `(delta, y_pred, n_genes, dropped)`；`dropped` 记录不在词表里的基因。

## 6. task one-hot 的映射（置信度分级）

| 索引 | 先验来源 | 置信度 |
|---|---|---|
| 7 | `mean_delta_global.json`（数据集全局均值） | **高** —— 官方唯一使用、bn0 统计显著 |
| 0 | unconditioned / 无先验 | 中 |
| 1 | perturbation 均值 | 低 |
| 2 | cell line 均值 | 低 |
| 3 | tisch 专用 | 中（仅 tisch 有非零统计） |
| 6 | norman / emeraldbay 专用 | 中（统计非零但很小） |
| 4、5 | 未训练 | 高（全数据集恒 0） |

**别踩的坑**：4 号索引在早前的猜测映射下会让 δ 爆到 **+741**（数值爆炸），因为它从未被训练。用 7 号（global）最安全。

## 7. 已知未解

- 任务 0/1/2 与论文四种先验 regime 的一一映射仍未 100% 确认（需要官方推理脚本或大量对照实验）。
- 13 个 decoder 是否共享 BN 统计、是否应按数据集重训（G4 的活）。
