# MLP 微调详细设计（Stage-2 ExpressionDecoder）

> v1.0 · 2026-12-08 · 只写设计，不运行。配套：`docs/80`（输入输出）、`docs/81`（评审与定稿）。
> 目标读者：实现者。读完应能不问任何问题把代码写出来。
> 定深 S：**伪 bulk 中位**（用户确认）。

---

## 1. 训练样本：一个 (条件, 基因) 就是一个训练行

### 1.1 条件（condition）怎么来

```
病人 × 细胞类型 × 时间点(Pre/Post)  →  一个条件
每个条件 → 若干「微伪 bulk」（k=3，簇内求和，定深 S，log1p）
```

我们队列的实际规模（已确认过）：

| 项 | 值 |
|---|---|
| 有 Pre+Post 的病人 | 18（P01,P03–P06,P08–P20） |
| 细胞类型（大群） | 5（Tcell/Myeloid/Epithelial/Bcell/Stromal） |
| 条件数（病人×细胞类型） | 82（celltype 级）/ 333（Anno 亚群级） |
| 每条件微伪 bulk 数 | ≤40（论文上限），我们实际 3–40 |
| 基因数 | 18,238 |

### 1.2 训练行怎么产生

对每个条件 c、每个微伪 bulk i、每个基因 g：

```
特征向量 φ(c,i,g) ∈ R^13
目标      y(c,i,g) ∈ R
```

**不是**一个条件一行，而是「一个条件的每个基因一行」。所以：

```
行数 ≈ Σ_conditions (#pseudobulk × 18,238)
      ≈ 3,000 个伪 bulk × 18,238 ≈ 5.5×10⁷ 行（如果全部基因都算）
```

我们只保留**有信号的基因**（见 §3.2），实测约 **5.4×10⁵ 行**（53 万），这就是 `train_decoder.py` 打印的 `rows`。

### 1.3 一个具体例子（条件 P12__Tcell，第 0 个微伪 bulk）

Stage-1 列表（截取）：

```
+SPP1 -GZMB +CD74 -MALAT1 +CTLA4 …
```

解析成 `(gene, sign, rank)`：`SPP1:(+,1) GZMB:(−,1) CD74:(+,2) MALAT1:(−,2) CTLA4:(+,3) …`

对 18,238 个基因中的 3 个：

| gene | 在列表里？ | sign | rank | N_up | N_down | x_pre | Δ̄ | x_base | y=δ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| SPP1 | 是 | +1 | 1 | 268 | 251 | 2.10 | 0.35 | 2.45 | +0.42 |
| GZMB | 是 | −1 | 1 | 268 | 251 | 1.84 | −0.12 | 1.72 | −0.09 |
| MALAT1 | **否** | **0** | **0** | 268 | 251 | 4.02 | 0.01 | 4.03 | **0（不训练）** |

`x_base = clip(x_pre + Δ̄, 0, None)`；`y = x_post − x_base`。

未列基因的 `y` 恒为 0，**不进训练集**（否则模型只学「预测 0」）。

---

## 2. 特征向量：13 维逐位定义

顺序与官方一致（`batchnorm` 的 13 个通道）：

| 位 | 名称 | 公式 | 取值/范围 | 备注 |
|---|---|---|---|---|
| 0 | `is_up` | 列表内 `+` → 1，`−` → 0 | {0,1} | 未列基因见 §2.2 |
| 1 | `rank` | **同符号内 1-based 名次** | 1…N_up（或 N_down） | 官方是整数；不要倒数 |
| 2 | `N_up` | 该列表 `+` 基因总数 | 整数 | 例：268 |
| 3 | `N_down` | 该列表 `−` 基因总数 | 整数 | 例：251 |
| 4–11 | `task_onehot` | 8 位 one-hot | 一个 1 | **主实验 task=7**（global 残差） |
| 12 | `x_base` | §1.3 | log1p 尺度 | 关键：这是 decoder **唯一**能看见「表达水平」的通道 |

### 2.1 为什么没有 gene id

官方 decoder 是逐基因独立打分的**同一个函数**：

```
δ̂_g = MLP(φ_g)
```

同一组 `(sign, rank, N_up, N_down, task, x_base)` 对不同基因给出**同一个** δ̂。这就是为什么「decoder 输出的全基因谱」= `x_base`（逐基因）+ 稀疏 δ̂（只对列表内非零）。

### 2.2 未列基因（评测时用，训练时不用）

```
φ = [0, 0, N_up, N_down, task, x_base]     δ̂ ≡ 0（硬编码，不进 MLP）
```

评测时把它们直接置 0，保证与论文 M.1.3 一致，也避免模型对 1.8 万个基因瞎猜。

### 2.3 边界处理

| 情况 | 处理 |
|---|---|
| 列表里重复基因 | **后出现的覆盖先出现的**（论文口径） |
| 列表基因不在 18,238 里 | 丢弃并计入 `invalid_rate`（>5% 判该条件无效） |
| `x_base` 为 0 | 保留（log1p 空间的 0 是合法值） |
| `N_up+N_down = 0` | 该条件无列表，跳过 |
| 同一条件多微伪 bulk | 每 bulk 独立成行，**不合并**（保留方差） |

---

## 3. 目标与掩码

### 3.1 目标

```
主口径（官方）：y = x_post − x_base,   x_base = clip(x_pre + Δ̄)
```

三个对照版本（见 `docs/81` §4.3）：A 去个体化、B 残差化、C β 去除。**主口径先跑通，再跑对照。**

### 3.2 哪些基因进训练（`--min-delta/--cap`）

| 规则 | 值 | 理由 |
|---|---|---|
| `--cap` | 每侧最多 **150** 个（按 \|y\| 降序） | 对齐 brain；我们实测 42,987→12,501 行 |
| `--min-delta` | \|y\| ≥ **0.05** | 低于此主要是噪声 |
| 未列基因 | 不进 | y=0 会教模型「预测 0」 |
| 补：`--include-unlisted-ratio` | 可选 1:1 负样本（y=0，sign/rank=0） | 只在需要校准「是否可预测」时开 |

### 3.3 目标分布检查（训练前必看）

```
按条件打印：y 的 std、|y| 的 p50/p90、>0.05 的基因数
若某条件 y 全为 0 → 该条件无真实变化，剔除并记录
```

---

## 4. 损失函数

### 4.1 官方非对称 MSE（主）

```
w_g = 50  if |δ̂_g| > |y_g|          # 高估：重罚
      1   otherwise                  # 低估：轻罚
L   = (1/B) Σ_g w_g · (δ̂_g − y_g)²
```

直觉：宁可低估幅度，也不要凭空放大（官方 α=50 是在「压平」预测）。

### 4.2 可选方向项（只在做「符号任务」时开）

```
L_dir = (1/B) Σ_g 1[sign(δ̂_g) ≠ sign(y_g)] · |y_g|      # 加权错向惩罚
L     = L_mse + 0.5 · L_dir
```

默认**不开**——我们的实测符号 acc≈0.5，加方向项先验上不会更好，只在诊断里用。

### 4.3 不用的东西

- 不加 LayerNorm（官方没有；改结构就不是官方 decoder）；
- 不加 cosine 项（官方没有；加权 MSE 已含方向信息，且余弦对小幅度敏感）。

---

## 5. 训练过程

### 5.1 超参

| 参数 | 值 | 说明 |
|---|---|---|
| 优化器 | Adam | 官方 |
| lr | **1e-3** | 官方 |
| batch | **256 行（基因行，不是样本）** | 官方 4096 在 5.5×10⁷ 行上；我们 5.4×10⁵ 行按比例缩到 256 |
| updates | **1,000** | 对齐 brain 有效步数；官方 1 epoch ≈ 10 步太少 |
| weight decay | 0（主）/ 1e-4（对照） | 官方 0 |
| lr schedule | 常数（主）/ cosine（对照） | 保持简单 |
| 早停 | 内层验证折 `r_model` 连续 200 步不升 | 只在 5 折内用 |
| seed | 0,1,2（三次） | 报均值±标准差 |

### 5.2 每步做什么（伪代码）

```python
for step in range(1000):
    idx = rng.integers(0, n_rows, 256)          # 行级采样
    phi, y = X[idx], Y[idx]                      # (256,13), (256,)
    pred = mlp(phi)                              # (256,)
    w = where(abs(pred) > abs(y), 50.0, 1.0)
    loss = mean(w * (pred - y) ** 2)
    loss.backward(); opt.step(); opt.zero_grad()
```

### 5.3 每个 epoch 的验证（内层折）

```
在验证折的条件上：
  组装完整 18,238 维 δ̂（未列为 0） → x̂ = clip(x_pre + Δ̄ + δ̂)
  计算（只在 DEG 掩码上）：
    r_model  = corr(Δ̂, Δ_true)
    r_prior  = corr(Δ̄, Δ_true)
  记录 r_model − r_prior（这是唯一有效的「学没学到」信号）
```

---

## 6. 交叉验证与统计基线（防泄漏的关键）

### 6.1 切分

```
外层留出：P12, P13, P16（永不进训练/调参）
内层：其余 15 病人 → 5 折（按病人分组，StratifiedGroupKFold）
每折：
  训练折病人 → 计算 cmean、Δ̄_ct、β（逐基因 LS）
  验证折病人 → 只用 cmean/Δ̄_ct（不看其 y）
```

### 6.2 基线统计必须「折内重算」

| 统计量 | 定义 | 用途 |
|---|---|---|
| `cmean_g` | 训练折所有 Pre 伪 bulk 的均值 | 版本 A 的 x_base |
| `Δ̄_ct,g` | 训练折同细胞类型所有 δ 的均值 | 版本 B 的目标偏移、版本 A 的先验 |
| `Δ̄_global,g` | 训练折全部 δ 的均值 | 主口径先验 |
| `β_g` | 逐基因回归 `δ ~ (x_pre − cmean)` 的斜率 | 版本 C 的去回均值项 |

**禁止**：用验证折或全量数据算这些量（我们此前 0.472→0.019 的教训就是泄漏）。

### 6.3 评测口径

| 口径 | 用法 |
|---|---|
| 条件级 Pearson（合并后） | 主指标，按 DEG 掩码（Wilcoxon ≥4.2）与全基因各报一次 |
| 逐条件 r 的中位数 | 稳健性 |
| NR | `(r_model − r_prior)/(r_upper − r_prior)`，r_upper 用 split-half 上界 |
| 五列对照 | `r_model / r_prior / r_shuffled / r_meanrev / β·x 单列` |

---

## 7. 交付与部署

### 7.1 产物（每折一个目录）

```
runs/zuominglei/decoders/mlp_v1_fold{k}/
├─ model.safetensors      # 13→32→32→32→1，2,619 参数
├─ config.json            # {"input_dim":13,"hidden":[32,32,32],"task":7,"alpha":50}
├─ baseline.npz           # cmean, Δ̄_ct, Δ̄_global, β, gene_order
└─ metrics.json           # 五列 + CI + 每条件明细
```

### 7.2 推理（新病人）

```python
dec = Decoder.from_dir("mlp_v1_fold0")           # 已有代码
z   = np.load("baseline.npz")                    # 折内统计
x0  = new_patient_pseudobulk                     # 18,238 维，定深 S 后 log1p
x_base = clip(x0 + z["delta_global"], 0)
delta  = np.zeros(18238)
for (sign, gene, rank), (n_up, n_down) in parse(stage1_list):
    g = idx[gene]; delta[g] = dec.predict([sign, rank, n_up, n_down, *onehot(7), x_base[g]])
x_post = clip(x_base + delta, 0)
```

**只依赖**：新病人的 Pre 谱 + Stage-1 列表 + `baseline.npz`。不需要治疗后数据。

---

## 8. 诊断清单（结果不对时按此顺序查）

| 现象 | 可能原因 | 检查 |
|---|---|---|
| `val r_model` 高但 `r_shuffled` 也高 | 泄漏（列表含真值/统计用了验证折） | 关掉列表重跑、检查 baseline 计算范围 |
| `r_model ≈ r_prior` 且 `δ̂` 中位 <0.001 | decoder 塌缩 | 打印 δ̂ 分布；查 BN 是否被冻结、α 是否过大 |
| `r_model` 随步数一直升 | 过拟合 | 加 wd、减 updates、看内层验证折 |
| `sign_acc` 恒 0.5 | 列表无方向信息 | 先跑「打乱对照」确认 |
| 某条件 y 全 0 | 该条件无真实变化 | 剔除并记录 |

---

## 9. 执行顺序（T0–T7，预计用时）

| 步 | 内容 | 预计 |
|---|---|---|
| T0 | 基因映射 36,129→18,238 + 三个 S 敏感性 | 10 min（CPU） |
| T1 | 单条件 P12__Tcell：四 regime prompt + 生成 + 解码 | 40 min（GPU） |
| T2 | 三臂（A/B/C 药物字段）单条件 | 30 min（GPU） |
| T3 | 5 条件 × M=3 稳定性 | 1.5 h（GPU） |
| T4 | 留出 15 条件 × 四 regime 批量生成 | 6–8 h（GPU） |
| T5 | 训练主口径（5 折 × 1,000 updates） | 20 min（CPU） |
| T6 | 三个对照版本 + 五列评测 | 40 min（CPU） |
| T7 | 出图与报告 | 1 h（CPU） |

GPU 只在 T1–T4 用；T5–T7 全是 CPU——**这也是为什么「微调不用 GPU」**。

---

## 10. 需要实现者改的代码（精确到函数）

| 文件 | 改动 |
|---|---|
| `code/scripts/train_decoder.py` | 加 `--feat-mode official13|recipe8`、`--target-mode official|deconf_input|deconf_target|beta_removed`、`--alpha 50`、`--updates`（已有）、`--cap`/`--min-delta`（已有）、`--fold-holdout`（已有 `--holdout-patients`） |
| `code/cellgemma_qa/replication/runner.py` | `build_rows()` 支持 `x_base` 三口径 |
| `code/scripts/gen_pairs_bulk.py` | 加 `--min-new-tokens 512`，落 `meta.json`（终止原因/长度/非法率） |
| `code/scripts/eval_custom.py` | 输出五列 + CI |
| `code/scripts/pipeline/meanrev_vs_model.py` | 并入 `eval_custom`，避免两套口径 |

---

## 11. 一句话总结

> 训练 = 「每个基因一行、13 维特征、官方 BN-MLP、非对称 MSE α=50、1,000 步」；验证 = 「按病人分组、折内重算基线、五列对照」；判据 = 「`r_model − r_prior ≥ +0.05` 且跑赢打乱与回均值」。
