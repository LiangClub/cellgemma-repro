# 微调方案评审与定稿（Stage-2 ExpressionDecoder）

> v1.0 · 2026-12-08 · 只做方案，不跑实验（用户要求「先不要运行」）
> 评审对象：①官方口径（论文 M.1.3 / HF 仓库）；②第三方公开做法（截至 2026-12-08）；③用户提供的 `finetune_mlp.py` 配方。
> 结论先行：官方没开源 Stage-1 训练代码；第三方 7 组微调 **0 次**打赢 mean-shift；用户提供的配方方向对，但**两处「防回均值」的做法恰好会制造新的假阳性**，且有三处与官方 decoder 规格冲突。

---

## 1. 官方到底怎么做（可核对的部分）

### 1.1 Stage-2 decoder（论文 M.1.3，逐字对照）

| 项 | 官方 | 出处 |
|---|---|---|
| 输入 | `[f_g, x_base,g]`，`f_g = [sign, rank, N_up, N_down, task_onehot(8)]`，共 **13 维** | M.1.3 |
| 结构 | `BatchNorm1d(13)` → 3×(Linear+ReLU, 32 单元) → Linear(32→1) | M.1.3 |
| 参数 | **2,619 个**、12,100 B（13 个数据集每个一份） | HF 文件 |
| 损失 | 非对称 MSE：`w=α if |δ̂|>|δ| else 1`，**α=50** | M.1.3 |
| 优化 | Adam，lr **1e-3**，batch **4096**，**1 epoch** | M.1.3 |
| 目标 | `δ = y − x_base`，`x_base = max(0, x_ctrl + Δ̄)` | M.1.3 |
| 训练样本 | 每数据集 ≥10⁴ 条件（论文口径） | M.1.2 表 |
| 未列基因 | `δ̂ = 0` | M.1.3 |
| 基因身份 | **没有**——同特征的不同基因得到同一 δ̂ | 结构本身 |

### 1.2 Stage-1（SFT）

论文 M.2：**1.18 亿 profiles、10 个数据集、13,000 steps、TPU v5p 512、batch 256、lr 5e-4→5e-5 cosine、16,384 packing**。
HF `google/cellgemma-e4b` 的 51 个文件里**没有任何训练脚本**（3 个权重分片 + tokenizer/config + 13 个 decoder + controls_sample + kg_sentences + README），Google 名下也没有 CellGemma 的 GitHub 仓库。→ **官方 Stage-1 微调不可复刻**，只能按论文描述近似。

---

## 2. 第三方公开做法（截至 2026-12-08，带关键数字）

| 仓库 | 动了什么 | 数据/步数 | 结果 |
|---|---|---|---|
| `raphaelhauser/cellgemma-brain` | LoRA(q,o r16 α32) + 脑 decoder | 24 个人脑 cohort，96 步 × 16 = 1,536 样本 | 64 条判据失败 30 条；**无变体赢 mean-shift**；正确/打乱靶基因同分 |
| `Dhinakarg/cellgemma-pbmc-native-k200` | 4-bit QLoRA | 165 步、K=200 | top-100 重叠 3.7%→**30.0%**，但输频率基线 35.7%；符号 60.1% vs 基线 59.8% |
| `abhimanyu12/cellgemma-pairing-qc` | LoRA adapter | CITE-seq 配对 QC | 改成**分类任务**才有效：AP 0.431 vs base 0.012 |
| `frankmorales2020/gov-mask-…` | 冻结特征 + head | Adamson 流式 | 只报灾难性遗忘 |
| `LEEGIYEONG/anndata-cellgemma` | decoder 重训 | 扰动分组 K 折 | dry-run 0.366→0.529；真模型 4 个训练扰动时**过拟合** 0.3658→0.2997 |
| `timeLordRaps/cellgemma-plus` | 不训练 | 经验贝叶斯 Wiener 收缩 | 声称 41/50 赢 MS；**我们在 15 个留出条件复现为 0** |
| `subho004/cellgemma-teardown` | 不训练（cap+clamp 补丁） | — | 修好后只到基线（0.219 vs 0.215 等） |

**共同点**：①凡是「预测全转录组扰动幅度」的目标，独立复现全部 ≤ mean-shift；②唯一有效的方向是**换任务**（分类/身份识别/校准）；③decoder 重训在小样本上最容易过拟合，必须分组 CV。

---

## 3. 对用户提供的 `finetune_mlp.py` 逐条评审

### 3.1 方向正确的部分（采纳）

| 配方做法 | 评价 |
|---|---|
| 冻结 8B 主干，只训 decoder | ✅ 与我们一致；24 GB 下唯一可行 |
| 剔除 `Group == 'Normal'` | ✅ 我们队列里 Normal 177,798 细胞，本就不进训练集 |
| 按 patient × cell_type 聚合伪 bulk | ✅ 与论文 M.2.2 一致 |
| 严格按 patient 切分 | ✅ 我们已有外层 P12/P13/P16 + 内层 5 折 |
| 非对称加权 MSE（方向错加重罚） | ✅ 与论文 α=50 同思路（配方用 α=10，偏轻） |
| 同时保存 `ct_mean_pre`/`ct_prior_delta` | ✅ 部署必须打包基线，否则推理不可复现 |
| 100–300 样本时 batch 16–32 | ✅ 合理；我们 1,000 updates × batch 256 ≈ 42 epoch，等价 |

### 3.2 必须改的部分（三处冲突 + 两处假阳性风险）

**① 结构冲突：8 维 vs 官方 13 维，LayerNorm vs BatchNorm**

官方 decoder 是 `BatchNorm1d(13)` + 3×32 ReLU，无 LayerNorm；输入含 `N_up / N_down / task_onehot`。
配方去掉了这三个，改成 `list_len/1000`、`sign×sign(Δ̄)`、`|Δ̄|` 三个手工特征，并加了两层 LayerNorm。
→ 这不是「官方 decoder 微调」，是**换了一个模型**。若目标是「证明 CellGemma 能微调」，必须保持 13 维 + BN；若目标是「做一个更好的小模型」，可以另立项目，但不要叫 CellGemma 微调。

**② 特征冲突：`1/(rank+1)` 与 `1−rank/L` 重复**

官方 rank 是整数（同符号内 1-based），decoder 训练时见到的就是整数。配方把 rank 变成倒数与线性衰减两个连续量，等于**改了特征分布**；在我们数据上 rank 变换的影响很小（Norman 上 1based/frac/log/sqrt 的 r 都在 0.79–0.80），但在小样本上会放大过拟合。

**③ 目标冲突：「减去群体平均」会引入新的作弊项**

配方：`Y_target = Δ_true − Δ̄_ct`，`Δ̄_ct` = 训练折内同细胞类型平均 Δ。
问题：`Δ_true` 里本身含**回均值项** `−β(x_pre − cmean)`（我们实测 β≈0.89）。把它从目标里减掉，等于要求模型用「群体均值特征」去解释「个体偏离」——**模型做不到，只能拟合噪声**；验证时又把 `Δ̄_ct` 加回去，于是 `r_model` 主要反映 `Δ̄_ct` 与真值的相关（≈先验），而不是模型学到的东西。

我们在 E-N19 实测过完全相同的做法：`r_final 0.5844`、`r_prior 0.3290`，看起来大涨；但**扣除 β·x 项后，模型残差与干净目标的相关只有 0.0435**（CI [0.011, 0.079]）。→ 这类「大涨」是 β·x 贡献的，不是模型。

**④ 输入去个体化会杀死信号**

配方把 `x_pre` 换成 `ct_mean_pre`（「切断个体回均值泄露」）。我们 E-N18 实测：去个体化后 `r_model 0.2917` vs `prior 0.3290`（更差）。因为 CellGemma 的残差本来就依赖个体基线（`x_base = x_pre + Δ̄`），换掉它等于把模型最需要的信息删了。

**⑤ 缺少必测对照**

配方只有 `r_model vs r_prior`。必须再加三个：
- **打乱对照**（shuffle 靶基因）：`r_shuffled`；
- **回均值对照**：`meanrev = cmean − x_pre`；
- **β·x 项**：把 `−β(x_pre−cmean)` 单列，看模型残差是否还有增量。

### 3.3 小问题

| 项 | 说明 |
|---|---|
| `min_new_tokens=512` | 方向对（我们 42% 列表 <50 条），但官方 engine 用 180 贪婪；建议 512 + `max_new_tokens 8192` 双约束，记录终止原因 |
| `pearsonr` 逐样本再平均 | 应报「合并后 Pearson」与「逐样本均值」两个口径，并给 CI |
| 没写 decoder 的 `sign_clamp` | 官方无 clamp；第三方 `subho004` 证明尾部符号翻转必须钳制，建议作为开关并在报告里注明 |
| `alpha_asym=10` | 论文 50；建议 50，并做 10/50 敏感性 |
| 没有负对照任务 | 至少要有「打乱列表」与「只给先验」两组 |

---

## 4. 定稿方案（我们接下来要做的，按此执行）

### 4.1 数据

1. 微伪 bulk：k=3、条件内 50-PC balanced k-means、簇内求和；
2. **定深：按论文取「该数据集中位库大小」**（用户拍板）——即 `S = median(每个 3 细胞伪 bulk 的总 counts)`；报告里同时给 `3×median(per-cell)` 与 `10,000` 两个敏感性；
3. 基因空间 18,238；未命中丢弃；
4. 剔除 `Normal`；只用 18 个有 Pre+Post 的病人；
5. 切分：外层留出 P12/P13/P16；内层 15 病人 5 折。

### 4.2 Stage-1（冻结，只推理一次，缓存）

- prompt 按 `docs/80` §1.6；四 regime（global/cellline/perturbation/unconditioned）；
- `T=0.7, seed=0, max_new_tokens=8192, min_new_tokens=512, M=3`；
- 输出落 `gen/<cond>_s{0,1,2}.txt` + `*.meta.json`（终止原因、token 数、非法率）。

### 4.3 Stage-2（官方口径 + 三个反作弊对照）

| 版本 | 特征 | 目标 | 目的 |
|---|---|---|---|
| **P（主）** | 官方 13 维，`x_base = clip(x_pre + Δ̄)` | `δ = y − x_base` | 复现官方协议 |
| A（去个体化） | 13 维，`x_base = clip(cmean + Δ̄)` | 同上 | 判断增益是否来自个体基线 |
| B（残差化） | 13 维，`x_base = clip(x_pre + Δ̄)` | `δ − (Δ̄_ct)` | 检验配方 ③ 的做法 |
| C（β 去除） | 13 维 | `δ + β(x_pre − cmean)`（β 折内 LS） | 把回均值显式扣掉，看还剩什么 |

- 结构：`BatchNorm1d(13)` + 3×32 ReLU + Linear；**不用 LayerNorm**；
- 损失：非对称 MSE α=50；
- 优化：Adam 1e-3、batch 256、**1,000 updates**（对齐 brain 的有效步数，官方 1 epoch 在我们 4 万行上只有 ~10 步）；
- 早停：内层 5 折的验证折上 `r_model` 连续 200 步不升则停；
- 每折保存 `model.safetensors` + `config.json` + `baseline.npz`（`cmean/Δ̄/β`）。

### 4.4 验收（先写死，再看结果）

| 指标 | 通过线 |
|---|---|
| 主口径 `r_model` vs `r_prior` | `r_model − r_prior ≥ +0.05` 且 bootstrap 95% CI 下界 > 0 |
| 打乱对照 | `r_model − r_shuffled ≥ +0.05` |
| 去个体化（A） | 不得比 P 高 0.02 以上（高则说明 P 靠个体基线「作弊」） |
| 回均值对照 | `r_model > meanrev` 且 `r_model > prior` 同时成立才算「有增量」 |
| 分类旁证 | 同数据做「扰动身份分类」（哪一臂/哪个病人），AUC 显著 > 0.5 才说明列表含可迁移信号 |

### 4.5 明确不做

- 不做 Stage-1 LoRA（7 组公开结果 0 次成功，81 条/2,446 条样本都不够）；
- 不用 LayerNorm 改架构后仍叫「官方 decoder」；
- 不在评测里混入训练病人（此前 81 对全评的教训）；
- 不把 `Y_target = Δ − Δ̄_ct` 的「大涨」当作模型能力。

---

## 5. 代码落点（现有 → 待改）

| 功能 | 现有文件 | 需要改 |
|---|---|---|
| 微伪 bulk | `code/scripts/pipeline/qs_micro_pseudobulk.R` | 已完成（k=3、定深参数化） |
| 训练 | `code/scripts/train_decoder.py` | 加 `--target-mode {residual,official,beta_removed}`、`--feat-mode {official13,recipe8}`、`--updates`（已有）、`--alpha 50` |
| 评估 | `code/scripts/eval_custom.py`、`code/scripts/pipeline/meanrev_vs_model.py` | 统一输出 `r_model/r_prior/r_shuffled/r_meanrev/β` 五列 |
| 列表缓存 | `gen_pairs_bulk.py` / `gen_micro` | 加 `min_new_tokens`、落 `meta.json` |
| 部署包 | `code/scripts/product/*` | 打包 `baseline.npz`，推理只读 |

---

## 6. 待确认（回答后才动手）

1. 定深 S 用「伪 bulk 中位」是否确认？（我已按论文原文与你的指示改成这个）
2. 主 decoder 用 `micro_ho`（自训）还是先空跑（`δ̂=0`，只验证 I/O）？我建议**先空跑验证 I/O**，再换 `micro_ho`；
3. Stage-1 是否先只跑 `global` 一个 regime（省 GPU），其余三个等 I/O 稳定后再补？
