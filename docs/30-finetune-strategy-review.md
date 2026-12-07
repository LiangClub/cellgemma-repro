# 30 · 微调策略复盘：与论文、第三方复现的差异，以及优化方案

> 日期：2026-12-07　范围：ExpressionDecoder（2.6k 参数 MLP）与主模型 LoRA 两条线
> 数据：zuominglei 配对队列（42 病人 / 502,208 细胞，其中 **18 个病人有 Pre+Post 配对**，81 个 patient×celltype 对）
> 结论先行：**我们不是在"微调"，而是在 81 个样本上训练一个 2.6k 参数网络**——数据量差 3 个数量级，任何超参都救不回来；真正该改的是（1）目标噪声（2）评测口径（3）训练起点。

---

## 1. 论文原文到底怎么做的

| 环节 | 论文做法（§M.1.3 / §M.2） | 出处 |
|---|---|---|
| 主模型 SFT | 118M profiles、10 数据集、15,905 扰动、235 细胞系、13,000 steps、batch 256、lr 5e-4→5e-5 cosine、TPU v5p×512 | M.2 |
| decoder 训练 | **每个数据集单独训一个**；输入 13 维（sign、rank、N_up、N_down、task one-hot×8、x_base）；3×32 ReLU；BatchNorm1d(13) | M.1.3 |
| decoder 目标 | 模型**自己生成的列表** + 该条件真实表达（不是人工 DEG 列表） | M.1.3 |
| decoder loss | **非对称 MSE**：`w = α if |δ̂|>|δ| else 1`，α=50（惩罚过冲） | 式 M.8 |
| decoder 超参 | Adam **lr 1e-3**、**batch 4096**、**1 epoch** | M.1.3 |
| 伪 bulk | 条件内 50-d PCA + balanced k-means，**k 个簇、每簇 N/k 细胞**，簇内求和 → 定深 → log1p | M.1.2 |
| 评测 | Pearson Δ **只在 DEG 上算**（Norman Wilcoxon ≥4.2）；NR 以 mean-shift 为基线 | 式 1 / M.4 |

**关键**：论文的 decoder 每个数据集有**上万到几十万个条件**（Tahoe 100M 细胞、L1000 13k 扰动），而 decoder 只有 2.6k 参数——它是"把列表解码成幅度的校准器"，不是"从 81 个样本学规律"的模型。

## 2. 我们的实现：现状 vs 应然

| 项 | 我们的实际做法 | 与论文的差 | 影响 |
|---|---|---|---|
| decoder 微调对象 | `train_decoder.py`（2.6k 参数） | 一致 | — |
| 训练样本 | **81 个 patient×celltype 对**（18 病人） | 论文单数据集 ≥10^4 条件 | **致命**：89 updates vs 官方 13,000 |
| 伪 bulk 重复 | `qs_export.R` 整组求和 → **每条件 1 条** | 论文 **k 个簇 = k 条** | 目标噪声大；81 条里方差全部进了 target |
| 超参 | 队列 run 用了 **2 epoch / lr 5e-4** | 论文 1 epoch / 1e-3 | 小数据上更容易过拟合（虽然默认值是对的） |
| 目标空间 | 全基因 `delta` | 论文用模型生成列表覆盖的基因；评测只在 DEG | 行数被"无关基因"稀释（42,987 行里大部分是零） |
| 评测 | 留出病人 4 人，r=−0.021 | 论文 NR vs mean-shift + DEG 掩码 + 复孔上界 | 无基线对照、无显著性 |
| 基线 | 未报**drug-blind 频率基线** | Dgalaxy 教训：频率基线 35.7% > 微调 30.0% | 无法判断"是否只学细胞类型" |
| shuffle 对照 | 做过（列表层 r_real 0.249 < r_shuffled 0.278） | brain 也发现同分 | 说明列表无靶基因特异性 |

**结论**：`train_decoder.py` 的默认超参本身是论文原样（1e-3 / 1 epoch / α=50 / BN13），偏离发生在**数据构造**（无重复伪 bulk、只有 81 对）和**评测**（无频率基线），而不是优化器。

### 2.1 审计抓到一个实现 bug（上次 r=−0.02 的一半原因）

`train_decoder.py` 的配对模式里：

```python
x_base    = pre_pb.mean(0)           # 对照表达（不是先验）
true_delta= post_pb.mean(0) - x_base # 真实变化 Δ
target    = true_delta - x_base      # ← 旧代码：把对照又减了一次
```

论文定义 `y = x_base + δ`。配对模式下 `x_base` 就是对照，所以 **δ 应当等于 Δ**；旧代码却算了 `Δ − x_pre`，等于把基线扣了两次，target 系统性偏移（强表达基因全被压到负值）。非配对模式（`x_base=Δ̄` 先验）下旧写法才是对的。

修复：`target = true_delta if paired else true_delta - x_base`。**上次「留出病人 r=−0.021」不能作为「decoder 微调不可行」的证据**，需要在修复 + 重复伪 bulk 后重测。

### 2.2 修复后的第一次测量（82 对、单条伪 bulk）

配置：`--epochs 1 --lr 1e-3 --alpha 50 --weight-decay 1e-2 --freeze-bn --split-by patient`，留出 4 个病人（P06/P11/P13/P15），DEG 掩码内 Pearson Δ，drug-blind 同细胞类型先验作基线：

| 指标 | 值 |
|---|---:|
| 训练集 val r（raw 空间） | −0.002 |
| 留出病人 r_pred（decoder δ vs 真 Δ） | **0.088** |
| 留出病人 r_prior（drug-blind 频率基线） | **0.248** |
| 差值 | −0.161 |
| 赢基线条数 | 6 / 17 |

结论：**修掉 target bug 后仍然输给药组盲的频率基线**——与 Dgalaxy 的观察同构（微调 30.0% < 频率基线 35.7%）。这不是优化器问题，是"82 个条件学不出扰动特异性"。

## 3. 第三方四家的做法与结果
| 项目 | 微调对象 | 数据量 | 目标 | 结果 | 教训 |
|---|---|---|---|---|---|
| `cellgemma-brain`（12-03） | 主模型 LoRA + 脑 decoder | 24 个人脑 cohort（~1,536 条件） | 全转录组 | 64 条判据失败 30；**无变体赢 mean-shift**；正确/打乱靶基因同分 | 换物种/组织没用，规模不够 |
| `Dgalaxy/pbmc-native-k200`（12-05） | 4-bit QLoRA（r16/α32，165 步） | 13,690 单 token 基因、K=200 | signed top-100 | top-100 重叠 30.0% vs 零样本 3.7%，**但 < drug-blind 频率基线 35.7%**（配对差 −5.60%） | **必须报频率基线**，否则"进步"是假的 |
| `abhimanyu12/pairing-qc` | LoRA adapter | CITE-seq 配对 QC | **分类任务** | AP 0.431 vs base 0.012 | 换成分类/排序任务才有增益 |
| `anndata-cellgemma` | decoder 校准（分组 K 折） | 小样本 | 幅度校准 | 零样本 4/6 赢 k562 先验；**4 个训练扰动时校准过拟合**（0.3658→0.2997） | 小 N 必须看分组 CV，且要正则 |
| 我们 | decoder（81 对） | 81 | 全基因 | 留出病人 r=−0.021 | 同上：小 N + 单条目标 |

**横向规律**：
1. 按"全转录组 PearsonΔ/NR"衡量，**公开微调 0 次赢 mean-shift**；
2. 能赢的都**换了任务**（分类、排名、QC）；
3. 所有失败都伴随"打乱靶基因同分"——模型没学到扰动特异性，只学到细胞类型/组织背景；
4. 成功案例的数据量都 ≥10^3 条件。

## 4. 优化后的微调方法（三层，按性价比排序）

### L1 · 零新增数据、分钟级（今天就能跑完）

**L1-a 条件级重复伪 bulk（已实现）**
`qs_export.R --replicates 3`：组内随机分 3 折，各折单独定深+log1p → `pseudobulk_rep.mtx`、`groups_rep.csv`、`paired_delta_rep.mtx`、`pairs_rep.csv`。
- 每个 patient×celltype 从 1 条目标 → 3 条，target 方差可估计；
- 训练行数 81→243；评测可用"重复间一致性"作为 target 质量上限。

**L1-b 训练协议回到论文 + 正则**
- `--epochs 1 --lr 1e-3 --batch 4096 --alpha 50`（论文原样）；
- 新增 `--weight-decay 1e-2`、`--freeze-bn`（81 对数据下 BN 统计不可信）；
- 新增 `--group-col patient`：**patient-grouped 5 折 CV**，报告每折 held-out r 与 NR；
- 早停：以留出病人的 r 为准，**不允许用训练集 val**（上次 val r 0.714 是尺度拟合假象）。

**L1-c 评测口径（决定结论真假）**
1. **drug-blind 频率基线**：同细胞类型的平均 delta（不看药物）；
2. **shuffle 靶基因**：预测 vs 其它病人真实 delta；
3. **DEG 掩码**（Wilcoxon ≥4.2）内 Pearson Δ + NR；
4. **配对 bootstrap**（病人为单位）95% CI，报"是否 >0"。

**判据**：L1 跑完若 `r_heldout − r_prior ≤ 0` 或 `r_real − r_shuffled < +0.05` → **判定 81 对不足以微调 decoder**，进 L2。

### L2 · 中等成本（GPU 小时级，1–2 天）

**公开数据预训练 + 本队列只调"末端"**
1. 在公开数据集（Norman、Replogle K562、Tahoe 子集、SciPlex）上按论文协议构造 `(生成列表, 真 delta)` 对，规模 ≥10^4；
2. 用论文超参训 decoder（这些数据集本身就有上万条件）；
3. 在本队列 81 对上**只微调最后一层 + BN 仿射参数**（冻结 3 个隐层），lr 1e-4、≤200 步、patient-grouped CV；
4. 报告 L1-c 的四项指标。

这是"迁移学习"的正确姿势：先学"列表→幅度"的通用映射，再用 81 对做**校准**而不是训练。

### L3 · 昂贵（GPU 天级，非当前优先）

主模型 LoRA（q/o 9M 参数，r16/α32，lr 1e-4，2,000 条件×2 epoch，12–18 h）。
**前置闸门**（缺一不可）：
- specificity gate：`r_real − r_shuffled ≥ +0.05`；
- 数据 ≥2,000 条件（本队列 81 对，必须混入公共数据）；
- 频率基线对照已建立；
- 否则会重演 Dgalaxy/brain 的负结果。

## 5. 执行顺序（今天 → 本周）

```
今天   L1-a 重导出（--replicates 3，约 20 min，已启动）
       L1-b 重训 decoder（论文超参 + weight decay + freeze BN + 病人分组 CV，约 5 min）
       L1-c 四项评测 + 频率基线 + shuffle（约 10 min）
       → 写结论：81 对是否够
明天   L2 公开数据预训练 decoder（Norman/Replogle 已有 pseudobulk；补齐 Tahoe/SciPlex 生成列表）
       本队列末端微调 + 评测
本周   如 L1/L2 均失败：结论"该队列只够做校准，不够做微调"，把资源转回疗效预测（现有 AUROC 0.692 的签名模型）
```

## 6. 代码改动清单

| 文件 | 改动 | 状态 |
|---|---|---|
| `code/scripts/pipeline/qs_export.R` | `--replicates R` → `pseudobulk_rep.mtx` / `groups_rep.csv` / `paired_delta_rep.mtx` / `pairs_rep.csv` | ✅ 已改，语法检查通过 |
| `code/scripts/train_decoder.py` | 加 `--weight-decay`、`--freeze-bn`、`--group-col`（病人分组 CV）、`--report-json`；**修配对模式 target 重复减基线的 bug** | ✅ 已改 |
| `code/scripts/pipeline/efficacy_baseline.py` | 已含 14 签名基线（AUROC 0.692） | 已有 |
| `code/scripts/cohort_replicate_cv.py` | 新增：L1-c 四项评测（频率基线 / shuffle / DEG 掩码 / bootstrap） | ⏳ 待写 |

## 7. 一句话给决策者

> 论文的 decoder 是"在上万条件上校准过的幅度映射"，我们只有 81 对——**在这个数据量下，正确做法不是训练，而是校准（收缩 α + sign clamp + 频率基线对照）**；若一定要训练，必须先拿公开数据预训练，再只用本队列做末端微调。
