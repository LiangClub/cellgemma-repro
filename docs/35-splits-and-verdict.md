# 35 · 训练/验证怎么切分 · 我们与 brain 谁更合理

> 2026-12-07。回答两个问题：我们的训练集/测试集到底怎么划的；我们和 `cellgemma-brain` 的微调为什么不同、哪个更合理。

## 1. 我们目前的切分（`code/scripts/train_decoder.py`）

- 数据单元：**基因级训练行**。每个（病人, 细胞类型）配对 = 1 份生成列表；列表里每个有符号基因 = 1 行，特征是 `[sign, rank, N_up, N_down, onehot8, x_base]`，目标是该基因的真实残差 δ。
- 切分参数：`--split-by patient --val-frac 0.15`（默认）。
  - `conds_list()` 用条件名 `"P01__Tcell"` 的 `__` 前段取病人（`train_decoder.py:53-57`）。
  - 18 个病人 → `n_val_p = round(18 × 0.15) = 3`，随机选 3 个病人留出（`train_decoder.py:178-186`）。
  - 结果：**train 33,837 行 / val 9,150 行**（约 81×0.85 份列表）。**同一个病人的所有细胞类型、所有行只出现在一侧**，没有跨病人的行泄漏。
- 这次实际留出：`P06 / P11 / P13 / P15`（seed 0）。
- **此前我报告的一个错误**：`eval_cohort_decoder.py` 默认评估全部 81 对，包含训练病人 → 那个「r_model −0.040 / +0.017」是在**训练集上**测的。只在留出病人上（19 对）重测：

| 配置 | 留出 15 对的 r_model | sign_acc | overlap100 |
|---|---:|---:|---:|
| 论文口径（1 epoch≈10 步） | **−0.021** | 0.455 | 0.011 |
| brain 口径（1,000 步、batch 256、wd 1e-4） | **+0.002** | 0.379 | 0.049 |
| 现成 4 个 decoder | −0.014（tahoe，n=15） | 0.517 | 0.057 |

即：**样本内也是 0，留出还是 0**。

## 2. `cellgemma-brain` 的切分

- 单元是**数据集/cohort（accession）**，不是病人：
  - 外层 `PRIMARY_OUTER_FOLDS = A_FOLDS + ("B_columbia",)`，每个 outer fold 的测试集是一组**完全没见过的 accession**（`gate2.py:67 OUTER_TEST_ACCESSIONS`、`:261 outer_pool`）。
  - 内层 `inner_partition_2fold`（`:306`）：把外层训练 accession 再分两半，按「有效训练行数差 / held-out 行数」最小化配对，且**purge 掉 held-out 半区的目标基因身份**。
  - decoder 训练用的列表来自 **inner held-out 半区**的生成结果，评测在外层测试 accession 上（`:295 _effective_train_rows` 保证 purge 后的行数）。
- 也就是三层不重叠：**生成用的细胞 ≠ decoder 训练目标的细胞 ≠ 最终评测的 accession**。

## 3. 谁更合理？——分问题看

| 问题 | 更合理的做法 | 理由 |
|---|---|---|
| 「decoder 能不能泛化到**新数据集/新平台**」 | **brain 的 outer-by-accession** | 单队列内部切分无法回答迁移问题；brain 的 outer fold 直接考 OOD |
| 「decoder 有没有**偷看目标**」 | **brain 的 cross-fitting（生成半区与训练半区分开 + purge）** | 我们同病人自生成 → 生成列表与训练目标来自同一批细胞，天然乐观；brain 把这层切断 |
| 「在我们的临床队列里能不能**预测新病人**」 | **我们的 patient-level split 是正确单元** | 细胞按病人聚集，按细胞随机切会泄漏；按病人切才是临床可用的口径 |
| 「18 个病人够不够」 | 都不够；brain 用 24 个 cohort、仍失败 | brain 自己 64 条判据失败 30 条、无变体赢 mean-shift |

**判断**：brain 的**方法学更严谨**（OOD 外层 + 交叉拟合 + purge），我们应抄它的 cross-fitting 与「生成/训练/评测三层不重叠」；但**切分单元**必须按我们的数据形态改成病人级（我们的队列只有一个 cohort，无法做 accession 外层）。我们的 `patient` 切分本身没错，错的是**评测时混入了训练病人**（已修：现在报表只用留出病人）。

## 4. 要改的三件事

1. `eval_cohort_decoder.py` 默认只评留出病人（把 `--patients` 作为必填，或从训练配置里读）。
2. decoder 训练加 **cross-fitting**：对每个留出病人，用它自己的 split-half 生成列表训 decoder、另一半算目标；避免同批细胞既生成又当目标。
3. 训练目标按 brain 过滤：`c>0 / FDR<0.05 / |δ|≥0.05 / 每侧 cap150`，再做 `--updates 1000`。
