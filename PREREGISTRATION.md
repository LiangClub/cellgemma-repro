# 预注册：CellGemma 复现的关键判据

> 写在跑数**之前**。目的：避免「跑完了再挑一个好结果」。
> 版本：v1，2026-12-02。任何偏离都要记到文末 §6 偏离日志，并说明原因。

## 1. 要检验的主张

论文的核心数字是：32 个 held-out setting 上，CellGemma 的 Pearson Δ 归一化恢复率（Normalized Recovery, NR）**49%**，mean-shift 基线 **33%**，最好的宽覆盖模型 **31%**。
我们要检验的是三条可证伪的推论：

- **H1（可复现性）**：在公开数据（Norman 2019 / Nadig-Replogle K562）上，CellGemma 的 NR **显著高于** mean-shift 基线（配对 bootstrap 95% CI 下界 > 0）。
- **H2（量级）**：我们复算的 NR 落在论文报告的区间内（单 setting 允许 ±0.10 的绝对偏差）。
- **H3（契约）**：把 prompt 从 `global` 换成 `unconditioned`，NR 下降但不会崩（降幅 < 0.15），说明「先验注入」是增量而非命门。

## 2. 数据与切分（跑数前锁定）

| 项 | 取值 |
|---|---|
| 数据集 | NormanWeissman2019（CRISPRa，K562）、ReplogleWeissman2022_K562_essential（CRISPRi） |
| 切分单位 | **扰动条件**（不是细胞）；同一扰动的细胞只出现在一侧 |
| 留出比例 | 20% 扰动进 test（`splits.split_unseen_perturbation(seed=0)`） |
| 细胞数 | 每个条件最多 200 个细胞（`--max-cells 200`），control 最多 500 |
| 采样 | 每个扰动 M=3 条生成（本地算力约束），温度 0.7，seed=0 |
| 基因空间 | 与数据集 var 对齐（大写 HGNC）；decoder 用同数据集目录 |
| 基线 | mean-shift = 训练集所有扰动的平均 delta（`--baseline global`） |
| 上界 | 该扰动细胞随机劈半的 delta 相关（`replicate_upper`，seed=0） |

## 3. 指标

- 主指标：`NR = (Pearson_model − Pearson_baseline) / (Pearson_upper − Pearson_baseline)`，逐 setting 算，再对 setting 取均值。
- 次指标：原始 Pearson Δ、DEG R²@k=20、方向一致率、靶基因命中率。
- 不确定性：对 setting 做 2000 次 bootstrap，报 95% CI；模型 vs 基线用**配对** bootstrap（同一个 setting 上相减）。

## 4. 判据（先写死，跑完只对照）

| 结论 | 条件 |
|---|---|
| H1 支持 | 配对差 95% CI 下界 > 0，且 ≥ 5 个 setting |
| H1 不支持 | CI 跨 0，或均值 < 0 |
| H2 支持 | 每个 setting 的 \|NR_ours − NR_paper\| ≤ 0.10；或均值差 ≤ 0.10 |
| H2 不支持 | 均值差 > 0.20（此时必须在报告里给出可能原因：预处理、decoder、采样数） |
| H3 支持 | `global` NR − `unconditioned` NR ∈ (0, 0.15) |

> 注意：论文的「49%」是 32 个 setting 的均值；我们只跑 2 个数据集，**不能**宣称复现了 49%，只能报「本 setting 的 NR」。

## 5. 停止规则（省算力）

- 单个 setting 的 3 条生成里，若两条解析出的基因 < 50 个 → 记 `degenerate`，不重试、不补采样，如实计入分母。
- 连续 3 个 setting 的 NR < 0 → 停下来写诊断，不再扩 setting。
- GPU 显存 OOM 一次 → 把 `--max-cells` 降到 100 重跑该 setting，并在偏离日志记录。

## 6. 偏离日志

| 日期 | 偏离内容 | 原因 | 影响 |
|---|---|---|---|
| — | （尚无） | — | — |

## 7. 不做什么（避免过度宣称）

- 不复现 Figure 4（训练数据广度消融）：需要 5 个中间 checkpoint，论文未公开。
- 不复现 Figure 6（CAR-T 杀伤）：湿实验。
- 不复现 Figure 5 的全基因组筛选（19,880 敲低 + 15,000 化合物，约 900 GPU·h）：只抽 200 个基因验证排序逻辑。
- 不重训任何 baseline（scGPT/C2S/TxPert/STATE/GEARS/Tx1/MLP/Rhaister）：引用论文数值并标注来源。
