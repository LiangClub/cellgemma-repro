# 51 · 外部验证 GSE343205（NSCLC 新辅助免疫+化疗，bulk TPM）

> 2026-12-07 18:50–19:15，212 容器 `cellgemma`；脚本 `pipeline/external_validate.py`、`external_transfer.py`；数据 `data/raw/external/GSE343205/`（GEO 匿名 FTP，12 MB）。

## 1. 队列

- GSE343205：治疗前 FFPE 活检 bulk RNA-seq，**128 例有标签**（MPR 20 / non-MPR 108）。
- 官方划分：Training68（MPR 15）/ Validation61（MPR 5）。
- 方案：新辅助免疫 + 化疗（NSCLC）；缺分期与 TMB。

## 2. 单签名 AUC（方向性验证）

打分：每个基因在队列内 z-score(log2 TPM+1)，签名取其基因 z 的均值。

| 签名 | 训练集 AUC | 验证集 AUC | 方向 |
|---|---:|---:|---|
| cytolytic | 0.66 | **0.81** | 一致（高→MPR） |
| exhaustion | 0.71 | **0.76** | 一致 |
| t_cell_inflamed | 0.58 | **0.74** | 一致 |
| antigen_presentation | 0.55 | **0.71** | 一致 |
| ifng_18 | 0.69 | 0.69 | 一致 |
| tgfb_exclusion | 0.82 | 0.55 | **不一致** |
| emt | 0.75 | 0.52 | **不一致** |
| chemotherapy_damage | 0.44 | 0.32 | 一致（低→MPR 方向） |
| apoptosis | 0.39 | 0.29 | 一致 |
| proliferation | 0.30 | 0.29 | 一致（增殖高→non-MPR） |

- **免疫类 5 个签名在独立验证集全部 >0.69，方向与假设一致**（免疫浸润高 → 更可能 MPR）。
- `tgfb_exclusion` / `emt` 在训练集 0.75–0.82、验证集 0.52–0.55：训练集的高值是本队列的过拟合或协变量混杂，不能当稳定证据。

## 3. 迁移模型（训练集拟合 → 验证集外部测试）

5 个免疫签名（z 标准化后用训练集均值/方差）→ L2 逻辑回归：

- 训练集 AUC **0.820**；验证集 AUC **0.725**，病人 bootstrap 95% CI **[0.464, 0.932]**（3,000 次）。
- 系数：ifng +1.50、cytolytic +0.68、exhaustion +0.49、antigen_presentation −0.58、t_cell_inflamed −1.36（后两个为负，与共线性有关，别单独解读）。

## 4. 判读

- **正向信号存在**：免疫签名方向在独立 bulk 队列上复现，迁移 AUC 0.725。
- **但不显著**：验证集只有 5 个 MPR，CI 下界 0.464 跨过 0.5；不能据此写「已验证」。
- 与内部队列（17 人，AUC 0.673，p 0.15）合起来看，方向一致、量级相近，属于「值得继续、证据不足」。

## 5. 下一步

1. **GSE207422**（toripalimab+铂类，bulk 24 例 MPR 9/NMPR 15 + scRNA 20 例，公开）——MPR 比例更高（37.5%），比 GSE343205 的 15.5% 更适合验证；预计 1 小时内可跑完。
2. 合并两个外部队列做 meta 分析（随机效应），提高统计功效。
3. 若两个外部队列方向一致，再把「5 个免疫签名 + 病人级 LOOCV」写进对外材料，并标注「探索性、需前瞻验证」。
