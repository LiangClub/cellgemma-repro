# 44 · Stage-1 列表质量诊断（2026-12-07）

## 0. 一句话

在我们的队列上，**留出病人**的生成列表几乎没有靶基因特异性：符号准确率 46.6%（抛硬币）、AUROC 48.7%、top-100 重叠 3.3%。因此任何 decoder（包括 oracle 级）都只能复述队列均值，赢不了先验。这条结论同时解释了 12-03 以来所有「微调不涨」。

## 1. 为什么必须单独测「列表」

`oracle` 实验（真值列表 → 同结构 decoder，1,000 updates）在留出病人上 r = **0.907**，而模型列表训出的 decoder 只有 0.17。二者用同一套训练脚本、同一批留出病人，唯一差别是列表来源。  
→ decoder 的表达能力不是瓶颈，**列表是**。

## 2. 指标定义（都不依赖尺度）

| 指标 | 定义 | 抛硬币水平 |
|---|---|---|
| `sign_acc` | 列出基因中，模型符号与真实 Δ 符号一致的比例（只看 \|Δ\|>0） | 0.50 |
| `spearman_abs` | 同符号内名次与 \|真实 Δ\| 的 Spearman（取负，越大越好） | 0 |
| `overlap100` | 模型 top-100 up ∩ 真 top-100 up / 100 | 0.003（100/36,129） |
| `auroc` | 用 `sign × 1/rank` 预测「真实 Δ > 0」的 AUROC | 0.50 |
| `r_prior_loo` | 留一病人均值先验与真实 Δ 的 Pearson | — |
| `r_rank` | `sign × w(rank)` 直接当 δ 的 Pearson（全基因） | 0 |

脚本：`code/scripts/pipeline/list_quality.py`、`rank_direct_eval.py`。

## 3. 结果（gen_v2 = 1,024 token、k_source=1,000、unconditioned、M=1；15 个留出条件）

| 列表 | n_listed | sign_acc | spearman_abs | overlap100 | auroc | r_rank(linear) | r_prior_loo |
|---|---:|---:|---:|---:|---:|---:|---:|
| gen_v2（cap=0） | 619 | **0.4664** | 0.1173 | **0.0333** | **0.4868** | −0.0021 | **0.4099** |
| gen_v2（cap=100） | 125 | 0.4645 | 0.0743 | 0.0333 | 0.4732 | — | — |
| gen_v2（cap=50） | 65 | 0.4516 | 0.0351 | 0.0187 | 0.4546 | — | — |

- **截断（subho004 的 cap+clamp 配方）在我们这里是负向的**：cap 从 0 → 100 → 50，sign_acc 与 AUROC 单调下降，overlap100 也下降。说明错误不在「尾部」，而在整条列表。
- 名次直读（`r_rank`）≈ 0，且 `rsub`（只在被列出的基因上算）也是 0.01 量级 → 名次没有携带「谁该变」的信息。

## 4. 纠正（撤回一条此前结论）

`docs/42` 曾写「原始基因名解码能到 0.27–0.36、信息全在名次」。该数字来自一次未落盘的临时脚本，口径未经子集/尺度校验（大概率是在被列出基因的子集上、且用了真值名次）。**以本节表为准：名次直读 ≈ 0；撤回该说法。**

## 5. 什么还能救

1. **先验注入 prompt**（`regime=cellline`：把 `Mean Cell Line prediction` 写进 prompt）——正在跑，判据就是本节四个指标是否显著高于抛硬币（sign_acc ≥ 0.55、AUROC ≥ 0.55、overlap100 ≥ 0.05）。
2. **评测口径**：报表必须并排「listed-only / 全基因」两列（未列出基因会被填成均值 → 全基因口径等于先验）。
3. **组合扰动**：文献里唯一稳定 > mean-shift 的格子（doubles 0.440 vs 0.395），但本队列是单药，做不了——若要做，需要一个新的组合扰动数据集。

## 6. 复跑

```bash
docker exec cellgemma bash -lc 'cd /work && python code/scripts/pipeline/list_quality.py \
  --pairs data/curated/zuominglei/pairs/cohort_pairs_v2.npz \
  --gen-dir data/curated/zuominglei/pairs/gen_v2 --patients P12,P13,P16 \
  --out projects/zuominglei/runs/lq_v2.json'
```
