# 45 · 先验注入（cellline regime）实测与混合扫描（2026-12-07）

## 1. 做了什么

用 `gen_pairs_prior.py`（regime=cellline，prompt 内含 `Mean Cell Line prediction:` 与 64 个训练折条件的 Δ̄）为 79 个留出条件生成列表（1,024 token），然后：

1. 列表质量（`list_quality.py`）
2. 名次直读（`rank_direct_eval.py`）
3. decoder 训练（`train_decoder --updates 1000 --x-base prior --prior cellline`）
4. 留出评估（`eval_custom --x-base prior`）与混合扫描（`eval_blend.py`，prior + α·δ̂）

## 2. 结果（15 个留出条件：P12/P13/P16 的 5 个细胞类型）

| 指标 | 值 |
|---|---:|
| n_listed | 282（比 v2 的 619 少一半） |
| sign_acc（列出基因） | **0.491**（抛硬币） |
| spearman_abs | 0.089 |
| overlap100 | 0.032 |
| **AUROC**（sign×1/rank 预测真符号） | **0.639** |
| rank-direct r（全基因） | +0.014 ~ +0.032 |
| rank-direct r（列出基因子集） | +0.048 ~ +0.092 |
| decoder 评估 r_model（prior+δ，top-500） | 0.2507 |
| **先验 r_prior（α=0）** | **0.3820** |
| 打乱对照 | 0.2019 |

## 3. 混合扫描（决定性）

| α | 0 | 0.25 | 0.5 | 0.75 | 1.0 | 2.0 | 4.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| r（top-500，先验+α·δ̂） | **0.3820** | 0.3595 | 0.3060 | 0.2723 | 0.2507 | 0.2100 | 0.1849 |
| r（全基因） | **0.2509** | 0.2385 | 0.2049 | 0.1819 | 0.1671 | 0.1390 | 0.1200 |

直接用列表打分（sign/√rank，标准化后）替代 δ̂ 也是同一结论：α=0.02 已从 0.3820 掉到 0.3720，α≥0.05 迅速劣化。

符号层面同样无增益：先验自身 sign_acc 0.5373，先验+δ 0.5367。

## 4. 结论

- 先验注入确实改善了「列表的信号结构」（AUROC 0.639 ≫ 0.5、overlap100 从 0.033 未变但与先验叠加后 sign_acc 更高），**但没有一条路径能在整转录组 Pearson 上超过先验本身**。
- 与今日公共扫描（docs/43）一致：单药、留出病人、全转录组 Pearson 这个战场上，公开与自测均无人靠微调翻越 mean-shift；唯一稳定赢的格子是组合扰动。
- 今日微调线到此收口：**链路全部验证、结论为负、诊断完整**（oracle 0.907 证明 decoder 不是瓶颈 → docs/44）。

## 5. 若要继续冲正结果，只剩三条

1. **组合扰动数据**（doubles 0.440 > MS 0.395 是文献里唯一稳定赢的格子）。
2. **换目标**：不做全转录组 Pearson，做「top-k 基因检索」或「通路/签名命中」——列表 AUROC 0.639 在这个口径上是有价值的。
3. **换样本**：单队列 18 个配对病人对 Stage-1 来说太小；按 docs/24 的第三方经验，需要 ≥10³ 条件才能让 Stage-1 学到药物特异方向。

## 6. 复跑

```bash
bash _chain5.sh            # 生成 + 列表质量 + 名次直读
bash _post_cellline.sh     # 训练 + 评估（--x-base prior）
python code/scripts/eval_blend.py --pairs data/curated/zuominglei/pairs/cohort_pairs_v2.npz \
  --gen-dir data/curated/zuominglei/pairs/gen_cellline_queue \
  --decoder model/decoders_local/zuominglei/cellline_ho --patients P12,P13,P16 \
  --out projects/zuominglei/runs/blend_cellline.json
```
