# 46 · 检索口径评估（用户选择路线②）— 结论：先验已经赢，列表无增量

> 2026-12-07 18:10–18:30，全部在 212 容器 `cellgemma` 内跑；脚本 `code/scripts/pipeline/retrieval_eval.py`、`_cond.py`。

## 1. 口径

把「全转录组 Pearson」换成检索：

- **auroc / auprc**：在 |真 Δ| 前 5% 的基因上，用各打分预测「Δ > 0」。
- **p@K**：按打分取 top-K，其中命中「真 Δ top-100 上升基因」的比例（K=50/100/200）。
- 四路打分：`prior`（drug-blind 先验）、`list`（生成列表 sign/√rank）、`decoder`（微调 decoder 的 δ̂）、`blend`（0.5·z(prior)+0.5·z(δ̂)）。
- 数据：`cohort_pairs_v2.npz` 的 15 个留出条件（P12/P13/P16 × 5 细胞类型），列表来自 `gen_cellline_queue`（cellline 先验注入，1,024 token）。

## 2. 结果（n=15，配对 bootstrap 1000 次）

| 指标 | prior | list | decoder | blend |
|---|---:|---:|---:|---:|
| AUROC | **0.686** | 0.502 | 0.513 | 0.680 |
| AUPRC | **0.723** | 0.513 | 0.512 | 0.721 |
| p@50 | **0.336** | 0.044 | 0.003 | 0.324 |
| p@100 | **0.247** | 0.033 | 0.002 | 0.233 |
| p@200 | **0.185** | 0.019 | 0.002 | 0.173 |

相对 prior 的配对差（95% CI）：

- AUROC：list **−0.184** [−0.289, −0.063]；decoder −0.173 [−0.287, −0.043]；blend −0.006 [−0.019, +0.007]
- p@100：list −0.215 [−0.282, −0.145]；decoder −0.245 [−0.311, −0.177]；blend −0.015 [−0.031, −0.003]

**没有任何一路显著优于先验；blend 与先验持平（略低）。**

## 3. 三条更细的检查（把「列表有没有用」问到底）

1. **只在被列出的基因上比**（|Δ| 前 20%，n=9 条件）：list AUROC **0.561** vs prior **0.755**——即使只看自己点名的基因，列表也不如先验。
2. **列表对「残差」有没有信息**（真 Δ − prior 的符号）：AUROC **0.5006**（15 条件）/ **0.553**（9 条件，弱）。
3. **名次融合**：`score = rank(prior) + λ·rank(list)`，λ 从 0.1 起 p@100 就从 0.247 掉到 0.109，λ 越大越差；λ=0 即纯先验最优。

## 4. 结论

- **路线②不成立**：把评测换成检索后，先验仍然全面领先；`list` 与 `decoder` 都显著更差，`blend` 打平先验。
- 之前 `list_quality` 报的 AUROC 0.639 是「只在自己列出的 ~282 个基因里、且只对绝对符号」的口径；换成「跨全基因排序」后立刻跌到 0.50——说明列表命中率来自**先验本来就覆盖的结构**，不是新增信息。
- 单药、留出病人、以及现在的检索口径，三条评测都指向同一件事：**这个队列上 Stage-1 没有可提取的药物特异增量**。

## 5. 还能交付什么（不再追「赢基线」）

| 已有资产 | 价值 | 证据 |
|---|---|---|
| 治疗前微环境签名 → 疗效（logreg，病人级 CV） | **AUROC 0.692**，可作科研分层工具 | docs/28 |
| 论文协议复现流水线（pseudobulk/先验/解码/评测/图） | 可迁移到任何新队列 | docs/13/26/45 |
| 诚实的方法学结论（oracle 0.907、列表≈chance、先验天花板） | 对外汇报/立项答辩的核心论据 | docs/44/46 |

## 6. 复跑

```bash
docker exec cellgemma bash -lc 'cd /work && python code/scripts/pipeline/retrieval_eval.py \
  --pairs data/curated/zuominglei/pairs/cohort_pairs_v2.npz \
  --gen-dir data/curated/zuominglei/pairs/gen_cellline_queue \
  --decoder model/decoders_local/zuominglei/cellline_ho \
  --patients P12,P13,P16 --out projects/zuominglei/runs/retrieval_cellline.json'
```
