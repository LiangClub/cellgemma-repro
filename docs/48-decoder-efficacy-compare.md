# 48 · 默认 MLP vs 我们训练的 MLP：疗效预测对比

> 2026-12-07 18:30–18:50，212 容器 `cellgemma`；脚本 `pipeline/efficacy_decoder_compare.py`。

## 协议

- 病人：`cohort_pairs_v2` 的 Pre 条件（覆盖 16 个有标签病人；MPR 12 / non-MPR 4）。
- 列表：同一份 `gen_cellline_queue`（cellline 先验注入生成），保证「只换 MLP，不换输入」。
- 每个条件用某个 decoder 解码后取 4 个特征：`n_listed`、`pred_l2`（δ 平均绝对值＝幅度）、`prior_corr`（δ 与 drug-blind 先验的相关）、`up_frac`。
- 病人级 = 该病人所有条件均值；模型 = 留一病人 + 折内选 2 特征 + L2=0.3（与 docs/47 同协议）。
- 对照：13 个官方 decoder + 我们自训的 `cellline_ho`。

## 结果（LOOCV AUC）

| Decoder | AUC(k=2) | n_listed | pred_l2 | prior_corr | up_frac |
|---|---:|---:|---:|---:|---:|
| tahoe | 0.417 | 0.58 | 0.79 | 0.65 | 0.27 |
| sciplex | 0.375 | 0.58 | 0.73 | 0.69 | 0.31 |
| **l1000** | **0.667** | 0.58 | 0.23 | 0.58 | 0.23 |
| emeraldbay | 0.438 | 0.58 | 0.79 | 0.56 | 0.56 |
| dong | 0.521 | 0.58 | 0.65 | 0.75 | 0.29 |
| parse | 0.146 | 0.58 | 0.71 | 0.58 | 0.56 |
| tisch | 0.208 | 0.58 | 0.65 | 0.50 | 0.35 |
| norman | 0.312 | 0.58 | 0.69 | 0.52 | 0.62 |
| k562 | 0.542 | 0.58 | **0.81** | 0.65 | 0.50 |
| hepg2 | 0.458 | 0.58 | 0.71 | **0.81** | 0.27 |
| jurkat | 0.354 | 0.58 | 0.75 | 0.60 | 0.46 |
| rpe1 | 0.396 | 0.58 | 0.62 | 0.58 | 0.27 |
| vcc | 0.312 | 0.58 | 0.67 | 0.62 | 0.54 |
| **cellline_ho（我们）** | 0.062 | 0.58 | 0.71 | 0.58 | 0.50 |

## 判读

1. **没有哪个 MLP 稳定占优**：k=2 的 AUC 在 **0.06–0.67** 之间乱跳，换一个 decoder 就从 0.67 掉到 0.15——在 16 个病人（4 个 non-MPR）上，2 维特征筛选本身就是噪声。
2. 单变量里 `pred_l2`（k562 0.81）与 `prior_corr`（hepg2 0.81）看着高，但同族其它 decoder 只有 0.6–0.7，**说明是选出来的，不是规律**。
3. 我们自训的 `cellline_ho` 的 k=2 AUC 0.062 不是"更差"，而是**同样不稳定的另一面**；它的单变量 pred_l2 0.71 与官方 decoder 同区间。
4. 结论：**在这个样本量下，"默认 MLP 更好"或"自训 MLP 更好"都无法成立**；MLP 选型不是瓶颈，样本量（尤其 4 个 non-MPR）才是。

## 对 docs/47 的影响

docs/47 里 "签名 15 维 → 0.673" 是另一套特征（不依赖 CellGemma 生成），它在同一协议下仍是最稳的一路；CellGemma 派生特征（无论哪家 MLP）都在 0.06–0.67 的噪声区间里，不能作为疗效证据。

## 复跑

```bash
docker exec cellgemma bash -lc 'cd /work && python code/scripts/pipeline/efficacy_decoder_compare.py'
# → projects/zuominglei/reports/efficacy_decoder_compare.json
```
