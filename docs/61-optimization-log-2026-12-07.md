# 优化日志 2026-12-07 夜间：头截断、符号口径、自训 decoder 退化

> 对应 `docs/WORKLOG.md` 的 E-N1 / E-N2 / E-N3。所有数字来自 212 容器内实跑，命令附在每节末尾。

## 一、E-N1：头截断不成立（阴性结果）

假设（来自 cellgemma-measured）：tahoe 只有前 167 条可靠，截断应提升。

| 使用条数 | n 条件 | 平均 r |
|---|---:|---:|
| 全部 | 79 | **0.0832** |
| 前 167 | 43 | 0.0771 |
| 前 100 | 45 | 0.0713 |
| 前 50 | 46 | 0.0707 |
| 前 20 | 47 | 0.0758 |

逐条件「赢全列表」的次数：16/47、19/46、19/45、19/43 —— 约四成，接近随机。

**结论**：measured 的可靠长度是「细胞系药物筛选」口径；患者肿瘤队列里尾部并不更差，截断没有收益。产品侧不必按 167 截断，但可以按「先验覆盖 + 生成长度」做动态截断。

命令：
```bash
python code/scripts/pipeline/head_eval.py --pairs data/curated/zuominglei/pairs/cohort_pairs_v2.npz \
  --gen-dir data/curated/zuominglei/pairs/gen_cellline_queue \
  --decoder model/decoders_local/zuominglei/cellline_ho \
  --out projects/zuominglei/runs/head_eval_cellline --ks 0,20,50,100,167
```

## 二、E-N2：列表符号相对「总 Δ」是反向的

单条件 P01__Bcell（512 条）：

| 列表方向 | 基因数 | 该处真实 Δ 均值 |
|---|---:|---:|
| `+` | 约 250 | **−0.099** |
| `−` | 约 250 | **+0.051** |

全 79 条件：

| 比较对象 | 平均 r |
|---|---:|
| δ̂ vs 总 Δ | 0.083 |
| δ̂ vs 残差（总 Δ − 留一先验） | 0.100 |
| 符号准确率 | 0.006（δ̂ 几乎为 0） |

**解释**：生成时用了 cellline 先验（`Mean Cell Line prediction`），模型的 `+/-` 是**相对先验**的残差方向，不是相对对照的方向；直接拿总 Δ 比符号必然反向。要评估必须 `pred = prior + δ̂` 再比（这也是 `eval_custom --x-base prior` 的做法）。

**动作**：所有「文本符号准确率」的旧数字（0.50 那批）要重算成「对残差」口径，否则会低估；这条已写进 WORKLOG 待办 3。

## 三、E-N3：自训 `cellline_ho` 退化成「输出 0」

| decoder | 79 条件平均 |δ̂| |
|---|---:|
| `model/decoders_local/zuominglei/cellline_ho` | **0.00065** |
| `model/decoders/norman`（对照） | 有量级（0.01–0.1） |

同一批列表换官方 decoder 就有量级 → 问题在我们自训的那个：1,000 updates + `cap 150` + `min-delta 0.05` + prior 模式。可能原因：
1. 训练 target 被 prior 口径污染（`x_base + δ` 里 δ 的定义与导出时的 `true_delta` 不一致）；
2. `cap 150 + min-delta 0.05` 过滤后，剩余基因的残差均值贴近 0，模型学成常数 0；
3. BN 塌缩（`--freeze-bn` 与 1,000 步叠加）。

因此，之前用 `cellline_ho` 得到的 0.25 / 0.17 这些数，需要用未退化 decoder 或修好后的 decoder 复核。

## 四、下一步（WORKLOG 已同步）

1. 打印 `cellline_ho` 训练 target 的 mean/std 与每步 loss，确认是否恒 0；
2. 用 `norman`/`k562` decoder 重做 `prior + α·δ̂` 的 α 扫描（未退化样本）；
3. 20 个条件抽样，量化「列表符号 vs 总 Δ / 残差」的一致率，写成产物；
4. 汇总 `docs/59`（public-scan2）与 `docs/60`（monotone-conformal）两个子智能体结果，决定校准层是否上线。
