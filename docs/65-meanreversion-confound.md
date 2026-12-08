# 65 · v2 实验与「回均值」伪信号（2026-12-08）

> 一句话：**冻结 CellGemma + 自训 decoder 的 5 折患者级 CV 表面上打赢了先验（0.472 vs 0.287），但消融证明它只学到了 `x_base` 的「回均值」——一个零参数的免训练基线（0.573）比它更强。**
> 这一条同时解释了此前所有「留出 r 只有 0.08–0.17」和「所有先验变体都赢不了」的现象。

---

## 1. v2 协议（论文对齐 + 患者级 CV）

| 项 | 设置 |
|---|---|
| 模型 | CellGemma 权重**冻结**，只训 Stage-2 decoder |
| 训练样本 | `micro_pairs.npz`（3,011 个 macro-pair，3-cell micro-pseudobulk）+ `gen_micro`（2,891 条生成列表）→ **1,848,793 个 (pair, gene) 行** |
| 输入 | 13 维：`sign, rank(同符号 1-based), N_up, N_down, task_one_hot(8), x_base` |
| 目标 | pair 级 `Δ = post − pre` |
| 损失 | 非对称 MSE（高估罚 50×）、Adam 1e-3、batch 256、1,000 updates |
| 切分 | **5 折患者级 CV**（17 个病人 → 4/4/3/3/3） |

### 结果（`projects/zuominglei/qc/v2_decoder_cv.json`）

| 折 | 留出病人 | n_pair | r_model | r_prior(留一) | A/B AUC |
|---|---|---:|---:|---:|---:|
| 0 | P04,P05,P13,P15 | 738 | 0.430 | 0.258 | 0.888 |
| 1 | P01,P06,P08,P10 | 662 | 0.479 | 0.340 | 0.917 |
| 2 | P16,P17,P20 | 469 | 0.501 | 0.272 | 0.950 |
| 3 | P09,P12,P18 | 451 | 0.406 | 0.285 | 0.868 |
| 4 | P03,P11,P19 | 571 | 0.547 | 0.282 | 0.977 |
| **均值** | | 2,891 | **0.472** | **0.287** | **0.920** |

看起来是「第一次稳定赢先验」，**但必须做消融**。

## 2. 消融（`v2_ablate.py`）

同一套 5 折，只改输入列：

| 变体 | 改动 | r |
|---|---|---:|
| `full` | 原样 | **0.472** |
| `no_xbase` | 把 `x_base` 列置 0 | **0.019** |
| `only_xbase` | 其余 12 列置 0，只留 `x_base` | **0.473** |
| `meanrev`（免训练） | `pred = −(pre − 同病人平均 pre)` | **0.573** |

结论：
1. 去掉 `x_base` 后信号**完全消失**（0.019）——模型没有从「列表/名次/符号」学到任何东西；
2. 只用 `x_base` 就复现 0.473——模型学到的是「表达越高越会往下走」；
3. **零参数的 `meanrev` 比训练过的网络更强（0.573 > 0.472）**。

## 3. 回均值基线 vs 现成 decoder（`meanrev_vs_model.py`，pair 级，n≈2,000）

| decoder | r_model | r_meanrev | 模型赢的 pair 数 |
|---|---:|---:|---:|
| `k562`（官方） | 0.074 | 0.525 | 22 / 1,957 |
| `micro_ho`（自训） | 0.267 | 0.528 | 83 / 2,013 |

→ **所有 decoder 都输给一个不需要任何模型的基线**。原因：3-cell micro-pseudobulk 的 log1p 值噪声极大，而 `Δ = post − pre` 与 `pre` 天然负相关（回归到均值）。

## 4. 条件级（82 个条件）复核（`meanrev_cond.py`）

把同一条件的 pair 平均后再比：

| 指标 | prior（同病人留一 Δ 均值） | meanrev |
|---|---:|---:|
| r（全基因） | **0.307** | 0.289 |
| r（top-5% \|Δ\|） | **0.433** | 0.349 |
| prior 赢的条件数 | 48 / 82 | — |

→ 条件级（≥50 细胞/条件）时回均值效应减弱，先验重新领先；但注意先验本身有 0.31–0.43，**任何 decoder 必须超过它才算有增量**。

## 5. 这对论文与他人复现意味着什么

- 论文的 decoder 输入里**也有 `x_base`**，而他们的评价也是「模型 vs mean-shift」——如果后者不含 `x_base` 条件化，那么「模型赢基线」就可能部分是回均值；
- 我们此前测得的 `cellline` 先验 0.442、留出 r 0.17 等数字，都需要在**同一 `x_base` 条件下**重新比较；
- `pooled normal` 负对照（第三方 `subho004`）本质也在查这个：模型对「打乱标签」是否还同样好。

## 6. 下一步（建议）

1. **公平比较协议**：所有对比都加 `meanrev` 与 `prior+meanrev` 两个免训练基线；decoder 的评价必须报告「增量 Δr = r_model − r_baseline」。
2. **去掉回均值可乘之机**：训练目标改为 `Δ − meanrev`（残差化），或让 `x_base` 只用「同病人均值」而不是单 pair 值（降低噪声）。
3. **用条件级（≥50 细胞）而不是 3-cell pair** 做最终评价；pair 级只用于训练。
4. 若以上之后 decoder 仍无增量 → 本队列的结论就是「CellGemma 列表无可用增量」，转「排序 + 不确定性」产品化（已在 `docs/58` 规划）。

## 7. 复跑命令（容器 `cellgemma`，`/work`）

```bash
export PYTHONPATH=/work/code
python code/scripts/pipeline/v2_decoder_cv.py \
  --pairs datasets/atlas-zuominglei/pairs/micro_pairs.npz \
  --gen-dir datasets/atlas-zuominglei/pairs/gen_micro \
  --out projects/zuominglei/qc/v2_decoder_cv.json
python code/scripts/pipeline/v2_ablate.py --pairs datasets/atlas-zuominglei/pairs/micro_pairs.npz \
  --gen-dir datasets/atlas-zuominglei/pairs/gen_micro --out projects/zuominglei/qc/v2_ablate.json
python code/scripts/pipeline/meanrev_vs_model.py --pairs datasets/atlas-zuominglei/pairs/micro_pairs.npz \
  --gen-dir datasets/atlas-zuominglei/pairs/gen_micro --decoder runs/zuominglei/decoders/micro_ho \
  --out projects/zuominglei/qc/meanrev_micro_ho.json
python code/scripts/pipeline/meanrev_cond.py --pairs datasets/atlas-zuominglei/pairs/micro_pairs.npz \
  --out projects/zuominglei/qc/meanrev_cond.json
```


## 8. 符号极性：不是常数，而是「解码器约定 × 列表约定」

`polarity_check.py`（不经过 decoder，直接比列表符号与条件级 Δ）：n=1,770,778 个基因-条件对，sign_acc **0.493**、Spearman(带符号名次, Δ) **−0.025** → 全局层面几乎无极性、略偏反。

`polarity_eval.py`（经过 decoder，15 个留出条件、sign_clamp）补跑：

| decoder | 原样 r | 符号取反 r |
|---|---:|---:|
| `k562`（官方） | **0.0337** | −0.0009 |
| `micro_ho`（自训） | 0.0169 | **0.1098** |

结论：官方 decoder 对「原样」略好、自训 decoder 对「取反」明显更好 —— 极性不是全局常数，而是**「列表约定」与「decoder 训练时见到的约定」叠加**的结果。因此：

- 不能用一个全局翻转去修所有 decoder；
- 任何跨 decoder 的比较，必须先用少量留出条件**逐 decoder 定标极性**，再固定。
