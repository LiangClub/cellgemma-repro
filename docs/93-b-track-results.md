# 93 · B 轨（亚群）生成与 decoder 结果

日期：2026-12-09 · 计算：212 容器 `cellgemma`（RTX 3090 24 GB）

## 1. 生成（四轨全部完成）

| 轨 | 目录 | 文件 | 完成(UTC) | 耗时 | 行数中位 | uniq/n 中位 | repeat_frac 中位 |
|---|---|---:|---|---:|---:|---:|---:|
| A_train | `runs/final/gen_a_train` | 67 | 12:43:44 | 2h33m | 4096 | 0.705 | 0.295 |
| A_hold | `runs/final/gen_a_hold` | 45 | 13:37:40 | 0h45m | 4096 | 0.666 | 0.334 |
| B_train | `runs/final/gen_b_train` | 150 | 19:14:43 | 5h44m | 2684 | 0.599 | 0.402 |
| B_hold | `runs/final/gen_b_hold` | 55 | 21:28:46 | 2h11m | 4096 | 0.574 | 0.425 |

总耗时 11h18m；<500 行 0/317、<50 行 0/317、`OutOfMemoryError` 0、Traceback 0。
参数：`regime=global`、`T=0.7`、`seed=0`、`max_new_tokens=8192`、`min_new_tokens=1000`（D7）、`batch=4`。

## 2. B 轨 decoder（`final_b_v2`）

训练：`anno_train150.npz`（150 条件 / 15 病人）+ `gen_b_train`，论文口径 `task=7, cap=150, lr=1e-3, α=50, batch=256, updates=1000, prior=global(train_only), x_base=prior`。
- `rows=22953`，内部留出 P14/P17（2/15）：`val rmse 0.757`、`val r 0.266`、`G-E rank_range 0.011`、`sign_effect 0.0146`。

评估：`anno_hold55.npz`（55 条件 / P12,P13,P16）+ `gen_b_hold`，`eval_custom.py --x-base prior --task-index 7`

| 指标 | 值 |
|---|---:|
| r_model | **0.4158** |
| r_prior_loo | **0.4159** |
| r_shuffled | **0.4231** |
| win rate | 31/55 |
| sign_acc | 0.7161 |
| overlap100 | 0.2387 |

## 3. 两轨并列（同一脚本 `eval_custom.py`，`--x-base prior --task-index 7`）

| 指标 | A 轨（大群，15 条件） | B 轨（亚群，55 条件） |
|---|---:|---:|
| r_model | 0.3466 | 0.4158 |
| r_prior_loo | 0.3399 | 0.4159 |
| Δ | +0.0067 | −0.0001 |
| r_shuffled | **0.4297** | **0.4231** |
| win rate | 9/15 | 31/55 |
| sign_acc | 0.6709 | 0.7161 |
| overlap100 | 0.1820 | 0.2387 |

（A 轨另有 `decoder_a_v2u1000.json` 口径：r_listed 0.3960 / prior 0.3893 / NR +0.0098，差异来自掩码与聚合方式，趋势一致。）

**共同结论**：两条轨都停在「与均值先验打平」，且 **`r_shuffled > r_model` 在两轨同时出现** —— decoder 输出里没有条件特异的基因信息，0.35–0.42 全部来自 `x_base` 的共享结构；把预测在条件间打乱反而更高，说明 δ̂ 的条件特异成分是噪声。

## 5. rank 维失效（两轨一致）

`rank_range`（名次维对输出的贡献幅度）A 0.025 / B 0.011，官方 decoder 为 1.44–4.21。原因是训练 `cap=150` 把 rank 分布压到 1–150（BN running_mean 73.2 / sd 43.6），而推理列表的名次中位 1,794（z≈39），模型在训练支持区外饱和；把训练 cap 放开（`final_a_v3`，125,580 行）后 r_listed 0.3880、NR −0.0038，**cap 不是瓶颈**，名次信号本身未被学到。

## 6. T/NK 塌陷跨数据集复现

A 轨 Tcell uniq/n 0.459（最差）、Myeloid 0.836（最好）；B 轨 T/NK 亚群 75 条 repeat_frac 中位 0.438 vs 非 T/NK 130 条 0.315。与疗效归因 AUC 0.827（Tcell 最高）对照 → 重复来自解码端模式塌陷，不是数据弱。

## 7. 复跑

```bash
# B 训练
python code/scripts/train_decoder.py --pseudobulk datasets/atlas-zuominglei/pairs/anno_train150.npz \
  --outputs runs/final/gen_b_train --out model/decoders_local/final_b_v2 --task-index 7 \
  --updates 1000 --batch 256 --lr 1e-3 --alpha 50 --cap 150 --prior global --prior-mode train_only \
  --x-base prior --split-by patient
# B 评估
python code/scripts/eval_custom.py --pairs datasets/atlas-zuominglei/pairs/anno_hold55.npz \
  --gen-dir runs/final/gen_b_hold --decoder model/decoders_local/final_b_v2 \
  --patients P12,P13,P16 --x-base prior --task-index 7 --out reports/decoder_b_v2.json
```

产物：`reports/gen_qc_final.md`、`reports/<track>_qc.md`、`reports/decoder_b_v2.json`、`reports/decoder_a_v2u1000.json`。
