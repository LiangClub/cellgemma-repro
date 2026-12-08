# 92 路 A 轨：decoder 训练与留出评估（regime=global + min_new_tokens=1000）

> **口径声明**：本文件所有数字来自 v2 链——生成侧 `gen_pairs_bulk.py --regime global --min-new-tokens 1000`；训练侧 `runs/final/gen_a_train`（67 条件），评估侧 `runs/final/gen_a_hold`（15 条件 × M=3 = 45 文件）。
>
> **正式口径（2026-12-08 22:30 定名）**：`final_a_official = final_a_v2u1000`（`--updates 1000 --batch 256`，即论文 D9 的 1000 updates）。它与 `final_a_v2s` **权重逐位相同**（safetensors sha256 `22fdd0bd080ee60d…8eef33`），两者数字完全一致；本文表格凡标 v2s 处，与 official 等价。
>
> **`final_a_v2`（`--batch 4096` × 13192 行 = 3 updates）是偏离 D9 的配置错误**，仅作敏感性保留（§4b）。
>
> 旧 v1（`regime=unconditioned`、无 floor）全部结果**作废**，仅在附录保留一行 `r_listed=0.3953` 供追溯；旧文件在 `reports/decoder_a_uncond_SUPERSEDED.*`。
>
> 本文由 `code/scripts/pipeline/build_docs92_official.py` 依据 `reports/decoder_a_v2*.json`、`decoder_a_v2s*.json`、`decoder_a_v2u1000*.json`、`reports/rank_diag_a.json` 自动生成，不手抄数字。

---

## 0. 结论摘要

1. **G1 未达成（三种训练量都不成）**：official 主口径 r_listed = 0.3960（CI [+0.1770, +0.5746]），r_prior = 0.3893，NR = +0.0098（CI [-0.0179, +0.0349]，**含 0**）——1000 updates 下模型只追平 mean-shift 先验，没有超过。3 步版本（v2）更差：NR = -0.3382（CI [-0.5353, -0.1586]）。
2. **训练口径**：v2 = batch 4096 → 3 updates（偏离 D9，已在案）；v2s/official = `--updates 1000 --batch 256`，train67 内部按病人切 P06/P09 做 val（val_rows 1431、val_r 0.0110），实际优化步数 1000（train_summary.json:updates（真实优化步数））。
3. **lead 判据已触发 → 定论**：official 的 `r_model_only = 0.0346 < 0.05`，`sign_agree_r1 = 0.5134 < 打乱零分布 0.8404±0.0046`（z = -2.14）→ **Stage-1 基因列表在该队列（P12/P13/P16）上没有可用的增量信号**，不应再加训练量。
4. **两口径一致**：official 的 all = 0.3960 / max = 0.4168（r_prior 0.3984，NR +0.0172）；v2 的 all 0.2690 / max 0.2248——没有任何口径能过 G1。
5. **其它 gate**：G2 NOT SHOWN（r_all 0.2490 vs prior_all 0.2541）；G3 NOT SHOWN（sign_acc 0.5065 < 0.52，overlap100 0.3660）；G4 SHOWN（pooled Spearman 0.3985）；G5 pending（需 B 轨 decoder 注入）。
6. **消融在 1000 步下全部略差**：cap0 -0.0080（CI [-0.0189, +0.0011]）、e6 -0.0164（CI [-0.0262, -0.0073]）、e15 -0.0091、k562 -0.0071——3 步时代「多训练都更好」的推断只对 3 步版本成立，不是数据集普遍性质。
7. **rank 机制（新）**：见 §8。cap=150 训练只见过 rank 0–149（BN rank 均值 73.24、sd 43.6），而推理列表 rank 中位 1794、最大 3565（92.1% 行 >150）→ rank 维在推理时是 20× 以上的分布外输入；且 cap 内斜率也≈0（rank 1–50 均值 0.00143 vs 51–150 0.00211）。**判定：rank 特征截断到 150 与训练分布不匹配，且训练支持区内 rank 也没被学出信号。**
8. **修复动作**：训练与推理统一 rank 口径——训练侧不截断（或在 cap 后重算 rank，并把推理列表同样截到 150），训 `final_a_v3` 后重跑 G1/G2；在此之前 A 轨一切数字以 official（0.3960，NR CI 含 0）为准，不引用旧口径。

9. **v3 成对检验（§8.3）**：训练不截断（v3）与「训练 cap150 + 推理截 150/侧」（v3cap）都不能让 rank 斜率在 cap 内出现——in-cap rank Pearson 分别为 0.1123 / 0.0593，v3 全列表 0.0497（平），official 全列表 0.6807 是 rank>150 的单调外推而非信号。判定：**rank 仍平，cap 不是瓶颈**；G1 仍未过，NR 的 CI 仍跨 0。
## 1. 训练配置与产物

| decoder | 定位 | epochs/updates | batch | rows | cap | init | rank_range | sign_effect | mean\|δ̂\| |
|---|---|---|---|---|---|---|---|---|---|
| `final_a_v2` | 敏感性（D9 错误） | 1 epoch / 3.2 up | 4096 | 13192 | 150 | None | 0.11587 | 0.000414 | 0.15967 |
| `final_a_v2u1000` = `final_a_v2s` | **official** | 1000 updates | 256 | 13192 | 150 | None | 0.02513 | 0.009507 | 0.02107 |

- official 与 v2s 权重逐位相同：`22fdd0bd080ee60da77f72fd47156b8045da3ce562a2dfc27cf010efb78eef33` = v2s `22fdd0bd080ee60da77f72fd47156b8045da3ce562a2dfc27cf010efb78eef33` → True
- 训练行按「首次出现去重」：行数 13192（67 条件 × 每条件去重后约 197 行含 up/down 两侧，cap=150 截断）。
- 生成指纹：`gen_fingerprint.aggregate = 039a349fb6a0e1b1…`（45 文件）→ 可复现。

## 2. 评估口径

- 条件 15 个（15 条件 × M=3 = 45 条列表），`n_main=15`，退化 0、缺失 0。
- 真值 `true_delta = post.pb.mean − pre.pb.mean`（36129 基因）；先验 = cohort_train67 均值（train-only，排除 P12/P13/P16）。
- 主掩码：DEG（p_adj<0.05 & |log2FC|>0.25）∩ 列表基因；`mask_fallback` 次数 0。
- M=3，δ̂ = 每条列表解码后平均；第二口径 `--sample-select max` 只用最长一条。
- Pearson 在 delta 空间算（pre 侧不 clip）；配对 bootstrap 1000 次，条件级。

## 3. G1–G5 判定（official）

| gate | 判据 | 实测（official） | 判定 |
|---|---|---|---|
| G1 | r_model > r_prior 且差值 95% CI 下界 > 0（r_listed，delta 空间，主掩码） | r_listed 0.3960 vs r_prior 0.3893，差 +0.0067（CI [-0.0051, +0.0193]） | **NOT SHOWN** |
| G2 | r_all 差值 95% CI 下界 > −0.01 | r_all 0.2490 vs prior_all 0.2541，差 -0.0051（CI [-0.0123, +0.0018]） | **NOT SHOWN** |
| G3 | sign_acc_unclamped ≥ 0.52 且 overlap100 ≥ 0.05 | sign_acc 0.5065（CI [+0.4375, +0.5817]），overlap 0.3660 | **NOT SHOWN** |
| G4 | 跨条件 Spearman ≥ 0.1 | pooled Spearman 0.3985，逐条件均值 0.3577 | **SHOWN** |
| G5 | 外部基线（SIMBA/BioST） | — | **pending** |

> G4 是单调性指标，单独成立不构成「模型可用」证据，需与 G1/G3 一起看——而 G1/G3 均未过。

## 4. 主结果（official，两口径对比）

| 指标 | M=3 平均（all） | 仅 full 样本（max） |
|---|---|---|
| r_listed | +0.3960 | +0.4168 |
| r_prior | +0.3893 | +0.3984 |
| NR | +0.0098 | +0.0172 |
| r_model_only | +0.0346 | +0.0362 |
| r_resid | +0.1042 | +0.1093 |
| sign_acc_unclamped | +0.5065 | +0.5191 |
| sign_acc_list_self | +0.2699 | +0.2625 |
| overlap100 | +0.3660 | +0.4293 |
| r_all | +0.2490 | +0.2426 |
| r_prior_all | +0.2541 | +0.2541 |
| r_listed CI | [+0.1770, +0.5746] | [+0.2079, +0.5903] |
| NR CI | [-0.0179, +0.0349] | [-0.0264, +0.0635] |
| r_resid CI | [+0.0147, +0.2006] | [+0.0040, +0.2188] |

## 4b. 三代对照（唯一口径判定的依据）

| 指标 | v2（3 steps, batch 4096） | v2s（1000 steps, batch 256） | official = v2u1000（同权重） |
|---|---|---|---|
| r_listed | +0.2690 | +0.3960 | +0.3960 |
| r_prior | +0.3893 | +0.3893 | +0.3893 |
| NR | -0.3382 | +0.0098 | +0.0098 |
| r_model_only | +0.0159 | +0.0346 | +0.0346 |
| r_resid | +0.0179 | +0.1042 | +0.1042 |
| sign_acc_unclamped | +0.4747 | +0.5065 | +0.5065 |
| overlap100 | +0.4360 | +0.3660 | +0.3660 |
| rank_range | +0.1159 | +0.0251 | +0.0251 |
| NR CI | [-0.5353, -0.1586] | [-0.0179, +0.0349] | [-0.0179, +0.0349] |

## 5. 敏感性消融（相对 official 的 Δr_listed）

| 消融 | 实际步数 | r_listed | Δ vs official | Δ 的 95% CI |
|---|---|---|---|---|
| cap0 | 1000 | 0.3880 | -0.0080 | [-0.0189, +0.0011] |
| e6 | 312（6 epochs×52） | 0.3796 | -0.0164 | [-0.0262, -0.0073] |
| e15 | 1500 | 0.3869 | -0.0091 | [-0.0174, +0.0007] |
| k562 | 1000 | 0.3889 | -0.0071 | [-0.0135, -0.0007] |

> e6 是 1000-step 家族原本缺的那一条（6 epochs × 52 = 312 steps），本轮新训；其余三条取自同一 1000-step 训练家族。

## 6. 五条基线（official，同一掩码同一 Pearson）

| 基线 | r_listed |
|---|---|
| mean-shift（= r_prior） | +0.3893 |
| cellline（训练折内 Δ̄） | +0.5458 |
| 频率（drug-blind） | +0.1125 |
| 打乱（同条件列表打乱名字） | +0.3995 |
| 恒 up | +0.3979 |

- 对照：`sign_agree_r1 = 0.5134`（CI [+0.4569, +0.5718]），打乱零分布 0.8404±0.0046，条件错配零分布 0.5256±0.0057（z = -2.14）。

## 7. 逐条件（official，主掩码）

| 条件 | n_listed | n_mask | r_listed | r_prior | NR | sign_acc | overlap100 |
|---|---|---|---|---|---|---|---|
| P12__Bcell | 3171 | 687 | +0.6731 | +0.7113 | -0.1322 | 0.378 | 0.060 |
| P12__Epithelial | 2210 | 1291 | +0.5788 | +0.5293 | +0.1051 | 0.578 | 0.100 |
| P12__Myeloid | 541 | 556 | +0.4861 | +0.4842 | +0.0037 | 0.471 | 0.040 |
| P12__Stromal | 585 | 147 | +0.7475 | +0.7463 | +0.0046 | 0.599 | 0.670 |
| P12__Tcell | 1737 | 142 | +0.8201 | +0.8115 | +0.0456 | 0.444 | 0.650 |
| P13__Bcell | 2572 | 661 | +0.5040 | +0.4664 | +0.0703 | 0.339 | 0.050 |
| P13__Epithelial | 2899 | 1870 | +0.3986 | +0.4124 | -0.0236 | 0.275 | 0.020 |
| P13__Myeloid | 1683 | 272 | +0.6206 | +0.6208 | -0.0004 | 0.346 | 0.180 |
| P13__Stromal | 1008 | 92 | +0.5582 | +0.5480 | +0.0227 | 0.484 | 1.000 |
| P13__Tcell | 1658 | 263 | +0.7053 | +0.7016 | +0.0126 | 0.376 | 0.190 |
| P16__Bcell | 2163 | 139 | +0.5622 | +0.5782 | -0.0379 | 0.532 | 0.650 |
| P16__Epithelial | 3024 | 1901 | -0.0874 | -0.1039 | +0.0150 | 0.649 | 0.010 |
| P16__Myeloid | 2260 | 675 | -0.2308 | -0.2229 | -0.0064 | 0.705 | 0.010 |
| P16__Stromal | 850 | 115 | +0.3239 | +0.2732 | +0.0697 | 0.774 | 0.860 |
| P16__Tcell | 1653 | 88 | -0.7204 | -0.7172 | -0.0018 | 0.648 | 1.000 |

## 8. rank 机制诊断（reports/rank_diag_a.json）

### 8.1 BN 实参对照（rank 维 = 第 1 维，x_base = 第 12 维）

| 模型 | rank running_mean | rank running_var（sd） | x_base mean / var |
|---|---|---|---|
| v2 | 25.196 | 652.0（25.5） | 0.128 / 0.8255 |
| v2s | 73.242 | 1904.3（43.6） | 0.394 / 0.4960 |
| k562 | 489.317 | 194279.9（440.8） | 0.773 / 0.8216 |

### 8.2 rank 桶上的 δ̂（45 条留出列表，signal-clamp）

| 模型 | 1–50 | 51–150 | 151–300 | 301–600 | 601+ | cap 内 Pearson(rank,δ̂) |
|---|---|---|---|---|---|---|
| v2 | +0.00803 | +0.01186 | +0.01072 | +0.02132 | +0.02318 | +0.0177 |
| v2s | +0.00143 | +0.00211 | +0.00183 | +0.00292 | +0.00365 | +0.0262 |
| k562 | +0.00337 | +0.00390 | +0.00406 | +0.00544 | +0.00381 | +0.0031 |

- 训练列表（`gen_a_train`，67 文件）：中位 1794、最大 3565、92.1% 的行 rank>150。
- 结论：**rank 特征截断到 150 与训练分布不匹配**（训练 BN rank≈73/43.6，推理中位 rank≈1794 → z≈39 vs 训练最大 z≈1.7，20× 以上分布外）；同时 cap 内斜率≈0，说明该维在训练支持区内也没被学出信号。官方 k562 在同样列表上 rank 桶同样平，说明「rank 单调性」在本数据上本就不成立——修口径是必要的，但不保证换来增量。

### 8.3 v3 成对检验：训练不截断 vs 推理截断（reports/decoder_a_v3*.json + rank_diag_v3.json）

| 组 | 训练 | 推理 | r_listed | r_prior | NR [95% CI] | r_model_only | r_resid | sign_acc | in-cap rank Pearson | 全列表 rank Pearson |
|---|---|---|---|---|---|---|---|---|---|---|
| `final_a_v3` | cap **0**（不截断，rows 125580） | 不截断 | +0.3880 | +0.3893 | -0.0038 [-0.0161, +0.0080] | -0.0368 | +0.0368 | +0.5368 | +0.1123 | +0.0497 |
| `final_a_v3cap` = official | cap 150（rows 13192） | 不截断 | +0.3960 | +0.3893 | +0.0098 [-0.0179, +0.0349] | +0.0346 | +0.1042 | +0.5065 | +0.1146 | +0.6807 |
| `final_a_v3cap` = official | cap 150 | **截 150/侧**（list-cap） | +0.3189 | +0.3162 | +0.0003 [-0.0126, +0.0121] | -0.0393 | +0.0610 | +0.5071 | +0.0593 | （同 in-cap，无 >150 行） |

- v3cap 与 official **权重逐位相同**（同一命令同 seed 重训，sha256 相同）→ v3cap 不是新模型，它是「cap150 训练」的复现；v3 才是新变量（cap 0）。
- **G 判定（v3 线）**：G1 NOT SHOWN（NR −0.0038，CI [−0.0161, +0.0080]）、G2 SHOWN（Δr_all −0.0009，CI [−0.0037, +0.0018]，等于先验）、G3 SHOWN、G4 SHOWN。**G2/G3 的 SHOWN 是退化产物**：v3 的 δ̂ 近似常数（bucket 均值 −0.005…−0.001、rank_range 0.0016），pred ≈ prior，sign_acc/overlap 测的是先验而不是模型；口径上应以 G1 与 r_model_only（−0.0368）为准。

| rank 桶 | `final_a_v3`（不截断） | official（不截断） | official（截 150/侧） |
|---|---|---|---|
| 1–50 | -0.00507 | -0.00463 | -0.00627 |
| 51–150 | -0.00207 | -0.00111 | -0.00231 |
| >150（151–300） | -0.00097 | +0.00155 | — |
| >150（301–600） | -0.00112 | +0.02161 | — |
| >150（601+） | -0.00122 | +0.05981 | — |
| ≤150 均值 | -0.00311 | -0.00233 | -0.00368 |
| >150 均值 | -0.00117 | +0.04568 | —（已截断） |

**结论（二选一，取 B）**：**rank 仍平，cap 不是瓶颈**。
- v3（训练不截断）把 official 的「>150 单调外推」（桶均值 0.0016→0.0216→0.0598）压平（−0.0051→−0.0021→−0.0012），但 in-cap 斜率只有 0.1123，全列表 0.0497 ≈ 0 → **放宽 cap 没有让 rank 学到信号**。
- 「训练 cap150 + 推理截 150/侧」严格对齐后 in-cap Pearson 0.0593（比不截断推理的 0.1146 更低），r_listed 0.3189、NR +0.0003（CI [−0.0126, +0.0121]），同样不过 G1。
- 因此 official 报出的「全列表 rank Pearson 0.6807」必须按**外推伪相关**解读，不能当模型证据；任何引用 rank 灵敏度的地方统一用 in-cap 口径（official 0.1146 / v3 0.1123 / cap 对齐 0.0593）或 §8.2 的桶均值。

## 9. 复跑命令

```bash
cd /work
# official：1000 updates（= v2s 同权重）
python code/scripts/train_decoder.py \
  --pseudobulk datasets/atlas-zuominglei/pairs/cohort_train67.npz \
  --outputs runs/final/gen_a_train --out model/decoders_local/final_a_v2u1000 \
  --task-index 7 --updates 1000 --batch 256 --lr 1e-3 --alpha 50 --cap 150 \
  --prior global --prior-mode train_only --x-base prior \
  --split-by patient --holdout-patients P06,P09

# 评估（official）
python code/scripts/pipeline/eval_final.py \
  --pairs datasets/atlas-zuominglei/pairs/cohort_hold15.npz \
  --gen-dir runs/final/gen_a_hold \
  --prior-from datasets/atlas-zuominglei/pairs/cohort_train67.npz \
  --decoder model/decoders_local/final_a_v2u1000 \
  --also-decoder cap0=model/decoders_local/final_a_v2s_cap0 \
  --also-decoder e6=model/decoders_local/final_a_v2u1000_e6 \
  --also-decoder e15=model/decoders_local/final_a_v2s_e15 \
  --also-decoder k562=model/decoders_local/final_a_v2s_k562 \
  --out reports/decoder_a_v2u1000.json --track A

# rank 诊断
python code/scripts/pipeline/diag_rank_buckets.py \
  --decoder v2=model/decoders_local/final_a_v2 \
  --decoder v2s=model/decoders_local/final_a_v2s \
  --decoder k562=model/decoders/k562 --out reports/rank_diag_a.json
```

### 9.1 v3 成对检验（cap 不截断 / 训练 cap150 + 推理截 150）

```bash
# 1) 训练：cap 0（不截断）与 cap 150（复现 official）
BASE="--pseudobulk datasets/atlas-zuominglei/pairs/cohort_train67.npz \
  --outputs runs/final/gen_a_train --task-index 7 --batch 256 --lr 1e-3 --alpha 50 \
  --prior global --prior-mode train_only --x-base prior --split-by patient \
  --holdout-patients P06,P09 --updates 1000"
python code/scripts/train_decoder.py $BASE --cap 0   --out model/decoders_local/final_a_v3
python code/scripts/train_decoder.py $BASE --cap 150 --out model/decoders_local/final_a_v3cap
# 2) 评估：全列表口径（v3 主，带 v3cap / official 两个 also-decoder）
python code/scripts/pipeline/eval_final.py --pairs datasets/atlas-zuominglei/pairs/cohort_hold15.npz \
  --prior-from datasets/atlas-zuominglei/pairs/cohort_train67.npz --prior-exclude-patients P12,P13,P16 \
  --gen-dir runs/final/gen_a_hold --decoder model/decoders_local/final_a_v3 \
  --also-decoder v3cap=model/decoders_local/final_a_v3cap \
  --also-decoder official=model/decoders_local/final_a_v2u1000 \
  --track A --n-boot 1000 --sample-select all --out reports/decoder_a_v3.json
# 3) 评估：推理截 150/侧（--list-cap 150，v3cap 主）
python code/scripts/pipeline/eval_final.py ... --list-cap 150 \
  --decoder model/decoders_local/final_a_v3cap --also-decoder v3=... --also-decoder official=... \
  --out reports/decoder_a_v3_cap150.json
# 4) rank 诊断（桶均值 + in-cap/全列表 Pearson）
python code/scripts/pipeline/diag_rank_v3.py --pairs ... --prior-from ... --gen-dir runs/final/gen_a_hold \
  --decoder v3=model/decoders_local/final_a_v3 --decoder v3cap=model/decoders_local/final_a_v3cap \
  --decoder official=model/decoders_local/final_a_v2u1000 --out reports/rank_diag_v3.json
```

驱动脚本：`_tmp_dec/run_a_v3.sh`，日志 `logs/decoder_eval/a_v3.log`。

## 附录：产物与作废记录

| 文件 | 内容 |
|---|---|
| `reports/decoder_a_v2u1000.json` | **official**（all 口径）+ 四消融 |
| `reports/decoder_a_v2u1000_full.json` | official（max 口径） |
| `reports/decoder_a_v2s.json` / `_full` | 同权重，历史命名 |
| `reports/decoder_a_v2.json` / `_full` | v2（3 步敏感性） |
| `reports/rank_diag_a.json` | rank 机制诊断 |
| `reports/decoder_a_uncond_SUPERSEDED.*` | 旧 unconditioned 口径（作废，仅追溯） |

> 旧 v1 口径（unconditioned）唯一保留数字：r_listed = 0.3953（不同生成链，不可与本表互认）。
