> **归档（2026-12-08 18:50）**：此文档记录的是 `regime=unconditioned` + `min_new_tokens=500` 的旧口径结果，**数字全部作废**，仅保留方法演进轨迹；现行结果见 `92-results-a.md`。


> **口径状态：本文档当前内容基于旧口径（`regime=unconditioned`），已作废，保留作对照。**
> 用户裁定 Stage-1 必须与论文一致（prompt 含 `Mean Global prediction:` 先验块，`regime=global`），全部列表正在按 global 重生成，A 轨将用同一套 `train_decoder.py` 参数重训 `final_a`（含 cap0/e6/e15/k562 四个敏感性）并重跑 `--track A` 评估。
> 作废快照：`reports/decoder_a_uncond_SUPERSEDED.json`（及 `_SUPERSEDED` 后缀的 csv/diag）。新版结果写入 `reports/decoder_a.json` 后，本文档 §5–§11 会整段替换。
# 92 A 轨 decoder 结果（cohort_pairs → 15 留出条件）

> **状态（v2，2026-12-08）**：A 轨训练 + 评估完成。**n_main = 12 / 15**——15 条留出条件全部有生成列表（`missing_conditions = []`），其中 3 条因生成质量退化（列表 < 50 条）不进主统计，但仍写进 CSV/JSON 并在 §7 单列。数值唯一来源 `reports/decoder_a.json`。
> **v1 → v2 更正**：v1 的 `sign_acc` 是在 `sign_clamp=True` 下测的，等于复述列表自带的符号，不是 decoder 学到的方向；v2 把它改名 `sign_acc_list_self`，并把 G3 改为在 `sign_clamp=False` 下测的 `sign_acc_unclamped`。**v1 的任何 sign_acc 数字都不可引用。**
> 生成侧由 gen-runner 负责（`runs/final/gen_a_hold`），本文件只记录 decoder 侧真实运行结果，不调参、不凑数。
> 闸门判据取自 `docs/90` §4（G2 以 CI **下界** 为准）：G1 `r_model > r_prior` 且差值 CI 下界 > 0；G2 `r_all` 差值 CI 下界 > −0.01；G3 `sign_acc_unclamped ≥ 0.52` 且 `overlap100 ≥ 0.05`；G4 跨条件 Spearman ≥ 0.1；G5 Track-B r ≥ 0.5。**只写 SHOWN / NOT SHOWN / pending**。

## 1. 训练

单卡被生成任务占用，训练全程 CPU（容器 `cellgemma`，torch 2.6.0+cu124，`--device cpu` 由脚本自动选择）。主口径与四个敏感性共用同一份训练列表（`gen_micro`，82 条件 × 40 采样 = 2891 条列表）。

| 名称 | 变体 | epochs | cap | init | rows | val_r | val_rmse | rank_range | sign_effect |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `final_a` | 主口径 | 1 | 150 | — | 565 920 | 0.1143 | 0.54064 | 0.0459 | 0.0294 |
| `final_a_cap0` | 不截断 | 1 | 0 | — | 1 848 793 | 0.1031 | 0.44710 | 0.0105 | 0.0017 |
| `final_a_e6` | 长训练 | 6 | 150 | — | 565 920 | 0.1466 | 0.53965 | 0.1264 | 0.0298 |
| `final_a_e15` | 更长训练 | 15 | 150 | — | 565 920 | 0.1661 | 0.53886 | 0.0938 | 0.0260 |
| `final_a_k562` | 迁移初始化 | 1 | 150 | `model/decoders/k562` | 565 920 | 0.0940 | 0.54140 | 0.0627 | 0.0283 |

- 划分：`--split-by patient --holdout-patients P12,P13,P16` → 训练 443 380 行 / 验证 122 540 行；先验 Δ̄ 只在 67 个训练折条件（15 位患者）上估计，未触碰留出患者。
- 参数量 2 645（BN + 32×32×32 + 输出），`--alpha 50` 为论文非对称 MSE 的过冲权重。
- 实际优化步数：`ceil(565 920 / 4096) × 1 ≈ 138` 步（写在 `params.updates`）；`--updates 0` 只是「用 epochs 路径」的标记，不是步数。
- 五个 decoder 的 `train_summary.json` 与权重都在 `model/decoders_local/`。

## 2. 评估口径

- 真值 δ = `pert_pb.mean(1) − pre_pb.mean(1)`（配对体，profile 级）。
- 先验 = `cohort_pairs.npz` 训练折（排除 P12/P13/P16）δ 的均值；**`x_base = clip(x_pre + prior, 0)`**，与 `train_decoder.py:101-113` 同式。
- 列表解码：每个条件读 `gen_<cond>_s{0,1,2}.txt`，`parse_gene_list` 解析为 `[(sign,gene)]`，**按基因名去重（保留首次出现）** 后 `Decoder.reconstruct(sign_clamp=True, rank_scope="sign", task_index=7)`，δ̂ 取 M=3 个采样的均值。
- 预测与相关都在 **delta 空间**：`pred = prior + δ̂`（不 clip；clip 版只在需要「预测谱」时用），`r = pearson(pred[mask], δ_true[mask])`。
- 主掩码 = 列表内基因 ∩ DEG 掩码（`degs_holdout.csv`：`p_val_adj < 0.05 且 |avg_log2FC| > 0.25`，按 `P_ID, celltype` 取）；交集 < 30 时退化为列表内基因并记 `mask_fallback=True`。
- `NR = (r_model − r_prior) / (1 − r_prior)`（`docs/17` 的口径，与 `LiangClub analyze_vectors.py` 一致）。
- 置信区间：条件级配对 bootstrap 1 000 次（seed 0，percentile 2.5/97.5）。
- 退化条件（任一采样列表 < 50 条）**不进主统计**，但仍写进 CSV/JSON 并单列；主统计与全条件两个版本都在 JSON 里（`eval.aggregate` / `eval.aggregate_all`）。
- 方向指标分两套：`sign_acc_list_self`（`sign_clamp=True`，度量列表符号质量，**自我实现**）与 `sign_acc_unclamped`（`sign_clamp=False`，度量 decoder 学到的方向，**G3 用这个**）。
- `r_model_only = corr(δ̂, δ_true)`、`r_resid = corr(δ̂, δ_true − prior)`：直接回答「列表是否提供了先验之外的信息」，比 `r_listed` 更少被先验吸收。
- **与 `eval_cohort_decoder.py` 的关系**：该脚本（external-agent 维护）此前把 `x_base` 传成只有 `pre`、漏了 `+Δ̄`，与 `train_decoder.py:101-113` 不一致；本文件的数字全部来自修正后的 `x_base = clip(pre + prior, 0)`。**两套数字不可互认**，引用时必须注明口径。

## 3. 与命令字面差异（两处，均已最小化处理）

| # | 字面命令 | 实际执行 | 原因 |
|---|---|---|---|
| D1 | `--outputs datasets/atlas-zuominglei/pairs/gen_micro` | `--outputs datasets/atlas-zuominglei/pairs/gen_micro_flat` | `train_decoder.py:103` 只 glob `gen_{cond}_s*.txt`，而 `gen_micro` 的 40 个采样是 `gen_<cond>__<NNN>_s0.txt`。`gen_micro_flat/` 是**符号链接视图**（2891 条，零拷贝），把命名映射成 `gen_<cond>_s<k>.txt`；不改任何既有脚本。`code/scripts/pipeline/program_eval_m3.py` 早已假设存在这种 "s0 全指向同一文件" 的视图。 |
| D2 | `--init model/decoders/k562/model.safetensors` | `--init model/decoders/k562` | `Decoder.from_dir()` 要求目录；传文件会 `FileNotFoundError: … 下没有 .safetensors`。权重与主口径其余参数完全一致。 |

另注：`gen_micro` 覆盖全部 82 个条件（含留出患者），但 `--split-by patient` 使 P12/P13/P16 的行只进验证集（val_rows 122 540），**不参与权重更新**，也不参与先验估计（`--prior-mode train_only`）。

## 4. 复跑命令

```bash
# 训练（主口径）
python code/scripts/train_decoder.py \
  --pseudobulk datasets/atlas-zuominglei/pairs/cohort_pairs.npz \
  --outputs datasets/atlas-zuominglei/pairs/gen_micro_flat \
  --out model/decoders_local/final_a --task-index 7 --epochs 1 --batch 4096 --lr 1e-3 \
  --alpha 50 --cap 150 --prior global --prior-mode train_only --x-base prior \
  --split-by patient --holdout-patients P12,P13,P16
# 敏感性：分别加 --cap 0 / --epochs 6 / --epochs 15 / --init model/decoders/k562
#        （--out 换成 final_a_cap0 / final_a_e6 / final_a_e15 / final_a_k562）

# 评估（15 条件 × 5 decoder × 6 基线 + bootstrap 1000）
python code/scripts/pipeline/eval_final.py \
  --pairs datasets/atlas-zuominglei/pairs/cohort_hold15.npz \
  --prior-from datasets/atlas-zuominglei/pairs/cohort_pairs.npz \
  --gen-dir runs/final/gen_a_hold --decoder model/decoders_local/final_a \
  --also-decoder cap0=model/decoders_local/final_a_cap0 \
  --also-decoder e6=model/decoders_local/final_a_e6 \
  --also-decoder e15=model/decoders_local/final_a_e15 \
  --also-decoder k562=model/decoders_local/final_a_k562 \
  --track A --tag a_hold15_v2 --n-boot 1000 --seed 0 \
  --out /work/reports/decoder_a.json --csv /work/reports/decoder_a.csv \
  --baseline-csv /work/reports/decoder_a_baselines.csv \
  --ablations-csv /work/reports/decoder_a_ablations.csv

# 诊断（秩敏感性 / rank_scope / cap / 幅度）
python code/scripts/pipeline/diag_decoder_rank.py \
  --pairs datasets/atlas-zuominglei/pairs/cohort_hold15.npz \
  --prior-from datasets/atlas-zuominglei/pairs/cohort_pairs.npz \
  --gen-dir runs/final/gen_a_hold --cond P12__Epithelial \
  --decoder main=model/decoders_local/final_a \
  --decoder cap0=model/decoders_local/final_a_cap0 \
  --decoder e6=model/decoders_local/final_a_e6 \
  --decoder e15=model/decoders_local/final_a_e15 \
  --decoder k562=model/decoders_local/final_a_k562 \
  --out /work/reports/decoder_a_diag.json
```

产出：`reports/decoder_a.json`（track / primary / baselines / controls / gates / params / training / provenance / eval / gates_detail / ablations）、`reports/decoder_a.csv`（逐条件）、`reports/decoder_a_baselines.csv`（逐条件六基线）、`reports/decoder_a_ablations.csv`（逐条件四敏感性）、`reports/decoder_a_diag.json`。

## 5. 生成质量（`runs/final/gen_a_hold`，M=3，45 个文件）

| 条件 | 原始条数（去重前） | 去重后 | 重复移除 | 采样一致率 | 去重后中位 | 掩码 | 退化 | 掩码回退 |
|---|---|---|---:|---:|---:|---:|---|---|
| `P12__Bcell` | 4095,4094,4095 | 2298,3145,2697 | 4144 | 0.382 | 2697 | 618 | 否 | 否 |
| `P12__Epithelial` | 4096,4094,4095 | 2886,3456,3470 | 2473 | 0.076 | 3456 | 1514 | 否 | 否 |
| `P12__Myeloid` | 4096,4096,4096 | 2543,3217,3216 | 3312 | 0.117 | 3216 | 1992 | 否 | 否 |
| `P12__Stromal` | 4096,4096,4096 | 3087,2493,2680 | 4028 | 0.111 | 2680 | 296 | 否 | 否 |
| `P12__Tcell` | 23,190,42 | 23,189,42 | 1 | 0.124 | 42 | 227 | 是 | 是 |
| `P13__Bcell` | 4089,4096,83 | 2969,2943,83 | 2273 | 0.009 | 2943 | 835 | 否 | 否 |
| `P13__Epithelial` | 4096,4096,4096 | 2792,2641,2182 | 4673 | 0.119 | 2641 | 2276 | 否 | 否 |
| `P13__Myeloid` | 4096,4096,4096 | 2744,3289,3256 | 2999 | 0.229 | 3256 | 490 | 否 | 否 |
| `P13__Stromal` | 113,4096,4096 | 113,2620,2784 | 2788 | 0.043 | 2620 | 211 | 否 | 否 |
| `P13__Tcell` | 114,10,176 | 113,10,176 | 1 | 0.027 | 113 | 47 | 是 | 否 |
| `P16__Bcell` | 4096,4096,4095 | 3371,3087,2898 | 2931 | 0.105 | 3087 | 230 | 否 | 否 |
| `P16__Epithelial` | 4096,4096,4096 | 3577,3526,3606 | 1579 | 0.226 | 3577 | 1744 | 否 | 否 |
| `P16__Myeloid` | 4096,2899,4096 | 3403,2377,3214 | 2097 | 0.060 | 3214 | 1215 | 否 | 否 |
| `P16__Stromal` | 4096,4096,4096 | 2934,3058,2936 | 3360 | 0.171 | 2936 | 137 | 否 | 否 |
| `P16__Tcell` | 12,43,109 | 12,43,109 | 0 | 0.087 | 43 | 154 | 是 | 是 |

- 原始列表绝大多数停在 **≈4096 个基因处 EOS**（prompt 里写死的 4096 上限，`list_cap_genes`），并非 8192 token 上限；中位 4096 条/文件，**尾部进入重复循环**；去重把中位长度压到 2936 条，平均每条文件移除 815 条重复。
- 生成 regime 为 `unconditioned`（`gen_pairs_bulk.py` 内硬编码，无 CLI 开关，A/B 两轨同脚本故一致）；采样 `T=0.7, do_sample=True`，每条件 3 个样本。
- 三个 T 细胞条件（P12/P13/P16__Tcell）列表 < 50 条，判 `degenerate`，不进主统计：`P12__Tcell`、`P13__Tcell`、`P16__Tcell`。它们仍完整写进 CSV/JSON（`n_main_statistics` 之外单列）。
- 采样间一致率 `sample_agreement` 全队列中位 0.111，即同一条件三次采样的基因集合重叠很低——生成只在“通路层面”稳定，不在“基因身份”上稳定。
- `missing_conditions = []`：15 条留出条件全部有列表，无缺失。

## 6. 干净闸门 G1–G5

| 闸门 | 判据（`docs/90` §4） | 实测 | 判定 |
|---|---|---|---|
| G1 | `r_listed > r_prior` 且差值 CI 下界 > 0 | r_listed 0.3953 vs r_prior 0.3978；Δ -0.0026 | **NOT SHOWN** |
| G2 | `r_all` 差值 CI **下界** > −0.01 | r_all 0.2194 vs prior_all 0.2628；Δ -0.0434 | **NOT SHOWN** |
| G3 | `sign_acc_unclamped ≥ 0.52` 且 `overlap100 ≥ 0.05` | sign_acc_unclamped 0.4514；overlap100 0.2017 | **NOT SHOWN** |
| G4 | 跨条件 Spearman ≥ 0.1 | 0.2815 | **SHOWN** |
| G5 | Track-B r ≥ 0.5 | B 轨未产出 | **pending** |

- 方向一致率两套口径：`sign_acc_unclamped = 0.4514`（真实方向，G3 用）；`sign_acc_list_self = 0.3489`（`sign_clamp=True`，等于复述列表符号，不可用作证据）。
- 附加方向证据：`sign_acc_pred_unclamped = 0.5637`（prior+δ̂ 的方向，主统计 12 条均值），说明**方向主要由先验提供**，δ̂ 自身的无 clamp 方向低于 0.5。
- 路线一致性对照：与官方 k562 decoder 的同基因符号一致率 `sign_agree_r1 = 0.5694`（CI 0.521–0.623），条件错配（derangement）零分布 0.542 ± 0.0034（z = 8.00）；基因名打乱零分布 0.853 ± 0.0031。

## 7. 逐条件指标（主统计 = 非退化 12 条）

| 条件 | n_listed | 掩码 | r_listed | r_prior | NR | r_model_only | r_resid | sign_acc_unclamped | overlap100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P12__Bcell` | 2298 | 618 | 0.7465 | 0.7374 | 0.0348 | 0.0416 | 0.0880 | 0.4360 | 0.2500 |
| `P12__Epithelial` | 2886 | 1514 | 0.5034 | 0.4856 | 0.0346 | 0.1416 | 0.1493 | 0.4616 | 0.0300 |
| `P12__Myeloid` | 2543 | 1992 | 0.4001 | 0.4569 | -0.1047 | -0.1100 | -0.0829 | 0.3569 | 0.0100 |
| `P12__Stromal` | 3087 | 296 | 0.7906 | 0.7905 | 0.0006 | 0.1254 | 0.1344 | 0.4223 | 0.2400 |
| `P12__Tcell` (退化) | 23 | 227 | 0.4032 | 0.3939 | 0.0153 | -0.0743 | 0.1976 | 0.4901 | 0.5700 |
| `P13__Bcell` | 2969 | 835 | 0.3913 | 0.3981 | -0.0113 | 0.0771 | 0.0536 | 0.3234 | 0.1100 |
| `P13__Epithelial` | 2792 | 2276 | 0.3795 | 0.3899 | -0.0169 | -0.0235 | 0.0681 | 0.2337 | 0.0200 |
| `P13__Myeloid` | 2744 | 490 | 0.5059 | 0.6300 | -0.3354 | -0.1911 | -0.1874 | 0.1592 | 0.1000 |
| `P13__Stromal` | 113 | 211 | 0.6018 | 0.6015 | 0.0007 | -0.0793 | -0.0186 | 0.1517 | 0.4500 |
| `P13__Tcell` (退化) | 113 | 47 | 0.8186 | 0.7588 | 0.2480 | 0.1077 | 0.2389 | 0.6809 | 1.0000 |
| `P16__Bcell` | 3371 | 230 | 0.5028 | 0.5090 | -0.0125 | 0.0378 | 0.0317 | 0.7087 | 0.4400 |
| `P16__Epithelial` | 3577 | 1744 | -0.0260 | -0.0334 | 0.0071 | 0.0200 | 0.0241 | 0.6452 | 0.0200 |
| `P16__Myeloid` | 3403 | 1215 | -0.2287 | -0.2309 | 0.0018 | 0.0082 | 0.0752 | 0.7951 | 0.0500 |
| `P16__Stromal` | 2934 | 137 | 0.1759 | 0.0393 | 0.1422 | 0.3922 | 0.4155 | 0.7226 | 0.7000 |
| `P16__Tcell` (退化) | 12 | 154 | -0.5496 | -0.6476 | 0.0595 | 0.5609 | 0.6360 | 0.6241 | 0.6600 |

- 12 条主条件里 `r_listed` 高于 `r_prior` 的只有 7 条，`r_model_only > 0` 的 8 条——方向不一致，说明信号很弱且条件间高度异质。

## 8. 五条基线（同一掩码、同一 delta 空间，主统计 12 条）

| 基线 | 含义 | r（均值） | CI95 | 与模型 r_listed 差 |
|---|---|---|---|---|
| `mean_shift` | 先验 Δ̄（与 `r_prior` 同值） | 0.3978 | [0.2271, 0.5639] | -0.0026 |
| `cellline` | 训练折内同 celltype 的 Δ̄（只用训练折，无泄漏） | 0.5841 | [0.3661, 0.7713] | -0.1888 |
| `freq` | drug-blind：sign(队列平均 δ) × \|δ̂\| | 0.2276 | [0.1278, 0.3327] | 0.1676 |
| `shuffled` | 同条件列表内 (sign, rank) 位置随机重排后重新解码 | 0.3916 | [0.2297, 0.5528] | 0.0036 |
| `const_up` | 同条件列表全部记为 '+'，rank 保持列表顺序 | 0.3856 | [0.2256, 0.5423] | 0.0097 |
| `meanrev` | mean-reversion（表达式空间）：pred_post = clip(pre − Δ̄, 0) 与 true_post 的相关 | 0.8130 | [0.7520, 0.8674] | -0.4178 |
| `neg_prior` | 取反先验 −Δ̄（零对照，应 ≈ −r_prior） | -0.3978 | [-0.5639, -0.2271] | 0.7931 |

- **最强基线是 cellline（0.5841）**，比最终模型高 0.1888：同细胞类型的平均响应本身就比“列表 → δ̂”更贴近真值，这是本轨最硬的负面结果。
- meanrev 在表达式空间为 0.8130（谱相关天然很高，因为 pre 与 post 高度相关），只能说明“预测谱”任务本身容易，不能与 delta 空间的 r 直接比较；delta 空间的取反先验 `neg_prior = -0.3978` 恰为 −r_prior，验证实现无误。

## 9. 四个敏感性（与主口径同数据、同评估，只换 decoder）

| 变体 | 改动 | r_listed | CI95 | Δ vs 主口径 | Δ CI95 |
|---|---|---:|---|---:|---|
| `final_a`（主） | — | 0.3953 | [0.2286, 0.5505] | — | — |
| `final_a_cap0` | `--cap 0` 不截断 rank | 0.4028 | [0.2303, 0.5705] | 0.0075 | [-0.0191, 0.0364] |
| `final_a_e6` | `--epochs 6` | 0.4100 | [0.2399, 0.5766] | 0.0148 | [-0.0030, 0.0368] |
| `final_a_e15` | `--epochs 15` | 0.4036 | [0.2353, 0.5619] | 0.0083 | [-0.0100, 0.0283] |
| `final_a_k562` | `--init model/decoders/k562` | 0.3657 | [0.2128, 0.5139] | -0.0296 | [-0.0537, -0.0064] |

- cap0 / e6 / e15 的 Δ CI 全部跨 0（e6 最高 +0.0148，下界 −0.0030 仍触 0）：**延长训练或取消 rank 截断都不能翻盘**；`k562` 迁移初始化则**显著更差**（Δ -0.0296，CI [-0.0537, -0.0064] 完全在 0 以下）。

## 10. 诊断：为什么 rank_range 和 gene-specificity 弱

### (a) 合成列表的 rank 敏感性（10 个探针基因，150 条全 '+' 列表，目标基因放在 rank 1/10/50/150）

| decoder | spread 均值 | spread 最大 | Spearman(rank, δ̂) | Δ(n_up=150) | Δ(n_up=300) |
|---|---:|---:|---:|---:|---:|
| `main` | 0.01133 | 0.01663 | 0.657 | 0.00000 | 0.00000 |
| `cap0` | 0.00179 | 0.00346 | -0.140 | 0.00000 | 0.00000 |
| `e6` | 0.03628 | 0.05506 | 0.880 | 0.00000 | 0.00000 |
| `e15` | 0.02305 | 0.03066 | -0.573 | 0.00000 | 0.00000 |
| `k562` | 0.00666 | 0.01094 | -0.644 | 0.00000 | 0.00000 |

### (b) rank_scope：`sign` vs `all`

- 15 条有列表条件上 mean r_sign **0.2274** vs r_all **0.2164**，Δ(all − sign) = **-0.0110**：官方 S4「rank_scope=all 更好」在本数据上**不成立**。
- 去重前后列表长度比 1.294。

### (c) cap 效应（cap=150 时真实 rank 分布超出训练网格的比例）

| 量 | 值 |
|---|---:|
| 列表数 | 45 |
| 列表长度（median/mean/p10/p90） | median 4015.0 / mean 3026.7 / p10 58.4 / p90 4051.6 |
| up 条数（median/mean） | median 2021.0 / mean 2115.9 |
| down 条数（median/mean） | median 115.0 / mean 910.8 |
| up 条数 > cap 的列表占比 | 0.7333 |
| down 条数 > cap 的列表占比 | 0.4667 |
| 全量行数 | 136200 |
| cap 后行数（≈训练行数） | 9493 |
| 全量/截断 行数比 | 14.3474 |
| 被截掉的 rank 占比 | 0.9303 |
| 观测到的最大 rank | 4066 |
| `architecture_checks` 使用的 n_up | 300 |

- **93.0% 的真实 rank 在 cap=150 之外**，而 `train_decoder.py:191-211` 的 `architecture_checks` 用 n_up=n_down=300 的网格、rank 只到 300 做外推，所以我们的 rank_range 与官方（1.44–4.21）**不同量纲**。
### (d) 幅度比与归一化

| decoder | mean\|δ̂\| | mean\|δ_true\| | 幅度比 | rank_range | 归一化 rank_range | 估计步数 |
|---|---:|---:|---:|---:|---:|---:|
| `main` | 0.0324 | 0.0685 | 0.473 | 0.0459 | 1.418 | 138 |
| `cap0` | 0.0064 | 0.0685 | 0.094 | 0.0105 | 1.642 | 451 |
| `e6` | 0.0094 | 0.0685 | 0.137 | 0.1264 | 13.455 | 829 |
| `e15` | 0.0144 | 0.0685 | 0.210 | 0.0938 | 6.514 | 2072 |
| `k562` | 0.0554 | 0.0685 | 0.809 | 0.0627 | 1.131 | 138 |

- 主口径幅度比只有 0.473：δ̂ 比真值小约 2 倍，归一化后 rank_range = 1.42，与官方量级（1.44–4.21）**同一数量级**，说明“塌缩到 0.01”主要是**幅度**问题而不是 rank 结构问题。
- `train_decoder.py:168-188` 把重复的 BN（mlp.0）固定为恒等，官方 SKILL 里两个独立 BN 才会出现 ~0.01 的塌缩；我们这里 cap0 的 0.0016 来自“rank 从不截断 + 幅度极小”，与 e6（0.040，归一化 2.7）对照可见步数确有影响但不能解释全部。

**路线一致性反直觉现象（必读）**：基因名打乱后的符号一致率 `sign_agree_shuffle = 0.853` 竟然**高于**与官方 decoder 的一致率 `sign_agree_r1 = 0.569`。这说明：

1. 我们的 δ̂ 符号**主要由“列表里哪些基因 + 名次/数量结构”决定**，而不是由基因身份决定（打乱名字后符号几乎不变）；
2. 与官方 decoder（R1）在“哪些基因会动”上差异很大，条件错配零分布 0.542 反而更接近 0.5 基线，z = 8.00 只说明我们的符号并非随机；
3. 因此**不能**用“与官方 decoder 一致”当作正确性证据，也不能用基因名打乱当零分布的主要判据（它同时改变了结构信息）。

## 11. 结论（写进最终报告的版本）

1. **A 轨训练全部完成**（5 个 decoder，CPU，1 epoch 主口径，val_r 0.1143）。
2. **G1 NOT SHOWN**：r_listed 0.3953 vs r_prior 0.3978，Δ -0.0026，CI 跨 0；即“列表 → δ̂”在 15 条留出条件上**没有稳定超过先验**。
3. **G2 NOT SHOWN**：r_all 0.2194 明显低于 prior_all 0.2628（Δ -0.0434），加入列表信息反而降低全基因相关。
4. **G3 NOT SHOWN**：无 clamp 的符号一致率 0.4514 < 0.52（overlap100 0.2017 达标但不够）。
5. **G4 SHOWN**：pooled Spearman 0.2815，跨条件排序确实有信号。
6. **G5 pending**：B 轨未生成，无法判定。
7. **最强基线是 cellline（0.5841）**，显著高于模型——同细胞类型平均响应是更强、更便宜的先验。
8. 敏感性：cap0/e6/e15 的 Δ 全部跨 0（无翻盘，e6 最好 +0.0148）；`k562` 迁移初始化**显著更差**（Δ -0.0296，CI 全程 < 0）。
9. 幅度比 0.473 + 去重后列表仍平均 2 600+ 条（cap 只保留前 150）→ 模型实际只在**列表头部**学到东西，而生成列表的头部又主要由共享 marker 决定。
10. 与官方 decoder 的符号一致率低于基因名打乱零分布，说明**两路线在“哪些基因会动”上差异很大**，任何“与官方一致 = 正确”的论证都不成立。

