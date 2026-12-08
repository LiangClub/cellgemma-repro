# 92 A 轨 decoder 结果（cohort_pairs → 15 留出条件）

> 状态：A 轨训练完成；评估以 `reports/decoder_a.json` 为唯一数值来源。
> 生成侧由 gen-runner 负责（`runs/final/gen_a_hold`），本文件只记录 decoder 侧真实运行结果，不调参、不凑数。
> 闸门判据取自 `docs/90` §4：G1 `r_model > r_prior`（CI 下界 > 0）；G2 `r_all` 差值 CI 下界 > −0.01；G3 `sign_acc ≥ 0.52` 且 `overlap100 ≥ 0.05`；G4 跨条件 Spearman ≥ 0.1；G5 Track-B r ≥ 0.5。**只写 PASS / NOT SHOWN**。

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
- 五个 decoder 的 `train_summary.json` 与权重都在 `model/decoders_local/`。
- 说明：官方 13 个 decoder 的 `rank_range` 是 1.44–4.21，我们的是 0.046–0.126（见 §7）。

## 2. 评估口径

- 真值 δ = `pert_pb.mean(1) − pre_pb.mean(1)`（配对体，profile 级）。
- 先验 = `cohort_pairs.npz` 训练折（排除 P12/P13/P16）δ 的均值；`x_base = clip(x_pre + prior, 0)`。
- 列表解码：每个条件读 `gen_<cond>_s{0,1,2}.txt`，`parse_gene_list` 解析为 `[(sign,gene)]`，**按基因名去重（保留首次出现）** 后 `Decoder.reconstruct(sign_clamp=True, rank_scope="sign", task_index=7)`，δ̂ 取 M=3 个采样的均值。
- 预测与相关都在 **delta 空间**：`pred = prior + δ̂`（不 clip；clip 版只在需要「预测谱」时用），`r = pearson(pred[mask], δ_true[mask])`。
- 主掩码 = 列表内基因 ∩ DEG 掩码（`degs_holdout.csv`：`p_val_adj < 0.05 且 |avg_log2FC| > 0.25`，按 `P_ID, celltype` 取）；交集 < 30 时退化为列表内基因并记 `mask_fallback=True`。
- `NR = (r_model − r_prior) / (1 − r_prior)`（`docs/17` 的口径，与 `LiangClub analyze_vectors.py` 一致）。
- 置信区间：条件级配对 bootstrap 1 000 次（seed 0，percentile 2.5/97.5）。
- 退化条件（任一采样列表 < 50 条）**不进主统计**，但仍写进 CSV/JSON 并单列；主统计与全条件两个版本都在 JSON 里（`aggregate` / `aggregate_all`）。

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

# 评估（15 条件 × 5 decoder × 5 基线 + bootstrap 1000）
python code/scripts/pipeline/eval_final.py \
  --pairs datasets/atlas-zuominglei/pairs/cohort_hold15.npz \
  --prior-from datasets/atlas-zuominglei/pairs/cohort_pairs.npz \
  --gen-dir runs/final/gen_a_hold --decoder model/decoders_local/final_a \
  --also-decoder cap0=model/decoders_local/final_a_cap0 \
  --also-decoder e6=model/decoders_local/final_a_e6 \
  --also-decoder e15=model/decoders_local/final_a_e15 \
  --also-decoder k562init=model/decoders_local/final_a_k562 \
  --out /work/reports/decoder_a.json --csv /work/reports/decoder_a.csv \
  --baseline-csv /work/reports/decoder_a_baselines.csv \
  --ablations-csv /work/reports/decoder_a_ablations.csv --n-boot 1000

# 诊断（秩敏感性 / rank_scope / cap / 幅度）
python code/scripts/pipeline/diag_decoder_rank.py \
  --pairs datasets/atlas-zuominglei/pairs/cohort_hold15.npz \
  --prior-from datasets/atlas-zuominglei/pairs/cohort_pairs.npz \
  --gen-dir runs/final/gen_a_hold --cond P12__Epithelial \
  --decoder main=model/decoders_local/final_a \
  --decoder cap0=model/decoders_local/final_a_cap0 \
  --decoder e6=model/decoders_local/final_a_e6 \
  --decoder e15=model/decoders_local/final_a_e15 \
  --decoder k562init=model/decoders_local/final_a_k562 \
  --out /work/reports/decoder_a_diag.json
```

产出：`reports/decoder_a.json`（training / provenance / eval / gates / ablations）、`reports/decoder_a.csv`（逐条件）、`reports/decoder_a_baselines.csv`（逐条件五基线）、`reports/decoder_a_ablations.csv`（逐条件四敏感性）、`reports/decoder_a_diag.json`。

## 5. 生成侧质量（评估的前置限制）

<!-- GENQUALITY -->

## 6. G1–G5

<!-- GATES -->

## 7. 逐条件结果

<!-- PERCOND -->

## 8. 五基线

<!-- BASELINES -->

## 9. 四敏感性

<!-- ABLATIONS -->

## 10. 诊断：为什么基因特异性弱

<!-- DIAG -->

## 11. 结论

<!-- SUMMARY -->
