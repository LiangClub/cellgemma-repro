# 96b 外部队列验证：预登记判定与结果

**状态**：骨架 + 预登记（2026-12-08 17:10 写定，**在任何外部 GPU 生成之前**）。
**结果数字全部为 `TBD`，跑完后按 §5 表格逐格填，不得改 §2 的判定规则。**
数据/指标可行性见 [96a](96a-external-feasibility.md)；早期骨架的数据表与指标表保留在 [96](96-external-results.md)，本文为实现与判定口径的唯一出口。

---

## 0. 结论（待填）

| 队列 | n / MPR | R1 列表驱动增量 | R2 列表驱动增量 | 判定 |
|---|---|---|---|---|
| GSE207422（bulk，治疗前） | 24 / 9（strict 4） | TBD | TBD | TBD |
| GSE343205（TPM，治疗前） | 129 / 20 | TBD | TBD | TBD |
| GSE207422（scRNA） | 15 样本 / 2 例带标签 / **0 例 MPR** | 不跑 | 不跑 | **不可验证** |

一句话（跑完后重写）：TBD。

---

## 1. 边界：外部能问什么、不能问什么

- 外部两个队列**都没有"同一病人的治疗后配对表达"**，所以 docs/94 §3 的五个配对指标（`r_listed` / `r_all` / `sign_acc` / `overlap100` / `NR`）在外部**一律 `not_computable`**，JSON 里逐项带 `reason` 字符串（见 96a §3、96 §2）。
- 外层能问的只有一个问题：**"由病人基线表达 + 列表驱动的解码位移，能否区分 MPR / non-MPR"**——这是一个 4-签名免疫位移的**关联**问题（L0 性质），不是"预测疗效"。
- 因此本文的判定**不允许**写成"外部队列验证了疗效预测能力"；只能说"在 XX 基线上没有/有可证增量"。

---

## 2. 预登记（写于生成前，跑完后不得修改）

### 2.1 假设

| 编号 | 假设 | 预期方向 |
|---|---|---|
| H1 | 列表驱动的免疫签名位移优于**先验零信息基线**（prior mean-shift，GSE343205 0.702 / GSE207422 0.830） | 若成立 → 列表携带外部可用的疗效信息 |
| H2 | 优于**随机/打乱列表零分布**（200 次 `null_gene`、`shuffle_ord`、`shuffle_sgn`，main baseline 已跑，见 96 §4） | 同上 |
| H3 | 优于**临床协变量基线**（GSE343205 CV AUC 0.620；GSE207422 0.733 但 sd 0.303） | 同 H1 |
| H4 | R1（官方 13 臂）与 R2（`model/decoders_local/final_a`）在同一列表、同一 `x_base` 下的 δ **符号一致率**显著高于 derangement 零分布 | 检验两路线是否在外部一致 |

### 2.2 指标（唯一允许进判定表的）

| 指标 | 定义 | 主/辅 |
|---|---|---|
| `auc_imm4_pred` | 4 免疫签名复合位移（`ifng_18`+`cytolytic`+`exhaustion`+`t_cell_inflamed`）对 MPR 的 AUC，`x_base = clip(X_i + Δ̄, 0)`，`task_index=7`，`sign_clamp=True` | **主** |
| `auc_imm4_resid` | 上式 AUC，但先对"基线免疫热"（同 4 签名均值表达，固定分母）做最小二乘残差化 | **主（增量证据）** |
| `auc_imm4_listed` | 只在列表内签名基因上算位移（另一个视图） | 辅 |
| `sign_agreement_mean`（unclamped） | δ 符号与列表符号一致率，全列表口径 | 辅（自证检查） |
| `r1_vs_r2_sign_agreement` + derangement 零分布 | 两路线同基因 δ 符号一致率 / 零分布均值 / z | 辅（H4） |
| `cov_listed_mean` | 签名基因在 top-1000 列表内的平均个数（可用性） | 必须先报 |

### 2.3 判定规则（**预先登记，禁止事后调整**）

对每个（队列 × 路线）组合，逐条满足才算「有可证增量」：

- **A1**：`auc_imm4_resid` 的 bootstrap 95% CI 下界 > 0.5，**且** 相对 §4 三条基线均有正向优势（先验基线 / 随机列表 95 分位 / 临床 CV）。
- **A2**：配对 bootstrap（1,000 次，同一批病人重采样）的 `AUC_pred − AUC_baseline` 差值 CI **不含 0**。
- **A3**：`auc_imm4_pred` 落在 200 次随机列表零分布 **95 分位之外**（`null_gene` 与 `shuffle_ord` 同时满足）。
- **A4**：`n_pos ≥ 4`（GSE207422 strict 口径 4 例只作敏感性，不进主判定）。

不满足 → **必须写"无可证增量"**，不得使用"趋势"、"接近显著"、"方向一致"等表述。
多重比较：R1 只报**预先指定的两臂**（`k562`、`tahoe`），其余 11 臂作为"13 臂探索"放附表并标 `exploratory`；选优只用**内部** hold-out `r_model`（`--select-best-from`），禁止用外部 AUC 选臂。

---

## 3. 数据与口径

（数字与理由见 96a §1–§3；此处只列口径，便于复现）

| 项 | GSE343205 | GSE207422（bulk） |
|---|---|---|
| n / MPR | 129 / 20（Training68 15 + Validation61 5） | 24 / 9（字面 MPR 4 + `MPR (pCR)` 5；strict 4 仅敏感性） |
| 矩阵 | TPM，117→18,684 行 | log2(TPM+1)，58,387 行（先 `2^x−1`） |
| 基因空间命中 | 16,428 / 18,238 = 90.08% | 16,969 / 18,238 = 93.04% |
| Stage-1 prompt | `regime=global`、Δ̄=67 训练条件、`NSCLC tumor` | 同 |
| `prompt_len` | 13,055 字符 | 13,011 字符 |

---

## 4. 基线（CPU 已完成，数字确定）

| 基线 | GSE343205（n=129, pos=20） | GSE207422（n=24, pos=9） |
|---|---|---|
| **B-clinical**（CV AUC，5 折分层） | **0.620** sd 0.103（histology/regimen/sex/age/smoking；TNI 不出现在此，属转录组） | **0.733** sd 0.303（n_pos=9 不稳定，只作描述） |
| **B-signature**（先验 mean-shift，4 签名复合） | **0.702** [0.576, 0.810]（Training 0.629 / Validation 0.671） | **0.830** [0.644, 0.971]（strict 0.900） |
| **B-random-list**（200 次，k562 / tahoe / final_a） | real 0.457 / 0.621 / 0.486；`null_gene` 0.502 [0.365,0.628] / 0.494 [0.349,0.630] / 0.477 [0.350,0.598]；`shuffle_ord` 0.484 [0.390,0.575] / 0.502 [0.370,0.620] / 0.466 [0.424,0.509] | real 0.837 / 0.844 / 0.800；`null_gene` 0.494 / 0.512 / 0.480；`shuffle_ord` **0.758 / 0.689 / 0.808** |
| 签名覆盖率 `cov_listed`（/35 基因） | k562 2.59、tahoe 1.96、final_a 3.30 | 3.08 / 1.96 / 4.71 |
| 主要可用签名 | `ifng_18` 2.43/18（100% 样本 ≥1）、`t_cell_inflamed` 0.53/9（43%） | `ifng_18` 2.83、`cytolytic` 1.21（50%）、`tci` 0.62 |

**已成立的负结果（不受 GPU 影响）**：外部 AUC 的排序主要由"免疫热基线表达"驱动；`shuffle_ord`（同基因集、只打乱顺序）与 real 持平甚至更高（GSE207422 final_a 0.808 vs 0.800）⇒ **列表的顺序/符号信息在外部没有可证增量**。`tahoe` 在 GSE343205 的 0.621 只比 `shuffle_ord` 上界 0.620 高 0.001，n_pos=20 且属 13 选中 1 → **不构成证据**。

---

## 5. 结果（待填）

### 5.1 GSE207422（24 条，先跑）

| 路线/臂 | `auc_imm4_pred` [CI] | `auc_imm4_resid` [CI] | `auc_imm4_listed` | `cov_listed` | `sign_agreement`(unclamped) | 判定 |
|---|---|---|---|---|---|---|
| R1 `k562` | TBD | TBD | TBD | TBD | TBD | TBD |
| R1 `tahoe` | TBD | TBD | TBD | TBD | TBD | TBD |
| R1 内部最优臂（`--select-best-from`） | TBD | TBD | TBD | TBD | TBD | TBD |
| R2 `final_a` | TBD | TBD | TBD | TBD | TBD | TBD |

生成质量：文件数 TBD / 24，退化（<200 项）TBD，`n_items` 中位 TBD。

### 5.2 GSE343205（129 条）

| 路线/臂 | `auc_imm4_pred` [CI] | `auc_imm4_resid` [CI] | per-split（Training68 / Validation61） | `cov_listed` | 判定 |
|---|---|---|---|---|---|
| R1 `k562` | TBD | TBD | TBD | TBD | TBD |
| R1 `tahoe` | TBD | TBD | TBD | TBD | TBD |
| R1 内部最优臂 | TBD | TBD | TBD | TBD | TBD |
| R2 `final_a` | TBD | TBD | TBD | TBD | TBD |

### 5.3 双路线一致性（H4）

| 队列 | R1 参考臂 | `r_pearson`(unclamped, [CI]) | `spearman` | `top100_overlap` | `sign_agreement` vs derangement 零分布 | z |
|---|---|---|---|---|---|---|
| GSE207422 | k562 | TBD | TBD | TBD | TBD | TBD |
| GSE343205 | k562 | TBD | TBD | TBD | TBD | TBD |

### 5.4 不可验证清单（每份 JSON 内同样写死）

`r_listed` / `r_all` / `sign_acc` / `overlap100` / `NR` —— `status = not_computable`，reason：外部队列无同一病人治疗前后配对表达（GSE343205 全为治疗前活检；GSE207422 bulk 全为治疗前，scRNA 治疗后 12 例无基线且 baseline 只有 2 例带标签、0 例 MPR）。

---

## 6. 判定执行记录（跑完填）

| 组合 | A1 | A2 | A3 | A4 | 最终表述 |
|---|---|---|---|---|---|
| GSE207422 × R1 k562 | TBD | TBD | TBD | TBD | TBD |
| GSE207422 × R2 final_a | TBD | TBD | TBD | TBD | TBD |
| GSE343205 × R1 k562 | TBD | TBD | TBD | TBD | TBD |
| GSE343205 × R2 final_a | TBD | TBD | TBD | TBD | TBD |

---

## 7. 产物与复现

```
reports/external_prompts/<cohort>/{prompts.jsonl,baseline.npz,stats.json}
reports/external_gen/<cohort>/gen_<sample>_s0.txt
reports/route1_external_<cohort>.json     # R1：13 官方臂 + unclamped + cross
reports/route2_external_<cohort>.json     # R2：final_a
reports/external_random_baseline_<cohort>.json        # B-random-list（CPU）
reports/external_random_baseline_<cohort>_scores.npz  # 逐样本分数（残差化用）
reports/prior_baseline_external.json                  # B-signature（CPU）
reports/clinical_baseline_external.json               # B-clinical（CPU）
```

```bash
# 生成（GPU，B 轨之后，先报备）
python code/scripts/pipeline/external_gen.py --cohort gse207422 --samples 1 --max-new-tokens 8192 --batch 4
python code/scripts/pipeline/external_gen.py --cohort gse343205 --samples 1 --max-new-tokens 8192 --batch 4
# 解码 + 指标（CPU）
python code/scripts/pipeline/external_eval.py --cohort gse207422 \
  --r1-dirs model/decoders --r2-dirs model/decoders_local/final_a \
  --xbase-modes prior_add,sample --report-unclamped --n-shuffle 200 \
  --select-best-from reports/decoder_a_diag_priorfix.json \
  --out-r1 reports/route1_external_gse207422.json \
  --out-r2 reports/route2_external_gse207422.json
```
