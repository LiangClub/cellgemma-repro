# 96b 外部队列验证：预登记、CPU 侧结果与判定

**版本**：v2（2026-12-08 17:55 北京）。v1（17:10）只有骨架与预登记；v2 填入 CPU 侧全部结果，并把「GPU 生成未执行」写成显式状态。
数据/指标可行性见 [96a](96a-external-feasibility.md)；早期数据表与指标表见 [96](96-external-results.md)。本文是判定口径的唯一出口。

> **数据完整性声明**：本文所有数字均可在 `reports/` 下找到对应的落盘文件（逐条标注 §7）。外部队列**没有**任何 GPU 生成产物：`reports/external_gen/` 只有 2026-12-08 07:46 造的 3 个**合成冒烟**文件（`_smoke_gse343205/`），既没有 `gse207422/` 也没有 `gse343205/` 的真实生成目录。因此 R1/R2 的**端到端**外部评估尚未执行（§5、§6.3），任何"外部 R1/R2 已跑出 AUC"的说法都不成立。

---

## 0. 结论

| 队列 | n / MPR | R1 / R2 端到端（模型生成列表 → 解码） | 解码层代理检验（真实 top-1000 列表 → 解码） | 判定 |
|---|---|---|---|---|
| GSE207422（bulk，治疗前） | 24 / 9（strict 4） | **未执行**（GPU 未分配） | pred 0.800 / 0.837 / 0.844 ≈ 基线 0.830（Δ CI 含 0）；残差化 0.504 / 0.393 / 0.422，随机列表残差化零分布 0.54 ± 0.15 → **与随机无异** | **无可证增量** |
| GSE343205（TPM，治疗前） | 129 / 20 | **未执行**（GPU 未分配） | pred 0.486 / 0.457 / 0.621 < 基线 0.702（Δ = −0.219 / −0.246 / −0.082，CI 全部不含 0）；残差化 0.385 / 0.250 / 0.314，随机列表残差化零分布 0.53–0.57 → **显著劣于随机列表** | **无可证增量（负结果）** |
| GSE207422（scRNA） | 15 样本 / 2 例带标签 / **0 例 MPR** | 不跑 | 不跑 | **不可验证** |

**一句话**：在 CPU 侧能做的全部检验里，把「病人基线表达 + 4 签名位移」去掉免疫热基线之后，**真实 top-1000 列表驱动的解码位移不比随机列表更好**（GSE343205 上显著更差）；先验零信息基线（0.702 / 0.830）已经吃掉了几乎全部可分性。外部端到端（含 Stage-1 生成列表）仍未测，需要 §10 的 5 条命令。

---

## 1. 边界：外部能问什么、不能问什么

- 外部两个队列**都没有"同一病人的治疗后配对表达"**，所以 docs/94 §3 的五个配对指标（`r_listed` / `r_all` / `sign_acc` / `overlap100` / `NR`）在外部**一律 `not_computable`**，JSON 里逐项带 `reason` 字符串（96a §3、96 §2）。
- 外层能问的只有：**"由病人基线表达 + 列表驱动的解码位移，能否区分 MPR / non-MPR"** —— 4-签名免疫位移的**关联**问题（L0 性质），不是"预测疗效"。
- 因此本文的判定**不允许**写成"外部队列验证了疗效预测能力"；只能说"在 XX 基线上没有/有可证增量"。
- 另一条边界（§8.1）：CPU 侧代理检验使用的列表是**病人自己的 top-1000 表达**（由数据得到，不是模型生成）。它检验的是**解码层**把列表映射成位移的能力，**不是** Stage-1 生成器的能力；后者只有 GPU 端到端才能测。
- 生成列表的**可解码率**必须与结果同报：tokenizer 词表（282,240）里有 `B2M`/`HLA-A` 这类单 token，但 18,238 数据集基因表里没有 → 这类条目只能计数、不能解码（§8.7）。`n_hits` = 列表里成功映射到基因空间的条目数，端到端结果必须报 `n_hits` 中位数与 `n_unknown` 比例。

---

## 2. 预登记（写于任何外部 GPU 生成之前，跑完后不得修改）

### 2.1 假设

| 编号 | 假设 | 预期方向 |
|---|---|---|
| H1 | 列表驱动的免疫签名位移优于**先验零信息基线**（prior mean-shift，GSE343205 0.702 / GSE207422 0.830） | 若成立 → 列表携带外部可用的疗效信息 |
| H2 | 优于**随机/打乱列表零分布**（200 次 `null_gene`、`shuffle_ord`、`shuffle_sgn`） | 同上 |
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

| 项 | GSE343205 | GSE207422（bulk） |
|---|---|---|
| n / MPR | 129 / 20（Training68 15 + Validation61 5） | 24 / 9（字面 MPR 4 + `MPR (pCR)` 5；strict 4 仅敏感性） |
| 矩阵 | TPM，18,684 行 | log2(TPM+1)，58,387 行（先 `2^x−1`） |
| 基因空间命中 | 16,428 / 18,238 = 90.08% | 16,969 / 18,238 = 93.04% |
| Stage-1 prompt | `regime=global`、Δ̄=67 训练条件、`NSCLC tumor` | 同 |
| `prompt_len` | 13,055 字符 | 13,011 字符 |
| 签名在 top-1000 内的覆盖 | `cov_listed` 2.59 / 1.96 / 3.30（k562/tahoe/final_a，共 35 基因） | 3.08 / 1.96 / 4.71 |

---

## 4. 基线（CPU 已完成，数字确定）

### 4.1 三条基线

| 基线 | GSE343205（n=129, pos=20） | GSE207422（n=24, pos=9） |
|---|---|---|
| **B-clinical**（CV AUC，5 折分层） | **0.620** sd 0.103（histology/regimen/sex/age/smoking；TNI 不出现，属转录组） | **0.733** sd 0.303（n_pos=9 不稳定，只作描述） |
| **B-signature**（先验 mean-shift，4 签名复合） | **0.702** [0.574, 0.815] | **0.830** [0.655, 0.968]（strict 0.900） |
| **B-random-list**（200 次） | 见 4.2 | 见 4.2 |

### 4.2 解码层代理检验（真实 top-1000 vs 随机/打乱列表）

`pred` = 4 签名复合位移（全签名基因，未列记 0）；`resid` = 对基线免疫热做最小二乘残差化后的 AUC；`Δ(base)` = 与 B-signature 的配对 bootstrap 差值。

**GSE343205（基线 0.702 [0.574, 0.815]）**

| decoder | pred [CI] | resid [CI] | Δ(base) [CI] | ρ(Spearman, pred vs base) |
|---|---|---|---|---|
| `k562` | 0.457 [0.337, 0.582] | **0.250 [0.124, 0.392]** | **−0.246 [−0.385, −0.113]** | 0.555 |
| `tahoe` | 0.621 [0.504, 0.739] | **0.314 [0.199, 0.454]** | **−0.082 [−0.145, −0.014]** | **0.837** |
| `final_a`(R2) | 0.486 [0.322, 0.637] | **0.385 [0.222, 0.550]** | **−0.219 [−0.406, −0.025]** | 0.257 |

对照零分布（200 次，**残差化后**才是与上表 `resid` 可比的口径）：

| decoder | `null_gene` resid 均值 [95%] | `shuffle_ord` resid 均值 [95%] | real resid 在零分布中的分位（null / shuffle_ord） |
|---|---|---|---|
| `k562` | 0.539 [0.348, 0.693] | 0.381 [0.281, 0.485] | **0.00 / 0.01** |
| `tahoe` | 0.530 [0.362, 0.684] | 0.394 [0.263, 0.524] | **0.01 / 0.13** |
| `final_a` | 0.569 [0.436, 0.706] | 0.365 [0.323, 0.403] | **0.01 / 0.81** |

**GSE207422（基线 0.830 [0.655, 0.968]）**

| decoder | pred [CI] | resid [CI] | Δ(base) [CI] | `shuffle_ord` raw | resid 分位（null / ord） |
|---|---|---|---|---|---|
| `k562` | 0.837 [0.674, 0.978] | 0.393 [0.245, 0.738] | +0.002 [−0.139, 0.147] | 0.758 [0.614, 0.889] | 0.21 / 0.19 |
| `tahoe` | 0.844 [0.674, 0.972] | 0.422 [0.266, 0.781] | +0.009 [−0.133, 0.153] | 0.689 [0.515, 0.859] | 0.22 / 0.42 |
| `final_a`(R2) | 0.800 [0.587, 0.958] | 0.504 [0.306, 0.741] | −0.031 [−0.136, 0.059] | **0.808 [0.741, 0.867]** | 0.39 / 0.35 |

**读法（三条已在 §6 落地的结论）**
1. **GSE343205 是强负结果**：三路 pred 全部**显著低于**先验基线（Δ 全负、CI 不含 0），残差化后掉到 0.25–0.39，且**低于随机列表的残差化零分布**（分位 0.00–0.01）。列表驱动位移在这里不只是"没增量"，而是系统性地把可分性**拉低**。
2. `tahoe` 与基线的 Spearman ρ = 0.837 ⇒ 它的分数**几乎只是基线表达的线性影子**；`shuffle_ord`（同基因集、只打乱顺序）在 GSE207422 上为 0.689–0.808，与 real 0.800–0.844 同量级 ⇒ **顺序/符号信息 ≈ 0**。
3. GSE207422 上三路与基线**打平**（Δ CI 全含 0）：pred 0.80–0.84 完全由"免疫热肿瘤"这一基线结构解释，残差化后 0.39–0.50 与零分布重叠。

---

## 5. 端到端结果（R1 / R2 真实生成列表）

### 5.1 状态：**未执行**

| 项 | 状态 | 证据 |
|---|---|---|
| `reports/external_gen/gse207422/` | 不存在 | `ls reports/external_gen/` → 只有 `_smoke_gse343205/` |
| `reports/external_gen/gse343205/` | 不存在 | 同上（3 个文件是 07:46 的合成冒烟） |
| `reports/route1_external_*.json` | 不存在 | `ls reports/` 无此文件 |
| `reports/route2_external_*.json` | 不存在 | 同上 |

原因：GPU 自 06:54 起一直被 gen-runner 的 A/B 内部生成占用（A-train 67 条 → B-hold 55 条），lead 已于 17:37 明确「外部队列生成优先级下调，先别启动」。因此 §5.2 的表格**保持空表**，等待 §10 的命令执行后填写；**不得用任何代理数字冒充端到端结果**。

### 5.1.1 端到端演练（**合成列表**，2026-12-08，CPU-only，不是结果）

放行前用合成 token 文件把整条链路跑了一遍，目的只有一个：确认明早 GPU 放开后一次跑通。**列表由 `external_synth_gen.py` 生成（每样本 top-1000，前 60% 标 `+`、其余标 `-`，再打乱），与模型输出无关，AUC 数值无任何解释意义。**

```
# 生成 + 评估（容器内，无一比特 GPU）
python code/scripts/pipeline/external_synth_gen.py --prompts reports/external_prompts/gse207422/prompts.jsonl \
    --out reports/_dryrun/gen_gse207422
python code/scripts/pipeline/external_eval.py --cohort gse207422 \
    --gen-dir reports/_dryrun/gen_gse207422 --pairs datasets/atlas-zuominglei/pairs/cohort_pairs.npz \
    --xbase-modes prior_add,sample --report-unclamped --n-shuffle 50 \
    --out-r1 reports/_dryrun/route1_gse207422.json --out-r2 reports/_dryrun/route2_gse207422.json
```

演练结果：R1 13 臂 × 2 个 x_base 模式 + 3 个 `@unclamped` 块、R2 3 块、`route_comparison`(basis=`unclamped`) 全部生成，审计 **0 个问题**（字段齐全、`n_conds=67/82`、`n_matched=17,676`、`n_items=1000`、`n_unknown=0`）。

**数值自检（这是演练真正的价值）**：GSE207422 全 24 例、`k562` 块的 `auc_imm4_base = 0.8296`，与 `reports/prior_baseline_external.json` 的 **0.830 [0.655, 0.968]** 一致 ⇒ 先验 Δ̄ 与基因映射在端到端路径上与 CPU 基线同源，不是两套口径。（GSE343205 演练只取前 24 例 `--limit 24`、其中 MPR 4，基线 0.6375 ≠ 0.702 属子集效应，正式跑仍用全 129 例。）

演练暴露并已修掉的 4 个真实缺陷（**都是"会静默给出错误数字"的那类**）：

| # | 缺陷 | 修法 |
|---|---|---|
| 1 | `--pairs` 默认指向 `cohort_hold15.npz`，而默认排除 P12/P13/P16 恰好把这 15 条全排除 → Δ̄ 全 0，`prior_add` 与 `sample` 输出**完全相同**（看起来像"先验无用"，实际是没测） | 默认改 `cohort_pairs.npz`(82 条)；`n_conds==0` 或 `n_matched==0` 直接 FATAL 退出 rc=2 |
| 2 | `n_unknown` 原定义是「δ 被 clamp 成 0 的基因数」，把"模型输出了不在 18,238 的 token"与"符号冲突被压成 0"混为一谈；而解析阶段已把不可映射基因丢弃，根本数不到 | 解析期单独累计 `n_unmappable`；块内分别报 `n_unknown`(真不可解码) 与 `n_zero`(映射到但 δ=0) |
| 3 | gen 目录为空时 `print` 用 `:.0f` 格式化 `None` → 解码途中 TypeError；且会把 0 条列表当"AUC 0.500"报出去 | None-safe 格式化；`generated.files==0` 直接 rc=2 并提示"这是 GPU 步骤，不能报假 0.5" |
| 4 | 判定所需字段缺失：没有残差化 AUC、没有 Δ(base) 的配对 CI、没有 listed 视图与覆盖率 | 新增 §5.2 列出的四个字段 |

### 5.2 字段契约（**名字已固定，填表时不许改名**）

以下 7 个字段直接决定 §2.3 的判定，`external_eval.py` 已按此名输出；`docs/96`、`reports/route*_external_*.json` 与给 lead 的汇报必须用同一套名字，避免出现"两份口径不同"的 AUC。

| 字段（JSON key） | 定义 | 统计口径 | 判定用途 |
|---|---|---|---|
| `n_items` | 该样本解析出的可解码列表项数（去重、且在 18,238 内） | 每样本 → 取中位 | 生成质量；`< args.min_items`(200) 记为退化 |
| `n_hits` | δ≠0 的列表项数 | 中位 | 解码覆盖率（clamp 下会把冲突项压成 0，故 `n_hits ≤ n_items`） |
| `n_unknown` | **模型输出、但不在 18,238 基因表**的 token 数（如 `B2M`/`HLA-A`/`HLA-B`/`TAP1`/`PSMB8`） | 中位 + 合计 | 可解码率必须与结果同报（lead 已要求 A/B 轨同步采用） |
| `auc_imm4_pred` | 免疫四件套复合位移的 MPR AUC（预测表达 = x_base+δ，签名基因取 **all** 视图，未列为 0） | 1000 次 bootstrap CI | A1 的起点 |
| `auc_imm4_base` | 同一复合分、但用 **B-signature 先验基线**（`X_i+Δ̄`，无 decoder） | 同上 | A1/A2 的对照；**必须≈0.830（GSE207422）/0.702（GSE343205 全 129 例）**，否则说明先验或映射接错了 |
| `auc_imm4_resid` | 把 `auc_imm4_pred` 对 `auc_imm4_base` 做线性残差化后的 AUC（bootstrap 内重新拟合） | CI 同上 | A1 的主判据；**只能与残差化零分布比（0.53–0.57），不能默认 0.5** |
| `delta_auc_vs_base` | `auc_imm4_pred − auc_imm4_base` 的配对 bootstrap 差 | 1000 次配对重采样 CI | A2：CI 不含 0 才算有增量 |
| `auc_imm4_listed` / `cov_listed` | 只在**该样本列表内的**签名基因上算的复合分 AUC / 覆盖率 | 均值 | 透明性：覆盖率 0.08–0.11 时该数不可解释，禁止单独引用 |

### 5.3 待填表（跑完后按 §5.2 字段填，不改名）

| 路线/臂 | `n_items` | `n_hits` | `n_unknown` | `auc_imm4_pred` [CI] | `auc_imm4_base` [CI] | `auc_imm4_resid` [CI] | `delta_auc_vs_base` [CI] | `sign_agreement`(unclamped) | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| R1 `k562` | — | — | — | — | — | — | — | — | 待执行 |
| R1 `tahoe` | — | — | — | — | — | — | — | — | 待执行 |
| R1 内部最优臂（`--select-best-from`） | — | — | — | — | — | — | — | — | 待执行 |
| R2 `final_a` | — | — | — | — | — | — | — | — | 待执行 |

另报：生成文件数 / 24、退化文件数（`n_items<200`）、`n_unknown` 合计、`x_base_mode`（主口径 `prior_add`，敏感性 `sample` 单列）。


### 5.3 双路线一致性（H4）

未执行（依赖 §5.1）。方法已就绪：`external_eval.py` 的 `cross_stats`（unclamped δ、两路都非零基因、derangement 零分布），签名与 decoder-eval 的 `eval_final.py` 对齐。

### 5.4 不可验证清单

`r_listed` / `r_all` / `sign_acc` / `overlap100` / `NR` —— `status = not_computable`，reason：外部队列无同一病人治疗前后配对表达（GSE343205 全为治疗前活检；GSE207422 bulk 全为治疗前；scRNA 治疗后 12 例无基线，baseline 只有 2 例带标签、其中 0 例 MPR）。

---

## 6. 判定执行（CPU 侧代理组合；端到端待 §10）

### 6.1 代理组合的判定

| 组合 | A1（resid CI 下界 > 0.5 且优于三基线） | A2（Δ(base) CI 不含 0） | A3（超随机 95 分位） | A4（n_pos ≥ 4） | 最终表述 |
|---|---|---|---|---|---|
| GSE343205 × `k562` | ✗（0.250，另劣于随机零分布） | ✗（−0.246，CI 全负） | ✗ | ✓（20） | **无可证增量（显著劣于基线）** |
| GSE343205 × `tahoe` | ✗（0.314） | ✗（−0.082，CI 全负） | ✗ | ✓ | **无可证增量（显著劣于基线）** |
| GSE343205 × `final_a` | ✗（0.385） | ✗（−0.219，CI 全负） | ✗ | ✓ | **无可证增量（显著劣于基线）** |
| GSE207422 × `k562` | ✗（0.393） | ✗（+0.002，CI 含 0） | ✗（0.837 vs 零分布 95% 上界 0.741） | ✓（9） | **无可证增量** |
| GSE207422 × `tahoe` | ✗（0.422） | ✗（+0.009） | ~（0.844 vs 上界 0.756） | ✓ | **无可证增量** |
| GSE207422 × `final_a` | ~（0.504，但下界 0.306） | ✗（−0.031） | ✗（vs `shuffle_ord` 0.867） | ✓ | **无可证增量** |

### 6.2 判定规则的执行纪律

- A1 明显不满足（残差化 AUC 下界 0.12–0.31），A2 在两个队列分别是"显著负"和"零"，A3 只有 `tahoe`/`final_a`@GSE207422 在单条零分布上略微越界（`shuffle_ord` 不满足）→ **按 §2.3，一律写"无可证增量"**。
- 需要强调 GSE343205 的**方向**：Δ 全负不是"没测出"，是"列表驱动的位移与 MPR 负相关"；这比"没增量"更强，必须原样写进结论。
- 不写"13 臂里 `tahoe` 最好"这种话：`tahoe` 是 13 选 1，且其残差化值 0.314 仍低于 0.5。

### 6.3 尚未判定的部分

R1/R2 的**端到端**（Stage-1 生成列表 → 解码）没有数据，故 §0 的"R1/R2 端到端"列只能写"未执行"。这不是"没问题"，是**没测**。§10 给出恢复路径。

**放行后的判定挂点（照此执行，不临场改规则）**：

1. 先看 `common.generated`：`files` 必须 = 24；`degenerate`（`n_items<200`）>0 要在表下注明；`n_unknown_total` 与 `n_hits` 一起报。
2. 再看 `auc_imm4_base`：**24 例必须 ≈0.830**。不等就说明 `--pairs`/`--exclude-patients`/基因映射接错了，**停下修管道**，不允许继续解释 AUC。
3. A1：`auc_imm4_resid` 的 CI 下界 > 残差化零分布（GSE207422 约 0.52–0.54，取自 `external_baseline_analysis_gse207422.json`）的 97.5 分位，且优于三基线；
4. A2：`delta_auc_vs_base` 的 CI 不含 0；
5. A3：`auc_imm4_pred` 超出 200 次 `null_gene` 与 `shuffle_ord` 两条零分布的 95 分位（**两条都要**，§4 已显示 `shuffle_ord` 会被"免疫热肿瘤"混淆）；
6. A4：`n_mpr ≥ 4`（本队列 9，满足）。
7. 任一条不满足 → §0 写「无可证增量」，并注明是"打平"（GSE207422 的预期）还是"显著劣于"（GSE343205 的情形）。**禁止**"趋势/接近显著/方向一致"。
8. `route_comparison`（H4）单独一节：`basis` 必须是 `unclamped`，报 `sign_agreement_mean` 与其 derangement 零分布 `z`；若 `sign_agreement_mean ≈ 1.0` 说明 δ 仍被 clamp，结论作废。

---

## 7. 产物与复现

```
# 全部已落盘（CPU）
reports/external_prompts/<cohort>/{prompts.jsonl,baseline.npz,stats.json}
reports/prior_baseline_external.json                       # B-signature（0.702 / 0.830）
reports/clinical_baseline_external.json                    # B-clinical（0.620 / 0.733）
reports/external_random_baseline_<cohort>.json             # B-random-list 汇总
reports/external_random_baseline_<cohort>_scores.npz       # 逐样本 × 200 rep 分数（残差化用）
reports/external_baseline_analysis_<cohort>.json           # pred/resid/Δ(base)/零分布分位

# 尚未产生（GPU）
reports/external_gen/<cohort>/gen_<sample>_s0.txt
reports/route1_external_<cohort>.json
reports/route2_external_<cohort>.json
```

---

## 8. 限制（必须与结果同页呈现）

1. **残差化后的零分布不是 0.5**：随机列表的残差化 AUC 均值在 0.53–0.57（`null_gene`）、0.37–0.52（`shuffle_ord`），因为 decoder 的 δ 量级对 `x_base` 是乘性放大，线性残差化去不掉这一项。因此 **"resid < 0.5" 不能直接读成"方向相反"**；判据必须是与同口径零分布的分位（§4.2 已给出）。
2. **代理列表不是模型生成的**：§4.2 用的是病人自己的 top-1000（数据得到），检验的是解码层；Stage-1 生成器（`regime=global` + Δ̄ 先验块）在外部**完全未测**。
3. **GSE207422 只有 9 个阳性**（strict 4）：AUC 的 CI 宽到 ±0.15，任何"0.84 vs 0.83"的差别都在噪声内。
4. **签名覆盖低**：`cytolytic`（5 基因）在 GSE343205 只有 12% 样本的列表里出现 ≥1 个，`exhaustion` 16%；4 签名并集平均只有 2.7–3.7 个基因 ⇒ 位移分数主要由 18 基因的 `ifng_18` 决定。
5. **粒度不可补**：内部是"病人 × 细胞类型"，外部是 bulk 病人级；`x_base` 的数值水平差约 2 倍（96a §6），只能比秩/符号，不能比幅度。
6. **单队列外推**：GSE343205 与 GSE207422 的治疗方案/平台/组织学构成不同（前者含 IO+化疗为主、后者 PD-1+铂类），负结果不能直接推广到其他外部队列。
7. **MHC-I 基因在 tokenizer 词表内、但不在数据集基因表 → 不可解码**：`B2M`(token 279622)、`HLA-A`(278168)、`TAP1`、`PSMB8` 在 tokenizer 里都是**单 token**（实测 `tok.encode("B2M", add_special_tokens=False) == [279622]`，`"HLA-A" == [278168]`），所以模型**能生成**这些名字；但它们不在 18,238 的数据集基因表里，因此外部队列映射不到、`Decoder` 会当 unknown（贡献 0），`antigen_presentation` 签名在外部**算不到**（0/8）。生成列表里若出现这些符号，**只能按符号统计次数，无法还原幅度**；`external_eval.py` 的 `n_hits`/`n_unknown` 字段就是用来暴露这一点的（`imm4` 不含该组，所以不影响主指标，但不能说"10 程序全口径"）。
8. **`external_eval.py --dry-run` 发现的接线问题（已修，未影响上述数字）**：先验 Δ̄ 原实现取 `--pairs` 的**全部条件**（82 条，含 P12/P13/P16）→ 会泄漏内部 hold-out，且与 prompt 里的 67 条件先验不一致；现改为按 `--exclude-patients` 过滤并报告 `n_conds`。基因映射同时改为大小写不敏感（`n_matched` 由 17,468 → **17,676**，与 `external_prompts.py` 一致）。

---

## 9. 结论

1. **外部可验证的部分（CPU 代理）全面为负**：两个队列、三条 decoder，列表驱动的 4 签名位移在去掉免疫热基线后都不优于随机列表；GSE343205 上三路**显著劣于**先验基线（Δ = −0.219 / −0.246 / −0.082，CI 全不含 0）。
2. **先验零信息基线是外部最强的单变量**（0.702 / 0.830），临床基线（0.620）更弱；这与内部 docs/46「prior wins」一致，说明 Stage-1 列表在当前实现里**没有提供药物/扰动特异的外部增量**。
3. **`tahoe` ≈ 基线的线性影子（ρ=0.837）**、`shuffle_ord` 与 real 同量级 ⇒ 顺序与符号信息在外部约为 0。
4. **端到端（R1/R2 + 模型生成列表）未测**，不能声称"外部双路线已验证"；恢复只需 §10 的 5 条命令（≈1.6 h GPU + 15 min CPU）。
5. 五个配对指标在外部队列**永久不可算**（无治疗前后配对），这一点不随算力变化。

---

## 10. 恢复路径（GPU 空出后按序执行，需先报备 lead）

```bash
# 0) 守卫：确认内部生成结束
test -f runs/final/gen_b_hold/_DONE && nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader

# 1) 生成（先 24 条，≈18 min；再 129 条，≈1.6 h，按 2.5 min/条实测）
python code/scripts/pipeline/external_gen.py --cohort gse207422 --samples 1 --max-new-tokens 8192 --batch 4
python code/scripts/pipeline/external_gen.py --cohort gse343205 --samples 1 --max-new-tokens 8192 --batch 4

# 2) 解码 + 指标（CPU，≈15 min/队列）
python code/scripts/pipeline/external_eval.py --cohort gse207422 \
  --r1-dirs model/decoders --r2-dirs model/decoders_local/final_a \
  --xbase-modes prior_add,sample --report-unclamped --n-shuffle 200 \
  --select-best-from reports/decoder_a_diag_priorfix.json \
  --out-r1 reports/route1_external_gse207422.json \
  --out-r2 reports/route2_external_gse207422.json
# gse343205 同法换 --cohort / --out-*
```

跑完后只改 §5 与 §6.3，不改 §2；若 A1–A3 仍不满足，结论仍是"无可证增量"。
