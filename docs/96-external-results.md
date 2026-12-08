# 96 · 外部队列验证结果（NSCLC：GSE343205 / GSE207422）

> 状态：**CPU 部分已全部完成**（盘点、可行性、prompt 构造、三条基线 + 先验零信息基线 + 随机列表零分布与残差化）；**GPU 端到端未执行**（外部队列生成从未启动，`reports/external_gen/` 只有 3 个合成冒烟文件）。判定与最终数字以 [96b](96b-external-results.md) 为准；本文保留数据表与早期骨架。
> **判定与最终结果以 [96b](96b-external-results.md) 为准**（预登记判定表写于生成之前）；本文件保留数据表、指标口径与基线明细。
> 规格：`docs/94-two-route-eval.md`；可行性：`docs/96a-external-feasibility.md`（本文件的每一个"不可算"都能在 96a §3/§5 找到证据链）。
> 双路线：**R1** = 零样本官方 decoder（`model/decoders/*`，13 个中选优，主用 `k562`/`tahoe`）；**R2** = 队列微调 decoder（`model/decoders_local/final_a`）。

---

## 0. 结论（占位，GPU 后填）

| 问题 | 回答 | 证据 |
|---|---|---|
| 外部队列能验证 r_listed / r_all / sign_acc / overlap100 / NR 吗？ | **不能**，五项全缺"治疗后配对真值" | §3 / 96a §3 |
| 能验证什么？ | 列表层、解码层、签名位移、双路线一致性、L0 描述性 AUC | §2 |
| 双路线在外部是否一致？ | 待填（`route_comparison`） | §6 |
| decoder 是否超过先验零信息基线？ | 待填（判定规则见 §5） | §5 |

---

## 1. 数据与预处理（已定稿，不随结果改动）

| 队列 | 样本 | 标签 | 矩阵 | 基因 → 18,238 词表 | 粒度 |
|---|---|---|---|---|---|
| GSE343205 | **129**（Training 68 + Validation 61） | MPR 20 / non-MPR 109 | TPM（列和 ~9.98e5） | 16,428 = 队列 87.93% / 词表 **90.08%** | bulk 病人级，治疗前活检 |
| GSE207422 | **24** | 临床 MPR **9**（MPR 4 + pCR 5）/ NMPR 15；strict 口径 4 | log2(TPM+1) → 2^x−1 还原 | 16,969 = 队列 29.06% / 词表 **93.04%** | bulk 病人级，全部治疗前 |
| GSE207422 scRNA | 15 样本 / 92,330 细胞 | 治疗前且有标签 **2** 例，**MPR 0 例** | UMI counts | — | **不可验证，不跑 GPU** |

- 并集覆盖 16,979 / 18,238 = **93.10%**；两队列都测不到的词表基因 1,259 个。
- 预处理：TPM → CP10K 近似（`/100`）→ `log1p` → 取 top-1000（只取 `>0`，stable 排序）。**log1p 严格单调 ⇒ top-1000 的选择与归一化方案无关**（已用 `--norm cp10k` vs `renormalize` 实测 6/6 样本列表完全一致）。
- prompt：与内部结构一致（指令 → 扰动块 → `Source:` → `Target:`），药物字段 `chemotherapy + tislelizumab` / `clinical standard dose` / SMILES `None`；`Cell name: NSCLC tumor` + "NSCLC patient; pre-treatment tumor biopsy; bulk RNA-seq; ..."（内部是 `patient tissue` + 单细胞描述）。**外部结论不可反向用于否定内部条件级结论**（prompt 分布不同）。

---

## 2. 指标清单：能算 / 不能算

| 指标 | 状态 | 计算定义（本文件采用） |
|---|---|---|
| `r_listed` | **not_computable** | 需 `δ_true = post − x_base`；两队列 0 例治疗后配对 |
| `r_all` | **not_computable** | 同上 |
| `sign_acc` | **not_computable** | 同上（且 clamp 下是自证量，见 §5） |
| `overlap100` | **not_computable** | 同上 |
| `NR`（相对 mean-shift） | **not_computable** | 同上 |
| 列表层：长度分布、`n_items`、退化率 | 可算 | 解析 `gen_*.txt` |
| 列表层：样本间 Jaccard、基因频率、与内部 top-1000 的 Jaccard | 可算 | 外部 Jaccard 0.422（GSE343205）/ 0.487（GSE207422）；与内部 0.223 / 0.289 |
| 解码层：`|δ|` 分布、`n_hits`（列表基因中 δ≠0 的比例）、符号方向 | 可算 | `Decoder.reconstruct(..., rank_scope="sign")` |
| 程序层：9 签名 + 复合位移 | 可算（主可算指标） | `mean_g∈sig(pred) − mean_g∈sig(pre)` |
| 双路线一致性 | 可算 | `cross_stats`（unclamped δ，§6） |
| L0 描述性 AUC | 可算（不进 R1/R2 比较） | 位移复合分 vs MPR |

**报告纪律**：五项 not_computable 在 JSON 与文档里都写显式理由字符串，不静默留空；`n_pos` 必须与 AUC 并列。

---

## 3. 不可验证项与理由（摘要，详见 96a §3/§5）

1. GSE343205 全部为**治疗前**活检（`tissue` 单一取值 `pretreatment tumor biopsy`），**没有任何治疗后样本** → 无 `post`，`δ_true` 无法构造。
2. GSE207422 bulk 24 例的 `Resource` 全部是治疗前（`Pre-treatment biopsy` 21 + `Pre_biopsy` 3）。
3. GSE207422 scRNA 15 个样本对应 P01–P15 各 1 例，**没有病人同时出现在 pre 与 post**（12 个治疗后、3 个治疗前），配对数为 0；3 个治疗前样本中 P01 为 `NE`，只有 P05/P08 有 `NMPR` 标签，**MPR 阳性 0 例**（阳性类为空，AUC 无定义）。
4. 外部数据不是"配对设计"，因此任何"预测 δ vs 观测 δ"的相关系数都无真值可对——这正是 `external_decoder_validate.py` 当初改用"签名位移 AUC"的原因。

---

## 4. 三条 B 基线 + 先验基线（lead 裁决 4 的硬要求）

| 基线 | 定义 | 状态 |
|---|---|---|
| **B-clinical** | 治疗前临床变量 → MPR 的 L2 logistic，分层 5 折 CV AUC（不碰表达矩阵） | **已算**：GSE343205 **0.620**（sd 0.103，16 特征）；GSE207422 **0.733**（sd 0.303，n=24 不稳定） |
| **B-signature（先验零信息）** | 先验位移的 9 签名/复合 AUC（不经过 decoder） | **已算**：GSE343205 复合 **0.702 [0.576, 0.810]**；GSE207422 **0.830 [0.644, 0.971]**（strict 0.900） |
| **B-random-list** | 随机/打乱 1000 基因列表走同一 decoder，200 次取均值与 95% 区间（**纯 CPU**） | **已算**：GSE343205 real 0.457/0.621/0.486、`null_gene` 0.502/0.494/0.477；GSE207422 real 0.837/0.844/0.800、`shuffle_ord` 0.758/0.689/0.808（k562/tahoe/final_a）。明细与残差化见 [96b](96b-external-results.md) §4.2 |
| 先验 mean-shift（内部对照） | `Δ̄` 直接当预测 | 已算（= B-signature 的 0.702 / 0.830） |

B-clinical 明细（`reports/clinical_baseline_external.json`）：

- **GSE343205**（n=129，20 MPR）：临床综合 **0.620**；单变量里只有 `TNI_group`（TNI-Low 富集 MPR，AUC 0.675）与 `age_group_years`（0.614）可读，`histology` 0.549、`sex` 0.473、`neoadjuvant_regimen` 0.377、`PGP95_IHC_score` 0.299（n=68，IHC 阳性越高 MPR 越少）。加上 `TNI_group` 后 0.746——但 **TNI 是表达衍生的签名，不是临床变量**，只能当"转录组基线"，不能算临床基线。
- **GSE207422**（n=24，9 MPR）：临床综合 **0.733**（5 折 sd **0.303**，n_pos=9 → 只作描述）；单变量 `PD1 Antibody`（Toripalimab 0.633）、`Chemotherapy`（0.589）、`Clinical Stage` 0.367、`Age` 0.474、`Sex` 0.511。
- **泄漏已排除**：GSE207422 的 `Residual Tumor`（AUC **0.000**，即"残留肿瘤比例"几乎完全分离 MPR/NMPR）与 `RECIST` 都是**治疗后结局**，不是基线协变量，已从基线特征中剔除并单独标注 `leak=true`——任何把这两个字段当预测因子的"基线"都是循环论证。
- 口径提醒：单变量 `best_level` 是"各类别里 |AUC−0.5| 最大者"，**有选择偏差**，只作描述；判定一律用 CV 综合 AUC。

**判定规则（预先登记，先写后跑，避免事后挑指标）**

decoder 路线在外部"有增量"当且仅当同时满足：

1. 预测位移的复合分 AUC **> 对应基线 AUC**，且 **1,000 次配对 bootstrap 的 AUC 差 CI 不含 0**；
2. 且该优势在 **B-random-list 零分布之外**（> 200 次随机列表的 95 分位）；
3. 且 n_pos ≥ 4（GSE207422 strict 口径仅 4 例 → 只报点估计 + CI，**不下结论**）。

不满足任一条 → 结论写"外部无可证增量"，**不允许**用"趋势"/"接近显著"表述。

---

## 5. 生成与解码口径（GPU 阶段）

- 生成：`external_gen.py`，M=1，`max_new_tokens=8192`，`batch=4`，`seed=0`，采样 `T=0.7`；输出 `reports/external_gen/<cohort>/gen_<sample>_s0.txt`（每行一个 `+GENE`/`-GENE`）。退化判定：`n_items < 100` 记为退化（**报告，不剔除**）。
- **Stage-1 regime = `global`**（2026-12-08 lead 裁决）：prompt 含 `Mean Global prediction:` 先验块，Δ̄ 取内部 67 个训练条件（`cohort_pairs.npz` 全部 − P12/P13/P16）的 `mean(pert_pb − pre_pb)`，与 `gen_pairs_bulk.py` 同式；外部病人不在内部队列里，故无可排除项。细节与内部/外部先验块重合度（902/1000）见 docs/96a §8.1。
- 解码：`external_eval.py`，`task_index=7`，`rank_scope="sign"`，**主口径 `x_base = clip(x_base_pre + Δ̄, 0)`**（与 `train_decoder.py:101-113` 同式；`sample` 口径作敏感性）；`Δ̄` 同上（内部 67 个训练条件），需在结果里声明。
- 解码层同时报：`n_hits`（δ≠0 的条目数，clamp 下方向冲突项会被压成 0）、`n_delta_zero_frac`、`sign_agreement`（**对全部列表基因算，0 计为不一致**）、`sign_agreement_on_nonzero`（仅透明性，clamp 下恒 1，不进判定）。
- `sign_acc` / `sign_agreement` **一律在 `sign_clamp=False` 下报**；clamp 下的数值标为 `tautology`，不进判定。
- 逐样本报告（129 + 24 行），不合格样本单列。

---

## 6. 双路线一致性（占位）

`route_comparison`（basis = `unclamped`）：`pearson_delta_mean`（基因维，逐病人）、`spearman`、`top100_overlap`、`sign_agreement_mean` + 病人 bootstrap CI、`null_mean/sd/z`（打乱病人配对的 derangement 零分布）。

预期形态（冒烟，非结论）：同一列表下两路 δ 的相关常在 0.2–0.3 量级，符号一致率可能**低于**随机配对零分布（负向一致），若在外部复现，说明两条路线的"扰动响应"在基因层面并不共享同一结构。

---

## 7. 产物

| 文件 | 内容 |
|---|---|
| `reports/external_prompts/gse343205/{prompts.jsonl,baseline.npz,stats.json}` | 129 例 prompt + 基线矩阵（18,238 空间） |
| `reports/external_prompts/gse207422/{...}` | 24 例 |
| `reports/clinical_baseline_external.json` | B-clinical：治疗前临床变量 → MPR（单变量 AUC + 5 折 CV 综合 AUC + 泄漏字段标注） |
| `reports/prior_baseline_external.json` | 先验零信息 AUC（§4） |
| `reports/route1_external.json` | R1：13 个官方 decoder（主表 k562/tahoe）+ 三基线 |
| `reports/route2_external.json` | R2：`final_a` |
| `reports/external_gen/<cohort>/manifest.jsonl` | 每样本生成耗时、token 数、prompt sha1 |

---

## 8. 待填清单（GPU 阶段）

**2026-12-08 20:55 lead 裁决**：只批准 **GSE207422 的 24 例 M=1**（≈1 h，2.5 min/条）；GSE343205 的 129 例**不跑**（CPU 侧已是显著负结果，见 `docs/96b` §6.1）。链路已用合成列表做过 CPU 演练并修掉 4 个接线缺陷，字段名固定为 `n_items / n_hits / n_unknown / auc_imm4_pred / auc_imm4_base / auc_imm4_resid / delta_auc_vs_base`（契约见 `docs/96b` §5.2，判定挂点见 §6.3）。

- [x] `external_gen.py --cohort gse207422` — 未执行（等放行）
- [ ] `external_eval.py --cohort gse207422`（R1 13 臂 + R2 `final_a`，`--n-shuffle 200`，`--xbase-modes prior_add,sample --report-unclamped`）
- [x] B-clinical / B-signature / B-random-list 基线（CPU，已完成，见 `docs/96b` §4）
- [ ] 把 §0/§6 的占位替换为实测值 + 逐样本表（`auc_imm4_base` 必须 ≈0.830 才继续）
- [ ] `external_run.sh` 已按新裁决改为默认只跑 `gse207422`，并保留 `gen_b_hold/_DONE` 与 GPU 空闲双守卫
