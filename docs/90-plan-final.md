# 90 · 执行方案（最终版 v2）：输入 / 输出 / 微调

> 状态：**待你确认后执行**（本文件不触发任何命令）。日期 2026-12-08。
> 四项定案：**S = 聚合伪 bulk 中位（≈6,210）**；**cap150 保留（主）**；**M=3 先出结论、M=10 补充**；**fresh init 为主、`--init k562` 仅敏感性**。
> 三部分：§1 输入 → §2 输出 → §3 微调；§4 评估与闸门；§5 执行序列；§6 偏离表；§7 确认清单。

---

## 1. 输入方案

### 1.1 数据与切分

| 项 | 值 |
|---|---|
| 数据文件 | `datasets/atlas-zuominglei/pairs/cohort_pairs.npz`（`genes(36129)`、`x_ctrl(36129)`、`ctrl_pb(82,36129)`、`conds(82)`、`pert_pb(82,1,36129)`、`pre_pb(82,1,36129)`） |
| 训练条件 | 81 个（82 − 1 个无配对） |
| 留出条件 | **15 个**：`P12__{Bcell,Epithelial,Myeloid,Stromal,Tcell}`、`P13__…`、`P16__…` |
| 内层切分 | 14 病人 5 折（超参/早停用，不进最终判定） |

### 1.2 预处理（论文 M.2.2）

| 步 | 参数 | 校验 |
|---|---|---|
| 微伪 bulk | k=3，簇内 raw counts 求和（50-PC balanced k-means） | 每条件 ≥3 细胞、簇数 ⌊N/3⌋ |
| 定深 | **S = 6,210（聚合伪 bulk 中位）** | 每伪 bulk 总和 = 6,210 |
| 变换 | log1p | 与 `controls_sample.json` 同尺度 |
| 基因空间 | 36,129 → **18,238**（k562 映射） | 映射率 ≥99%，未命中丢弃 |

### 1.3 Source / 先验 / Prompt

- Source：log1p 后表达降序 **top-1000**（恰好 1000、全大写、无重复）。
- 先验（主）：`Mean Global prediction:` = 训练折内其它条件平均 δ 加到 x_pre（`--prior global --prior-mode train_only`）。
- 三臂：药（`chemotherapy + tislelizumab`、`clinical standard dose`）+ 细胞（`NSCLC patient-derived <celltype>, pre-treatment`）+ `Source` + `Mean Global prediction` + `Target:`（逐字模板 `docs/80` §1.6）。

### 1.4 生成（Stage-1 冻结）

| 参数 | 训练用 | 评估用 |
|---|---|---|
| max_new_tokens | 8,192 | 8,192 |
| M | 1 | 3 → 10 |
| T / seed / batch / dtype | 0.7 / 0 / 4 / bf16 | 同 |

耗时：65 s/条件（M=1）；15 条件 × M=3 ≈ 50 min；× M=10 ≈ 2.7 h。短列表 >10% 判该批无效。

---

## 2. 输出方案

### 2.1 单条件目录（一个病人 × 一个细胞类型）

```
runs/zuominglei/final/<P_ID>__<celltype>/
├─ input.json             # ①
├─ stage1.txt             # ②
├─ stage1.parsed.tsv      # ③
├─ prediction.npz         # ④
├─ prediction.csv         # ⑤
└─ meta.json              # ⑥
```

| # | 文件 | 关键字段 / 形状 |
|---|---|---|
| ① | `input.json` | `cond_id`、`pid`、`celltype`、`genes_hash`（sha256）、`source`（1000 个基因）、`source_expr`（1000 个 float32）、`prior_name`、`prior_expr`（1000）、`drug{name,smiles,concentration,description}`、`cell{name,line_description}`、`prompt_text`、`prompt_sha256`、`regime`、`task_index` |
| ② | `stage1.txt` | 原始生成（`+GENE -GENE …`）与 `M` 个样本各一份：`stage1.s<k>.txt` |
| ③ | `stage1.parsed.tsv` | `gene, sign(+1/-1), rank_in_sign, list_index, sample_index` |
| ④ | `prediction.npz` | `genes(18238,)`、`x_pre(18238,)`、`delta_prior(18238,)`、`delta_model(18238,)`、`pred_post(18238,)`、`delta_pred(18238,)`、`listed_mask(18238,)bool`、`in_source_mask(18238,)bool`、`task_index` |
| ⑤ | `prediction.csv` | `gene,x_pre,delta_prior,delta_model,x_post,listed,in_source`（按 `|delta_pred|` 降序） |
| ⑥ | `meta.json` | `decoder_path`、`decoder_sha256`、`provenance_sha256`、`M`、`max_new_tokens`、`temperature`、`seed`、`short_list_rate`、`n_listed`、`runtime_s`、`gpu_mem_mib` |

公式：`x̂_post = clip(x_pre + Δ̄ + δ̂, 0)`；未列基因 `δ̂ = 0`；`Δ̂ = x̂_post − x_pre`。

### 2.2 汇总输出

```
reports/
├─ decoder_final.json      # 训练 provenance + G1–G5 判定 + 敏感性四行
├─ eval_conditions.csv     # 15 行：cond_id, r_listed, r_all, NR, sign_acc, overlap100, n_listed
├─ eval_baselines.csv      # 15 行 × 5 基线（mean-shift/cellline/freq/shuffled/const-up）
└─ decoder_ablation.csv    # 主口径 vs 3 条敏感性
```

`decoder_final.json` 结构（键）：`training{epochs,batch,lr,alpha,task,cap,init,n_rows,n_conditions,seed}`、`provenance{…9 字段}`、`eval{M,conditions,per_condition{…},aggregate{r_listed,r_all,nr,sign_acc,overlap100,bootstrap_ci}}`、`gates{g1…g5:{verdict,evidence}}`、`ablations[{name,r_listed,r_all,delta_vs_main}]`。

### 2.3 图表（9 张，一图一脚本一 JSON）

| # | 图 | 内容 |
|---|---|---|
| F1 | 火山 | 每条件 `Δ̂` vs `−log10(p)`（仅列出的基因实心） |
| F2 | Top-20 条形 | 按 `|Δ̂|` 的基因与模型排名 |
| F3 | 签名条 | 9 组签名变化（治疗的 T 细胞方向） |
| F4 | 病人×类型热图 | 签名 z-score，格内写数 |
| F5 | MPR vs non-MPR 箱线 | 复合分（固定 4 签名等权） |
| F6 | ROC + 校准 | 疗效 AUC 与校准曲线（附 CI） |
| F7 | UMAP | 真实 Post vs 预测 Post（可选，用 patient/type 着色） |
| F8 | 列表长度分布 | 15 条件 × M 条列表长度、短列表率 |
| F9 | δ̂ vs 真 δ 散点 | 唯一「诚实性」图：留出条件的 `r_listed` 与 1:1 线 |

### 2.4 交互页（单文件 HTML，无后端）

三个视图：**条件选择**（15 个）→ **火山 + 签名条 + 闸门徽章**；**病人总览**（热图 + 箱线）；**方法页**（参数、偏离表、provenance）。所有数字来自 `reports/*.json`，页面可离线打开。

### 2.5 目录落位

```
datasets/atlas-zuominglei/final/<cond>/        # 单条件六件套
reports/                                       # 汇总 JSON/CSV
docs/figures/final/                            # 九图（png+pdf）
deliverables/virtual-cell-report.html           # 交互页
docs/90a-decoder-results.md                     # 结论文档（含 G1–G5 表）
```

---

## 3. 微调方案（decoder / Stage-2）

### 3.1 主口径

```bash
python code/scripts/train_decoder.py \
  --pseudobulk datasets/atlas-zuominglei/pairs/cohort_pairs.npz \
  --outputs    datasets/atlas-zuominglei/pairs/gen_micro \
  --out        model/decoders_local/zuominglei_final \
  --task-index 7 --epochs 1 --batch 4096 --lr 1e-3 --alpha 50 \
  --cap 150 --prior global --prior-mode train_only --x-base prior \
  --split-by patient --holdout-patients P12,P13,P16
```

### 3.2 三条敏感性

| 编号 | 改动 | 目的 |
|---|---|---|
| S1 | `--cap 0` | 验证 cap 是否掩盖问题 |
| S2 | `--epochs 6`、`--epochs 15` | 实例对齐（≈6 万/15 万行） |
| S3 | `--init model/decoders/k562/model.safetensors` | 第三方常用初始化 |

### 3.3 产物

`model/decoders_local/zuominglei_final/{model.safetensors(2,619 参数), config.json(input_dim 13, hidden [32,32,32]), baseline.npz(fold-local Δ̄ + S=6,210), provenance.json(9 字段)}`。

---

## 4. 评估与闸门

- 15 个留出条件；先 M=3，M=10 补充。
- 指标：`r_listed`（主）、`r_all`、`NR`、`sign_acc`、`overlap100` + 配对 bootstrap 1,000 次。
- 基线：mean-shift、cellline 先验、频率（drug-blind）、打乱、恒 up。
- 闸门：G1 `r_model > r_prior`（CI 下界>0）；G2 `r_all` 差值 CI 下界 > −0.01；G3 `sign_acc ≥ 0.52` 且 `overlap100 ≥ 0.05`；G4 跨条件 Spearman ≥ 0.1；G5 Track-B（真值列表）r ≥ 0.5。只写 PASS / NOT SHOWN。

---

## 5. 执行序列

| 步 | 动作 | 时长 |
|---|---|---|
| E1 | 训练主口径 | 1–2 min（CPU） |
| E2 | 三条敏感性 | 6–10 min（CPU） |
| E3 | M=3 生成（15 条件） | ≈50 min（GPU） |
| E4 | 解码 + 四基线 + G1–G5 | 5 min |
| E5 | M=10 补充 | ≈2.7 h（GPU） |
| E6 | 九图 + HTML + `docs/90a` + 推送 | 10 min |

---

## 6. 偏离表

| # | 偏离 | 理由 | 缓解 |
|---|---|---|---|
| D1 | cap150 | 论文无规定；第三方报 13/13 decoder 尾部符号翻转 | S1 无 cap |
| D2 | fold-local Δ̄ | 论文用全局；留出病人会泄漏 | `train_only`；`full` 仅敏感性 |
| D3 | S=6,210 | 论文未写对象；按「dataset-specific median」取聚合伪 bulk 中位 | 10,000 敏感性 |
| D4 | 每队列一个 decoder | 论文按数据集/细胞系 | 报告中注明 |
| D5 | M=3 先行 | 论文 M=10 | M=10 补充后以 M=10 为准 |

---

## 7. 确认清单

- [ ] 输入：k=3 / S=6,210 / 18,238 / top-1000 / global(train_only)
- [ ] 生成：8,192 / M=1→3→10 / T=0.7 seed 0 batch 4 bf16
- [ ] 输出：六件套字段（§2.1）+ 汇总四文件（§2.2）+ 九图（§2.3）+ HTML（§2.4）
- [ ] 微调：1 epoch / 4,096 / 1e-3 / α=50 / task7 / cap150 / fresh init
- [ ] 敏感性：cap0 / epochs 6&15 / k562 init
- [ ] 评估：15 留出条件 / 五基线 / G1–G5 / 只写 PASS·NOT SHOWN

---

## 8. 细胞类型粒度与疗效标签（2026-12-08 追加讨论）

### 8.1 亚群（Anno）能不能用：能，而且条件数从 81 涨到 333

实测（`datasets/atlas-zuominglei/pseudobulk/anno/groups.csv`，1,997 个「病人×亚群×时间点」组）：

| 指标 | 数值 |
|---|---|
| Pre / Post 组数 | 736 / 714 |
| **同时有 Pre+Post 的配对数** | **333** |
| 其中 Pre 与 Post 均 ≥20 细胞的 | **333（全部）** |
| 覆盖病人 | **18 / 18** |
| 覆盖亚群 | **38 个**（top：C4_CD8_Tem_EOMES 17、C5_cDC2_CD1C 17、C4_monocyte_FCN1 17、C1_CD8Texp_LAG3 17、C0_CD4T_naive_IL7R 17…） |
| 每病人配对数 | P01 19、P03 24、P04 25、P05 23、P06 21、P08 15、P09 **4**、P10 14、P11 19、P12 18、P13 17、P14 11、P15 26、P16 20、P17 15、P18 20、P19 24、P20 18 |

现成数据：`datasets/atlas-zuominglei/pairs/anno_pairs.npz`（333 条件，`pre_pb`/`pert_pb`/`x_ctrl`，已存在，无需重导）。

**这与「81 条件是上限」的判断直接冲突——亚群把条件数放大 4.1 倍。** 因此建议两条轨道并行：

| 轨道 | 条件数 | k | 用途 |
|---|---|---|---|
| **A：大群（主）** | 81 | 3 | 与论文口径最接近，作主结论 |
| **B：亚群（辅）** | 333 | 3 | 检验「条件数是否是 decoder 的瓶颈」，若 B 的留出 r 明显高于 A，则主口径切到 B |

B 轨的已知代价：每亚群细胞更少（20–几百），DEG 统计功效弱、列表更短；且亚群定义本身是聚类结果（不是生物学标记），跨病人注释一致性未验证——需先做一致性检查（同一亚群名在不同病人的 marker 是否一致）。

### 8.2 疗效（PEffect2）有没有进条件：没有，现在只用在疗效模型里

现状：`PEffect2` 是**病人级**标签（27 人有标签：MPR 18 / non-MPR 9；其中同时有 Pre 的 18 人：13 MPR / 5 non-MPR）。它**没有**进入 decoder 的输入或目标——条件只有「病人 × 细胞类型」；疗效只在独立的疗效模型（签名/AUC）里作为 label 使用。

三种可选接法：

| 方案 | 做法 | 风险 | 建议 |
|---|---|---|---|
| C1 | prompt 加一行 `Patient response: MPR` | 模型没见过该字段，可能被当成普通文本噪声 | 不推荐 |
| C2 | **分层评估**：decoder 只用表达训练，但评估/报表按 MPR vs non-MPR 分开报 | 无泄漏，样本更小（15 条件里 13 MPR / 2 non-MPR） | **推荐**（零成本） |
| C3 | 疗效条件化 decoder（输入多一维响应标签） | 需要每类 ≥200 条件，我们只有 81/333 | 暂不可行 |

### 8.3 对定案的影响

- 轨道 A/B 同时跑，A 为主结论、B 为「条件数效应」检验；两轨各训一个 decoder（同参数，仅 `--pseudobulk` 换文件）。
- C2 只影响报表分组，不改变训练；`reports/eval_conditions.csv` 增列 `efficacy_group`（MPR/non-MPR/unknown）。
- 若 B 轨留出 r > A 轨 + 0.05，则把主口径切到 B，并在报告中说明「亚群粒度带来条件数红利」。

---

## 9. 讨论：疗效标签不进模型，怎么预测疗效？

### 9.1 为什么标签不该进 Stage-1 / Stage-2

- Stage-1（生成基因列表）与 Stage-2（δ 解码）是**生成器**：输入是「扰动 + 背景」，输出是「表达变化」。疗效标签描述的是**结局**，把它写进 prompt 等于把预测目标提前告诉模型（推理时没有标签，训练时却给了），会产生两道问题：训练-推理不一致、以及「标签 → 特征」的捷径学习。
- 论文的 decoder 也没有标签维度（13 维里没有 response），这是设计使然。
- 所以：**标签只进「判别器」层，不进「生成器」层**。

### 9.2 疗效预测的三层结构（推荐的落地方式）

```
L0  治疗前表达 ──► 基线免疫签名（IFN-γ / cytolytic / exhaustion / antigen / TGF-β）
                     └─ 固定等权复合分（预注册）→ 概率 + conformal CI
L1  CellGemma ──► 预测治疗后谱 ──► 「治疗诱导的程序位移」（Δ签名）→ 分类器
L2  外部队列（GSE343205 训练 / GSE207422 验证）──► 迁移权重 ──► 与本队列堆叠
```

- **L0 不需要 CellGemma**：只用治疗前谱。我们实测「4 签名等权复合分」内部 AUC **0.827**（n=17、置换 p=0.031）；外部队列 GSE343205 训练/验证 **0.667 / 0.746**、GSE207422 **0.850**。这条线最稳，但它是「基线预测」，不是「虚拟细胞预测」。
- **L1 才是 CellGemma 的价值点**：用 Stage-1 列表 + Stage-2 解码得到 `x̂_post`，再算「签名位移」；判别器只在有标签的病人上训练（18 人，13 MPR / 5 non-MPR）。它回答的是「这个药会把免疫程序推向哪个方向」，与 L0 互补。
- **L2 解决样本量**：我们只有 18 个有标签且有 Pre 的病人，单靠 L1 训练分类器必然过拟合。做法是**在外部队列上学权重、在本队列上只做验证**（或反过来做迁移检验），报告时明确「权重来源」。
- 输出：`P(MPR)` + 95% conformal 区间 + 校准曲线；不用「疗效概率」这种绝对说法，用「MPR 可能性分层（高/中/低）」。

### 9.3 新病人（无标签）的推理路径

1. 取治疗前微伪 bulk（病人 × 细胞类型或亚群）；
2. L0：算 4 签名复合分 → 基线概率；
3. L1：CellGemma 生成列表（M=10）→ Stage-2 解码 → 预测治疗后谱 → 算 Δ 签名 → 判别器概率；
4. L2：若该病人来自外部队列分布内，用外部权重；否则用本队列 LOOCV 权重，并标注「低置信」；
5. 输出三层概率 + conformal 区间 + 一致性标记（L0 与 L1 同向 → 高置信）。

**全程不需要疗效标签**——标签只在训练判别器与校准器时使用。

### 9.4 我们的实测证据（供取舍）

| 特征来源 | 疗效 AUC | 说明 |
|---|---:|---|
| 4 签名等权复合分（L0，内部） | **0.827** | n=17、置换 p=0.031、CI 宽 |
| 23 维签名 + 占比（折内选 2 特征） | 0.673 | 置换 p 0.15，不显著 |
| GSE343205 训练 → 验证 | 0.667 → **0.746** | 外部迁移，n=61（MPR 5） |
| GSE207422 | **0.850** | n=24（MPR 4） |
| 13 个官方 decoder 特征（L1 雏形） | **0.534** | 基本无信号（cellline_ho 0.06） |
| 模型预测谱的签名位移（L1，未训练判别器） | 待测 | 依赖 G1 是否成立 |

结论：**L0 现在就能用（0.827），L1 取决于 decoder 能否赢先验**；若 G1 是 NOT SHOWN，L1 退化为「先验位移」，疗效预测仍走 L0 + L2。

### 9.5 与本次执行的关系

- 本次执行（A/B 两轨 decoder）只产出 `x̂_post` 与九图；**疗效部分不在本次执行范围内**，等 decoder 结果出来再决定 L1 是否值得做。
- 报表先加 `efficacy_group` 列（C2），为后续 L1 分层留接口。

---

## 10. 疗效预测：L1 的三项定案（2026-12-08）

| # | 事项 | 定案 |
|---|---|---|
| L1-① | 判别器权重来源 | **两种都做**：`local`（本队列 LOOCV，18 人 13 MPR/5 non-MPR）与 `external`（GSE343205 训练 + GSE207422 验证，再迁移），两套并列比较 |
| L1-② | 表述方式 | **同时给**「疗效分层（高/中/低）」**与**「疗效概率 P(MPR)」；概率必带 conformal 区间与校准曲线，并标注权重来源 |
| L1-③ | 本次执行 | **不做 L1**；本次只跑 decoder（A/B 两轨）并加 `efficacy_group` 报表列，为 L1 留接口 |

L1 的推理路径（无标签病人）：治疗前伪 bulk → L0 复合分概率 → CellGemma 预测治疗后谱 → 签名位移 → 判别器概率 → 与 L0 一致性标记 → 分层 + 概率 + CI。**全程不需要疗效标签**（标签只训练判别器与校准器）。

---

## 11. 偏离 D6（**已撤回**，2026-12-08 15:58）：B 轨 head-1,536 截断

> 用户裁定：**A 轨与 B 轨必须一致，且与论文原文一致**。D6 撤回，两轨统一 `max_new_tokens=8192, T=0.7, seed=0, batch=4, k_source=1000, regime=cellline`。
> 撤回依据（实测量化）：截断到 1,536 token 后 δ̂ 与完整列表的相关在 0.84–0.97，但个别条件（P13__Bcell）**符号翻转 r=−0.57**，幅值比 0.41–0.96；不足以支撑「A/B 并列」。

**做法**：B 轨（333 训练 / 55 留出）生成时 `--max-new-tokens 1536`（≈380 个基因），其余参数不变。

**为什么训练无损**：自回归生成是前缀保留的——同一 seed 下，截断列表的前 300 个基因与完整列表逐位一致；而训练只用 cap150/侧 = 300 个基因。

**什么会变**：

| 项 | 完整列表（A 轨） | 截断（B 轨） | 影响 |
|---|---|---|---|
| 列表基因身份/顺序/符号 | — | 前 380 个完全一致 | 无 |
| `N_up` / `N_down`（13 维里的两维） | ≈500/侧 | ≈190/侧 | **有**：δ̂ 幅度会变（官方 BN 统计是 454/429，截断后偏离） |
| 全列表指标（r_all、overlap100） | 4,600+ 基因 | 380 基因 | **有**：不可与 A 轨全列表指标直接比 |

**保证可比的三条控制**：

1. **B 轨内部自洽**：训练与评估都用截断列表，N 特征一致；
2. **A vs B 的跨轨比较只在 head 口径做**：A 轨的完整列表可在评估时**离线截到前 1,536 token**（前缀无损），与 B 轨同口径；
3. **R1（官方 decoder）与 R2 的比较用完整列表**，在 A 轨做——不把 B 轨的截断引入路线对比。

**报告写法**：B 轨所有指标标注 `head_1536=True`；跨轨表并列 `A(head)` 与 `B(head)`，不并列 `A(full)` 与 `B(head)`。

---

## 12. Stage-1 提示词与论文对齐（2026-12-08，D2 关闭）

### 12.1 结论：此前**不一致**，现已改
此前 `code/scripts/gen_pairs_bulk.py` 硬编码 `regime="unconditioned"`（无先验块），而论文/模型卡默认是 **`global`**（含 `Mean Global prediction:`），Table M.3 的示例用 `cellline`。这是实质偏离，已修。

### 12.2 现在的生成口径（A/B 轨统一）
```
Using the details below, predict the gene expression changes in the single-cell sample, as represented by the cell sentence in 'Source:', following treatment with the specified perturbation. You are given the dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.

Drug name: chemotherapy + tislelizumab
Concentration: clinical standard dose
Drug description: Platinum-based chemotherapy combined with tislelizumab (anti-PD-1).
Cell name: patient tissue
Cell line description: Patient-derived tumor tissue; pre-treatment single-cell RNA-seq; standard clinical dose of chemotherapy plus tislelizumab.

Source: <该条件 Pre 伪 bulk 表达最高的 1,000 个基因，空格分隔>

Mean Global prediction: <x_base = clip(x_pre + Δ̄_global, 0) 的 top-1,000，空格分隔>

Target:
```
- 先验 `Δ̄_global` = **训练条件**（排除 P12/P13/P16）的 mean(Post − Pre)，`mean |d| = 0.0115`（A 轨 67 条件）。
- 生成参数：`T=0.7, seed=0, max_new_tokens=8192, batch=4, k_source=1000`；每条件 M=3（留出）/M=1（训练）。
- 代码：`gen_pairs_bulk.py --regime global --prior-npz … --prior-exclude-patients P12,P13,P16`；`prompt.py` 空 SMILES 不再输出该行。

### 12.3 仍存在的数据缺口（不可凭空补，已声明）
| 项 | 论文要求 | 我们 | 处置 |
|---|---|---|---|
| Drug SMILES | 化学结构 | 无（化疗方案 + 单抗，非单一 SMILES） | 省略该行 |
| Concentration | **必须带单位** | 只有「临床标准剂量」 | 原样写入并声明 D3 |
| Cell name | 细胞系名（K562 等） | 患者来源组织 | 写 `patient tissue` + 描述 |
| 先验 | 数据集专属 Δ̄ | 训练条件 Δ̄_global | 已按论文公式算 |

### 12.4 与评测的关系
- 列表语义变了：现在是**相对 Δ̄_global 的残差方向**，因此 `R1`（零样本 decoder）与 `C-meanrev` 对照必须在同一条清单上重跑；旧的 A 轨数字作废。
- 双轨（大群 A / 亚群 B）都按本节口径重生成，零样本 R1 也两轨都做。

---

## 13. D7：生成地板 `min_new_tokens=500`（2026-12-08）

### 13.1 问题
Stage-1 在部分条件上**确定性早停**：P01__Myeloid 4 行、P01__Tcell 6 行；换 seed（1234）仍是 3–5 行 → 不是采样抖动，而是「给定 prompt 必崩」。

### 13.2 探针（同一 prompt、同一模型）
| 设置 | P01__Myeloid | P01__Tcell | 耗时 |
|---|---:|---:|---:|
| 自然停止（seed 0） | 4 行 | 6 行 | 2 s |
| seed=1234 | 5 行 | 3 行 | 1 s |
| `min_new_tokens=200` | 102 行 | 115 行 | 17 s |
| `min_new_tokens=500` | **784 行（uniq 694）** | — | 100 s |
| `min_new_tokens=1000` | 784 行（与 500 相同） | — | 100 s |

### 13.3 决定
- 全链统一 `--min-new-tokens 500`（A/B 两轨、训练与留出一致）；
- 不再使用「换 seed 重试」补丁（对确定性崩塌无效）；
- 该设置**偏离论文的自然停止**，记为 **D7**，方法节需声明，并同时报告自然停止率（当前 8 条中 4 条 <10 行）。

### 13.4 代价与影响
- 单条生成从 2 s 变成 ~100 s，全链 ETA 从 15 h 变为 ~15 h（早停的省时被地板吃掉）；
- 列表长度趋于一致（784±），`N_up/N_down` 方差变小 → decoder 的「长度特征」信息减少，需在结果里说明；
- 所有旧的自然停止列表（A/B 两轨）作废，按本口径重生成。
