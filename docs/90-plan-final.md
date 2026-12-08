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
