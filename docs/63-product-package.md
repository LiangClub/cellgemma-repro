# 63 · 产品化脚本包：`rank_report` / `efficacy_report`

本文件描述 CellGemma 复现仓库里两个**产品口径**脚本的输入输出、口径依据、已知限制和最小示例。
两个脚本都只做一件事：把已验证的两条结果转成可交付、可复算的报告，**不训练模型、不跑 GPU、不输出绝对表达值**。

| 脚本 | 回答的问题 | 一句话口径 |
|---|---|---|
| `code/scripts/product/rank_report.py` | 一个 CellGemma 生成的基因列表，哪几个基因值得先看？ | 只声明**排序 + 覆盖度 + 不确定性**，不声明表达量 |
| `code/scripts/product/efficacy_report.py` | 一批治疗前（Pre）病人，谁更可能 MPR？ | 4 个免疫签名等权复合分 + logistic 校准的**分层**，不是诊断 |

依赖：Python ≥ 3.10，`numpy`（必需）；`scipy`（仅读 `pseudobulk_mean.mtx` 时需要）。两个脚本都不 import torch，容器内脚本自计时 rank 3.5–3.7 s（2 条件 / 100 次 bootstrap）、eff 1.4 s（17 病人 / 500 次 bootstrap）。

---

## 1. `rank_report.py`

### 1.1 输入

| 参数 | 必填 | 说明 |
|---|---|---|
| `--gen-dir` | ✔ | 目录，内含 `gen_<cond>_s<k>.txt`。文件名里的 `<cond>` 必须能在 npz 的 `conds` 里找到（用于取该条件的真值 delta 和先验）；`s<k>` 是同一条件的多次采样 |
| `--pairs` | ✔ | 伪 bulk npz，键 `genes` / `pre_pb` / `pert_pb` / `conds`（`ctrl_pb`、`pid`、`celltype` 可选） |
| `--decoder` | ✖ | decoder 目录（含 `config.json` + `*.safetensors`）。缺失或加载失败时自动退回 `list` 打分，并写入 `warnings` |
| `--score-mode` | ✖ | `auto`（默认）/ `decoder` / `list` |
| `--rank-by` | ✖ | `list`（默认，按列表自己的顺序）/ `score`（按 decoder 的相对强度重排） |
| `--topn` / `--source-k` / `--boot` | ✖ | top-N（默认 50）、Source 基因数（默认 1000，按基线表达取 top-K）、bootstrap 次数（默认 500） |
| `--conds` / `--max-conds` / `--sample-glob` | ✖ | 只跑指定条件 / 只跑前 N 个条件（按名字排序）/ 自定义 sample 文件匹配 |
| `--no-center` | ✖ | 关掉 decoder delta 的逐方向去中位数 |
| `--task-index` | ✖ | decoder 的任务槽（默认取 config 里的 `task_index` 或 0） |
| `--out-json` / `--out-md` | ✔ / ✖ | 输出路径；目录不存在会自动创建 |

### 1.2 输出

`JSON`（`schema: cellgemma-product-rank-report/1`）顶层字段：`created`、`inputs`、`summary`、`conditions[]`、`warnings[]`。

每个 condition 记录：

- `coverage`：`n_listed`（列表总条数）、`n_unique`（去重基因数）、`n_claims`（去符号冲突后的声明数）、`n_direction_conflicts`、`source_k`、`listed_in_source`、`frac_of_source`、`frac_of_all_genes`、`n_genes`；
- `prior_agreement`：`compared` / `agree` / `frac`，先验定义为**留一条件**的平均 delta（`prior = (Σ delta − delta_cond) / (n−1)`）；
- `uncertainty`：`n_samples`、`n_boot`、`degenerate`；
- `diagnostics`：`pearson/spearman_listed`、`pearson/spearman_all`、`spearman_prior_listed`、`n_sign_tested`、`sign_acc_listed` / `sign_acc_prior`、`sign_acc_listed_flipped`、`balanced_sign_acc_*`、`direction_split`、`strong_subset`、`decoder_bias`、`polarity_suspect`；
- `top_genes[]`：`gene`、`direction`、`list_rank`、`dev`、`delta_raw`、`list_score`、`in_source`、`selection_freq`、`sign_consistency`。

`Markdown`：头部元信息 → 口径提醒 → 全条件汇总表 → 每条件一节（覆盖度、先验一致、相关、分方向同号率、decoder 偏置、不确定性、top-20 表）→ `warnings`。

### 1.3 三个数字分别是什么

1. **覆盖度** `frac_of_source` / `frac_of_all_genes`
   列表只覆盖约 1000 个基因（`gen_micro` 是 1024 条 / 962 个去重基因），占 36129 个基因的 **2.7%**。因此「模型说了什么」永远只是全转录组的一小片，报告必须把这个分母写在最前面。
2. **先验对比** `prior_agreement`
   模型 top-N 里有几个基因与「留一条件均值先验」同号。它只是一个一致性检查：micro 数据上先验本身就比模型强（见 §4），所以这个数字**不能**当作「模型有效」的证据。
3. **不确定性** `selection_freq` / `sign_consistency`
   对同一条件的多个 sample 列表做 bootstrap（每次按 sample 重采样、重建共识列表、重算分数与 top-N）：
   - `selection_freq`：该基因在多少次重采样里仍进 top-N；
   - `sign_consistency`：该基因在多少个 sample 列表里与多数符号一致。
   `n_samples = 1` 时 bootstrap 退化，两列固定为 1.0 并在 `warnings` 里明说「不可估」。

### 1.4 打分口径（重要）

decoder 的 `delta` 在 `micro_ho` 上**逐方向近似常数**（+GENE 约 +13.8，−GENE 因 `sign_clamp` 被压成 0，标准差 <1）。这意味着：

- `delta_raw` 不能当效应量读；
- 报告默认按方向去中位数（`dev`），并翻转 down 基因的符号，使 `dev > 0` 恒表示「沿自己声明的方向偏得更远」；
- `dev` 只用于**同一条件内**的相对排序，跨条件不可比；
- 若某方向被 clamp 饱和（`up_frac_nonzero` 或 `down_frac_nonzero` = 0），报告会显式告警：该方向的基因名次**只来自列表本身**。

多个 sample 的方向用**多数票**合并：跨 sample 符号冲突的基因不计入方向声明（仍计入覆盖度），冲突个数写在 `coverage.n_direction_conflicts`。

---

## 2. `efficacy_report.py`

### 2.1 输入

| 参数 | 必填 | 说明 |
|---|---|---|
| `--pseudobulk` | ✔（二选一） | 目录，内含 `genes.txt`、`groups.csv`（`patient,group,celltype,n_cells`）、`pseudobulk_mean.mtx` |
| `--npz` | ✔（二选一） | 伪 bulk npz（`pre_pb` / `genes` / `conds`），无细胞类型拆分，只用全局签名 |
| `--labels` | ✖ | `P_ID,PEffect2` 风格的 csv；缺失或读失败只告警，不中断 |
| `--meta` | ✖ | `qc/02_metadata.csv.gz`，按末 5 列位置解析 `Group,PEffect2,P_ID` |
| `--group` | ✖ | 取哪一组做基线，默认 `Pre` |
| `--signatures` | ✖ | 签名表 JSON，默认 `code/scripts/pipeline/signatures.json`；缺失时用内嵌的 4 个签名兜底 |
| `--sig-keys` | ✖ | 默认 `ifng_18,cytolytic,exhaustion,t_cell_inflamed` |
| `--calib-json` | ✖ | 形如 `{"a":…,"b":…}` 的已交付校准参数；不给则**在本队列内拟合**（样本内，乐观） |
| `--boot` | ✖ | 病人 bootstrap 次数，默认 2000 |

### 2.2 特征与打分

对每个病人 × 5 个细胞区室（Myeloid / Tcell / Epithelial / Bcell / Stromal）分别算 4 个签名的平均表达，按 `n_cells` 加权得到病人级签名分，再在该队列内做 z 标准化，最后取 4 个 z 的等权均值作为 `composite_z`：

```
p(MPR) = sigmoid(a * composite_z + b)
```

`a, b` 来自 `--calib-json`，或（默认）在本队列上拟合的两参数 Platt 校准，`calibration_source` 记为 `fitted_in_sample` 并在 `warnings` 里提示「乐观」。

### 2.3 输出

`JSON`（`schema: cellgemma-product-efficacy-report/1`）：`inputs`、`summary`（`n_patients`、`n_mpr`、`auc`、`auc_ci95`、`auc_boot_gt_half`、`brier`、`calibration_slope`、`calibration_source`、`composite_means`）、`patients[]`（`patient`、`label`、`composite_z`、`p_mpr`、`ci95`、`drivers[3]`（含 `signature`、`z`、`top_celltype`、`celltype_z`）、`cell_share`、`n_cells`）、`warnings[]`。

`Markdown`：队列指标表 → 按概率降序的病人分层表（名次 / 标签 / 复合分 z / 概率 / 95% CI / 主驱动签名）→ 前 6 个病人的 3 个驱动签名明细 → `warnings`。

---

## 3. 最小示例（212 容器 `cellgemma` 内实跑）

### 3.1 命令

```bash
# 容器内 /work == /mnt/ssd/genecloud_wushan/liangyu/03.虚拟细胞/00.cellgemma
mkdir -p projects/zuominglei/product

python code/scripts/product/rank_report.py \
  --gen-dir datasets/atlas-zuominglei/pairs/gen_micro \
  --pairs datasets/atlas-zuominglei/pairs/micro_pairs.npz \
  --decoder projects/zuominglei/runs/decoders/micro_ho \
  --max-conds 2 --topn 30 --boot 100 \
  --out-json projects/zuominglei/product/rank_report_demo.json \
  --out-md  projects/zuominglei/product/rank_report_demo.md

python code/scripts/product/efficacy_report.py \
  --pseudobulk datasets/atlas-zuominglei/pseudobulk/celltype \
  --labels datasets/atlas-zuominglei/qc/labels.csv \
  --boot 500 \
  --out-json projects/zuominglei/product/efficacy_report_demo.json \
  --out-md  projects/zuominglei/product/efficacy_report_demo.md
```

### 3.2 `rank_report` 实跑输出（节选）

数据事实：`gen_micro` 下 2891 个文件全是 `gen_cellline_m3/..._s0.txt` 的软链，**每个条件只有 1 个 sample**，所以本示例的 bootstrap 退化为「不可估」，报告会在 `warnings` 里写明。

```
- 列表目录：datasets/atlas-zuominglei/pairs/gen_micro
- 伪 bulk：micro_pairs.npz（36129 基因 / 3011 条件）
- decoder：projects/zuominglei/runs/decoders/micro_ho
- 打分口径：decoder；top-N = 30；排序依据：列表名次；Source = top-1000 表达基因
```

| 指标 | 值（2 个条件均值） |
|---|---:|
| `frac_of_source` | 0.220 |
| `frac_of_all_genes` | 0.027 |
| `prior_agreement` | 0.567 |
| `spearman_listed` | 0.120 |
| `spearman_all` | 0.029 |
| `sign_acc_listed` | 0.403 |
| `sign_acc_listed_flipped` | 0.597 |
| `sign_acc_prior` | 0.540 |
| `strong_sign_acc_listed`（\|真Δ\| top-5% 子集） | 0.334 |
| `strong_sign_acc_prior` | 0.511 |
| `strong_precision_topn_listed` | 0.117 |
| `strong_precision_topn_prior` | 0.183 |

`P01__Bcell__001` 一节：

```
- 覆盖度：列出 1024 条 / 去重 962 基因；占 Source 215/1000 = 0.215；占全基因 0.027
- 先验一致：top-30 中可比 30 个，同号 17 个（0.567）
- 列表内相关：Spearman 0.121（Pearson 0.092）；全基因 Spearman 0.029
- 符号一致：全部可比 962 基因上列表方向同号率 0.393（先验 0.531）
- 分方向同号率：上调声明 0.167（n=480）vs 先验 0.515；下调声明 0.618（n=482）vs 先验 0.548
- decoder 逐方向偏置：up Δ 中位数 13.827 / down 0.000；up 中正号占比 1.000 / down 中负号占比 0.000
- 不确定性：不可估（该条件只有 1 个 sample 列表）
```

| # | 基因 | 方向 | 列表名次 | dev | delta_raw | 在 Source | 入选频率 | 符号一致率 |
|---:|---|---|---:|---:|---:|---|---:|---:|
| 1 | SSR4 | down | 1 | 0.0000 | 0.0000 | 否 | 1.00 | 1.00 |
| 2 | IGHA1 | down | 2 | 0.0000 | 0.0000 | 否 | 1.00 | 1.00 |
| 3 | RPL12 | up | 3 | −1.2783 | 12.5486 | 是 | 1.00 | 1.00 |
| 4 | IGHG1 | down | 4 | 0.0000 | 0.0000 | 否 | 1.00 | 1.00 |
| 5 | RPL28 | up | 5 | −1.2226 | 12.6043 | 是 | 1.00 | 1.00 |

（`dev` 为 0 的是 down 基因：该 decoder 在 down 方向被 `sign_clamp` 压平，名次只来自列表本身，报告同时给出这条告警。）

不确定性机制另用**合成 3 个采样**验证过（把 `s0` 截成 1024 / 800 / 640 三个前缀，`--boot 200`，仅用于跑通代码路径）：

```
- 覆盖度：列出 2464 条 / 去重 962 基因；跨 sample 符号冲突 1 个（不计入方向声明）
- 不确定性：200 次 sample bootstrap（M=3）
| 1 | SSR4 | down | 1 | 0.0000 | 0.0000 | 否 | 1.00 | 0.67 |
```

即：头部基因在任意重采样里都留在 top-30（`selection_freq` 1.00），而跨采样符号不一致的 SSR4 拿到 `sign_consistency` 0.67。

### 3.3 `efficacy_report` 实跑输出（节选）

```
- 输入：datasets/atlas-zuominglei/pseudobulk/celltype（36129 基因，组 Pre）
- 复合分：ifng_18 + cytolytic + exhaustion + t_cell_inflamed（等权 z 均值，细胞数加权）
- 校准：a=0.8877, b=1.3372（fitted_in_sample）
```

| 指标 | 值 |
|---|---:|
| 病人数 | 17 |
| MPR | 13 |
| AUC（样本内，非 LOOCV） | 0.750 |
| AUC 95% CI（病人 bootstrap） | [0.467, 1.000] |
| bootstrap 中 AUC>0.5 的比例 | 0.943 |
| Brier | 0.163 |
| 校准斜率（logit 空间） | 0.18 |

| 名次 | 病人 | 标签 | 复合分 z | MPR 概率 | 95% CI | 主驱动签名（z） |
|---:|---|---|---:|---:|---|---|
| 1 | P17 | MPR | +1.41 | 0.930 | 0.19–1.00 | t_cell_inflamed (+1.72); cytolytic (+1.53) |
| 2 | P03 | MPR | +1.28 | 0.922 | 0.27–1.00 | exhaustion (+2.38); t_cell_inflamed (+1.08) |
| 3 | P06 | MPR | +1.01 | 0.904 | 0.29–1.00 | t_cell_inflamed (+1.46); ifng_18 (+1.41) |
| 4 | P01 | MPR | +0.91 | 0.895 | 0.18–1.00 | ifng_18 (+1.31); exhaustion (+1.06) |
| … | | | | | | |
| 16 | P16 | non-MPR | −1.85 | 0.425 | 0.18–1.00 | cytolytic (−2.23); t_cell_inflamed (−2.04) |
| 17 | P20 | MPR | −1.51 | 0.499 | 0.19–1.00 | ifng_18 (−1.91); cytolytic (−1.76) |

`warnings` 两条：14 个无标签病人被排除；校准为样本内拟合。

### 3.4 降级行为（实测）

| 场景 | 行为 |
|---|---|
| `--decoder` 目录不存在 | `warnings`: `decoder unavailable (...); falling back to list score`，报告仍产出，`score_mode=list` |
| `--labels` 文件不存在 | `warnings`: `could not read --labels (...); continuing without labels`，31 个病人全部给概率，AUC/Brier 记 `null` |
| 指定条件不在 npz 里 | `warnings` 提示并用零基线，仍产出该节 |
| 列表全空 | 该条件跳过并写 `warnings` |
| 表达式输入完全打不开 | 打印 `FATAL` 并 `return 2`（不产出半成品 JSON） |

---

## 4. 为什么是「排序 + 覆盖度 + 不确定性」

`docs/62` 的微伪 bulk 协议里，四种 regime 都没有在**全基因口径**上超过「留一条件均值先验」；本仓库另有记录：列表内残差 r ≈ 0.349、符号一致率约 63.6%，但覆盖率只有 5–10%。这两件事并不矛盾，只是说明：

- 列表在**它自己列出的那一小片基因里**带有真实的排序/符号信息（本示例 `spearman_listed` ≈ 0.12，可证伪子集上仍有正信号）；
- 一旦放大到全基因或换成「命中真值 top-5% 的比例」，先验反而更好（`strong_precision_topn_prior` 0.183 vs `listed` 0.117）。

所以产品只卖三样东西：

1. **排序**：同一条件内，先看哪几个基因（附 `list_rank`，可追溯到原始列表位置）；
2. **覆盖度**：这份排序只覆盖了 2.7% 的基因、22% 的 Source 基因——用户必须知道分母；
3. **不确定性**：多个采样之间，这个基因还稳定在头部吗？符号一致吗？

反过来，**不卖**绝对表达值：decoder 在该数据上逐方向近似常数（up Δ ≈ 13.8、down Δ ≡ 0），任何「表达量预测」的解读都会把这些常数当成生物学信号。

---

## 5. 已知限制

1. **单队列、小样本**：efficacy 只有 17 个可用病人（13 MPR / 4 non-MPR），样本内 AUC 0.750、bootstrap CI [0.467, 1.000]，区间宽到只能用于排序；`docs/56` 的 LOOCV 口径是 0.635，折内选 2 特征 0.673（置换 p 0.15），不要混用。
2. **外部验证是别的队列**：固定 4 签名复合分在 GSE343205 训练 0.667 / 验证 0.746、GSE207422 0.850（见 `docs/56`）。跨队列迁移时**必须**用 `--calib-json` 传入交付的 `a/b`，否则默认在本队列内重拟合，概率会整体偏移。
3. **校准乐观**：默认 `fitted_in_sample`，Brier 0.163、校准斜率 0.18 都偏乐观；同一队列上的概率不能直接当风险。
4. **不能用于临床诊断**：输出是研究用途的分层/排序，不构成任何诊断、预后或用药建议。
5. **decoder 偏置**：`micro_ho` 的 down 方向被 `sign_clamp` 压平，`dev` 恒为 0；换 decoder 时该结论不自动成立，需重跑 `warnings` 检查。
6. **单 sample 条件无法估不确定性**：`gen_micro` 只有 `s0`，bootstrap 退化为 1.0；要得到真实 `selection_freq`，必须提供同一条件的多次采样列表（用 `--sample-glob`）。
7. **`frac_of_source` 依赖 `--source-k`**：默认 1000，改这个数会改覆盖度分母，报告会把它写进 `inputs.source_k`。

---

## 6. 待确认（不要当成结论使用）

1. **列表符号的极性**：以 `truth = pert_pb − pre_pb` 为真值时，`+GENE` 只有 16.7% 真的上调、`−GENE` 有 61.8% 真的下调；**整体取反后**符号一致率反而升到 0.597（高于先验 0.540）。也就是说这份 micro 列表的 `+/-` 可能与「上调/下调」相反，或 `pre_pb` / `pert_pb` 的方向与 `docs/62` 的定义相反。`rank_report` 已把这一点作为 `sign_acc_listed_flipped` 和 `polarity_suspect` 写进 JSON，但**尚未定论**，需要对照生成这些列表的原始代码确认符号约定。
2. **`dev` 的生物学含义**：decoder delta 在 up 方向近似常数，`dev` 只是「相对同方向中位数的偏离」，没有经过任何效应量校准，不应跨数据集比较。
3. **覆盖率口径**：「占 Source 比例」里的 Source 是「按基线表达取 top-K」，与 `docs/62` 中若使用别的 Source 定义（如高变基因）会得到不同分母，需统一。
4. **`strong_subset` 的 5% 阈值**：沿用 `retrieval_eval.py` 的 `quantile(|Δ|, 0.95)`；该阈值随队列规模变化，跨队列比较前要固定。
5. **efficacy 概率的 CI 含义**：当前 CI 来自病人重采样（同时重估 z 标准化与校准），**不含**表达测量噪声；若下游要报「技术上重复」的不确定性，需要另做基因级 bootstrap。

---

## 7. 复现清单

| 项 | 值 |
|---|---|
| 代码 | `code/scripts/product/rank_report.py`、`code/scripts/product/efficacy_report.py` |
| 依赖 | numpy（必需）、scipy（仅 mtx 输入） |
| GPU | 不需要 |
| 示例产物 | `projects/zuominglei/product/{rank,efficacy}_report_demo.{json,md}`（在 212 主机上，未入 git） |
| 实测耗时 | 脚本自计时 rank 3.7 s（2 条件 / 100 boot）、eff 1.4 s（17 病人 / 500 boot）；含容器与 ssh 往返的墙钟约 7 s / 5 s |
| 相关文档 | `docs/56-atlas-delivery.md`、`docs/57-product-strategy-and-public-signals.md`、`docs/62-micro-pseudobulk-protocol.md` |
