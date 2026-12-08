# CellGemma 输入 / 输出方案（测试用规范）

> **2026-12-08 定案**：训练行=81 条件级；评估 M=10；cap150 保留（论文无规定）；MSE α=50 为主、Huber 仅敏感性；task=7。执行版见 `docs/88-io-exec-checklist.md`，微调定稿见 `docs/87-decoder-finetune-final.md`。

> 版本 v1.0 · 2026-12-08 · 依据：论文（M.1.3、M.2.2、M.3）、官方 HF 仓库 `google/cellgemma-e4b`、官方 Space `engine.py`、第三方复现（`alex00010/cellgemma-measured`、`subho004/cellgemma-teardown`、`ZhaojieC/cellgemma-bench`、`LEEGIYEONG/CellGemma-StressTest`、`radutanasa/cellgemma-lusc-bench`）。
> 本文件只写「输入什么、输出什么、怎么落盘、怎么验」，不含训练细节（见 `docs/79`）。

---

## 0. 一句话

输入 = **一个微伪 bulk（3 细胞一簇）+ 一条方案文本**；输出 = **该 bulk 治疗后的 18,238 维连续表达谱**（log1p 空间）及其与治疗前的差。

---

## 1. 输入

### 1.1 推理单元

| 项 | 取值 | 说明 |
|---|---|---|
| 单元 | 微伪 bulk（micro-pseudobulk） | 论文 M.2.2：簇内 raw counts 求和 |
| 簇大小 k | **3** | Norman 同款；少于 3 个细胞的簇丢弃（`min-cells 20` 过滤条件） |
| 建簇方法 | 条件内 50 维 PCA → balanced k-means | 每簇恰好 k 个细胞；`M=⌊N/k⌋` 簇 |
| 归一化 | 簇内 counts 求和 → 定深 S → log1p | **S = 该数据集「聚合伪 bulk 库大小的中位数」**（论文 M.2.2 原文：`target library size S (dataset-specific median library size, Table M.4)`）。我们 T0 时实测三个候选值：per-cell 中位 6,210 × 3 ≈ 18,630、聚合伪 bulk 中位（实测）、10,000；主实验用实测中位，其余作敏感性。 |
| 每病人每细胞类型簇数 | 最多 40 | 论文每条件最多 40 个微伪 bulk |

> 注意：不是单细胞。单细胞推理机制上可行（65 s/细胞），但论文的推理与评估都在微伪 bulk / 条件级。

**定深 S 的口径（论文原文）**：M.2.2 写的是「Aggregated pseudobulk expression vectors are normalized … to a target library size `S` (dataset-specific median library size, Table M.4)」。字面是「该数据集的中位库大小」，但没写是**单细胞**还是**聚合后伪 bulk**。工程上按「被归一化的对象」取聚合后中位更自洽（聚合向量归一化到聚合中位），因此：

- 主口径：`S = median(sum of counts per 3-cell pseudobulk)`（T0 实测）；
- 敏感性：`S = 3 × median(per-cell counts)` 与 `S = 10,000`；
- 报告里必须写明用了哪个 S，并给另两个 S 下 top-1000 的重叠率。


### 1.2 基因空间

| 项 | 取值 |
|---|---|
| 基因数 | **18,238**（官方 k562 `controls_sample.json` 的基因表） |
| 映射 | 我们 36,129 基因 → 官方 18,238：大小写归一 + 别名表 + 直接名匹配 |
| 未命中 | 丢弃；若 Source top-1000 命中 < 900，该条件标 `low_coverage` 并跳过 |
| 大小写 | 全部大写 HGNC symbol |

### 1.3 Source（「Source:」那一段）

1. 取该微伪 bulk 的 log1p 表达（定深 10,000 后）；
2. 按表达降序取 **top-1000**；
3. 空格拼接大写基因名（不加 `+/-`，不加逗号）。

```
Source: A1BG A1CF A2M AAAS AACS AADAC AAGAB …（恰好 1000 个）
```

论文原文（Figure M.1c）：「top 1,000 expressed genes of the unperturbed control cell and its mean-shift baseline」。

### 1.4 先验（三种，一次跑一个）

| 名称 | 标签 | 取值 | 用途 |
|---|---|---|---|
| `global`（默认） | `Mean Global prediction:` | `weights/mean_delta_global.json`（逐基因） | 官方默认 |
| `cellline` | `Mean Cell Line prediction:` | 留一法：同细胞类型、其它病人的平均 Δ | 论文 Table M.3 的 Norman 示例 |
| `perturbation` | `Mean Perturbation prediction:` | clip(pre + Δ̄_pert)，Δ̄_pert 来自训练病人 | 论文 Table M.2 的 perturbation regime |
| `unconditioned` | 无 | 无先验段 | 对照 |

先验与 Source 用**同一份 18,238 基因表**，长度必须都是 1000。

### 1.5 方案文本（三臂）

| 字段 | A 臂：联合治疗 | B 臂：仅化疗 | C 臂：仅免疫 |
|---|---|---|---|
| `Drug name` | `chemotherapy + tislelizumab` | `chemotherapy` | `tislelizumab` |
| `Drug SMILES` | 留空（联合方案无单一 SMILES） | 留空 | `CC1=C(C=C(C=C1)NC(=O)C2=CC(=C(C=C2)CN3CCN(CC3)C)Cl)F` |
| `Concentration` | `clinical standard dose` | `clinical standard dose` | `200 mg IV` |
| `Drug description` | `Platinum-based chemotherapy combined with an anti-PD-1 antibody.` | `Platinum doublet chemotherapy.` | `Humanized IgG4 anti-PD-1 monoclonal antibody.` |
| `Cell name` | 细胞类型名（如 `T cell`） | 同 | 同 |
| `Cell line description` | `Primary tumor-infiltrating T cells from NSCLC patients.` | 同 | 同 |

### 1.6 完整 prompt（示例，`cellline` 先验）

```
Using the details below, predict the gene expression changes in the single-cell sample, as represented by the cell sentence in 'Source:', following treatment with the specified perturbation. You are given the mean cell line reactivity prediction in 'Mean Cell Line prediction:' and you need to predict the residual from that mean to the true final expression.

Drug name: chemotherapy + tislelizumab
Concentration: clinical standard dose
Drug description: Platinum-based chemotherapy combined with an anti-PD-1 antibody.
Cell name: T cell
Cell line description: Primary tumor-infiltrating T cells from NSCLC patients.
Source: A1BG A1CF A2M …（1000 个）
Mean Cell Line prediction: 0.00 0.12 0.00 …（1000 个，与 Source 同序）
Target:
```

外层由 `wrap_turns()` 包成：

```
<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n
```

### 1.7 生成参数

| 参数 | 值 | 依据 |
|---|---|---|
| dtype | **bf16** | fp16 会 NaN |
| temperature / seed | 0.7 / 0 | 论文；第三方的 T=0 贪婪作为敏感性对照 |
| max_new_tokens | **8,192** | 不降（用户定案） |
| min_new_tokens | 0（默认） | 短列表靠闸门判废，不强行延长 |
| 每条件样本数 M | **3**（评估）；1（快速筛查） | 论文 M=10；我们用 3 折中 |
| batch | 4 | 24 GB 实测；batch 8 为 72 tok/s 但显存 17.2 GB |
| 禁止 | system prompt、`<|think|>` | 论文 |

### 1.8 切分（训练/验证专用）

| 层 | 规则 |
|---|---|
| 外层留出 | 病人 **P12、P13、P16**（3/18），任何训练都不得出现 |
| 内层 | 其余 15 病人 5 折，按病人分组 |
| 疗效 | 17 个有 Pre 且有 `PEffect2` 的病人，LOOCV |
| 禁止 | 按细胞随机切分（同病人泄漏） |

### 1.9 输入自检（7 条，任一不过则该条件不入库）

1. Source 恰好 1000 个、全部在 18,238 内、全大写、无重复；
2. 先验向量长度 = 1000、与 Source 同序；
3. prompt 总 token ≤ 8,192 − max_new_tokens（`231 + 4×1000 ≈ 4,231`，余量充足）；
4. 微伪 bulk 的 cells ≥ 3、定深后 log1p max ≤ 15；
5. 该条件未出现在外层留出病人里（训练期）；
6. 药物字段：名称非空、浓度必带单位或 `clinical standard dose`；
7. `Drug SMILES` 空时不得出现 `Drug SMILES:` 行。

---

## 2. 输出

### 2.1 定义

```
x̂_post = clip(x_pre + Δ̄_prior + δ̂_listed, 0, None)      # 18,238 维，log1p 空间
Δ̂      = x̂_post − x_pre
```

- `δ̂` 只对 **Stage-1 列表内**的基因非零；**未列基因 δ̂ = 0**（论文 M.1.3）；
- `x_pre` 是该微伪 bulk 的 log1p 表达；
- decoder 输入 13 维：`[is_up, rank(1-based, 同符号内), N_up, N_down, task_onehot(8), x_base]`，**无基因身份**——同特征的基因得到同一 δ̂；
- 官方默认 `task=7`（global 残差）；我们用 `x_base = clip(x_pre + Δ̄)` 的 residual 模式。

### 2.2 落盘结构（每条件一个目录）

```
run_<YYYYMMDD>_<P_ID>_<celltype>/
├─ input.json          # 1.3–1.7 的全部字段 + sha256
├─ stage1.txt          # 原始生成文本（可能含重复/非法 token）
├─ stage1.parsed.tsv   # gene, sign, rank, n_up, n_down
├─ prediction.npz      # 见 2.3
├─ prediction.csv      # 人读版
└─ meta.json           # 见 2.4
```

### 2.3 `prediction.npz`

| key | shape | dtype | 含义 |
|---|---|---|---|
| `genes` | (18238,) | `<U16` | 官方基因表顺序 |
| `x_pre` | (18238,) | float32 | 治疗前（微伪 bulk，log1p） |
| `x_post` | (18238,) | float32 | 预测治疗后 |
| `delta_prior` | (18238,) | float32 | Δ̄ |
| `delta_model` | (18238,) | float32 | δ̂（未列为 0） |
| `listed` | (18238,) | bool | 是否在 Stage-1 列表 |

### 2.4 `meta.json`

```json
{
  "condition": "P12__Tcell",
  "patient": "P12", "celltype": "T cell", "group": "Pre",
  "drug": {"name": "chemotherapy + tislelizumab", "arm": "A", "dose": "clinical standard dose"},
  "model": {"weights": "google/cellgemma-e4b", "sha256": "6212145e…", "dtype": "bf16"},
  "decoder": {"name": "k562", "bytes": 12100, "task": 7, "sign_clamp": true},
  "prior": {"kind": "cellline", "n_conditions": 51},
  "stage1": {"n_tokens": 512, "n_valid_genes": 511, "n_in_source": 76,
             "terminated_by": "eos", "seed": 0, "temperature": 0.7, "max_new_tokens": 8192},
  "qc": {"short_list": false, "duplicate_rate": 0.0, "seconds": 65.2},
  "versions": {"transformers": "5.25.1", "torch": "2.6.0+cu124"}
}
```

### 2.5 `prediction.csv`（前 5 行示例，示意值）

| gene | x_pre | delta_prior | delta_model | x_post | listed |
|---|---:|---:|---:|---:|---|
| SPP1 | 2.10 | +0.35 | +0.42 | 2.87 | true |
| GZMB | 1.84 | −0.12 | −0.09 | 1.63 | true |
| MALAT1 | 4.02 | +0.01 | 0.00 | 4.03 | false |
| ACTB | 5.11 | −0.02 | 0.00 | 5.09 | false |
| CD74 | 0.00 | +0.18 | +0.11 | 0.29 | true |

### 2.6 批次汇总

```
deliverables/<run>/
├─ atlas_post.h5ad     # (n_cond, 18238)，obs: patient/celltype/group/PEffect2/n_listed
├─ atlas_delta.h5ad    # Δ̂
├─ conditions.csv      # 每条件一行 + QC 列
└─ qc.json             # 覆盖率、短列表率、δ̂ 幅度、与 mean-shift 的一致性
```

### 2.7 输出闸门（不通过就不进交付包）

| 闸门 | 阈值 | 依据 |
|---|---|---|
| 短列表率 | < 10% 条件 < 50 条 | 42% → 批次无效 |
| 列表基因合法性 | ≥ 95% 在 18,238 内 | 词表外/非基因 token 计入非法 |
| 重复率 | < 5% | 生成退化 |
| `δ̂` 幅度 | 中位 \|δ̂\| ≥ 0.0015 | 低于此说明 decoder 塌缩（实测 0.0007 需修） |
| 与先验相关性 | ρ(Δ̂, Δ̄) < 0.995 | 过高说明输出≈先验 |

---

## 3. 下游整理（给用户的图）

### 3.1 图清单（9 张，一图一脚本一 JSON）

| 编号 | 图 | 内容 | 必带元素 |
|---|---|---|---|
| A1 | 火山图 | x=`delta_prior`、y=`delta_model`，点大小=表达 | 列表基因标注、四象限计数 |
| A2 | Top-20 双向柱 | `Δ̂` 排序，上/下各 10 | CI（多 seed）、与 mean-shift 并排 |
| A3 | 签名条 | 6–8 个签名 z 值 | mean-shift 对照 |
| B1 | 病人×细胞类型热图 | 9 签名 z 值 | 格内写数、`RdBu_r` 居中、行按 PEffect2 排序 |
| B2 | MPR vs non-MPR 箱线 | 每签名一组 | n、p、效应量、个体点 |
| B3 | ROC + 校准 | 模型/临床/复合分 | bootstrap CI、Brier |
| B4 | 预测谱 UMAP | `atlas_post` 降维 | 与真实谱并排、按 PEffect2 上色 |
| C1 | 列表长度分布 | 全部条件 | 标注 50/400 阈值线 |
| C2 | δ̂ vs 真值 | 散点 | 斜率、r、1/18 参考线 |
| C3 | 与 mean-shift 一致性 | 散点/箱线 | 必须放，否则隐瞒 |

### 3.2 交付物形态

- `report.html`：单文件，左侧条件下拉（病人×细胞类型），右侧 A1–A3 联动；顶部四数字卡（列表长度 / δ̂ 幅度 / 与先验一致性 / 是否建议使用）；
- `figures/*.png|pdf`：300 dpi，宽 6.5 in；
- `figures/*.json`：每张图的原始数值，便于复现。

### 3.3 可对外 / 仅内部

| 输出 | 对外 | 前提 |
|---|---|---|
| A1/A2 基因排序 | ✅ | 标「候选，未经实验验证」+ 与 mean-shift 并排 |
| A3/B1/B2 签名与分层 | ✅ | n、CI、置换 p |
| B3 疗效 ROC | ⚠️ 仅研究 | 17 例、CI [0.47, 1.00] |
| B4 预测谱 UMAP | ⚠️ 并排真实谱 | 否则被误读为生成真实细胞 |
| C1–C3 | ✅ 必须 | 不放即隐瞒 |

---

## 4. 测试清单（按顺序执行，每步留档）

| 步骤 | 做什么 | 通过标准 | 产物 |
|---|---|---|---|
| T0 | 基因映射 36,129 → 18,238 | 命中 ≥ 17,000（94%+） | `gene_map.tsv` |
| T1 | 单条件端到端（P12__Tcell） | prompt 合法、生成非空、npz 六键齐全 | `run_…/` |
| T2 | 三臂对照（A/B/C） | 三臂 prompt 仅药物字段不同 | `runs/arms/` |
| T3 | 5 条件 × M=3 稳定性 | 同条件三次列表重叠 ≥ 60% | `stability.json` |
| T4 | 四 regime 对照 | 同条件四份 prompt + 四份解码 | `regimes.json` |
| T5 | 留出 15 条件批量 | 闸门 2.7 全过 | `atlas_*.h5ad` |
| T6 | 出图 A1–C3 | 9 张 + 9 个 JSON | `figures/` |
| T7 | 与 mean-shift 对照 | 报告 r 与 NR，不修饰 | `compare.json` |

---

## 5. 已知限制（必须随交付物一起写）

1. `δ̂` 中位幅度约 0.0007，真值约 0.013（1/18）——最终谱 95% 由 `x_pre + Δ̄` 决定；
2. 留出病人 r：unconditioned 0.08–0.12、cellline 0.17、四种 regime 均低于先验 0.29–0.45；
3. 细胞级相关性 0.08，分布指标（MMD/W1）输给 mean-shift；
4. 极性需逐 decoder 定标（官方 k562 原样、自训 micro_ho 需取反）；
5. 18,238 之外的基因无法输出。
