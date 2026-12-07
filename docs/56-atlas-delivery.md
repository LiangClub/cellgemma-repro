# 基于 zuominglei 单细胞图谱的工作交付（NSCLC 新辅助 chemo + tislelizumab）

> 只写**有价值且已成立**的内容。已排除的路线（decoder 微调、LoRA 微调、列表注入/检索口径、GSE207422 scRNA、食管癌队列）在 §7 用一行交代，不展开数据。
> 数据：`all_cluster.qs`，14,964,369,454 B，md5 `0d5825ec…d8f`；36,137 基因 × 502,208 细胞；42 病人 / 88 样本；`celltype` 5 大群 + `Anno` 47 亚群；`Group`=Pre/Post/Normal；`PEffect2`=MPR/non-MPR；`P_num=3` 表示治疗前后配对。

---

## 1. 把图谱变成「条件级」数据（pseudobulk）

**是什么**：把 50 万细胞压成「病人 × 治疗时点 × 细胞类型」的条件均值矩阵（伪 bulk）。

**为什么**：CellGemma 的条件输入是「一个细胞谱」，不是 5 万张单细胞；细胞级噪声会把差异淹没。配对分析要求同一病人的 Pre/Post 对齐，只有按病人建条件才能做。

**怎么做**：
- `code/scripts/pipeline/qs_export.R` 直读 qs（scop 镜像，R 4.5.2 + qs + Seurat），按 `P_ID × Group × celltype` 切组，组内计数求和 → 归一化到 10k → log1p → 求均值；`--min-cells 20` 丢弃过小组。
- 大群与亚群各导一份：`--celltype-col celltype` 与 `--celltype-col Anno`。
- 同时导配对表 `pairs.csv`（同病人 Pre/Post 同时存在的条件）。

**结果**：
- 大群：**396 个条件**（42 病人），其中 **82 对** Pre/Post 配对；
- 亚群（47 类）：**333 对**、覆盖 18 个配对病人（`P15` 26 对 … `P09` 4 对）；
- 病人级疗效标签：**27 人有 `PEffect2`（18 MPR / 9 non-MPR）**，其中 **17 人有 Pre 伪 bulk（13 MPR / 4 non-MPR）**——这是后面所有疗效模型的样本量上限。

## 2. 让 CellGemma 在这张图谱上「跑起来」

**是什么**：对每个治疗前条件生成一份「治疗后基因变化」的有符号列表（`+GENE / -GENE`）。

**为什么**：CellGemma 的第一阶段输出就是这样一份列表，第二阶段 decoder 再把它变成表达量；先看列表质量，才知道模型到底有没有信息。

**怎么做**（`code/scripts/pipeline/gen_pairs_bulk.py`，212 容器内）：
- Source = 该条件 Pre 伪 bulk 的 top-1000 表达基因（模型卡要求）；
- 扰动文本 = `chemotherapy + tislelizumab`、`clinical standard dose`、组织/细胞描述；
- 原始 `cellgemma-e4b`（bf16），T=0.7、seed=0、≤1024 token、batch 4；每条件约 16 s。

**结果**：
- 列表长度 ≈620 条/条件，符号准确率 0.47–0.49，AUROC（判别真实上调/下调基因）0.49–0.50；
- 注入 **cell-line 先验**（把训练集其它病人的平均变化放进 prompt）后：AUROC **0.639**、overlap@100 **0.033**；
- 结论：**列表可用作弱排序，但单靠它无法定方向**——这是为什么后面疗效模型走「治疗前微环境签名」而不是「模型预测的差异谱」。

## 3. 疗效预测（本图谱上最硬的信号）

**是什么**：用治疗前伪 bulk 计算 4 个免疫签名（IFN-γ、细胞溶解、耗竭、T 细胞炎症）的等权 z 均值，得到病人级「免疫活跃度」评分 **M_T**，预测 MPR。

**为什么**：模型生成的差异谱 → 13 个官方 decoder → 特征 → AUROC 只有 0.534；而治疗前**真实**微环境本身携带强信号，这是可交付的部分。

**怎么做**（`code/scripts/pipeline/efficacy_patient_model.py`、`_v2.py`）：
- 5 个细胞类型 × 15 个签名的细胞数加权均值 + 5 个分区占比；
- 病人级标签 17 例（13 MPR / 4 non-MPR）；10,000 次标签置换检验 + 病人 bootstrap；
- 同时跑 23 维折内选特征模型、13 个官方 MLP 特征对比。

**结果**：
- **M_T 单指标：AUC 0.827，置换 p=0.031，bootstrap 95% CI [0.583, 1.000]**；
- 多变量 23 维：0.673（p=0.15）；13 个官方 decoder 特征：最高 0.667 且 fold 间抖动大（0.062–1.0）→ **不值得用**；
- 说明：17 例里只有 4 个 non-MPR，CI 很宽，这是数据决定的，不是方法问题。

## 4. 信号来自哪一类细胞（可解释性）

**是什么**：按细胞类型分别算 M_T 与 MPR 的关系。

**为什么**：如果信号只来自 T 细胞，那么取样、建库、质控的取舍就有了依据；也解释了为什么上皮区室相关性差。

**怎么做**（`code/scripts/pipeline/celltype_attribution.py`）：5 个 celltype 各自计算 4 签名复合分 → 与 MPR 做单变量 AUC。

**结果**：

| 细胞类型 | AUC |
|---|---:|
| Tcell | **0.827** |
| Bcell | 0.731 |
| Myeloid | 0.692 |
| Stromal | 0.604 |
| Epithelial | 0.577（IFN-γ 单独 0.481） |

→ 疗效信号集中在**T 细胞区室**，与「免疫治疗疗效由 T 细胞浸润/活化决定」一致。

## 5. 外部 NSCLC 队列验证

**是什么**：把签名/复合分搬到公共 NSCLC 新辅助免疫治疗队列上验证。

**为什么**：内部 17 例不足以证明泛化；必须看外部同适应证数据。

**怎么做**：GSE343205（bulk RNA-seq，NSCLC 新辅助免疫+化疗，128 例，MPR 20）→ 训练 68 / 验证 61；GSE207422（24 例，MPR 4）→ 独立验证 + LOOCV；签名打分用 ssGSEA 式 z 均值，固定权重不重新拟合。

**结果**：

| 数据 | 指标 | 结果 |
|---|---|---|
| GSE343205 验证集 | 单签名 cytolytic | **0.81** |
| GSE343205 验证集 | 5 签名迁移模型 | **0.725**，95% CI [0.464, 0.932] |
| GSE207422 | 固定 4 签名复合分 | **0.850** |
| GSE207422 | 5 签名 LOOCV | 0.575，CI [0.333, 0.810] |
| GSE343205 增量 | 临床变量 0.633 → 临床+复合分 0.677 | +0.044，置换 p=0.166（不显著） |

结论：**签名可跨队列迁移（0.72–0.85），但在临床变量之上还没证明独立增量**（样本量与事件数限制）。

## 6. 7:3 部署口径（测试集怎么用）

**是什么**：按病人 7:3 切分（13 训练 / 5 测试：P01/P04/P05/P13/P15），只用训练病人训练 decoder，再在测试病人上评估——这是「上线前」的诚实口径。

**为什么**：之前 15 折留出只留 3 个病人，且部分评估混入训练病人；7:3 是用户要求的部署比例。

**怎么做**（`code/scripts/pipeline/deploy_eval.py`）：训练集列表 → `train_decoder`（1,000 updates、cap150、|δ|≥0.05）→ 测试集条件解码 → 与真 δ 比（DEG 掩码 Pearson），并与「治疗前先验」对比。

**结果（复用零样本列表）**：14 个测试条件，**r_model 0.039 vs r_prior 0.409** → 训练出的 decoder 在测试集上不如直接用先验。

**完整重跑（测试集现场跑 CellGemma）**：24 个测试条件（5 个测试病人 × 5 类细胞中可用者）× 2 个生成样本，重新加载 `cellgemma-e4b`、逐条件生成、再解码（423 s，GPU 独占）：

| 口径 | n_cond | r_model | r_prior | 列表长度 |
|---|---:|---:|---:|---:|
| 测试集现场生成（M=2） | 20 | **0.020** | 0.426 | 337 |
| 复用零样本列表 | 14 | 0.039 | 0.409 | 474 |

→ 「完整跑一遍」与「复用列表」结论一致：**CellGemma 的列表在未见病人上不携带可用于幅度还原的信号**；先验（其它训练病人的平均变化）仍是最强基线。

## 7. 已排除（不展开）

- decoder 微调（论文/brain 口径）：留出 r 0.04–0.15 < 先验 0.33–0.41；
- LoRA 微调（81 条 SFT）：留出 r 0.105；
- 列表/检索口径（AUROC 0.50 vs 先验 0.69）；GSE207422 scRNA（可用样本 2、0 例 MPR）；食管癌队列（适应证不符）。

## 8. 可复跑命令（212 容器内）

```bash
# 伪 bulk（大群）
Rscript code/scripts/pipeline/qs_export.R --qs data/raw/zuominglei/all_cluster.qs \
  --out data/curated/zuominglei_pb --patient-col P_ID --group-col Group --celltype-col celltype --min-cells 20 --auto-pair
# 伪 bulk（亚群）
Rscript code/scripts/pipeline/qs_export.R --qs ... --out data/curated/zuominglei_anno --celltype-col Anno ...
# 生成列表
python code/scripts/pipeline/gen_pairs_bulk.py --pairs data/curated/zuominglei/pairs/cohort_pairs_v2.npz ...
# 疗效（M_T）
python code/scripts/pipeline/efficacy_patient_model_v2.py --pb data/curated/zuominglei_pb ...
# 细胞类型归因
python code/scripts/pipeline/celltype_attribution.py --pb data/curated/zuominglei_pb ...
# 7:3 部署（测试集完整重跑）
python code/scripts/pipeline/deploy_eval.py --pairs .../cohort_pairs_v2.npz --holdout-frac 0.3 --samples 2 ...
```
