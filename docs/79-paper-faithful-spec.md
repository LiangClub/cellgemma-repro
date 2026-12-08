# 79 · 贴原文环境规格与迁移方案（v1，待启动）

> 状态：**方案，未执行**。参数已由项目负责人定案：
> - target library depth = **10,000**（固定）
> - k（每簇细胞数）= **3**
> 其余一切以论文附录为准；论文本身有 bug 的地方，只接受第三方**已复现验证**的修正，且逻辑细节不变。

---

## 0. 与现状的差异总表（先看这张）

| # | 维度 | 论文原文 | 我们现在 | 目标 | 影响面 |
|---|---|---|---|---|---|
| E1 | 聚类 | 50 PC + balanced k-means（**线性求和指派**最小化欧氏距离），`M=⌊N/k⌋`，每簇恰 k 个细胞 | 贪心容量约束（近似） | 精确指派 `scipy.optimize.linear_sum_assignment` | 伪 bulk 组成 |
| E2 | k | k∈[3,20]，按数据集校准（Table M.4） | 3 | **3（定案）** | — |
| E3 | 聚合 | 簇内 raw counts 求和（式 M.11） | 同 | 同 | — |
| E4 | 归一化 | 求和后归一到 target library depth，再 log1p | 6,210（本队列中位） | **10,000（定案）** | 全部下游数值 |
| E5 | 基因空间 | 各数据集自己的基因表（k562 = 18,238；tahoe = 19,720） | 36,129（含 lncRNA/假基因） | **18,238（官方 k562 列表）** | Source/target/先验/解码/评估 |
| E6 | 对照配对 | optimal transport | PCA 最近邻贪心 | 真 OT（`ot.emd`，余弦或欧氏代价） | 配对 δ |
| E7 | Source | 该条件**对照伪 bulk** 表达最高 1,000 个基因，降序 | 条件级多簇均值 | **每个配对用它自己的 pre 伪 bulk** | 生成输入 |
| E8 | 先验 | Δ̄_pert / Δ̄_cell / Δ̄_global / Δ̄_additive，`x_base=max(0,x_ctrl+Δ̄)` | Δ̄_cell（留一）、Δ̄_global | 同定义，但**只用训练折病人**估计 | 生成输入 + 评估基线 |
| E9 | target | 双侧 Wilcoxon + BH，Wilcoxon Score ≥ 4.2；δ=mean(Post)−mean(Pre)；正负交替 | 同（曾用 0.05/0.25 自定义阈值） | **严格 4.2** | 评估掩码 |
| E10 | 推理 | T=0.7、max_new_tokens=8192、bf16、M=10 | 2048、M=1–3 | **8192、M=10**（可先 M=3 试跑） | GPU 时间 |
| E11 | decoder | 13 维、2,619 参数、非对称 MSE α=50、Adam 1e-3、batch 4096、1 epoch | 同（训练时改过 lr/wd/updates） | **回到论文默认**，只保留三处第三方已验证修正（见 §4） | 解码数值 |


---

## 0.5 输入定义（先定这个，其余都从它推出）

CellGemma 的输入**只有一段文本**（对话模板包一层），五段拼接，顺序固定：

```
<bos><|turn>user
{指令：Table M.2 对应 regime 的原文}
<空行>
Drug name: {药名}
Drug SMILES: {SMILES｜方案臂无 SMILES 时整行省略，并在 QC 里记一笔}
Concentration: {剂量，必须带单位}
Drug description: {一句话机制/方案描述}
Cell name: {细胞类型，如 T cell}
Cell line description: {背景，如 primary human NSCLC tumor-infiltrating T cells, treatment-naive}
<空行>
Source: {该配对 pre 伪 bulk 表达最高的 1,000 个基因，降序，空格分隔}
<空行>
Mean Cell Line prediction: {x_base 表达最高的 1,000 个基因，降序}
<空行>
Target: <turn|>
<|turn>model
```

硬性规则（写进代码断言）：

1. **指令逐字**取自论文 Table M.2（cellline regime）：`Infer the transcriptional shifts in the single-cell sample, using 'Source:' as a reference, upon treatment with the given perturbation under the defined conditions. You are given the mean cell line reactivity prediction in 'Mean Cell Line prediction:' and you need to predict the residual from that mean to the true final expression.`
2. 基因**只给符号**，不给数值；顺序即「表达量降序」；不足 1,000 就取全部非零。
3. 所有基因必须在官方 18,238 空间内（见 §1.1），否则抛出 `KeyError`（不静默丢弃）。
4. `Source` 与 `Mean Cell Line prediction` 各恰好一次；`Target: ` 后为空（模型续写）。
5. 剂量必须带单位；方案臂（化疗+PD-1）用 `clinical standard dose (platinum doublet; tislelizumab 200 mg q3w)` 这类**可读文本**，不写空。
6. token 预算：Source-only 实测 ≈4.2k token；加先验句 ≈5.2k；上限 16k，输出 8,192。
7. 模型**看不到**：患者 ID、细胞数、Group、PEffect2、疗效标签、靶基因、任何数值矩阵。

### 0.5.1 字段取值（三臂 × 五细胞类型，逐字定稿）

| 字段 | 化疗臂 | 化疗+PD-1 臂 | PD-1 臂 |
|---|---|---|---|
| `Drug name` | `chemotherapy (platinum doublet)` | `chemotherapy (platinum doublet) + tislelizumab` | `tislelizumab` |
| `Drug SMILES` | 省略整行（无单化合物） | 省略整行 | 省略整行（抗体无 SMILES） |
| `Concentration` | `clinical standard dose (platinum doublet, AUC 5-6, every 3 weeks)` | `clinical standard dose (platinum doublet + tislelizumab 200 mg, every 3 weeks)` | `clinical standard dose (tislelizumab 200 mg, every 3 weeks)` |
| `Drug description` | `platinum-based cytotoxic chemotherapy` | `platinum-based chemotherapy combined with anti-PD-1 checkpoint blockade` | `anti-PD-1 monoclonal antibody checkpoint inhibitor` |
| `Cell name` | `T cell` / `Myeloid` / `B cell` / `Epithelial` / `Stromal`（五选一） | 同 | 同 |
| `Cell line description` | `primary human NSCLC tumor-infiltrating {cell} cells, treatment-naive biopsy` | 同 | 同 |
| `Source` | 该配对 pre 伪 bulk 表达 top-1,000（18,238 空间） | 同 | 同 |
| `Mean Cell Line prediction` | `x_base = max(0, pre + Δ̄_cell)` 的 top-1,000 | 同 | 同 |
| `Target:` | 空（模型续写） | 空 | 空 |

**为什么省略 SMILES**：论文给化合物时才用 SMILES；我们三个臂是「方案」而非单化合物（PD-1 是抗体、无 SMILES）。省略整行、不写 `N/A`，避免制造模型没见过的字面量；这一点写进 QC 记录。

### 0.5.2 推理超参（定案）

`T=0.7`、`seed=0`、`max_new_tokens=8192`、`bf16`、`add_special_tokens=False`、turn 模板不变；`M=3`（同条件 3 个 seed 采样）；batch 先 2，OOM 降到 1，**不降 8,192**。

### 0.5.3 输入自检（代码断言，任一失败即中止）

1. 指令逐字等于 Table M.2 cellline 原文（`assert prompt.startswith(INSTRUCTION)`）；
2. `Source:` 与 `Mean Cell Line prediction:` 各出现 1 次；
3. Source 基因数 = min(1000, 非零基因数)，且全部 ∈ 18,238；重复基因数 = 0；
4. `Target:` 之后为空；
5. 剂量串含 `mg` 或 `AUC` 等可读单位；
6. tokenized 长度 ≤ 16,000（Source+先验各 1,000 时实测 ≈5.2k）；
7. 同一 (病人, 细胞类型, 臂) 的 3 个 seed prompt **逐字节相同**（只有采样种子不同）。

### 0.5.4 完整示例（P12__Tcell，化疗臂，示意截断）

```
Infer the transcriptional shifts in the single-cell sample, using 'Source:' as a reference, upon
treatment with the given perturbation under the defined conditions. You are given the mean cell line
reactivity prediction in 'Mean Cell Line prediction:' and you need to predict the residual from that
mean to the true final expression.

Drug name: chemotherapy (platinum doublet)
Concentration: clinical standard dose (platinum doublet, AUC 5-6, every 3 weeks)
Drug description: platinum-based cytotoxic chemotherapy
Cell name: T cell
Cell line description: primary human NSCLC tumor-infiltrating T cells, treatment-naive biopsy

Source: MALAT1 TMSB4X B2M ACTB EEF1A1 RPL13 ... (共 1,000 个)

Mean Cell Line prediction: MALAT1 TMSB4X B2M ACTB ... (共 1,000 个)

Target: 
```

## 0.6 切分与「群体平均反应基线」的定义

### 0.6.1 切分（三层，互不重叠）

| 层 | 用途 | 规则 |
|---|---|---|
| 外层（最终评测） | 只用于报最终数字 | **病人级留出**：P12/P13/P16（15 个条件：3 病人 × 5 细胞类型），任何阶段不参与训练/选参/先验估计 |
| 内层（训练与选参） | decoder 训练、早停、超参 | 剩余 14 个病人做**病人级 5 折**；每折用 11 训练 / 3 验证；最终模型用全部 14 病人重训一次 |
| 疗效模块（独立） | 疗效预测 | 17 个有标签且有 Pre 的病人 → LOOCV；外部 GSE343205/GSE207422 只验证不再训 |

配套规则：

- 配对（OT）在**病人 × 细胞类型内部**做，不跨病人，因此不会把测试病人信息带进训练；
- 先验 Δ̄ 只用训练折病人估计（见 0.6.2）；测试病人评估时用「留一」版本（排除该病人，避免自环）；
- 同一病人的不同细胞类型视为不同条件，但**切分以病人为单位**，不允许同病人跨折；
- 报告里所有数字标注切分（`5-fold patient CV` / `holdout P12/P13/P16` / `LOOCV efficacy`）。

### 0.6.2 群体平均反应基线（Δ̄）怎么生成

记号：`D_p,c,g` = 病人 p、细胞类型 c 的配对 δ（Post−Pre，伪 bulk 级，OT 权重 w）。训练病人集合 `T`，留出病人 `p*`。

| 基线 | 定义 | 用途 |
|---|---|---|
| `Δ̄_cell(c,g)` | `Σ_{p∈T, p≠p*} Σ_pairs w·D_p,c,g / Σ w` | 先验句 `Mean Cell Line prediction`；`x_base = max(0, pre + Δ̄_cell)` |
| `Δ̄_global(g)` | `Σ_{p∈T,p≠p*} Σ_{c,pairs} w·D / Σ w` | 评估的 **mean-shift 基线**（`Δ̂ = Δ̄_global`） |
| `Δ̄_pert` | 本队列只有一种方案，退化为 `Δ̄_global`（文档注明） | 论文四先验之一，不可单独估计 |
| `meanrev(g)` | 用 Pre 自身回归到队列均值：`Δ̂ = β·(cmean − pre)`，β 在训练折最小二乘 | 阴性对照（证明不是「回均值」在起作用） |
| `freq(c,g)` | 该细胞类型训练集里「Post 高于 Pre」的基因频率排序 | drug-blind 检索基线 |

评估换算：

- `r_model`、`r_prior`(=Δ̄_cell)、`r_mshift`(=Δ̄_global)、`r_meanrev` 都在**同一 Wilcoxon≥4.2 掩码**上算 Pearson；
- `NR = (r_model − r_mshift) / (r_upper − r_mshift)`，`r_upper` 用 split-half（Spearman-Brown 校正）；
- 所有 Δ̄ 都必须「只用训练病人」，测试时留一；**任何用到测试病人真值的 Δ̄ 都算泄漏**，代码里加断言。

---

## 1. 数据层

### 1.1 基因空间（E5）

来源：`weights/controls_sample.json` → `k562.genes`（18,238 个，顺序为 ENSEMBL 顺序）。已核验 tahoe 分支是 19,720。

落地规则：

1. 建立 `datasets/atlas-zuominglei/gene_space_18238.txt`（保存顺序），并保存 `gene_map.json`：`我们的符号 → 官方符号`；
2. 我们 36,129 个基因里与官方列表同名的直接保留；大小写/别名差异用 HGNC 别名表做一次手工映射（预计 <200 个）；
3. **无法映射的基因丢弃**，记录在 `qc/gene_dropped.csv`（数量、原因）；
4. 所有下游矩阵（pseudobulk、pairs、target、先验）统一 reshape 到 18,238 列，列序固定为官方顺序。

预期：36,129 → 18,238，保留约 50.5%（官方列表是全基因组蛋白编码 + 部分 lncRNA，与我们的注释差异需实测）。

### 1.2 微伪 bulk（E1–E4）

对每个「病人 × 细胞类型 × Group」条件：

1. 取该条件的 raw counts（`LayerData(assay,"counts")`，稀疏）；
2. 顶部 2,000 高变基因上做 50 维 PCA（`irlba`，`nv=50`，`center=TRUE`）；
3. **平衡 k-means**：目标是把 N 个细胞分成 `M=⌊N/3⌋` 组、每组恰好 3 个。实现：
   - 先对 PCA 坐标跑普通 k-means（`M` 个中心，`nstart=5`）；
   - 用 `linear_sum_assignment` 在「细胞 × 中心」代价矩阵（欧氏距离）上做二次指派，保证每组恰好 3 个；
   - 若 `N % 3 != 0`，剩余 1–2 个细胞丢弃（论文 `M=⌊N/k⌋` 同样丢尾部）；
4. 组内 raw counts 求和（式 M.11）；
5. 归一到 **10,000**（`counts * 1e4 / sum`），再 `log1p`；
6. 输出：每条伪 bulk 一行，附 `pid/celltype/group/cluster_id/n_cells`。

产物：`datasets/atlas-zuominglei/micro_pb_v2.rds`（list: `norm` 18,238×n_pb、`meta`、`target_depth=10000`、`k=3`）。

预计：18 病人 × 88 样本，CPU 约 15–25 min。

### 1.3 对照配对（E6）：论文是 Sinkhorn + 平方欧氏，在 50 维 PCA 空间

论文原文（M.2.2 末）：

> Rather than pairing randomly within this pool, we establish a bijective OT map between perturbed pseudobulks `Ypert ∈ R^{M1×d}` and matched control pseudobulks `Xctrl ∈ R^{M1×d}` **in 50-dimensional PCA space**. We solve the entropy-regularized Kantorovich OT problem via the **Sinkhorn algorithm** with cost matrix `C_ij = ||y_i − x_j||²₂` and regularization parameter `ε = 0.05 · C̄`. Discrete deterministic 1-to-1 pairings are extracted via **linear sum assignment on the negative transport plan**.

落实到我们：

1. 空间：对每个「病人 × 细胞类型」，把 Pre 与 Post 的微伪 bulk 一起投到**同一套 50 维 PCA**（用该病人该细胞类型的 Pre+Post 合并矩阵拟合 PCA，避免两套坐标）；
2. 代价：`C[i,j] = ||pre_i − post_j||²₂`（**平方欧氏**，不是余弦）；
3. Sinkhorn：`ε = 0.05 × mean(C)`，`ot.sinkhorn(a, b, C, reg=eps, numItermax=1000)`，`a=b=均匀`；
4. 若 `n_pre ≠ n_post`：多的一侧**有放回重采样**到等量（论文对 control 也这么做），再跑 OT；
5. 取配对：`linear_sum_assignment(−γ)` 得到 1-1 映射，写成 `(pre_idx, post_idx)`；
6. **重要**：论文明确「测试时只用 control 与训练得到的先验 Δ̄，所有指标都在**条件均值/无序分布**上算，不用配对残差」——所以 OT 只影响**训练 target/decoder**，不影响推理输入，也不影响评估口径。

产物：`pairs_v2.npz`（`pre_pb/pert_pb` 18,238 维、`pid/celltype`、`pair_idx`）。

预计：CPU 20–30 min（需 `pip install pot`）。

---

## 2. 生成层（E7–E10）

### 2.1 Source

对每条配对：取 `pre_pb` 向量在 18,238 空间内降序，取前 1,000（>0），空格拼接。

### 2.2 先验

- `Δ̄_cell`：同细胞类型、**训练折病人**的 (Post−Pre) 伪 bulk 级均值（留出病人不参与）；
- `Δ̄_global`：训练折全部配对的均值；
- `x_base = max(0, pre + Δ̄)`；
- prompt 用 `regime="cellline"`（`Mean Cell Line prediction:`），与 Table M.3 的 Norman 示例一致；
- 只在实验需要时用 `regime="global"` 做对照。

### 2.3 生成

- T=0.7、seed=0、`max_new_tokens=8192`、bf16、`batch` 视显存（先 2，观察 8192 是否 OOM）；
- 先做 **15 个留出条件 × M=1** 的协议校验（确认列表长度、自终止率、解析率），再上 M=10；
- 产物：`projects/zuominglei/runs/gen_v2/<pid>__<ct>__<pair>_s<k>.txt`。

预计（单卡 3090）：8192 token 时约 90–120 s/条 → 15 条件×1 = 25–30 min；M=10 = 4–5 h。

### 2.4 target（E9）

- δ = mean(Post 伪 bulk) − mean(Pre 伪 bulk)（按 OT 权重加权）；
- 逐基因双侧 Wilcoxon（Pre vs Post 的**伪 bulk 样本**，不是单细胞），BH 校正；
- 保留 `Wilcoxon Score ≥ 4.2`；
- 排序按 |δ|，正负交替拼 `+GENE -GENE …`；
- 产物 `target_v2.json`（每条件：基因、符号、score）。

---

## 3. 解码与评估

### 3.1 decoder 训练（论文默认 + 三处修正）

- 训练数据：本队列 18,238 空间、OT 加权配对、target 来自 §2.4；
- 超参：`lr=1e-3、batch=4096、epochs=1、α=50、Adam`（与论文一致）；
- 允许修正（见 §4），默认开启 1 和 2，3 作为开关默认关闭；
- **评估切分**：病人级 5 折（不是随机），留出折只做评估。

### 3.2 评估

- Pearson Δ 在 DEG 掩码（Wilcoxon ≥4.2）上算，条件级均值；
- 基线：mean-shift（Δ̄_global）、meanrev、`drug-blind` 频率基线；
- NR：`(r − r_baseline)/(r_upper − r_baseline)`，upper 用 split-half + Spearman-Brown；
- 报表必须并排「listed-only / 全基因」，并给 bootstrap CI 与置换 p。

---

## 4. 允许的第三方已验证修正（逻辑不变，默认值见括号）

| # | 问题 | 证据 | 修正 | 默认 |
|---|---|---|---|---|
| F1 | `mlp.0` 与 `bn0` 是同一个 BN，被前向过了两次 | 我们实测（`num_batches_tracked` 相同、五张量逐元素相同） | 前向只过一次 | **开** |
| F2 | 13/13 数据集 decoder 在列表尾部出现符号翻转 | `subho004/cellgemma-teardown`、`antoine-olivier/ai-safety-cellgemma-xray` | 符号钳制 / PAVA 单调化 | **开（sign_clamp）**，PAVA 作对照 |
| F3 | `N_up/N_down` 应传训练期统计（`bn0.running_mean[2:4]` = 454.1/428.7），而非列表长度 | `S4 chemistry-bench`（r_res 0.2451→0.3317） | `count_mode="train"` | **关**（对我们无差异，留作对照） |

**不接受的修正**：改 loss、改超参、改特征定义、加新输入（这些属于改论文，不属于修 bug）。

---

## 5. 执行计划（待启动）

| 步骤 | 内容 | 产物 | 预计 |
|---|---|---|---|
| P0 | 生成 18,238 基因空间 + 映射，丢弃清单 | `gene_space_18238.txt`、`gene_dropped.csv` | 10 min |
| P1 | 重算微伪 bulk（k=3、depth=10,000、精确指派） | `micro_pb_v2.rds` | 20 min |
| P2 | OT 配对 | `pairs_v2.npz` | 30 min |
| P3 | target（Wilcoxon ≥4.2） | `target_v2.json` | 10 min |
| P4 | 15 留出条件 × **M=3** 生成（8,192 token，不降档） | `gen_v2/…_s{0,1,2}.txt` | 1.5 h GPU |
| P5 | decoder 训练（论文默认 + F1/F2） | `decoders_local/zuominglei/v2_paper` | 5 min |
| P6 | 评估：r / NR / sign / 检索 | `qc/v2_paper_eval.json`、图表 | 10 min |
| P7 | 与旧口径对照 + 文档 | `docs/80-paper-faithful-results.md` | 20 min |
| P8 | （可选）M=10 正式跑 | 15 h GPU |

总 GPU 预算：P4 ~0.5 h、P8 ~4.5 h；其余 CPU。

---

## 6. 验收标准

1. **口径自检**（硬性）：每条伪 bulk `sum(expm1(x)) ≈ 10,000`；Source 长度 = 1,000 且全部 ∈ 18,238；target 正负交替、score ≥4.2；OT 配对权重和 = 1。
2. **可比性**：在 15 个留出条件上，新口径 vs 旧口径的 r 用同一掩码、同一基线算，差异给 bootstrap CI。
3. **判定**：
   - 若新口径 r_model 显著高于旧口径且仍低于 mean-shift → 说明「贴原文没有改变结论」，写清楚；
   - 若新口径接近或超过 mean-shift → 进入 M=10 正式跑；
   - 若新口径更差 → 逐项回退（先回退 OT，再回退逐配对 Source），定位是哪一步引入损失。

---

## 7. 风险与回滚

| 风险 | 处置 |
|---|---|
| 18,238 映射丢基因过多（>55% 丢失） | 记录丢失列表；若 >55%，改用「单 token 基因集 18,757」并在文档标注 |
| OT 在 n_p≠n_q 时退化为均匀分配 | 同时保留最近邻配对做对照，报两种配对的相关性 |
| 8,192 token 在 3090 上 OOM | 先降 batch 到 1 + `expandable_segments`；仍 OOM 才降 4,096（并记录），不降 2,048 |
| 微伪 bulk 每簇 3 个细胞导致亚群条件不足 | 亚群仅评估「伪 bulk 数 ≥ 5」的条件，其余标注 |

回滚：全部新产物带 `_v2` 后缀，旧文件不动；文档明确「旧口径结果不可与新口径混引」。

---

## 8. 已定案（无需再确认）

1. OT 代价：**平方欧氏，50 维 PCA，Sinkhorn ε=0.05·C̄**（论文原文）；
2. 生成长度：**8,192，不降档**；OOM 时先降 batch，再考虑 4,096；
3. 采样数：**直接 M=3**（15 条件 × 3 = 45 条，约 1.5 h GPU）；
4. 定深 10,000、k=3、基因空间 18,238、病人级留出 P12/P13/P16——见 §0.5/§0.6/§1。
