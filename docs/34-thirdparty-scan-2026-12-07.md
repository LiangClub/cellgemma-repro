# 34 · 第三方 CellGemma 内容再扫描（2026-12-07）与「取长补短」清单

> 方法：GitHub Search API（`q=cellgemma`，按 updated 排序，**total_count=105**，2026-12-02 时仅 16）+ HuggingFace API + 逐个读 README/代码。只记录能落到我们管线里的具体做法，不写泛泛评价。

## 1. 新出现的、有方法价值的内容

| 仓库 | 时间 | 做法 | 对我们的价值 |
|---|---|---|---|
| `Obed-Ababio/calibrated-virtual-cell` | 12-06 | 在**原代 PBMC（OP3/GSE279945，6 谱系 3 供体）**上做 matched-budget 迁移审计：**leave-one-donor-out** 上界 r=0.510（top-50 DEG）；**重训 CellGemma rank decoder 只有 r=0.074**，而 2D Morgan 指纹 Tanimoto kNN 0.347、Morgan Ridge 0.351 | ①「按供体留一」正是我们的病人留一 ②他们给了**化学描述符基线**——我们做药物反应时缺这条最朴素的对照 ③再次证明 decoder 重训在原代组织上失败 |
| `phamlam25/CellGemma-OOD-Audit` | 12-06 | **OSF 预注册**（osf.io/cp2zt）+ GATE 1–4 分层审计 + 三层事后校准（three-tier post-hoc calibration）+ 600 DPI 图表 + SAP/SOP 文档 | 我们的 PREREGISTRATION 里可以补「校准层」与 SAP 结构 |
| `antoine-olivier/ai-safety-cellgemma-xray` | 12-06 | **13/13 个 decoder 在列表尾部把符号翻转**（`+GENE` 解出负残差，`-GENE` 解出正）；**只有 k562 和 tahoe 有真实对照细胞，其余 11 个 decoder 用模型内置的 stand-in baseline**；给出两个 drop-in patch | ①我们用的 `tisch`/`sciplex`/`l1000` 先验可能是**假基线**——直接解释了我们「先验强、模型弱」的怪现象 ②尾部翻转与我们 G2 的发现一致，可直接打补丁 |
| `nminusonee/cellgemma-diagnostics` | 12-04 | 零 GPU 失败模式套件，7,561 次生成重算：校准、排序塌缩、输入表示敏感性、OOD 提示行为；全部指标可从原始日志确定性重算 | 我们的评测脚本应补「确定性重算 + 原始日志留存」 |
| `jonugos/flash-cellgemma` | 12-06 | **单次前向的 logit 读出**（不逐 token 生成）+ 跨 assay 的条件化解码 | 我们 65 s/细胞的生成可换成一次前向读出 → 吞吐 ×10 以上，且顺序更稳定 |
| `Mateooo93/NeuroCellGemma-Finetune` | 12-06 | CNS 方向的完整微调管线（与 brain 同类） | 与 brain 结论互为独立重复：脑组织微调也没有正结果 |
| `Sandeep-Hipparagi/cellgym` | 12-04 | 用 CellGemma 做 RL 虚拟实验室 | 与我们的应用方向无关，忽略 |

## 2. 四个具体问题上的证据

- **切分**：Obed-Ababio 用 leave-one-donor-out；phamlam25 用预注册的 OOD 划分；brain 用 outer-by-accession + inner 2-fold + purge。**没有一家按细胞随机切**——我们的 patient-level 切分方向正确，但缺 cross-fitting。
- **训练目标**：brain 过滤（c>0、FDR<0.05、|δ|≥0.05、cap150）；Obed-Ababio 直接用化学描述符做对照；nminusonee 指出「用模型自生成列表训 decoder」会放大自身偏差。
- **评测**：Obed-Ababio 同时报「相对供体上界」与「相对 Morgan 基线」；brain 报置换 z 与打乱靶基因；phamlam25 报校准斜率与 OOD 分层。我们的评测只有 Pearson/NR，缺**打乱对照与基线对照**。
- **正结果**：本轮仍未发现「全转录组扰动预测」的正结果；唯一正结果仍是换任务（abhimanyu12 的抗体配对 QC 分类 AP 0.431 vs 0.012）。

## 3. 我们缺什么 / 值得抄什么（按优先级）

1. **先查 decoder 基线真伪**（xray）：`k562`、`tahoe` 有真实对照；`tisch`/`sciplex`/`l1000`/`emeraldbay` 等用 stand-in baseline → 用它们做先验等于用一个虚构的均值，必须换成「用我们自己的对照细胞算的 Δ̄」。
2. **加打乱与频率基线**（brain/diagnostics）：任何 r 都要报「打乱靶基因」和「每细胞类型频率 top-k」两个对照；我们此前的 0.62/0.71 很可能就是频率结构。
3. **化学描述符基线**（Obed-Ababio）：药物反应任务必须并列 Morgan 指纹 kNN / Ridge，否则无法判断 CellGemma 是否只是复述结构相似性。
4. **单次前向读出**（flash-cellgemma）：把 65 s/细胞的逐 token 生成换成一次 forward 的 logit 排序，吞吐提升后才能在 18 病人上跑 M=10。
5. **尾部符号 patch**（xray）：把 13/13 的尾部翻转修掉，再看列表质量；这可能比继续调 prompt 有效。
6. **cross-fitting**（brain）：生成半区与 decoder 训练半区分开，purge 目标。

## 4. 备注

- 本轮由主智能体直接检索（GitHub total 105）；子智能体 `scan3` 仍在做更细的代码级拆解，回来后会补到本文 §1/§3。
