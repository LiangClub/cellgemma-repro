# 98 · Stage-2 四步漏斗：虚拟给药 → 患者级疗效分层（2026-12-08 夜）

按用户设计（m11779）实现的四步漏斗，全部在 212 容器 `cellgemma` 内跑；结论：**动态虚拟特征没过门禁，回退到治疗前签名基线**。

## 0. 一句话

基线（治疗前 4 免疫签名等权复合分）LOOCV AUROC **0.604**；加 Stage-2 动态特征后 **0.688**，Δ **+0.083（95% CI −0.107~+0.333）**、标签置换 **p=0.30** → 门禁不通过。原因是**通路覆盖只有 0.4–3.4 个基因/单元**（MHC-I 多数基因不在可解码的 18,238 基因表内），不是模型没方向。

## 1. 数据与单元

| 项 | 值 |
|---|---|
| 单元 | 论文口径微伪 bulk（3 细胞/簇），`datasets/atlas-zuominglei/micro_pb/micro_pb.rds` |
| 治疗前单元 | **33,878** 个（18 例 × 5 细胞类型，82 个条件） |
| 基因 | 15,806（112 条生成列表的并集，与单元表达取交集） |
| 条件列表 | `runs/final/gen_a_train`（67）+ `gen_a_hold`（15），regime=global、8192 token、T=0.7 |
| decoder | `model/decoders_local/final_a_v2u1000`（task 7、cap 150/侧、rank_scope=sign、sign_clamp） |

导出脚本：`_export_units.R`（scop 镜像）。坑：`micro_pb.rds$norm` **无 colnames**，只能按 `meta` 行序取列；文件名用 `P01__Bcell`、meta 用 `P01||Bcell`，必须 `gsub("__","||")`。

## 2. 四步实现

1. **单元级通路打分**（`code/scripts/pipeline/stage2_unit_scores.py`）：每个单元用自己的表达当 `x_base`——同一条件不同单元解出的 δ̂ 不同，异质性才存在。四个 panel：
   - 凋亡：BAX/BAK1/CASP3/CASP8/CASP9/FAS/TNFRSF10A/B/BID/BBC3
   - 抗原呈递：HLA-A/B/C、B2M、TAP1/2、PSMB8/9、NLRC5、CIITA
   - 耐药-EMT：MKI67/TOP2A/VIM/FN1/TGFB1/CDH2/ZEB1/SNAI2/TWIST1/ITGB1
   - 细胞毒-IFNγ：GZMB/GZMA/PRF1/IFNG/STAT1/CXCL9/10/NKG7/GNLY/CD8A
2. **顽固细胞占比**：上皮单元凋亡得分 < 0 的比例（`epi_resistant_ratio`）。
3. **门禁融合**（`code/scripts/pipeline/stage2_efficacy_model.py`）：基线 1 维（4 签名等权复合）+ 动态 5 维（上皮凋亡中位/Q75、顽固比例、T 细胞毒 Q75、T 抗原呈递中位），LOOCV 逻辑回归（class_weight=balanced、标准化折内拟合）。
4. **校准**：LOO 残差 split-conformal 90%。

## 3. 结果

| 模型 | 特征数 | LOOCV AUROC |
|---|---:|---:|
| 仅基线 | 1 | **0.604** |
| 基线 + 动态 | 6 | **0.688** |
| 仅动态 | 5 | 0.250 |

- Δ +0.083，配对 bootstrap（2,000 次）95% CI **[−0.107, +0.333]**；置换（1,000 次）**p=0.30** → `gate_pass=false`。
- Conformal：q90 = 0.640，覆盖率 **0.875**，区间平均宽 **0.93** → 太宽，只能做排序，不能给概率。
- 样本：n=16（12 MPR / 4 non-MPR）；`dynamic_only` 0.25 说明动态特征单独是反的。

## 4. 覆盖度（瓶颈）

`unit_scores.csv` 的 `n_panel` 均值：Bcell 3.4、Stromal 3.0、Myeloid 2.3、Epithelial 1.0、**Tcell 0.4**。原因：列表只覆盖条件 top 表达基因（每条件约 500 个），而 panel 基因多为低表达免疫基因；MHC-I 的 HLA-A/B/C、B2M、TAP1/2 不在 18,238 基因表 → 解码必为 0。

**结论**：通路级读数在当前生成口径下不可用，下一步要么「定向生成」（把 logits 约束到 panel 基因 token），要么对 panel 基因单独做多次生成再解码。

## 5. 复跑

```bash
# 1) 单元打分（CPU，约 1 min）
python code/scripts/pipeline/stage2_unit_scores.py
# 2) 门禁 + 校准（CPU，约 3 min）
python code/scripts/pipeline/stage2_efficacy_model.py
```

产物：`$W/_eff/unit_scores.csv`（33,878 行）、`$W/reports/stage2_efficacy.json`。

## 6. 写进 PPT 的口径

- 只写「基线 0.604 → 加动态 0.688，CI 跨 0、p=0.30，门禁不通过 → 回退基线」。
- 不写「疗效概率」；conformal 只写覆盖率与宽度，说明「只能分层」。
- 与旧页 `0.827` 的区别：那是 n=17（含 P40）且未走 LOOCV 的直读 AUC，本页 n=16、统一 LOOCV，**不可混用**。
