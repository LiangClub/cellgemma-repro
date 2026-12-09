# 101 · TranscriptFormer：镜像部署与「pre 样本 + 疗效标签」分类实验

状态：镜像已部署并验证；分类实验进行中（结果见 §5，随跑随填）。

## 1. 问题

只有**治疗前（pre）**单细胞样本 + 病人级疗效标签（MPR / non-MPR），能不能用
TranscriptFormer 这个「理解模型」直接对**新的单细胞图谱**做疗效分类？

回答分两层：

- **能做的**：把 TF 当冻结的特征提取器——每个细胞过一遍编码器得到 2048 维嵌入，
  病人级聚合（均值 / 分细胞类型均值），再训一个线性探针做 MPR 二分类。
  这叫**基础模型 + 监督探针**，属于「表示是否携带疗效相关信息」的检验。
- **不能做的**：TF 是观察性图谱模型，没有扰动/药物条件化接口，也不能对
  「治疗后表达谱」做反事实预测。所以它**不替代** CellGemma 的
  delta 生成路线，只能回答「pre 状态的表示里有没有可分的疗效信号」。

必须守住的评估口径：**按病人 LOOCV**（不是按细胞切分，否则同一病人的细胞
跨训练/测试会严重高估）、必须报 **shuffle 标签对照**、必须和**签名基线**比。

## 2. 镜像

`172.16.50.43/liangyu/transcriptformer:v0.6.0`（6.95 GB），构建与用法见
`image/transcriptformer/README.md`。要点：

| 项 | 值 |
|---|---|
| 基座 | `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`（本机已有） |
| Python / torch | 3.11.11 / 2.6.0+cu124 |
| 源码 | v0.6.0 tarball → `/opt/transcriptformer`，`PYTHONPATH` 暴露 |
| 权重 | `/work/tf_ckpt/tf_sapiens`（1.72 GB，23,823 ENSG 词表） |
| CLI | `/usr/local/bin/transcriptformer`（shim，绕开缺失的 `__main__`） |
| 关键 ENV | `TORCHDYNAMO_DISABLE=1`（基座无 gcc，inductor 编译会失败） |

已验证：200 细胞 smoke 通过（32 s），输出 `obsm["embeddings"]` (200, 2048) float32。

## 3. 数据

- 来源：`/work/tf_pre_16.h5ad`，96,733 个 pre 细胞 × 36,137 基因，16 例病人
  （P01,P03,P04,P05,P06,P08,P09,P10,P11,P12,P13,P16,P17,P18,P19,P20；
  12 MPR / 4 non-MPR）。
- `X` 取自 Seurat `RNA@counts`，但**做过环境 RNA 校正**，24.5% 的非零值非整数，
  因此 TF 会警告 "Data does not appear to be raw counts"。这是已知偏差，
  记在这里而不是假装数据是原始 counts。
- `var.ensembl_id`：mygene 映射覆盖 65.2%（23,554/36,137），未映射的多是
  AL/AC/AP 克隆型符号；经 TF 词表过滤后剩 **19,275** 个基因进入模型。
- `obs.assay` 必须补：模型 `aux_cols="assay"`，缺失会 `KeyError: 'assay'`。
  统一填 `10x 3' transcription profiling`（词表 id=2）。

## 4. 实验设计

两条输入尺度，同一套评估：

| 运行 | 细胞 | 用途 |
|---|---|---|
| `tf_out_sub` | 23,166（每病人 ≤1,500 随机） | 快速读数，约 1 h |
| `tf_out_full` | 96,733 | 全量复核，约 4.3 h |

聚合与探针（`code/scripts/pipeline/tf_embed_classify.py`）：

- **A 全局均值**：每病人对 2048 维嵌入取均值 → PCA(5/10/20/40) + LogisticRegression
  (`class_weight=balanced`, C=1) → LOOCV AUC；
- **B 分细胞类型均值**：取 top8 细胞类型，各自均值后拼接（16,384 维）→ 同探针；
- **C 细胞类型占比**：`crosstab(patient, celltype)` 归一化 → 纯组成基线，
  用来判断 A/B 的优势是不是只来自「细胞比例不同」；
- **D shuffle 对照**：打乱病人标签 20 次，取 AUC 均值/标准差。

判读标准（先写死，避免事后解释）：

- A/B 的 AUC 必须**显著高于 shuffle 均值**，否则等于没学到东西；
- 必须**高于 C（组成基线）**，否则说明只是复现了细胞比例差异；
- 与签名基线 **0.604**（4 个 IFN/细胞毒/耗竭/T 细胞炎症签名，Tcell pre，
  z-score 等权平均 → LOOCV LogisticRegression，n=16）比较才有意义。

## 5. 结果

（待填）

## 6. 已知局限

1. n=16（12:4），LOOCV 的 AUC 置信区间很宽，任何 0.1 级别的差异都不足以下结论；
2. 嵌入来自 16-mixed 半精度，均值/标准差已记录，但未做 32 位复核；
3. TF-Sapiens 词表只覆盖 19,275/36,137 个基因，未覆盖部分（含部分 HLA/克隆型基因）
   完全不参与嵌入；
4. 输入不是严格 raw counts（环境 RNA 校正），与 TF 预训练分布有偏移。
