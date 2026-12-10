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

跑的是 23,166 细胞子集（每病人 ≤1,500，P09 只有 666），61.5 min，0.78 it/s。

### 5.1 嵌入是真的（先排除「特征坏了」）

| 探针 | 准确率 | 随机 | 倍数 |
|---|---|---|---|
| 病人身份（16 类） | 0.858 | 0.0625 | 13.7× |
| 细胞类型（5 类） | 1.000 | 0.200 | 5.0× |

病人级均值嵌入两两相关 mean 0.873（0.686–0.975）——高相关说明病人均值被一个
共同成分（肿瘤/组织背景）主导。结论：嵌入编码了供体与细胞状态，探针不是空转，
所以后面的 null 是**表型信号**的 null，不是**特征**的 null。

### 5.2 疗效分类：全部落在噪声里

| 特征 | AUC | 备注 |
|---|---|---|
| TF 嵌入 全局均值（PCA 5/10/20/40） | 0.29–0.31 | 低于 shuffle |
| TF 嵌入 分细胞类型拼接 | 0.42 | |
| TF 嵌入 T/NK 子集均值 | 0.40–0.48 | shuffle 0.33 |
| **TF 嵌入 上皮/肿瘤子集均值** | **0.646** | 置换 p=0.18（200 次） |
| 表达谱 pseudobulk（PCA 10） | 0.396 | |
| 细胞类型占比 | 0.083 | 方向反了 |
| 4 签名（T/NK，固定公式） | 0.667 | **置换 p=0.145**（200 次） |
| 4 签名（LOOCV 拟合） | 0.604 | 与既有基线一致 ✓ |
| shuffle 对照（各配置） | 0.33–0.40 | |

上皮子集 0.646 的逐病人得分不是单点驱动（去掉任一病人后 AUC 0.614–0.705），
但置换 p=0.18 说明**在 n=16 下无法与随机区分**。

### 5.3 判读

1. **能跑通，但没有可证信号。** TF 作为冻结编码器 + 病人级线性探针的链路完整，
   最高 0.646（上皮子集），与 4 签名基线 0.667 基本持平；两者的置换 p 分别
   0.18 / 0.145，**都不显著**。
2. **这不是「TF 不如签名」的证据**，而是「16 例、12:4 的队列，0.6–0.67 的 AUC
   本来就可能是运气」。要在统计上分开这两者，至少需要 40–60 例有标签配对病人。
3. **上皮子集高于 T/NK 子集**是个值得记下的方向性观察（0.646 vs 0.48）：
   疗效差异可能更多写在肿瘤细胞状态里，而不是 T 细胞浸润程序里——但这只有
   n=16，只能当假设，不能当结论。
4. 全局均值（0.31）反而低于细胞类型拼接（0.42）和上皮子集（0.646），说明
   **病人均值被共同背景淹没**，聚合方式比模型本身更关键。

### 5.4 复现命令

```bash
# 1) 嵌入（约 62 min / 23k 细胞）
docker run --rm --gpus all -v /work:/work \
  172.16.50.43/liangyu/transcriptformer:v0.6.0 \
  transcriptformer inference --checkpoint-path /work/tf_ckpt/tf_sapiens \
    --data-file /work/tf_sub24k.h5ad --output-path /work/tf_out_sub \
    --batch-size 8 --precision 16-mixed --remove-duplicate-genes \
    --use-raw false --clip-counts 30 --n-data-workers 2

# 2) 病人级探针 / 置换检验 / 嵌入自检
python tf_embed_classify.py --emb /work/tf_out_sub/embeddings.h5ad --out /work/tf_classify_sub.json
python tf_perm_check.py    --emb /work/tf_out_sub/embeddings.h5ad --regex 'Epithelial|Tumor' \
                           --out /work/tf_perm_epi.json --n-pca 10 --n-perm 200
python tf_sig_perm.py      --h5ad /work/tf_sub24k.h5ad --sig /work/signatures.json \
                           --out /work/tf_sig_perm.json --n-perm 200
python tf_sanity.py        --emb /work/tf_out_sub/embeddings.h5ad --out /work/tf_sanity.json
```

结果 JSON：`/work/tf_classify_sub{,_tnk,_epi}.json`、`/work/tf_perm_epi.json`、
`/work/tf_sig_perm.json`、`/work/tf_sanity.json`、`/work/tf_baseline_sub.json`。

## 6. 已知局限

1. n=16（12:4），LOOCV 的 AUC 置信区间很宽，任何 0.1 级别的差异都不足以下结论；
2. 嵌入来自 16-mixed 半精度，均值/标准差已记录，但未做 32 位复核；
3. TF-Sapiens 词表只覆盖 19,275/36,137 个基因，未覆盖部分（含部分 HLA/克隆型基因）
   完全不参与嵌入；
4. 输入不是严格 raw counts（环境 RNA 校正），与 TF 预训练分布有偏移。

## 9. 后续：换有功效的队列（2026-12-10）

- 16 例单细胞无功效；GSE207422 单细胞部分只有 3 例治疗前活检（其余 12 例是治疗后手术）→ 不能扩样。
- 改用 GSE343205（129 例治疗前 bulk，MPR 20）：TF 嵌入 AUC 0.79–0.84（置换 p<0.003），
  但**与原始表达直接 PCA 打平**（ΔAUC 的 95% CI 跨 0）→ 信号属于数据，不属于 TF 表征。
- 详见 `docs/102-tf-bulk-gse343205.md`。
