# 20 · 通用数据接口（manifest → 数据集 → 微调）

数据方向会不断变（药物筛选、治疗前后、跨癌种、自有队列），但**下游不动**：

```
任意表达矩阵 + manifest  ──build_dataset.py──▶  PerturbationDataset (.npz)
                                                   │
        ┌──────────────────────────────────────────┼──────────────────────────┐
        ▼                                          ▼                          ▼
 paper_repro.py（生成 + 真值，评测）      train_decoder.py（自训 MLP）   build_sft_jsonl.py（LoRA）
```

换数据只改 manifest，不改代码。

## 1. manifest 字段

| 字段 | 必填 | 说明 |
|---|---|---|
| `name` | 是 | 数据集名，写进 npz 与 run 元数据 |
| `source.type` | 是 | `h5ad` / `mtx`（10x 目录）/ `csv` / `npz` |
| `source.path` | 是 | 文件或目录 |
| `source.layer` | 否 | h5ad 的 layer（如 `counts`）；不填用 `.X` |
| `source.orientation` | 否 | 仅 csv：`genes_x_cells`（默认）或 `cells_x_genes` |
| `source.labels` | 否 | 矩阵无 obs 时的旁路表：csv/tsv，**行序必须与矩阵列序一致** |
| `obs.condition` | condition 模式必填 | 条件列名（药物名/扰动名/样本名） |
| `obs.control` | 否 | 对照标签，默认 `control` |
| `obs.donor` | paired 模式必填 | 病人/供体列 |
| `obs.timepoint` | paired 模式必填 | 时间点列 |
| `obs.pre` | 否 | 治疗前标签，默认 `pre` |
| `obs.cell_type` / `obs.label` | 否 | 只用于 QC 统计（细胞类型数、疗效标签数） |
| `mode` | 否 | `condition`（默认）或 `paired` |
| `genes.uppercase` | 否 | 默认 true，统一成 HGNC 大写 |
| `genes.min_cells` | 否 | 基因至少在多少个细胞中有表达，默认 3 |
| `normalize` | 否 | `auto`（自动判 counts）/ `log1p`（强制 CP10k+log1p）/ `raw` |
| `max_cells_per_group` | 否 | 每条件最多抽多少细胞，默认 400 |
| `max_control_cells` | 否 | 对照最多抽多少，默认 2000 |
| `min_cells` | 否 | 条件少于多少细胞就丢弃，默认 3 |
| `seed` | 否 | 抽样随机种子 |

## 2. 两种模式

**condition**：一行一个条件，`labels` 是条件名。适用于药物筛选、CRISPR 筛选、跨细胞系比较。

**paired**：同一个 donor 的 `pre` 与 `post` 合成一个条件（`donor||post`），额外产出每个 donor 的
`x_base`（治疗前均值）与 `delta`（治疗后 − 治疗前）。这正是自定义 decoder 要的训练对：

```
build_dataset.py --spec datasets/mine_paired.json --out data/curated/mine.npz
# → data/curated/mine.npz        （细胞级，给 pseudobulk / LoRA）
# → data/curated/mine_pairs.npz  （x_base/delta/donors/genes，给 train_decoder.py）
```

## 3. 三个可以直接抄的例子

### 3.1 药物筛选（h5ad，条件在 obs）

```json
{
  "name": "lusc_drug",
  "source": {"type": "h5ad", "path": "data/raw/lusc_drug.h5ad", "layer": "counts"},
  "obs": {"condition": "drug", "control": "DMSO", "cell_type": "cell_type"},
  "normalize": "auto",
  "max_cells_per_group": 500
}
```

### 3.2 治疗前后配对（核心场景）

```json
{
  "name": "io_response",
  "source": {"type": "h5ad", "path": "data/raw/io.h5ad"},
  "obs": {"donor": "patient_id", "timepoint": "tp", "pre": "pre", "label": "response"},
  "mode": "paired",
  "min_cells": 10,
  "max_cells_per_group": 800
}
```

### 3.3 只有一个矩阵 + 旁路标签（csv/mtx）

```json
{
  "name": "legacy_matrix",
  "source": {"type": "csv", "path": "data/raw/matrix.csv",
             "orientation": "genes_x_cells", "labels": "data/raw/matrix_labels.csv"},
  "obs": {"condition": "condition", "control": "vehicle"},
  "normalize": "log1p"
}
```

`matrix_labels.csv` 第一列名即 `obs.condition` 指向的列，行序与矩阵列序一致。

## 4. 运行与 QC

```bash
python code/scripts/build_dataset.py --spec datasets/lusc_drug.json --out data/curated/lusc_drug.npz
```

输出 `data/curated/lusc_drug.qc.json`：

| 字段 | 用途 |
|---|---|
| `n_cells_input` / `n_cells_kept` | 抽稀前后细胞数 |
| `n_conditions` / `n_control` | 条件数与对照细胞数 |
| `cells_per_condition_median` | 中位细胞数；< 10 不适合 k=3 伪 bulk |
| `dropped_conditions` | 因 `min_cells` 被丢弃的条件 |
| `n_donor` / `n_timepoint` / `n_label` | 配对设计的规模 |

判据：`cells_per_condition_median ≥ 10` 才能做 k=3 伪 bulk；`n_conditions ≥ 200` 才值得训 decoder（少于 50 别训）。

## 5. 接下游

```bash
# 评测（生成 + 真值）
python code/scripts/paper_repro.py --pseudobulk data/curated/lusc_drug.npz \
    --decoder model/decoders_custom/lusc --targets DRUG1,DRUG2 --samples 5 \
    --out projects/drug-response/runs/$(date +%Y%m%d-%H%M)-lusc

# 自训 MLP（decoder）：需要先有生成结果（上一条命令的 run 目录）
python code/scripts/train_decoder.py --pseudobulk data/curated/lusc_drug.npz \
    --outputs projects/drug-response/runs/<ts>-lusc --out model/decoders_custom/lusc

# 校准（写 calibration.json，predict_drug 自动读）
python code/scripts/fit_calibration.py --run projects/drug-response/runs/<ts>-lusc \
    --decoder model/decoders_custom/lusc --dataset lusc

# LoRA 数据（可选）
python code/scripts/build_sft_jsonl.py --pseudobulk data/curated/lusc_drug.npz \
    --out projects/finetune/data/lusc.jsonl --k-source 700
```

## 6. 扩展新来源

`code/cellgemma_qa/replication/adapters.py` 里注册一个 loader 即可，返回 `(X, genes, obs)`：

```python
def load_loom(path, **kw):
    import loompy
    with loompy.connect(path) as ds:
        return ds[:, :].T.astype("float32"), list(ds.ra.Gene), {}

LOADERS["loom"] = load_loom
```

要求：`X` 形状 `(cells, genes)`，`genes` 与列对齐，`obs` 是 `{列名: 字符串数组}`。

## 7. 已知限制

- **基因对齐**：不做跨数据集基因名映射；不同来源的基因集以交集为准（下游按 `genes` 对齐）。
- **内存**：h5ad 稀疏矩阵会转稠密（约 `n_cells × n_genes × 4` 字节）。100 万细胞 × 3 万基因需 ~120 GB，请先 `max_cells_per_group` 抽样或提前切片。
- **配对设计**：同一 donor 只保留 `pre` 与**一个** `post`（多个 post 会生成多个 pair，下游按需过滤）。
- **标签旁路表**：只支持单表、行序一致；不要排序后另存。

