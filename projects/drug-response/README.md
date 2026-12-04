# 项目：药物反应预测（drug-response）

**目标**：给定「对照表达谱 + 药物 + 细胞系」，预测处理后的表达变化并排序（top up / top down），用于药效排序、联合用药与标志物发现。

**方法**：CellGemma 生成有符号基因列表 → 选对应数据集训好的 ExpressionDecoder（2.5k 参数 MLP）→ `y = max(0, x_base + δ)`。decoder 选择按「药物模态 × 细胞背景」：`tahoe`（小分子×50 细胞系）→ `sciplex`（A549/K562/MCF7 剂量）→ `dong`/`parse`（PBMC）→ `l1000`（bulk）。

**输入清单**（5 必需 + 3 可选）：

| 项 | 参数 | 说明 |
|---|---|---|
| 对照表达谱 | `--control-tsv` | `gene<TAB>expr`，log1p，决定 Source top-1000 |
| 药物名 | `--drug-name` | 必填 |
| SMILES | `--smiles` | 可选，有则更准 |
| 浓度 | `--concentration` | 必须带单位（`1 uM`） |
| 药物描述 | `--drug-description` | 可选 |
| 细胞名 | `--cell-name` | 必填 |
| 细胞系描述 | `--cell-line-description` | 可选 |
| decoder | `--decoder` | `model/decoders/<dataset>` |
| 先验 | `--prior-json` | 默认 `<decoder>/mean_delta_global.json` |

## 跑一次

```bash
python code/scripts/predict_drug.py \
  --control-tsv data/samples/A549_control.tsv \
  --model model/weights --decoder model/decoders/sciplex \
  --drug-name Dexamethasone --concentration "1 uM" \
  --cell-name A549 --cell-line-description "A549 is a lung adenocarcinoma cell line." \
  --samples 5 --out projects/drug-response/runs/$(date +%Y%m%d-%H%M)-a549-dex
```

产物：`prompt.txt`、`gen_*.txt`、`predicted.csv`、`top_up.csv`、`top_down.csv`、`summary.json`（含 QC：条数/唯一率/重复率/截断）。

## 验收口径

- 与**同数据集 mean-shift 先验**并列比（Δ̄_global 单独预测），报告 NR 与配对 bootstrap；
- 药物层面看 top-k 命中率（对照已知 DEG 集）与方向一致性；
- 结果标注「研究用途，非临床诊断」。

方法学细节见 [`docs/14-drug-response.md`](../../docs/14-drug-response.md)。
