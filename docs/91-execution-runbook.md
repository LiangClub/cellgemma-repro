# 91 · 执行手册（A/B 两轨 decoder + 报表）：可委派子智能体

> 状态：**文档已定，待开跑**。对应 `docs/90` §1–§10。原则：所有计算在 212 容器 `cellgemma` 内；每一步留痕（日志 + WORKLOG + commit）。

## 0. 轨与排期

| 轨 | 条件数 | 列表生成 | 训练 | 评估 |
|---|---:|---|---|---|
| **A 大群** | 81（训练）/ 15（留出） | 训练列表已有（`gen_micro`）；留出 **M=3** 需新生成（≈50 min） | 1–2 min（CPU） | 15 条件 × M=3 |
| **B 亚群** | 333（训练）/ 55（留出：P12 18 + P13 17 + P16 20） | 训练 **M=1 × 333 ≈ 6 h**；留出 **M=3 × 55 ≈ 1 h** | 1–2 min | 55 条件 |

GPU 只有一张卡，**生成必须串行**；CPU 训练/评估可与生成并行。

## 1. 任务拆分（可派子智能体）

| ID | 任务 | 执行体 | 依赖 | 验收 |
|---|---|---|---|---|
| T1 | 构建 A 轨留出子集 npz（15 条件） | 主控 | — | `pairs/cohort_hold15.npz` 存在、conds 15 个 |
| T2 | A 轨留出 M=3 生成 | **gen-runner（子智能体）** | T1 | `runs/final/gen_a_hold/` 45 个文件、短列表率 ≤10% |
| T3 | B 轨训练集 M=1 生成（333） | gen-runner（串行在 T2 后） | — | `runs/final/gen_b_train/` 333 个文件 |
| T4 | B 轨留出 M=3 生成（55） | gen-runner | T3 | 165 个文件 |
| T5 | A 轨训练（主口径 + 3 敏感性） | **decoder-eval（子智能体）** | T2（可选，训练不依赖新生成） | 4 个 decoder 目录 + provenance |
| T6 | A 轨评估（15 条件、五基线、G1–G5） | decoder-eval | T2, T5 | `reports/decoder_a.json` |
| T7 | B 轨训练 + 评估（333/55） | decoder-eval | T3, T4 | `reports/decoder_b.json` |
| T8 | 九图 + HTML + `docs/92-results.md` | 主控 | T6, T7 | 图 18 张（两轨各 9）、HTML、文档 |

## 2. 逐条命令（全部在容器内）

```bash
docker exec cellgemma bash -lc 'cd /work && ...'
```

### T1 构建留出子集

```python
import numpy as np
z = np.load("datasets/atlas-zuominglei/pairs/cohort_pairs.npz", allow_pickle=True)
conds = [str(c) for c in z["conds"]]
keep = [i for i, c in enumerate(conds) if c.split("__")[0] in {"P12", "P13", "P16"}]
out = {k: z[k][keep] for k in ("genes", "x_ctrl", "ctrl_pb", "conds", "pert_pb", "pre_pb")}
np.savez_compressed("datasets/atlas-zuominglei/pairs/cohort_hold15.npz", **out)
```

### T2 / T4 生成（M=3）

```bash
python code/scripts/gen_pairs_bulk.py \
  --pairs datasets/atlas-zuominglei/pairs/cohort_hold15.npz \
  --out runs/final/gen_a_hold --samples 3 --max-new-tokens 8192 --batch 4
```

### T3 生成（M=1，333 条，约 6 h）

```bash
python code/scripts/gen_pairs_bulk.py \
  --pairs datasets/atlas-zuominglei/pairs/anno_pairs.npz \
  --out runs/final/gen_b_train --samples 1 --max-new-tokens 8192 --batch 4
```

### T5 训练（A 轨）

```bash
python code/scripts/train_decoder.py \
  --pseudobulk datasets/atlas-zuominglei/pairs/cohort_pairs.npz \
  --outputs datasets/atlas-zuominglei/pairs/gen_micro \
  --out model/decoders_local/final_a \
  --task-index 7 --epochs 1 --batch 4096 --lr 1e-3 --alpha 50 \
  --cap 150 --prior global --prior-mode train_only --x-base prior \
  --split-by patient --holdout-patients P12,P13,P16
```

敏感性：`--cap 0`；`--epochs 6`；`--epochs 15`；`--init model/decoders/k562/model.safetensors`。

### T7 训练（B 轨）

```bash
python code/scripts/train_decoder.py \
  --pseudobulk datasets/atlas-zuominglei/pairs/anno_pairs.npz \
  --outputs runs/final/gen_b_train \
  --out model/decoders_local/final_b \
  --task-index 7 --epochs 1 --batch 4096 --lr 1e-3 --alpha 50 \
  --cap 150 --prior global --prior-mode train_only --x-base prior \
  --split-by patient --holdout-patients P12,P13,P16
```

## 3. 报表规格（两轨相同）

`reports/decoder_{a,b}.json`：`training`、`provenance`、`eval{per_condition, aggregate, bootstrap_ci}`、`gates{g1..g5}`、`ablations[]`、`efficacy_group` 列（C2）。

## 4. 交付

- `docs/92-results-a.md`、`docs/93-results-b.md`（各含 G1–G5 表 + 敏感性四行）
- `docs/figures/final/{a,b}_*.png`（各 9 张）
- `deliverables/virtual-cell-report.html`
- WORKLOG 三行（生成/训练/评估）

## 5. 失败处理

| 现象 | 处理 |
|---|---|
| 生成短列表 >10% | 该条件重跑；累积 3 次仍失败则标记 degenerate 并计入报表 |
| 训练 val r < 0.05 | 照实记录；不调参硬凑 |
| GPU 被他人占用 | 等卡或降 batch；记录等待时间 |
| B 轨 6 h 生成未完成 | 保存已完成部分，用已生成条件先训；剩余继续 |
