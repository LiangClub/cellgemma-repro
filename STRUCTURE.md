# CellGemma 研发环境 —— 目录规范 v2（2026-12-07 重组）

> 位置：`/mnt/ssd/genecloud_wushan/liangyu/03.虚拟细胞/00.cellgemma`（容器内挂载 `/work`）
> 原则：**模型只读、数据分三源、过程文件全进 runs、每个目录有 README。**
> 参考了官方 HF 仓库（`weights/` + `decoders/<dataset>/` 的二元结构）与三个第三方仓库的布局：`cellgemma-bench`（`bench/` + `results/`）、`anndata-cellgemma`（`src/` + `tests/` + `docs/`）、`cellgemma-serve`（`app/` + `data/` + `runs/`）。

## 1. 目录树

```
00.cellgemma/
├── README.md                 # 总览与快速开始
├── STRUCTURE.md              # 本文件
├── Makefile
│
├── model/                    # 只读模型资产
│   ├── weights/              # 官方 51 文件 / 15 GB（safetensors×3、tokenizer、config）
│   ├── decoders/             # 官方 13 个 ExpressionDecoder（12 KB/个）
│   ├── decoders_local/       # 我们自训：zuominglei/cellline_ho、anno_*、ct_*
│   ├── decoders_custom/      # 早期实验 decoder（不再引用）
│   └── adapters/             # LoRA（zuominglei_lora_r16）
│
├── datasets/                 # 数据（三源分立）
│   ├── atlas-zuominglei/     # ★ 我们的单细胞图谱（微调数据源）
│   │   ├── raw/all_cluster.qs            # 14 GB Seurat 对象
│   │   ├── pseudobulk/{celltype,anno,replicate}/
│   │   ├── pairs/                        # 配对 npz + 生成列表
│   │   ├── gen_pre/                      # Pre 组零样本列表
│   │   ├── sft/                          # 微调 jsonl
│   │   └── qc/                           # 病人标签、队列 QC
│   ├── public-scperturb/     # 公共 Perturb-seq
│   │   ├── raw/                          # Norman / Replogle h5ad（16 GB）
│   │   └── curated/{norman,k562,hepg2}/
│   └── external/             # 外部评估（GSE343205 / GSE207422）
│
├── runs/                     # ★ 全部过程文件：一个实验一个目录
│   └── zuominglei/           # 42 个实验目录（含 20261207-*、anno_ho37、deploy_eval_*）
│
├── code/                     # 库 + 脚本 + 单测
│   ├── cellgemma_qa/         # decoder / prompt / metrics / output_qa / replication
│   ├── scripts/              # 入口脚本
│   │   ├── pipeline/         # 队列管线（qs_export.R、cohort.py、train_decoder…）
│   │   ├── experiments/      # 探针脚本
│   │   └── dev/              # 调试脚本（原根目录 _*.py）
│   ├── tests/  figures/
│
├── docs/                     # 文档 + WORKLOG + figures + reports
├── projects/                 # 项目代码与配置（zuominglei / reproduction / drug-response / finetune / _template）
├── configs/                  # datasets.json、efficacy-matrix.json
├── image/                    # Dockerfile、build.sh、run.sh、check_gemma4.py
├── logs/                     # build/ pipeline/ runs/ analysis/
├── tools/                    # box_ssh.py、check_transfer.py 等本机调度脚本
├── archive/                  # 归档（2026-12-07-reorg/）
└── data/                     # 兼容软链（旧路径 → datasets/），2026-12 底移除
```

## 2. 每个目录放什么

| 目录 | 放 | 不放 |
|---|---|---|
| `model/` | 权重、tokenizer、官方/自训 decoder、adapter | 代码、数据、实验产物 |
| `datasets/<源>/` | 原始数据 `raw/` + 派生数据 + 数据集 README | 实验输出（进 `runs/`）、模型 |
| `runs/<项目>/<run>/` | 一次实验的全部过程文件（命令、配置、预测、日志、report.md） | 交付图表（进 `docs/figures/`） |
| `code/` | 可复用库、入口脚本、单测 | 数据、权重、运行产物 |
| `docs/` | 方法、结论、图、报告、WORKLOG | 原始日志（进 `logs/`） |
| `projects/<线>/` | 该线的配置与项目专用脚本 | 通用代码（进 `code/`） |
| `data/` | 只放兼容软链 | 真实数据 |

## 3. 命名与最小内容

- run 目录：`YYYYMMDD-HHMM-<短名>`（如 `20261207-1340-eval-ct-rep`）。
- 每个 run 至少：`command.txt`、`config.json`、`report.md`（3–5 行结论）、`summary.json`、`gen/` 或 `preds/`、`logs/`。
- 每个数据集目录至少：`README.md`（来源、列含义、生成命令、规模）。
- 每个顶层目录必须有 `README.md`（2026-12-07 已补齐 15 个）。

## 4. 兼容软链

旧脚本仍用 `data/curated/zuominglei`、`data/raw/scperturb` 等路径，通过软链指向 `datasets/`：
`data/curated/{zuominglei,norman,k562,hepg2}`、`data/raw/{zuominglei,scperturb,external}`、`projects/zuominglei/runs → runs/zuominglei`。
新代码请直接写 `datasets/...`；软链在 2026-12-31 后移除。

## 5. 本次重组做了什么（2026-12-07 21:40）

1. 新建 `datasets/{atlas-zuominglei,public-scperturb,external}` 与 `runs/zuominglei`。
2. `data/raw/zuominglei`（14 GB）→ `datasets/atlas-zuominglei/raw/`；`data/raw/scperturb`（16 GB）→ `datasets/public-scperturb/raw/`；`data/raw/external` → `datasets/external/`。
3. `data/curated/zuominglei/*` → `datasets/atlas-zuominglei/{pseudobulk,pairs,sft,qc,replicate_npz}`；`projects/zuominglei/{runs,eval_ho2_pretrained}` → `runs/zuominglei/`；`gen_pre_norm` → `datasets/atlas-zuominglei/gen_pre/`。
4. 根目录 20 个 `_*.py` / `_*.sh` → `code/scripts/dev/`；`_mc` → `archive/2026-12-07-reorg/`。
5. 建 15 个 `README.md`（model、datasets×3、runs、code、logs、projects、data、configs、image、tools、archive）。
6. 总量不变：model 15 G、datasets 35 G、runs 53 M、projects 231 M。
