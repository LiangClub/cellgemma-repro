# CellGemma 研发环境 —— 目录规范

> 位置：`/mnt/ssd/genecloud_wushan/liangyu/03.虚拟细胞/00.cellgemma`（容器内挂载为 `/work`）
> 本文件是目录契约。顶层按**模型 / 数据 / 代码 / 项目 / 文档**分域，新文件只能进对应目录；根目录只放 4 个文件。
> 一句话原则：**代码共享一份，项目只放配置和产物。**

## 1. 顶层布局

```
00.cellgemma/
├── README.md              项目说明与快速开始
├── STRUCTURE.md           本文件（目录契约）
├── Makefile               所有常用命令（make help）
├── PREREGISTRATION.md     预注册的验收判据（改动要记修订）
│
├── model/                 ← 模型本体（只读，除了 decoders_custom）
│   ├── weights/           主模型：safetensors×3、tokenizer、config、manifest（15 GB）
│   ├── decoders/          官方 13 个 ExpressionDecoder（只读）
│   └── decoders_custom/   自己训的 decoder（训练产物落这里）
│
├── data/                  ← 数据
│   ├── raw/               原始下载（h5ad），只读
│   ├── curated/           脚本生成的 npz（pseudobulk / 子集）
│   ├── samples/           小样本、词表、示例输入
│   └── annotations.json   STRING / mygene 缓存
│
├── code/                  ← 共享代码（唯一来源，所有项目共用）
│   ├── cellgemma_qa/      包：decoder / prompt / metrics / replication
│   ├── scripts/           可执行脚本
│   │   ├── experiments/   一次性探针（G1/G2 时期）
│   │   └── dev/           临时小脚本
│   ├── tests/             单元与回归测试
│   └── figures/           出图脚本
│
├── projects/              ← 项目（每条业务线一个目录，只放配置/产物/报告）
│   ├── _template/         新项目骨架（cmd.txt / env.json / summary.json / report.md）
│   ├── reproduction/      论文复现（G0–G3）：runs/ 下 14 个实验
│   ├── drug-response/     药物反应预测：configs/、runs/
│   └── finetune/          自有数据微调：configs/、runs/
│
├── docs/                  ← 文档
│   ├── figures/           论文图产物（png/pdf/svg）
│   └── history/           早期中文编号文档（只读）
├── deliverables/          对外交付物（定稿报告、图表、表格）
├── logs/                  后台任务日志（nohup 输出）
├── archive/               归档（旧版本、失败实验、清理物）
├── image/                 容器镜像定义（Dockerfile、run.sh、build.sh）
├── notebooks/             Jupyter（空）
└── cache/                 运行时缓存（HF hub、HOME）
```

## 2. 分域规则

| 目录 | 放什么 | 不放什么 |
|---|---|---|
| `model/` | 权重、tokenizer、官方/自训 decoder | 代码、数据、实验产物 |
| `data/` | h5ad（raw）、npz（curated）、样本与缓存 | 模型权重、脚本 |
| `code/` | 全部 `.py`、`requirements.txt` | 数据、权重、运行产物 |
| `projects/<线>/` | 该线的 `configs/`、`runs/`、`reports/` | 通用代码（放 `code/`）、通用数据（放 `data/`） |
| `docs/` | 方法与结论 | 原始日志（放 `logs/`） |
| `deliverables/` | 给客户/评审的定稿 | 未验证的中间结果 |
| `archive/` | 只读归档，带日期目录 | 还要继续用的东西 |

判断放哪：**代码/数据/权重/结论** 四类天生跨项目 → 放顶层对应目录；**某条业务线特有的一次运行** → `projects/<线>/runs/`。

## 3. 项目与 run 约定

项目名固定为 `reproduction` / `drug-response` / `finetune`；新增业务线才加目录，并在 `projects/<线>/README.md` 写清目标与验收。

run 目录：`projects/<线>/runs/<YYYYmmdd-HHMM>-<阶段>-<数据集>`，例如 `projects/reproduction/runs/20261203-1800-paper-k562`。每个 run 至少包含：

```
cmd.txt          完整命令行（可直接复跑）
env.json         git sha、镜像 tag、显存、随机种子
summary.json     指标汇总
report.md        结论（人写）
gen/             模型原始输出（大，>30 天可压缩归档）
```

`make new-run NAME=xxx PROJ=reproduction` 会从 `projects/_template/` 复制骨架。

## 4. 文档编号

| 段 | 用途 | 当前文件 |
|---|---|---|
| 00 | 总览/决策 | `00-当前进展与待拍板事项.md` |
| 01–09 | 契约、先行工作、复现矩阵 | `01-input-contract` … `09-first-replication` |
| 10–19 | 实验与协议 | `10-experiments-log`、`11-gate-status`、`13-paper-protocol`、`14-drug-response` |
| 20–29 | 产品与竞品 | `20-…适配方案`、`21-…核查`、`22-竞品` |
| 30–39 | 规范 | `30-目录规范` |
| `history/` | 早期中文编号（01/02/10），只读 | `01-CellGemma调研报告`、`02-测试方案`、`10-G1-冒烟报告` |

新增文档：先在 `docs/README.md` 的索引表登记，再写文件；**同一编号不得两份**。

## 5. 微调与分析：最短路径

```bash
make shell          # 进入容器（挂载点 /work）

# 1) 建 pseudobulk（自有数据）
python code/scripts/build_pseudobulk.py --h5ad data/raw/mydata.h5ad \
  --control-cells 360 --k 3 --depth 12441 --out data/curated/mydata_pb.npz

# 2) 生成基因列表
python code/scripts/paper_repro.py --pseudobulk data/curated/mydata_pb.npz \
  --model model/weights --decoder model/decoders/norman \
  --auto-targets 50 --samples 5 --out projects/finetune/runs/$(date +%Y%m%d-%H%M)-gen

# 3) 训 decoder（2.5k 参数，1 epoch）
python code/scripts/train_decoder.py --pseudobulk data/curated/mydata_pb.npz \
  --outputs projects/finetune/runs/<上一步> --out model/decoders_custom/mydata \
  --task-index 7 --epochs 1

# 4) 验收（留出扰动）
python code/scripts/replicate.py --pseudobulk data/curated/mydata_pb.npz \
  --labels <留出条件> --model model/weights --decoder model/decoders_custom/mydata \
  --samples 5 --out projects/finetune/runs/$(date +%Y%m%d-%H%M)-val
python code/scripts/analyze_vectors.py --run <同上> --pseudobulk data/curated/mydata_pb.npz

# 5) 药物反应预测
python code/scripts/predict_drug.py --control-tsv data/samples/A549_control.tsv \
  --model model/weights --decoder model/decoders/sciplex \
  --drug-name Dexamethasone --concentration "1 uM" --cell-name A549 \
  --cell-line-description "A549 is a lung adenocarcinoma line." \
  --samples 5 --out projects/drug-response/runs/$(date +%Y%m%d-%H%M)-demo
```

Make 封装（参数可覆盖）：`make pb` / `make gen` / `make train-decoder` / `make eval-decoder` / `make predict-drug`。

## 6. 保留策略

- `projects/*/runs/`：保留全部 `summary.json` / `report.md`；`gen/` 超 30 天或 >100 MB 时 `tar.gz` 后移入 `archive/`。
- `logs/`：超 30 天归档（`make archive-logs`）。
- `data/raw/`：只增不删（预算 2 TB）；`data/curated/` 可重建，满了删旧的。
- `model/decoders_custom/`：每个模型带 `train_log.json`（数据版本、超参、验证指标），没日志的不许用。
- `archive/`：按日期建目录，不再修改；`archive/README.md` 记录归档内容与原因。

## 7. 整理记录

- **2026-12-04 分域整理**：顶层改为 `model/ / data/ / code/ / projects/ / docs/`。`weights/` → `model/weights/`，`weights/decoders` → `model/decoders`，`weights/decoders_custom` → `model/decoders_custom`；15 个实验 run → `projects/reproduction/runs/`；`runs/_template` → `projects/_template`；新增 `projects/{reproduction,drug-response,finetune}/` 三个项目目录与 `README.md`；脚本默认路径、`Makefile`、`image/run.sh` 同步改为新路径。
- **2026-12-03 清理**：6 个散落日志移入 `logs/`；归档 7 个失败/空/smoke run；12 个与 `code/scripts/` 重复的旧脚本移入 `archive/2026-12-03-pre-cleanup/code-legacy/`；归档旧 venv、`data/_ops`、两个采样 h5ad（407 MB + 101 MB）；`figures/` 并入 `docs/figures/`；HF 缓存归档。容量 19.5 → 19.0 GB。
