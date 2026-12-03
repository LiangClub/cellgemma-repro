# CellGemma 研发环境 —— 目录规范

> 位置：`/mnt/ssd/genecloud_wushan/liangyu/03.虚拟细胞/00.cellgemma`（容器内挂载为 `/work`）
> 本文件是目录契约：**新文件只能进下面列出的目录**；根目录只放 `README.md`、`Makefile`、`STRUCTURE.md`、`PREREGISTRATION.md`。

## 1. 顶层布局

```
00.cellgemma/
├── README.md              项目说明与快速开始
├── STRUCTURE.md           本文件（目录契约）
├── Makefile               所有常用命令（make help）
├── PREREGISTRATION.md     预注册的验收判据（改动要记修订）
├── code/                  全部代码（唯一来源）
│   ├── cellgemma_qa/      包：decoder / prompt / metrics / replication
│   ├── scripts/           可执行脚本（训练、复现、预测、分析）
│   │   ├── experiments/   一次性探针（G1/G2 时期）
│   │   └── dev/           临时小脚本（不带入文档）
│   ├── tests/             单元与回归测试
│   └── figures/           出图脚本
├── docs/                  文档（编号见 §4）
│   ├── figures/           论文图产物（png/pdf/svg）
│   └── history/           早期中文编号文档（只读）
├── data/
│   ├── raw/               原始下载（h5ad 等），只读
│   │   └── scperturb/
│   ├── curated/           由 raw 生成的 npz（pseudobulk / 子集）
│   ├── samples/           小样本、词表、示例输入
│   └── annotations.json   STRING / mygene 缓存
├── weights/
│   ├── model-*.safetensors 主模型（15 GB）
│   ├── decoders/          官方 13 个 decoder（只读）
│   └── decoders_custom/   自己训的 decoder（训练产物落这里）
├── runs/                  每次实验一个目录（见 §3）
├── logs/                  后台任务日志（nohup 输出）
├── deliverables/          对外交付物（报告、图表、表格）
└── archive/               归档（旧版本、失败实验、清理物）
```

## 2. 各目录规则

| 目录 | 允许放 | 禁止放 |
|---|---|---|
| `code/` | `.py`、`requirements.txt`、`README.md` | 数据、权重、运行产物 |
| `data/raw/` | 下载的原始文件，**只读** | 手改的文件 |
| `data/curated/` | 由脚本从 raw 生成的 `.npz` | 临时文件 |
| `weights/` | 模型与 decoder（大文件） | 代码、脚本 |
| `runs/` | 单次实验的 `summary.json` / `report.md` / `gen/` | 跨实验共享的数据 |
| `logs/` | `nohup` 日志、构建日志 | 实验产物 |
| `deliverables/` | 给客户/评审的定稿 | 未验证的中间结果 |
| `archive/` | 只读归档，带日期目录 | 还要继续用的东西 |

## 3. run 目录约定

名字：`<YYYYmmdd-HHMM>-<阶段>-<数据集>`，例如 `20261203-1800-paper-k562`。
每个 run 至少包含：

```
cmd.txt          完整命令行（可直接复跑）
env.json         git sha、镜像 tag、显存、随机种子
summary.json     指标汇总
report.md        结论（人写）
gen/             模型原始输出（大，>30 天可压缩归档）
```

`runs/_template/` 是空模板；`make new-run NAME=...` 会复制它。

## 4. 文档编号

| 段 | 用途 | 当前文件 |
|---|---|---|
| 00 | 总览/决策 | `00-当前进展与待拍板事项.md` |
| 01–09 | 契约、先行工作、复现矩阵 | `01-input-contract` … `09-first-replication` |
| 10–19 | 实验与协议 | `10-experiments-log`、`11-gate-status`、`13-paper-protocol`、`14-drug-response` |
| 20–29 | 产品与竞品 | `20-…适配方案`、`21-…核查`、`22-竞品` |
| 30–39 | 规范 | `30-目录规范` |
| `history/` | 早期中文编号（01/02/10），只读 | `01-CellGemma调研报告`、`02-CellGemma测试方案`、`10-G1-冒烟报告` |

新增文档：先在 `docs/README.md` 的索引表登记，再写文件；**同一编号不得两份**——早期中文编号一律进 `history/`。

## 5. 微调与分析：最短路径

```bash
# 0) 进入容器
make shell

# 1) 建 pseudobulk（自有数据）
python code/scripts/build_pseudobulk.py --h5ad data/raw/mydata.h5ad \
  --control-cells 360 --k 3 --depth 12441 --out data/curated/mydata_pb.npz

# 2) 生成基因列表（每个条件 5–10 条）
python code/scripts/paper_repro.py --pseudobulk data/curated/mydata_pb.npz \
  --auto-targets 50 --samples 5 --out runs/$(date +%Y%m%d-%H%M)-gen-mydata

# 3) 训 decoder（2.5k 参数，1 epoch）
python code/scripts/train_decoder.py --pseudobulk data/curated/mydata_pb.npz \
  --outputs runs/$(date +%Y%m%d-%H%M)-gen-mydata \
  --out weights/decoders_custom/mydata --task-index 7 --epochs 1

# 4) 验收（留出扰动）
python code/scripts/replicate.py --pseudobulk data/curated/mydata_pb.npz \
  --labels <留出条件> --decoder weights/decoders_custom/mydata \
  --samples 5 --out runs/$(date +%Y%m%d-%H%M)-val-mydata
python code/scripts/analyze_vectors.py --run runs/$(date +%Y%m%d-%H%M)-val-mydata \
  --pseudobulk data/curated/mydata_pb.npz

# 5) 药物反应预测
python code/scripts/predict_drug.py --control-tsv data/samples/A549_control.tsv \
  --decoder weights/decoders/sciplex --drug-name Dexamethasone --concentration "1 uM" \
  --cell-name A549 --cell-line-description "A549 is a lung adenocarcinoma line." \
  --samples 5 --out runs/$(date +%Y%m%d-%H%M)-drug-demo
```

## 6. 保留策略

- `runs/`：保留全部 `summary.json` / `report.md`；`gen/` 超过 30 天或 >100 MB 时 `tar.gz` 后移入 `archive/`。
- `logs/`：超过 30 天压缩归档。
- `data/raw/`：只增不删（磁盘预算 2 TB）；`data/curated/` 可重建，满了就删旧的。
- `archive/`：按日期建目录，不再修改；`archive/README.md` 记录每次归档了什么、为什么。

## 7. 清理记录

- **2026-12-03 整理**：清掉根目录遗留在 `runs/` 的 6 个日志（移入 `logs/`）；归档 7 个失败/空/smoke run；把 `code/` 根目录 12 个与 `code/scripts/` 重复的旧脚本移入 `archive/2026-12-03-pre-cleanup/code-legacy/`；归档 `data/env`（旧 venv）、`data/_ops`、两个采样 h5ad（407 MB + 101 MB）；`figures/` 合并进 `docs/figures/`；HF 缓存 `cache/` 归档；新增 `weights/decoders_custom/` 与 `deliverables/`。
- **容量**：整理前 19.5 GB → 整理后 19.0 GB（归档占 490 MB，可随时删）。
