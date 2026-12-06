# CellGemma 复现与微调工作区

> 唯一入口文档。**目录结构、每层的职责、常用命令、命名与保留规则，都在这一份里**（原先的 `STRUCTURE.md` 已合并进来并删除）。
> 目标模型：[`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b)（DeepMind，2026-12-01，7.73B，bf16）
> 宿主：`10.0.22.212`，路径 `/mnt/ssd/genecloud_wushan/liangyu/03.虚拟细胞/00.cellgemma`，容器内挂载为 `/work`
> 镜像：`172.16.50.43/liangyu/cellgemma:latest`（自建，torch 2.6.0+cu124 / transformers 5.25 / peft）

---

## 一、目录结构

```
00.cellgemma/
├── README.md                  ← 本文件（结构 + 结论 + 命令）
├── Makefile                   ← 统一入口，先 `make help`
├── .github/workflows/ci.yml   ← CPU 自检 CI（无 GPU）
│
├── datasets/          5K    通用数据清单（_template*.json），换数据方向只改这里\n├── code/                      ← 所有代码（唯一代码根）
│   ├── cellgemma_qa/          ← 可 import 的库
│   │   ├── decoder.py         ← Stage-2 MLP 复原（含 sign clamp / M.9 边界）
│   │   ├── prompt.py          ← 5 种 prompt regime
│   │   ├── metrics.py         ← PearsonΔ / NR / bootstrap / verdict
│   │   ├── safetensors_io.py  ← 无 torch 读写 safetensors
│   │   └── replication/       ← 数据集、pseudobulk、runner、splits
│   ├── scripts/               ← 可执行脚本（推理 / 评测 / 训练 / 数据处理）
│   │   └── experiments/       ← 一次性实验脚本（不保证可复用）
│   ├── tests/                 ← 单测（纯 CPU，`make test`）
│   └── figures/               ← 绘图脚本（输出到 docs/figures/）
│
├── model/                     ← 模型资产（15 GB，**.gitignore**，不入库）
│   ├── weights/               ← CellGemma 主权重（51 文件 / 15.6 GB）
│   ├── decoders/              ← 官方 13 个 ExpressionDecoder
│   └── decoders_custom/       ← 自训 decoder（按 <数据集>_<配置> 命名）
│
├── data/                      ← 数据（3.6 GB）
│   ├── raw/                   ← 原始 h5ad（scPerturb / 自有）
│   ├── curated/               ← 规范化产物（pseudobulk / 子集 npz）
│   ├── samples/               ← 小样例（<10 MB，可入库）
│   └── annotations.json       ← STRING / mygene 缓存
│
├── projects/                  ← 项目工作区（每个项目一个目录）
│   ├── _template/             ← 新 run 的模板（`make new-run`）
│   ├── reproduction/          ← 论文复现
│   │   └── runs/<时间戳>-<短名>/   ← 每次运行一个目录
│   ├── drug-response/         ← 药物反应预测（predict_drug）
│   └── finetune/              ← 微调实验（LoRA / decoder）
│
├── docs/                      ← 文档（编号 00–19，按主题分）
│   ├── figures/               ← 所有图（唯一图目录）
│   └── history/               ← 历史文档（只读）
│
├── image/                     ← 容器镜像（Dockerfile / requirements / run.sh）
└── logs/                      ← 构建与长跑日志（只读，按 <时间戳>-<名字>.log）
```

**一句话原则**：代码在 `code/`、资产在 `model/` 与 `data/`、产出在 `projects/*/runs/`、文档在 `docs/`。
根目录只放这 9 项，**不再新增根级目录**；新实验一律进 `projects/`。

---

## 二、各目录允许 / 禁止

| 目录 | 允许 | 禁止 |
|---|---|---|
| `code/` | 库、脚本、测试、绘图 | 权重、数据、run 产物 |
| `model/` | 权重、decoder、tokenizer 副本 | 任何代码、任何 run 产物 |
| `data/` | 原始 / 规范化 / 样例数据 | 训练日志、图、报告 |
| `projects/*/runs/` | 一次运行的全部产物（含日志、图、metrics） | 跨 run 复用的代码（应提到 `code/`） |
| `docs/` | Markdown 文档 + `figures/` | 大文件二进制、临时文件 |
| `image/` | Dockerfile、依赖清单、启停脚本 | 数据集、模型权重 |
| `logs/` | 构建日志、长跑 nohup 日志 | 代码、结果文件 |

---

## 三、run 目录规范

```
projects/<project>/runs/<YYYYmmdd-HHMM>-<short-name>/
├── args.json          ← 完整参数（可复跑）
├── command.txt        ← 实际执行命令
├── run.log            ← stdout/stderr
├── summary.json       ← 汇总指标（每 setting 一行 + 均值）
├── results.jsonl      ← 逐 setting 明细
├── gen/               ← 生成文本（每 setting × 每样本一个 .txt）
├── metrics/           ← 重打分 / 诊断产物（*.json）
└── report.md          ← 该 run 的结论（必须写，否则视为未完成）
```

命名：`<YYYYmmdd-HHMM>-<短名>`，短名用连字符、全小写，例如 `20261203-1630-paper-norman`。
**一次 run 只回答一个问题**；跨 run 的结论写进 `docs/`，不写进 run 目录。

---

## 四、文档编号

| 段 | 用途 | 现有 |
|---|---|---|
| 00–09 | 项目主线（调研、测试方案、复现） | 00 01 02 09 10 13 14 |
| 10–19 | 方法与生态（生态、微调、先验工作） | 15 16 17 18 19 |
| 20–29 | 契约与适配（输入契约、decoder、产品适配） | 20 21 22 |
| 30–39 | 规范与运维（本文件替代 30） | — |
| `PREREGISTRATION.md` | 预注册（改动必须留痕 + sha256） | 有 |

新增文档：`docs/<两位编号>-<kebab-case>.md`，并在 `docs/README.md`（若有）登记。

---

## 五、常用命令

```bash
make help                 # 所有目标
make test                 # CPU 自检（decoder / prompt / replication / semantics）
make tree                 # 打印当前目录树（两层）
make new-run NAME=x       # 在 projects/reproduction/runs 下建模板
make pb H5AD=... LABELS=...  # 构建 pseudobulk
make gen PB=... RUN=...   # 生成
make train-decoder PB=... GEN=... OUT=...
make predict-drug CTRL=... DRUG=... CONC=... DEC=...
```

容器内执行（所有实验必须在容器里跑）：

```bash
docker exec cellgemma bash -lc 'cd /work && export USE_HUB_KERNELS=NO && <command>'
```

`USE_HUB_KERNELS=NO` 是必需的：transformers 5.25 默认从 `kernels-community` 拉 kernel 并校验发布者信任，国内网络会直接失败。

---

## 六、镜像与容器

| 项 | 值 |
|---|---|
| 镜像 | `172.16.50.43/liangyu/cellgemma:latest`（私有 registry，172.16.50.43） |
| 构建 | `bash image/build.sh`（基于 `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`） |
| 启动 | `bash image/run.sh`（自动 --gpus all、挂载 `$PWD:/work`、命名 `cellgemma`） |
| 依赖锁 | `image/requirements.txt` |

拉取（其他机器）：`docker pull 172.16.50.43/liangyu/cellgemma:latest`

---

## 七、保留策略

- `model/`、`data/raw/`：长期保留，不入 git。
- `projects/*/runs/`：保留最近 20 个 + 所有被 `docs/` 引用的；其余归档到 `projects/<project>/archive/`。
- `logs/`：滚动保留 30 天。
- `docs/history/`：只读，不再修改。

---

## 八、六条已钉死的结论（详见 `docs/`）

| # | 结论 | 文档 |
|---|---|---|
| 1 | 基因是单 token（18,238/18,238） | 21 |
| 2 | `tokens ≈ 231 + 4n`，16K ≈ 4,036 基因，Source 1,000 硬闸门 | 21 |
| 3 | 官方 decoder 有双 BatchNorm bug（修复后与官方差 3.3e-07） | 21 |
| 4 | 吞吐：单细胞 14–16 tok/s，batch 8 达 72 tok/s | 10 |
| 5 | 输出契约是瓶颈：靶基因能排到但符号不可信 | 10、13 |
| 6 | 论文幅度优势未复现：Norman 上 r 0.19 vs 基线 0.38；K562 上 +0.009 | 13 |

**当前判定**：契约层（G0/G1）通过；论文基准层（G3）未通过——模型对 mean-shift 先验只有 +0.01~+0.02 的边际增益，且生成的基因列表缺乏靶基因特异性（真实 r 0.249 vs 打乱 0.278）。下一步是「decoder 校准 + 2,000 条件 LoRA + 打乱审计」。

---

## 九、队列项目：zuominglei 图谱（疗效预测 + 微调）

自有单细胞图谱（ll_cluster.qs，含 Anno/celltype/Group/PEffect2/P_num，用药「化疗 + 替雷利珠单抗」）
走独立管线，脚本在 code/scripts/pipeline/，设计与命令见 [docs/26-cohort-pipeline.md](docs/26-cohort-pipeline.md)：

`
all_cluster.qs
  ├─ qs_inspect.R    结构 / 列基数 / 交叉表（scop 镜像，R 4.5.2 + qs + Seurat）
  ├─ qs_export.R     pseudobulk（patient x Group x celltype）+ 配对 delta，--auto-pair 认前后
  ├─ cohort.py build         -> PerturbationDataset .npz
  ├─ cohort.py gen           -> CellGemma 生成 +GENE/-GENE 列表（cellline regime）
  ├─ cohort.py features      -> 多 decoder 解码 + 响应签名打分（9 组）
  ├─ cohort.py efficacy      -> StratifiedGroupKFold(按病人) + 逻辑回归 AUROC
  └─ figures/make_cohort_figures.py -> AUROC / 签名热图 / 模型-先验一致性 / 微调前后 NR
`

微调遵循「先证伪」：配对病人少于 10 例时**只训 decoder**（2,619 个参数），按病人留一；
LoRA 仅在样本足够且第 0 步闸门（
_real - r_shuffled >= +0.05）通过后才启用。

复现图表（论文协议，212 上生成）：docs/figures/fig2_benchmark.{png,pdf}、
docs/figures/fig3_scatter.{png,pdf}；队列图表由 make_cohort_figures.py 产出到
projects/drug-response/figures/。

## English summary

A reproducible workspace for `google/cellgemma-e4b`: contract checks (tokenizer, length, decoder), throughput benchmarks, paper-protocol replication on Norman/K562, and a fine-tuning harness (decoder retraining + LoRA). Key finding: the model's signed gene lists carry real signal (sign accuracy 0.95) but the Stage-2 decoder cannot turn that into amplitude-level accuracy, and the list is not target-specific under a shuffled-target audit.

## 十一、zuominglei 队列结果（2026-12-06）

数据：42 病人 / 88 样本 / 502,208 细胞；有疗效标签且前后配对 17 人（13 MPR / 4 non-MPR）。

| 任务 | 结果 |
|---|---|
| 现成 decoder 预测治疗前后变化 | r_model −0.01 ~ −0.03（先验 0.04–0.10）；符号 ~0.58 |
| 微调 decoder（病人留出 4 人） | r_model −0.021，无增益 |
| 疗效预测：13 个 decoder 特征 | AUROC 0.534 |
| 疗效预测：生成列表统计 | ≤0.48 |
| **疗效预测：治疗前表达签名 + logreg** | **AUROC 0.692**（cytolytic/proliferation 单变量 0.77） |

结论：CellGemma 在本队列不提供疗效信号；有信号的是治疗前微环境表达。

**可部署基线**（docs/28-efficacy-baseline.md）：14 组签名 + 5 个分区占比 → logreg，10 次重复×4 折病人级 CV **AUROC 0.692 ± 0.082**，bootstrap 95% CI [0.40, 1.00]，Brier 0.189。任何新方法都要先超过它。

详见 docs/27-cohort-results.md，图 docs/figures/fig_cohort_efficacy.png。
