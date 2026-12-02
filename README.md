# CellGemma 复现与核验（google/cellgemma-e4b）

[English summary below](#english) · 目标模型：[`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b)（DeepMind，2026-12-01 发布，7.73B 参数 BF16）
作者：LiangClub ｜ 状态：G0–G2 完成，G3（论文基准复现）进行中

---

## 这个仓库要解决什么问题

CellGemma 发布一天内就出现了十几个人仓库，但几乎全是**运行时/工具/单次虚拟筛选**。真正意义上「按论文口径独立跑一遍基准、并把工程契约钉死」的复现，公开仓库里**一个都没有**（盘点见 [`docs/05-prior-art.md`](docs/05-prior-art.md)）。

本仓库补的是这一块：**不是**复述论文数字，而是回答「要用它做产品，哪些数字可以信、哪些不能信」。

## 六条已经钉死的结论

| # | 结论 | 证据 | 影响 |
|---|---|---|---|
| 1 | **基因是单 token**：词表里 18,238 个蛋白编码基因全部一 token，且输出 gene token 就是裸符号（无 `+`/`-` 前缀） | `docs/21` 契约核查；tahoe 19,720 同 | 可以按 token 精确定位输出，无需子串匹配 |
| 2 | **长度契约**：`tokens ≈ 231 + 4·n`（n = Source 基因数），16K ≈ 4,036 基因；Source 有 **1,000 硬闸门**，传 8,000 也只吃 4,231 token | 同上，实测 4,110 token 对 1,000 基因 | 「全转录组预测」不能对外讲 |
| 3 | **decoder 官方实现有双 BatchNorm**：`bn0` 与 `mlp.0` 是同一个 BN（`num_batches_tracked` 均 23,489，五张量逐元素相同），原实现过了两次，把 rank/N 压到 1e-5 量级 | 13 个数据集 state_dict 全一致；修复后与官方差 **3.3e-07** | 不修，δ 与基因几乎无关（跨细胞 PearsonΔ **−0.96 → +0.30**） |
| 4 | **吞吐**：单细胞 922 token / 65 s（14–16 tok/s），峰值 15.9 GiB；4 并发 58.6 tok/s，8K 档掉到 28 tok/s | `docs/03` | 1×3090 够用；提吞吐靠 batch，不靠量化 |
| 5 | **输出契约是瓶颈，不是预算**：靶基因 BCL2L11 在 6K/8K 档能排出（rank 2,225），但**符号反了**（应 `−`，给 `+`）；4K 档 0/3 | `docs/04`，`runs/20261202-1522-g2-length/` | 卖排序必须配符号校验；下一步是「先验注入 + 定向解码」 |
| 6 | **在 Norman K562 CRISPRa 上没赢 mean-shift**：12 个靶基因、M=3、复孔上界 0.50–0.97 时，模型 PearsonΔ 均值 **+0.189** vs 基线 **+0.379**（10/12 setting 输） | [`docs/09-first-replication.md`](docs/09-first-replication.md)，`runs/20261202-1740-g3-norman-deep/` | 「32/32 全胜」不可外推；验收判据应改成配对差 CI，而不是 NR |

## 首轮复现结果（2026-12-02）

数据：scPerturb `NormanWeissman2019_filtered`（111,445 × 33,694，control 11,855）；
子集 7,800 细胞（3,000 control + 12 扰动 × 400），bfloat16、单卡 RTX 3090。

| 指标 | 值 |
|---|---|
| mean PearsonΔ（模型） | **+0.189** |
| mean PearsonΔ（mean-shift 基线） | **+0.379** |
| mean NR | **−1.10**（NOT SHOWN） |
| 靶基因符号正确 | 5/12 |
| 赢基线的 setting | 1–3/12（随口径） |
| 总耗时 | 854 s（含加载 160 s） |
| 批生成吞吐 | batch 1 = 6.5 tok/s → batch 8 = **72.2 tok/s**，wall-clock 缩短 3.6× |

四组配置都试过（同一批 12 个靶基因）：

| 配置 | control | M | 解码 | mean_r | 基线 | mean_NR |
|---|---:|---:|---|---:|---:|---:|
| 首轮 | 500 | 3 | standard | +0.167 | +0.412 | −3.00 |
| 深版 | 3,000 | 3 | standard | +0.189 | +0.379 | −1.10 |
| M=10 | 3,000 | 10 | standard | +0.230 | +0.379 | −0.91 |
| 残差 | 3,000 | 5 | residual | +0.202 | +0.379 | −0.99 |

DEG 子集口径（top-100）能把模型 r 从 0.189 抬到 0.338，但同口径基线也涨到 0.524 ——
**差距不随数据量、采样数、解码先验消失**。完整实验日志见 [`docs/10-experiments-log.md`](docs/10-experiments-log.md)。

## 快速开始

```bash
# 1) 取权重（51 文件 / 14.53 GB，默认走 hf-mirror）
python code/scripts/fetch_weights.py list
python code/scripts/fetch_weights.py download --include "*.safetensors" --include "*.json"
python code/scripts/fetch_weights.py verify

# 2) 起容器（torch 2.6.0+cu124 / transformers 5.25）
docker build -t cellgemma:repro -f Dockerfile .
docker run -d --gpus all --name cellgemma -v $PWD:/work cellgemma:repro sleep infinity

# 3) 自检（纯 numpy，几秒）
docker exec cellgemma bash -lc "cd /work && python -m cellgemma_qa.selftest \
  && python -m cellgemma_qa.decoder && python -m cellgemma_qa.prompt \
  && python code/tests/test_decoder_semantics.py"

# 4) 单细胞冒烟
docker exec cellgemma bash -lc "cd /work && python code/scripts/infer.py \
  --model /work/weights --decoder /work/weights/decoders/k562 \
  --genes-file data/samples/k562_source_top1000.tsv --gene BCL2L11 \
  --cell-name K562 --out runs/smoke"

# 5) 吞吐与截断
docker exec cellgemma bash -lc "cd /work && python code/scripts/bench.py --model /work/weights --samples 4"
```

> 必须 `torch_dtype=bfloat16`（fp16 会 NaN），必须 `USE_HUB_KERNELS=NO`（transformers 5.25 会去拉 `kernels-community/activation` 并校验发布者信任，国内必失败）。

## 实测结果

### G1 冒烟 / 吞吐（RTX 3090 24GB）

| 项 | 值 |
|---|---|
| 加载 | 14.1 s，14.4 GiB |
| 单样本 | 922 token / 65.2 s = 14–16 tok/s |
| 峰值显存 | 15,892 MiB（66%） |
| 4 并发 | 58.6 tok/s（每细胞 8.7–33.3 s） |
| 强制 8192×4 | 32,768 token / 555.7 s，唯一率 0.892，长尾重复 0.142 |
| 自然收尾 | 约 922 token（≈460 条 = 230 对 `+A −B`） |

### G2b 输出长度扫描（K562，敲低 BCL2L11，V0 prompt，每档 3 条）

| 预算 | 靶基因命中 | rank | 符号（应为 −） | 长尾重复 | 撞顶 | tok/s |
|---|---|---|---|---|---|---|
| 4,096 | 0/3 | — | — | 2.1% | 2/3 | 42.0 |
| 6,144 | 1/3 | 2,225 | **+（错）** | 5.3% | 0/3 | 44.7 |
| 8,192 | 1/3 | 2,225 | **+（错）** | 10.0% | 0/3 | 28.0 |

**读法**：加预算买不到正确性。模型会把靶基因排出来，但排在第 2,225 位、方向还反了 —— 这意味着「排序」这个卖点必须自带符号校验，否则等于卖噪声。

## 仓库结构

```
code/
  cellgemma_qa/        # 契约、解码、指标（纯 numpy 部分可离线跑）
    prompt.py          #   5 种 regime 的 prompt 构造 + 契约检查
    decoder.py         #   ExpressionDecoder 前向（已修双 BN）、边界公式、覆盖语义
    metrics.py         #   NR / PearsonΔ / deg_r2 / overlap@N / bootstrap
    output_qa.py       #   输出质量：重复率、合法率、靶基因召回、符号一致性
    safetensors_io.py  #   不依赖 torch 的 safetensors 读写（含 BF16）
    selftest.py        #   合成数据自测
  scripts/
    infer.py           # G1 冒烟推理（bf16 强制、M 采样）
    bench.py           # 吞吐 / 显存 / 截断矩阵
    fetch_weights.py   # hf-mirror 下载 + sha256 校验 + 断点续传
  tests/
    test_decoder_semantics.py   # 8 条语义断言
data/samples/          # K562 Source top-1000、先验表
docs/                  # 01 输入契约 / 02 decoder 语义 / 03 吞吐 / 04 输出契约 / 05 先行工作
runs/                  # 实测产物（metrics.json、report.md、原始输出）
```

## 我们**没有**复现的部分（明确边界）

- 论文 32 个 held-out setting 的 Normalized Recovery 全表（需要 Tahoe-100M / L1000 / SciPlex / Norman 全量预处理，约 10 亿细胞级）。
- 13 个官方 decoder 的训练与交叉验证（我们只做了**解码语义核验**与 1 个 decoder 的实跑）。
- 前瞻验证（GPNMB 甲状腺癌 19,880 敲低 × 15,000 化合物）—— 那是论文的湿实验闭环，不在算力范围内。

这些是 G3 的目标，进度写在 [`FINDINGS.md`](FINDINGS.md)。

## 许可与合规

- 本仓库代码：Apache-2.0。
- 模型权重：`google/cellgemma-e4b`，Apache-2.0，但 DeepMind 的使用条款限定**研究用途**；本仓库不提供权重，只提供下载脚本。
- **不是医疗器械，不用于临床诊断。** 所有输出都是研究假设。

---

<a id="english"></a>
## English

An independent reproduction and **contract verification** of `google/cellgemma-e4b`. Instead of restating the paper's benchmark numbers, this repo pins down what you can and cannot trust when you build on the model:

1. **Every protein-coding gene is one token** (18,238/18,238), emitted as a bare symbol.
2. **Length contract**: `tokens ≈ 231 + 4·n`; 16K context ≈ 4,036 genes; the prompt hard-caps Source at 1,000 genes.
3. **The reference `ExpressionDecoder` applies the same BatchNorm twice** (`bn0` == `mlp.0`), squashing rank/count features to ~1e-5 and making δ nearly gene-independent. Removing the duplicate restores agreement with the official forward pass to 3.3e-07 and lifts cross-cell PearsonΔ from **−0.96 to +0.30**.
4. **Throughput on one RTX 3090**: 14–16 tok/s single stream (922 tok / 65 s, 15.9 GiB peak), 58.6 tok/s at batch 4. Throughput scales with batching, not quantization.
5. **The bottleneck is the output contract, not the token budget**: the knocked-down gene shows up at rank 2,225 in the 6K/8K budgets — with the **wrong sign**. Longer budgets buy repetition, not correctness.

Not reproduced (yet): the full 32-setting Normalized Recovery benchmark, decoder retraining, and the paper's wet-lab prospective validation.

```bibtex
@misc{cellgemma_repro_2026,
  title  = {CellGemma reproduction and contract verification},
  author = {LiangClub},
  year   = {2026},
  note   = {Independent reproduction of google/cellgemma-e4b},
  url    = {https://github.com/LiangClub/cellgemma-repro}
}
```
