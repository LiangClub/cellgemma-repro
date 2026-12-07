# 60 · 校准层：VerifiedMonotoneDecoder 与 Split-Conformal（Norman 实测）

- 日期：2026-12-07
- 范围：仅新增/修改 `code/cellgemma_qa/decoder_monotone.py`、`code/scripts/pipeline/conformal_calibrate.py`、`code/tests/test_monotone_conformal.py`、本文件；未改动 pipeline 其它文件。
- 执行环境：212 服务器 `cellgemma` 容器（`/work` 挂载），Python 3.11.11 / numpy 2.2.2 / scipy 1.17.1 / scikit-learn 1.9.1，纯 CPU。
- 原则：所有数字来自容器内实际运行；统计口径在正文中写明，未跑通/不可行的设置如实标注。

## 0. 结论（TL;DR）

1. **符号安全成立**：`sign_floor="zero"` / `"flip"` 在 10 个 target × 2 个 sample 上，命中基因的 delta 反转数全部为 **0**（逐 sample 检查）。原始 decoder 与仅做 PAVA 的版本每个 target 有 694–1344 个命中基因符号与列表相反（约占命中基因一半），说明 decoder 输出存在系统性反号，`sign_floor` 不是锦上添花而是必需项。
2. **真实收益（10 target 均值，delta 口径）**：raw `r_deg=-0.148`、sign_acc(hits)=0.345；monotone `-0.024 / 0.397`；`sign_floor=zero` `+0.227 / 0.363`；`sign_floor=flip` `+0.327 / 0.885`。flip 的排序相关与符号一致率同时最好；zero 在表达式口径下 r 更高（见 §4.2）。
3. **复现口径已对齐**：以 `task_index=0, rank_scope="all"`、两个 sample 的 delta 取平均，raw 与 run 内 `pred_delta` 逐元素一致（max|diff| ≤ 1.2e-7）；raw 的表达式口径 r 与 run 的 `summary.json` 完全吻合（DEG 0.0231 / all -0.0193），证明对比链路没有跑偏。
4. **Conformal**：LOO、α=0.1 时 **pooled/全基因覆盖率 94.5%（名义 90%，达标）**，平均区间宽度 0.1501、按基因中位宽度 0.0090；但把评估限制在 DEG 条目上只有 **75.8%**（未达 90%），按基因的 DEG 覆盖均值 90.2%（10 折粒度下即 0.9）。原因见 §4.5，不能只看 pooled 数字。
5. α=0.05（LOO）与 KFold-5、α=0.1 在 n=10 条件下**统计上不可行**（需要的分位点 k>n_cal），实现按设计输出 `inf` 宽度并在表中标注，不是 bug，也未伪造覆盖率。

## 1. 交付物

| 文件 | 内容 | sha256 |
|---|---|---|
| `code/cellgemma_qa/decoder_monotone.py` | `VerifiedMonotoneDecoder`：PAVA 单调投影 + `sign_floor` 符号修正 | `8a47ffc7…29f13f` |
| `code/scripts/pipeline/conformal_calibrate.py` | split-conformal（LOO/KFold、可选 Mondrian）、覆盖率/宽度/曲线 | `2241c514…7753d` |
| `code/tests/test_monotone_conformal.py` | 合成数据单测 20 个，CPU 可跑 | `00b239c6…54d44e` |

本地 `D:\虚拟细胞\repro-repo` 与容器 `/work` 内三个文件 sha256 一致。

## 2. 方法

### 2.1 VerifiedMonotoneDecoder

对 `Decoder.reconstruct` 返回的 `delta` 做后处理，不改变其形状与 `y_pred = x_base + delta` 语义：

1. 按与 `Decoder` 完全一致的语义重建命中列表：重复基因后出现者覆盖先出现者，`ordered` 保留首次出现顺序（即 rank 顺序）。
2. 按列表符号把命中基因分成 `+` / `-` 两组；组内按 rank 对 `|delta|` 做保序回归（PAVA，L2 最优、只合并相邻违反单调的块）。
   - 默认 `direction="decreasing"`：同符号内 rank 越大 `|delta|` 越小（rank 1 最强）；`"increasing"` 可切换。
   - 两个符号组方向一致，均按各自 rank 1..n 单调，因此不会因符号不同而翻转序关系。
3. `sign_floor`（默认 `"zero"`）处理与列表符号相反的 delta：
   - `"zero"`：判为不可信，从 PAVA 中剔除并最终置 0；
   - `"flip"`：保留幅值，按列表符号反向修正；
   - `"none"`/`False`：不修正（消融用，允许反转）。
4. 最后用**列表符号**写回，并断言 `delta * sign >= -1e-7`，从实现层面保证不反转。
5. 可选 `min_magnitude`：把投影到 0 的保留基因抬到下限，避免整组被压成 0（默认关闭）。

注意：`zero` 置 0 的基因不参与投影，0 会打断全序列的序关系，所以「单调」保证的是**保留基因按 rank 的子序列**；这是符号安全优先的刻意取舍，已写入类文档。`return_diagnostics=True` 会附带 `{n_hits, n_sign_wrong, n_changed}`。

### 2.2 split-conformal

- 非一致性分数 `s = |true - pred|`（逐元素、逐基因）。
- 有限样本分位点：`k = ceil((n_cal+1)(1-alpha))`，`q = 第 k 小的校准分数`；`k > n_cal` 时 `q = +inf`（诚实反映样本不足）。区间为 `pred ± q`，宽度 `2q`。
- 切分：`--split loo`（留一条件，主结果）或 `kfold`；LOO 下每个被留出条件都用其余 n-1 个条件校准，再在该条件上评估，避免「用自己校准自己」。
- Mondrian：`--strata-key` 从每个 `vectors_*.npz` 读一个标量标签（如细胞类型），按「层 × 基因」分别取分位点；某层校准样本 <2 时回退全局分位点。Norman 只有 K562 单一细胞系、无分层标签，**Mondrian 只在合成单测中验证**。
- 输出：`coverage_pooled`（所有 条件×基因 条目）、`mean/min/p10/p90 per-gene coverage`、`mean/median width`、`frac_infinite_width`、`gap_to_nominal`，以及 α 曲线；可选 per-gene CSV。

## 3. 环境与命令

本地通过 `D:\虚拟细胞\tools\box_ssh.py` 上传，容器内执行：

```python
import sys; sys.path.insert(0, r"D:\虚拟细胞\tools")
import box_ssh
ROOT = "/mnt/ssd/genecloud_wushan/liangyu/03.虚拟细胞/00.cellgemma"
for f in ("code/cellgemma_qa/decoder_monotone.py",
          "code/scripts/pipeline/conformal_calibrate.py",
          "code/tests/test_monotone_conformal.py"):
    box_ssh.upload(r"D:\虚拟细胞\repro-repo" + "\\" + f.replace("/", "\\"), ROOT + "/" + f)
```

单测（容器内，必须通过）：

```bash
docker exec cellgemma bash -lc 'cd /work && python code/tests/test_monotone_conformal.py'
# ...
# 20/20 passed
```

覆盖：PAVA 正确性与幂等、两符号组单调、zero/flip/none 三模式、重复基因 last-wins、increasing、min_magnitude、空/未知基因、非法参数；conformal 的 k 计算、LOO/KFold 切分、覆盖率、Mondrian、小组回退、inf 宽度、曲线、npz 加载。合成数据，无 GPU/无外网依赖。

## 4. Norman 实测

### 4.1 数据与口径

- run：`/work/projects/reproduction/runs/20261203-1630-paper-norman`（10 个 `vectors_<TARGET>.npz`，33694 基因）。
- decoder：`/work/model/decoders/norman`，`task_index=0`、`rank_scope="all"`，`gen_<T>.txt` 的 s0/s1 两个 sample 各跑一次后 delta 取平均。
- 重构核验：raw 平均 delta 与 npz 的 `pred_delta` 逐元素一致（10 个 target 的 `max|diff|` 为 1.49e-8～1.19e-7，Pearson=1.000000）。
- **两个 r 口径**（必须区分，否则会得到互相矛盾的数）：
  - **delta 口径**：`pearson(pred_delta, true_delta)`。本报告主表用它，因为 npz 的 `pred_delta` 严格等于 `Decoder` 的 delta。
  - **expression 口径**：`pred_expr = clip(x_base + delta, 0) - x_ctrl`，与 `true_delta` 相关。这是 run 的 `results.jsonl` / `summary.json` 实际使用的口径。由于该 run 的 `x_base != x_ctrl`（max 差 0.442），两种口径差异很大，不可混用。
- DEG 掩码：`wilcoxon_mask & (|true_delta| > 0)`（沿用 run 存下的 Wilcoxon 掩码，未重算）。
- `sign_acc_hits`：命中基因 ∩ DEG 上 `sign(pred)==sign(true)` 的比例；`sign_acc_DEG`：全部 DEG 条目上的比例。
- 复现一致性：raw 的 expression 口径 `r_deg=+0.0231`、`r_all=-0.0193`，与 `summary.json` 的 `mean_wilcoxon_r=0.0231`、`mean_all_r=-0.0193` 完全一致；说明「decoder + 生成列表 + 平均」链路正确。

### 4.2 总体结果（10 target 均值 ± 标准差）

| 变体 | r_deg (delta) | r_all (delta) | r_deg (expr) | r_all (expr) | sign_acc_hits | sign_acc_DEG | 平均后反转命中数（合计） |
|---|---|---|---|---|---|---|---|
| raw | -0.148 ± 0.146 | -0.180 ± 0.058 | +0.023 ± 0.176 | -0.019 ± 0.077 | 0.345 | 0.051 | 6155 |
| monotone | -0.024 ± 0.207 | -0.028 ± 0.079 | +0.192 ± 0.201 | +0.184 ± 0.090 | 0.397 | 0.057 | 5824 |
| sign_floor_zero | +0.227 ± 0.307 | +0.283 ± 0.126 | +0.582 ± 0.170 | +0.572 ± 0.082 | 0.363 | 0.055 | 10 |
| sign_floor_flip | +0.327 ± 0.237 | +0.435 ± 0.106 | +0.466 ± 0.202 | +0.552 ± 0.099 | 0.885 | 0.129 | 14 |

读法：

- `monotone`（`sign_floor="none"`）只做 PAVA，r 有改善（delta `-0.148→-0.024`，expr `+0.023→+0.192`），sign_acc 0.345→0.397，但**不保证符号**，反转仍有 5824 个。
- `zero` 的 expression r 最高（0.582），因为它把「与列表矛盾」的基因直接置 0，等于弃权，保留的幅值更干净；代价是命中覆盖率下降，`sign_acc_hits` 只有 0.363。
- `flip` 的 delta 口径 r 最高（0.327）、sign_acc_hits 0.885：它不弃权，而是按列表符号纠正，方向一致性最好；expression r 略低于 zero（0.466），因为符号修正改变了幅值结构。
- `sign_acc_DEG` 普遍很低（0.05–0.13），原因是这 10 个 target 的 DEG 真值 delta 只有 25%–51% 为正，而 decoder 原始 delta 只有 3%–14% 为正（系统性偏负）；DEG 是按 `|true|` 选的，符号不是。该指标主要用于说明「DEG 子集上的符号很难」，不宜作为唯一结论。

### 4.3 分 target（delta 口径）

| target | n_DEG | n_hits | raw r_deg | monotone r_deg | zero r_deg | flip r_deg | raw sign_acc | monotone sign_acc | zero sign_acc | flip sign_acc |
|---|---|---|---|---|---|---|---|---|---|---|
| ARID1A | 333 | 940 | -0.076 | -0.207 | -0.074 | -0.049 | 0.345 | 0.416 | 0.295 | 0.840 |
| CEBPA | 186 | 952 | -0.328 | -0.320 | -0.129 | +0.269 | 0.305 | 0.331 | 0.349 | 0.949 |
| HES7 | 446 | 421 | +0.033 | +0.255 | +0.684 | +0.479 | 0.389 | 0.621 | 0.635 | 0.993 |
| HOXA13 | 635 | 948 | -0.179 | +0.108 | +0.521 | +0.693 | 0.255 | 0.339 | 0.352 | 0.987 |
| IKZF3 | 826 | 936 | -0.258 | -0.192 | -0.123 | +0.171 | 0.303 | 0.293 | 0.292 | 0.867 |
| NIT1 | 748 | 946 | -0.201 | -0.178 | +0.181 | +0.271 | 0.344 | 0.352 | 0.208 | 0.692 |
| PRDM1 | 556 | 937 | +0.159 | +0.367 | +0.689 | +0.659 | 0.425 | 0.435 | 0.470 | 0.888 |
| SPI1 | 719 | 937 | -0.135 | +0.035 | +0.376 | +0.497 | 0.356 | 0.359 | 0.286 | 0.901 |
| TP73 | 400 | 693 | -0.323 | -0.023 | -0.022 | +0.028 | 0.340 | 0.405 | 0.442 | 0.962 |
| ZBTB10 | 413 | 941 | -0.168 | -0.085 | +0.162 | +0.256 | 0.385 | 0.422 | 0.306 | 0.773 |

`flip` 在 10/10 个 target 上相对 raw 提升 r_deg，幅度最小的是 ARID1A（-0.076→-0.049，仍为负）；sign_acc 在 10/10 上 ≥0.69，多数 >0.85。ARID1A 同时也是 n_DEG 最小的 target（333），提示该 target 的列表方向与真实效应关系更弱。

### 4.4 符号安全（逐 sample 核验）

对每个 sample 单独重建 delta，统计「命中基因 delta 符号与列表相反」的个数：

| target | s0/s1 列表符号不一致基因数 | raw 反转（s0+s1） | monotone 反转 | zero 反转 | flip 反转 |
|---|---|---|---|---|---|
| ARID1A | 1 | 842 | 842 | 0 | 0 |
| CEBPA | 1 | 1332 | 1332 | 0 | 0 |
| HES7 | 1 | 926 | 926 | 0 | 0 |
| HOXA13 | 1 | 1036 | 1036 | 0 | 0 |
| IKZF3 | 3 | 1119 | 1119 | 0 | 0 |
| NIT1 | 22 | 936 | 936 | 0 | 0 |
| PRDM1 | 1 | 1137 | 1137 | 0 | 0 |
| SPI1 | 1 | 694 | 694 | 0 | 0 |
| TP73 | 2 | 1129 | 1129 | 0 | 0 |
| ZBTB10 | 15 | 1344 | 1344 | 0 | 0 |

- zero / flip 在**每个 sample** 上都是 0 反转，满足硬约束。
- §4.2 表中「平均后反转」zero=10、flip=14，不是实现漏洞：s0 与 s1 的列表对个别基因签号不同（NIT1 22 个、ZBTB10 15 个），平均后无法同时满足两个列表，这些基因在平均 delta 上必然与其中一个列表相反。该现象在原始 decoder 上同样存在，只是被海量反转掩盖。

### 4.5 Conformal 覆盖率与宽度

命令：

```bash
docker exec cellgemma bash -lc 'cd /work && python code/scripts/pipeline/conformal_calibrate.py \
  --run projects/reproduction/runs/20261203-1630-paper-norman \
  --alpha 0.1 --split loo \
  --out /work/_mc/out/conformal_loo_a10.json \
  --csv /work/_mc/out/conformal_loo_a10_per_gene.csv'
```

真实 CLI 输出（LOO，10 条件 × 33694 基因）：

```text
== split-conformal (loo, alpha=0.1, nominal=0.90) ==
conditions=10  genes=33694
coverage: pooled=0.9450  mean/gene=0.9450  min/gene=0.9000  gap=+0.0450
width: mean=0.1501  median=0.0090  inf_frac=0.000

 alpha  nominal  cov_pooled  cov_mean     width
 0.500     0.50      0.7625    0.7625    0.0412
 0.300     0.70      0.8510    0.8510    0.0691
 0.200     0.80      0.8966    0.8966    0.0941
 0.100     0.90      0.9450    0.9450    0.1501
 0.050     0.95      1.0000    1.0000       inf
```

- α=0.1：pooled 0.9450 ≥ 0.90，达标；per-gene 均值同为 0.9450，min 0.9000（LOO 只有 10 个条件，单基因覆盖率粒度是 0.1，min=0.9 是离散下界）。
- 宽度：均值 0.1501，中位数 0.0090；**42.1% 的基因宽度为 0**（这些基因 9 个校准残差全为 0，分位点为 0），它们贡献了 100% 覆盖，把 pooled 覆盖率抬高。
- α=0.05：k=ceil(10×0.95)=10 > n_cal=9，按定义无有限分位点，宽度 `inf`、覆盖率 1.0。这是样本量不足的诚实结果，不是「跑通」。

DEG 子集补充（同一 LOO 结果，只统计 DEG 条目）：

| α | 名义 | pooled 全基因 | pooled DEG 条目 | 宽度均值 全基因 | 宽度均值 DEG | 按基因 DEG 覆盖均值 |
|---|---|---|---|---|---|---|
| 0.1 | 0.90 | 0.9450 | **0.7575** | 0.1501 | 0.6441 | 0.9022 |
| 0.2 | 0.80 | 0.8966 | 0.5616 | 0.0941 | 0.4136 | 0.8036 |

- 全基因 pooled 达标，但 **DEG 条件覆盖只有 75.8%，未达 90%**。两个原因：(a) 52% 的基因真值 delta 恒为 0，残差为 0、宽度为 0，拉高 pooled；(b) DEG 成员是用**真值**按条件选的（只有 10.06% 的基因在任何条件 DEG），被留出的测试条件是否 DEG 与校准集不独立，破坏可交换性，条件覆盖没有有限样本保证。
- 按基因的 DEG 覆盖均值 0.9022 ≈ 0.9，但这也是「每基因 10 个条件里覆盖 9 个」的离散结果，不能理解为连续 90% 保证。
- 结论：**名义 90% 在 pooled/全基因口径达到（94.5%），在 DEG 条目口径未达到（75.8%）**；报告时必须同时给两个口径，不能只报 pooled。

### 4.6 覆盖率-宽度曲线

见 §4.5 表：α 从 0.5 收紧到 0.1，覆盖率 0.7625→0.9450、宽度 0.0412→0.1501，曲线单调、无交叉；α=0.05 因 k>n 进入 inf。该曲线可直接用于「给定可接受宽度选 α」：例如要求宽度 ≤0.1，则 α≈0.2（覆盖 0.897、宽度 0.094）。

## 5. 结论

1. `VerifiedMonotoneDecoder` 的硬约束（命中基因符号不反转、形状与原始 decoder 一致）在 10×2 个真实样本上成立；`sign_floor` 是必要组件，PAVA 单独不够。
2. 若下游依赖**方向/排序**（如 sign_acc、通路方向），推荐 `sign_floor="flip"`：delta r 0.327、sign_acc_hits 0.885，均为四者最佳；若下游只做**表达量相关**且允许弃权，`sign_floor="zero"` 的 expression r 最高（0.582），但命中覆盖率下降。
3. `monotone`（不修符号）可作为消融/低风险版本：r 与 sign_acc 均小幅提升，但不解决系统性反号。
4. Split-conformal 在 LOO、α=0.1 下 pooled 覆盖 94.5%，达到名义 90%；但 DEG 条件覆盖 75.8%，说明当前 10 个条件下的校准只能提供边际保证，不能承诺「DEG 上也 90%」。
5. n=10 下 α=0.05 与 KFold-5/α=0.1 不可行是统计事实，已按 `inf` 与明确标注处理；要让高名义覆盖率与 DEG 条件覆盖同时可检验，需要更多条件（≥20）或按层（细胞类型/扰动类别）分层校准。

## 6. 局限与风险

- **数据规模**：仅 Norman 10 个扰动、K562 单一细胞系、一个 decoder；结论不能外推到 other cell lines / other decoders。
- **DEG 掩码**：沿用 run 存下的 Wilcoxon 掩码（|z|>4.2），未重算；掩码本身依赖真值，所有「DEG 上」的指标都有选择偏差，不能当作无偏泛化估计。
- **两种 r 口径**：run 的 `results.jsonl` 用 expression 口径（`clip(x_base+delta)-x_ctrl`），而 `vectors_*.npz` 的 `pred_delta` 是 delta 口径；且 `x_base != x_ctrl`。本报告主表用 delta 口径，§4.1 给出 expression 口径对照；引用数字时必须带口径，混用会得到相反符号的结论（例如 ARID1A：delta -0.076 vs expr +0.130）。
- **产物时间戳不一致**：run 目录 `vectors_*.npz` 的 mtime 为 08:33，`results.jsonl/summary.json` 为 08:53，二者不是同一次写出；我们用 `pred_delta` 重算的 expression r 与 summary 完全一致，说明 summary 对应的是「当前 vectors + expression 口径」，但该目录不是原子产物，复现时应以 vectors 为准并自行重算。
- **列表符号**：s0/s1 两个 sample 的列表对 1–22 个基因签号不一致，平均后 zero/flip 仍会出现 10/14 个「与其中一个列表相反」的基因，这是输入本身的冲突，不是投影失败；若要求严格单列表一致，应固定单 sample 或对列表做投票。
- **Mondrian**：真实数据无细胞类型标签、且每层样本极少，只在合成单测验证；未在 Norman 上产生分层覆盖率数字。
- **单调方向**：默认 `decreasing`（rank 越大 |δ| 越小）是假设，未做「increasing 更好」的真实数据消融；单测覆盖了 increasing 的正确性，但真实收益未验证。
- **未跑通项**：无。α=0.05（LOO）与 KFold-5/α=0.1 属于 n=10 下不可行，输出 `inf` 并在表中标注，不是运行失败；若必须给有限区间，只能降 α 或增加条件数。

## 7. 复现（附录脚本）

容器内 `cd /work && python _mc/repro_min.py`（脚本内容如下，已实测输出与 §4.2 一致）：

```python
import glob, os
import numpy as np
from cellgemma_qa.decoder import Decoder
from cellgemma_qa.decoder_monotone import VerifiedMonotoneDecoder

RUN = "/work/projects/reproduction/runs/20261203-1630-paper-norman"
DEC = "/work/model/decoders/norman"

def parse(path):
    out = []
    for tok in open(path, encoding="utf-8", errors="replace").read().split():
        if tok and tok[0] in "+-":
            out.append((1 if tok[0] == "+" else -1, tok[1:]))
    return out

def r(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")

dec = Decoder.from_dir(DEC)
wraps = {
    "monotone": VerifiedMonotoneDecoder(dec, sign_floor="none"),
    "sign_floor_zero": VerifiedMonotoneDecoder(dec, sign_floor="zero"),
    "sign_floor_flip": VerifiedMonotoneDecoder(dec, sign_floor="flip"),
}
res = {k: {"r_deg": [], "r_all": [], "re": [], "ra": [], "s": []} for k in ("raw",) + tuple(wraps)}

for npz in sorted(glob.glob(os.path.join(RUN, "vectors_*.npz"))):
    t = os.path.basename(npz)[len("vectors_"):-len(".npz")]
    z = np.load(npz)
    genes = [str(g) for g in z["genes"]]
    gidx = {g: i for i, g in enumerate(genes)}
    xb, xc = z["x_base"].astype(np.float32), z["x_ctrl"].astype(np.float32)
    true = z["true_delta"].astype(np.float64)
    mask = z["wilcoxon_mask"].astype(bool) & (np.abs(true) > 0)
    items = [parse(os.path.join(RUN, f"gen_{t}_s{i}.txt")) for i in (0, 1)]
    hits = {g for _, g in items[0] if g in gidx}
    hm = np.zeros(len(genes), bool)
    hm[[gidx[g] for g in hits]] = True
    hm &= np.abs(true) > 0

    preds = {}
    for name in res:
        ds = []
        for it in items:
            if name == "raw":
                d = dec.reconstruct(it, gidx, xb, task_index=0, rank_scope="all")["delta"]
            else:
                d = wraps[name].reconstruct(it, gidx, xb, task_index=0, rank_scope="all")["delta"]
            ds.append(np.asarray(d, np.float64))
        preds[name] = 0.5 * (ds[0] + ds[1])

    for name, d in preds.items():
        expr = np.clip(xb + d, 0, None) - xc
        res[name]["r_deg"].append(r(d[mask], true[mask]))
        res[name]["r_all"].append(r(d, true))
        res[name]["re"].append(r(expr[mask], true[mask]))
        res[name]["ra"].append(r(expr, true))
        res[name]["s"].append(float(np.mean(np.sign(d[hm]) == np.sign(true[hm]))))

for name, v in res.items():
    f = lambda a: f"{np.mean(a):+.3f}±{np.std(a):.3f}"
    print(f"{name:16s} r_deg={f(v['r_deg'])} r_all={f(v['r_all'])} "
          f"expr_deg={f(v['re'])} expr_all={f(v['ra'])} sign_acc={np.mean(v['s']):.3f}")
```
