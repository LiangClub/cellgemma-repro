# 78 · 虚拟细胞报告：可运行演示（L1 / L2 / L3）

> 研究用途 / 非诊断用途（research use only, not for diagnostic use）。
> 本文把 [`75-virtual-cell-product.md`](75-virtual-cell-product.md) 的产品定义**落成一个能跑的脚本**，
> 并用一组真实数据给出三个样例输出。**不输出绝对 LFC、不预测疗效**——详见 §5。

一句话：给一个病人的治疗前伪 bulk，出三层证据 + 一份中文报告。

| 层 | 内容 | 落在哪 |
|---|---|---|
| L1 | 有符号候选（top-30 up / top-30 down，带名次，标注是否在 Source top-1000 内） | `report.json → L1_candidates` |
| L2 | 10 个程序的方向 + 支持度（极性标定后；r/p 来自 `program_eval_flip.json`） | `report.json → L2_programs` |
| L3 | 与 `mean-shift` / `meanrev` 两条基线的并排对比 | `report.json → L3_baselines` |

---

## 1. 快速开始

脚本：`code/scripts/product/virtual_cell_report.py`（numpy only、纯 CPU、无 GPU 调用，36k 基因规模约 10–13 s）。

```bash
# 本地
python code/scripts/product/virtual_cell_report.py \
    --pairs datasets/atlas-zuominglei/pairs/micro_pairs.npz \
    --gen-dir datasets/atlas-zuominglei/pairs/gen_micro \
    --patient P12 --celltype Tcell \
    --out projects/zuominglei/product/p12_tcell

# 212 容器内（脚本在 /work 下，或先 docker cp 进去）
docker exec cellgemma bash -lc 'cd /work && PYTHONPATH=/work/code python -u \
  /tmp/virtual_cell_report.py \
  --pairs datasets/atlas-zuominglei/pairs/micro_pairs.npz \
  --gen-dir datasets/atlas-zuominglei/pairs/gen_micro \
  --condition P12__Tcell --out /tmp/vcr_p12'
```

目标病人三选一：

| 写法 | 含义 |
|---|---|
| `--patient P12 --celltype Tcell` | 该病人 × 细胞类型的**全部条件聚合**（产品口径：病人级伪 bulk） |
| `--condition P12__Tcell` | 同上，显式写前缀 |
| `--condition P12__Tcell__001` | **单个条件**，与 `program_eval_flip.json` 的标定口径完全一致 |

其它开关：`--top-n 30`、`--source-k 1000`、`--polarity flipped|as-listed`、`--min-tokens 50`、
`--sample-glob "gen_{cond}_s*.txt"`（种子多样本可换 `s1..s4`）、`--no-retrospective`、`--perm 2000`、
`--programs` / `--program-eval` 可换程序集与标定文件。

缺省路径全部**带回退**：脚本被 `docker cp` 到 `/tmp` 后，仍会去 `$PWD/code/scripts/pipeline/…` 与
`/work/code/scripts/pipeline/…` 找 `signatures.json` 和 `program_eval_flip.json`。

### 输入契约

| 输入 | 必需字段 | 说明 |
|---|---|---|
| `--pairs` npz | `genes`/`pre_pb`/`pert_pb`/`conds`，可选 `pid`/`celltype` | `pre_pb` 形如 `(n_cond, 1, n_gene)`，log1p 归一化伪 bulk |
| `--gen-dir` | `gen_<cond>_s*.txt`，内容 `+GENE -GENE …` | 允许 symlink（按 realpath 去重）；也支持**组级**文件 `gen_<patient>__<celltype>_s0.txt` |
| `--programs` | `{程序名: [基因…]}` | 缺省 `signatures.json`（10 个程序，`_comment` 之类下划线键自动忽略） |
| `--program-eval` | `{程序名: {r_flipped, p_perm, n}}` | 缺省 `program_eval_flip.json`；**缺失时现场算**（同 flip 约定 + 置换检验，写进 warnings） |

---

## 2. 输出怎么读

`--out <dir>` 产出两个文件：`report.json`（机器读）+ `report.md`（人读，中文）。JSON 顶层：

```
schema / created / inputs / L1_candidates / L2_programs / L3_baselines / qc / limitations / disclaimer / warnings
```

**任何缺失、退化、口径妥协都写进 `warnings`，报告照常产出**——不静默插补，这是本脚本的硬约定。

### L1 · 有符号候选

- `rank`：方向内名次（上调和下调各自从 1 开始）；`list_rank`：**生成列表自己的位置**。
- `score = ±1/√rank`：**只用于排序，不是效应量**。
- `in_source` / `source_rank`：该病人自己的基线表达 top-`--source-k` 名次 → 回答「这个畅销基因是不是本来就不表达」。
- `baseline_expr`：该病人该组的基线表达（log1p 尺度）。
- `sample_sign_agreement`：多个样本列表里同号的占比（单列表时恒为 1）。
- `coverage`：列表 token 数 / 去重基因数 / 落在 Source 内的比例 / 覆盖全基因的比例。

### L2 · 程序层方向与支持度

- **方向** = 本病人列表在程序上的**分值符号**（`Σ sign/(rank+1)` 后按 `--polarity` 取号）；
- **r / p** = **队列级标定统计**，从 `program_eval_flip.json` 读（n=79 个条件），描述「这个程序的分值在队列里是否真的跟 Δ 同向」，**不是**本病人的个体统计量；
- 极性约定：该 M3 decoder 的列表符号与 `pert − pre` **相反**（[`65-meanreversion-confound.md`](65-meanreversion-confound.md) §8），故默认 `--polarity flipped` 取反；`as-listed` 时 r 取相反数（`r_as_listed = −r_flipped`，精确换算，无需重算）。
  §8 的结论是「极性不是全局常数，而是解码器约定 × 列表约定叠加」，所以报告里附了 `qc.polarity_live_check`
  （池化「组×程序」符号一致率，flipped vs as-listed 两套，仅核查**不参与拟合**）：本数据集上是 **0.542 vs 0.458**，取反约定成立；换 decoder 时这一行要重新看。
- 置信度：**A** p≤0.05 且 |r|≥0.20；**B** p≤0.10 且 |r|≥0.15；**C** p≤0.20 且 |r|≥0.10；**D** 其余 → 方向记 `uncertain`（**不出方向**）；
- `n_hit / n_genes`：该程序有多少基因真的出现在本病人列表里（稀疏是常态，见 §5）；
- `retrospective`：只有数据集里有 post 时才出现（观测 Δ + 符号是否对），**不参与任何拟合**，`--no-retrospective` 可关。

> **必读的前置证据**：[`docs/76`](76-program-level-m3-crossfit.md) 用病人级 5 折交叉拟合重做了程序层评价，
> 结论是**没有任何程序正显著**（最强 `chemotherapy_damage` 0.152 / p=0.154），
> 且 `t_cell_inflamed` 从 in-sample +0.208 掉到 −0.084（p=0.42）——原 +0.208 有一部分是 |r| 的事后取号，
> 病人间 r=−0.579 vs 病人内 −0.085 的 Simpson 反转。另外**自由斜率下极性翻转会被代数吸收**
> （`pred = a + |cov|/var·x`），所以 flip 只影响**方向的正负号**，不改变 r 的量级。
> 因此：本报告的 L2 r/p 是 `program_eval_flip.json` 的**队列级 in-sample 统计**，
> 只能当**探索性**标定，A/B/C 阈值是「读表时别过度解读」的护栏，不是统计保证。

### L3 · 与两条基线并排

三条路径都投到**同一病人、同一程序层**，单位是 pre/pert 的 log1p 尺度：

| 路径 | 定义 |
|---|---|
| `model` | CellGemma 分值无量纲 → 用**其它组**拟合的逐程序斜率 `slope=Σxy/Σx²`（n≥8 组才做）映射到 Δ 单位；**目标组不参与拟合** |
| `mean_shift` | 同病人**留一**（其它细胞类型/条件）的 Δ 均值 |
| `meanrev` | 同病人均值基线 − 该组基线（「回归到均值」） |

输出 `metrics`（Pearson r / 符号一致率 / MAE）与 `increment_vs_baseline`（Δr、Δ符号率）。n=10 个程序，单个 r 的置信区间很宽，**差值只作方向参考**。

---

## 3. 三个样例（都在 `docs/examples/`）

| 样例 | `--gen-dir` | 列表 token | L1 | L2 够格方向 | L3（r：model / mean-shift / meanrev） |
|---|---|---|---|---|---|
| [`virtual_cell_report_P12_Tcell`](examples/virtual_cell_report_P12_Tcell.md) | `gen_micro`（模型） | **2** | 2 up / 0 down | 0 / 10 | n/a / −0.142 / 0.596 |
| [`virtual_cell_report_P12_Myeloid`](examples/virtual_cell_report_P12_Myeloid.md) | `gen_micro`（模型） | 963 | 30 / 30 | 1 / 10 | −0.245 / 0.400 / −0.114 |
| [`virtual_cell_report_P12_Tcell_oracle`](examples/virtual_cell_report_P12_Tcell_oracle.md) | `gen_oracle`（**标签上限参考**） | 300 | 30 / 30 | 2 / 10 | 0.573 / −0.142 / 0.596 |

对应 JSON：同名 `.json`。

### 3.1 P12__Tcell：模型列表退化（真问题，不是脚本问题）

该分组在 `gen_cellline_m3/gen_P12__Tcell_s0.txt` 里只有 **11 字节**（`+SGK3 +DTX3`），
`gen/`、`gen_cellline_queue/` 分别是 34 / 19 字节，`gen_micro`、`gen_ot`、`gen_v2` 全部 symlink 回这条退化列表。
同一目录里 `gen_P12__Myeloid/Bcell/Epithelial/Stromal` 都是 7.2–7.5 KB（≈1024 token）——**只有 Tcell 塌了**。

脚本对此的处理是**如实报告 + 显式告警**：

- L1 只给 2 个候选（SGK3、DTX3，均不在 Source top-1000：名次 7067 / 5524）；
- L2 十个程序 `n_hit = 0`，分值恒为 0 → **0/10 出方向**；
- L3 的 `model` 列恒为 0 → r 不可算（`n/a`），报告顶部打 ⚠️「生成列表退化」；
- `warnings` 里点名「本仓库 `gen_micro`/`gen_ot`/`gen_v2` 多指向 `gen_cellline_m3` 的共享列表，部分分组只有几字节」，
  并给出 `--gen-dir gen_oracle` 看上限的出路。

**结论：这个分组的模型输出没有信号，需要先修数据生成（M3 解码），脚本本身是好的。**

### 3.2 P12__Myeloid：模型能跑，但 L3 输给 mean-shift

- L1：963 个去重基因，覆盖 Source top-1000 的 33.8%；top 上调是 JCHAIN / S100A9 / S100A8 / MNDA，
  top 下调是 APOE / HLA-DRA / C1QB / HLA-DQB1（典型髓系/巨噬极化方向，肉眼可读）。
- L2：只有 `t_cell_inflamed` 够格给方向 → **↓ 下调**（分值 −0.0006，r=+0.208、p=0.069、B 级），
  观测 Δ = −0.092，符号对上了。其余 9 个一律写 `uncertain`：`chemotherapy_damage` / `exhaustion` 是 C 级但分值为 0，
  `cytolytic`(−0.005) / `tgfb_exclusion`(−0.002) / `ifng_18`(+0.201) / `antigen_presentation`(−0.003) 有非零分值
  却只有 D 级，`emt` / `apoptosis` / `proliferation` 分值与等级都没够。
  **注意：本队列没有任何程序达到 A 级**，L2 整体只能当探索性假设。
- L3：`model` r = **−0.245**、符号率 0.20；`mean_shift` r = **0.400**、符号率 0.60 →
  **模型在程序层明显不如「同病人其它条件的 Δ 均值」这条免训练基线**（Δr = −0.645）。
  机理：963 个基因里每个程序只命中 **0–8 个**（`ifng_18` 最多 8 个、`t_cell_inflamed` 5 个、其余多为 0–4），
  程序分值几乎全 0，斜率映射退化成噪声。
  这是**诚实结论**，报告里照写，不做粉饰。

### 3.3 P12__Tcell_oracle：上限参考（不是模型）

`gen_oracle` 是标签上限参考（299 token：150 up / 163 down）。三层全满：L1 30/30、
L2 两个方向（`t_cell_inflamed` ↓ B、`exhaustion` ↑ C）、L3 `model` r = 0.573 与 `meanrev` 0.596 基本持平。
**它只回答「结构跑通了能读到什么」，不代表产品能力**；脚本检测到目录名含 `oracle` 会在报告头和 warnings 里标注。

---

## 4. 与现有脚本/文档的关系

| 对象 | 关系 |
|---|---|
| [`75-virtual-cell-product.md`](75-virtual-cell-product.md) | 产品定义（三层输出、必须并排两条基线、不预测疗效）→ 本脚本是其最小可运行实现 |
| [`74-recommendation.md`](74-recommendation.md) | 疗效概率走治疗前基线模型（AUC 0.827），与本报告**并列不混算** |
| [`76-program-level-m3-crossfit.md`](76-program-level-m3-crossfit.md) | 程序层交叉拟合：无显著信号、t_cell_inflamed 反转、极性在自由斜率下被吸收 → 本报告把 L2 标为探索性，`--polarity` 只影响方向符号 |
| [`65-meanreversion-confound.md`](65-meanreversion-confound.md) §8 | 极性必须逐 decoder 标定；本脚本 `--polarity` 即此约定的开关 |
| `code/scripts/product/rank_report.py` | 条件级批次报告（覆盖率/极性/置换检验）；本脚本复用它同款 token 解析与 flip 约定 |
| `code/scripts/pipeline/meanrev_cond.py` | mean-shift / meanrev 的原始定义；本脚本的 L3 与之同口径 |

---

## 5. 限制（务必与结论一起读）

1. **不输出绝对 LFC / 逐基因效应量**：程序层最好也只有 r≈0.21、p≈0.07（`program_eval_flip.json` in-sample），
   而 [`docs/76`](76-program-level-m3-crossfit.md) 的交叉拟合复核把 `t_cell_inflamed` 打到 −0.084（p=0.42）、
   全 10 个程序无一正显著 → L2 只是**探索性**方向假设，不能当结论，更不能当 biomarker。
2. **不预测疗效**：疗效概率由治疗前基线模型独立承担（`docs/74`），本报告不与其混算、不给概率、不给推荐。
3. **L1 名次 ≠ 效应量**：名次是生成列表自己的顺序；列表一般只覆盖约 2–3%（去重后 963/36 129）的基因，
   程序命中更稀疏（5–8 个基因），所以 L2/L3 的程序分值非常接近 0，方向容易翻。
4. **单列表无不确定性**：`gen_micro` 的 40 个条件全部 symlink 到同一条 M3 列表 → `M=1`，无法做样本均值化与 bootstrap；
   报告会在 warnings 里说明。要得到多列表，需换 `--sample-glob` 指向多 seed 生成结果。
5. **L3 的「观测 Δ」只在回顾性场景存在**（本数据集同时有 pre/post）；真实产品输入没有 post，
   L3 只剩「模型 vs 两条基线」的预测值对比。
6. **反事实没有 ground truth**：同一病人同时接受两种方案不可观测，L3 只做符号合理性与跨条件一致性核查。
7. **退化分组必须先修数据**：见 §3.1；脚本不会替你造列表，也不会悄悄换目录。
8. `gen_oracle` 是标签上限，用它出的报告**不是产品输出**。

---

## 6. 复现

```bash
S=code/scripts/product/virtual_cell_report.py
P=datasets/atlas-zuominglei/pairs

python $S --pairs $P/micro_pairs.npz --gen-dir $P/gen_micro  --condition P12__Tcell \
       --out /tmp/vcr_p12
python $S --pairs $P/micro_pairs.npz --gen-dir $P/gen_micro  --patient P12 --celltype Myeloid \
       --out /tmp/vcr_mye
python $S --pairs $P/micro_pairs.npz --gen-dir $P/gen_oracle --condition P12__Tcell \
       --out /tmp/vcr_oracle
```

样例文件是 2026-12-08 在 212 容器内用上述三条命令生成的（脚本版本见 git 提交 `feat(78)`）。
