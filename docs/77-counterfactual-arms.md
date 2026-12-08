# 77 · 三臂反事实生成与程序支持度比较（CellGemma，15 留出条件）

**问题**：同一批「治疗前伪 bulk」条件下，只改用药描述（化疗 / 化疗+PD-1 / 仅 PD-1），虚拟细胞给出的基因列表是否在**程序层**（IFN-γ、细胞毒、T 细胞炎症等）呈现可解释、可重复的方案差异？

**假设 H1**：PD-1 臂的 `ifng_18`、`cytolytic`、`t_cell_inflamed` 支持度高于化疗臂（配对，n=15，单侧符号检验）。

**结论（一句话）**：**H1 不成立**。14 个可用条件上，PD-1 臂这三个程序的支持度与化疗臂的配对差分别为 −0.005 / −0.015 / −0.001（单侧 p = 0.50 / 0.89 / 0.89，符号一致率 0.50 / 0.29 / 0.29），方向与假设相反且幅度与噪声同量级；换极性、换条件集（n=15）都不改变这一判断。

---

## 1. 方法

### 1.1 条件、Source 与先验

- 数据：`datasets/atlas-zuominglei/pairs/micro_pairs.npz`（3,011 对 × 36,129 基因；列 `pre_pb` / `pert_pb` / `pid` / `celltype` / `conds` / `genes`）。
- 留出病人 `P12,P13,P16` × 5 细胞类型（`Bcell,Epithelial,Myeloid,Stromal,Tcell`）= **15 个留出条件**（每条件取该条件内 `pre_pb` 的均值作 Source，即患者级治疗前伪 bulk）。
- 先验：`Δ̄_cell(c) = mean(pert_pb − pre_pb)`，只用**训练病人**（其余 15 个病人）在同细胞类型上的样本；`x_base = clip(pre + Δ̄_cell(c), 0)`，作为 prompt 里的 `Mean Cell Line prediction:`。
- prompt：`build_prompt(perturbation_text=…, genes=top1000(Source), source_expr=pre, prior_expr=x_base, regime="cellline", k_source=1000)`；top-1000 取 Source 中表达 >0 的基因按表达降序。

### 1.2 三臂（只改扰动文本）

`build_drug_text(name, None, concentration="clinical standard dose", description=…, cell_name=…)`，`cell_name` 渲染为 `patient-derived {celltype} cells (treatment-naive NSCLC, {pid})`：

| 臂 | drug name | description |
|---|---|---|
| `chemotherapy` | `chemotherapy` | platinum-based cytotoxic chemotherapy |
| `chemo_pd1` | `chemotherapy + tislelizumab` | platinum-based chemotherapy plus anti-PD-1 monoclonal antibody |
| `pd1` | `tislelizumab` | anti-PD-1 monoclonal antibody checkpoint inhibitor |

渲染后的 prompt 形如 `Drug name: … / Drug SMILES: None / Concentration: clinical standard dose / Drug description: … / Cell name: …`，随后是 Source top-1000、先验块、`Target: `（三个臂的 prompt 长度 12,882–13,430 字符，仅扰动段不同）。

### 1.3 生成

- T=0.7、seed=0、`max_new_tokens=2048`；主 run `batch=2`（GPU 单用户，RTX 3090 24 GB，占用约 22 GB）。
- 输出 `projects/zuominglei/runs/gen_arms/<arm>/gen_<pid>__<ct>_s0.txt`；脚本 `code/scripts/pipeline/gen_arms.py`。

### 1.4 退化输出与重采样（重要）

主 run（41.5 min，45 条）里 **21/45 塌缩**：模型在 `Target: ` 后立即 EOS，文件只有 12–1,659 字节（如 `+EFCAB8 +ZNF77`）。逐条验证 `batch=1, seed=0` 仍 1.9 s 塌缩 → 不是批/填充问题，而是该 prompt 在 seed=0 下第一步就采到 EOS。

处理：给 `gen_arms.py` 加 `--min-bytes`（默认 3,000）与 `--attempt-seeds`，对塌缩条件逐 seed 重采样（batch=1），第一个 ≥3,000 字节即接受，尝试写入 `runs/gen_arms/_resample_manifest.jsonl`。共 5 轮、seed 1–20：

- seed 1–3 修复 18/20，seed 4–8 再修 3 个，seed 9–13 修 1 个；
- 最终 **44/45 可用**，仅 `chemo_pd1/P13__Stromal`（217 字节，20+ 次尝试）仍塌缩 → 从配对分析中排除（`excluded`，故主分析 n=14）。

可用文件长度中位 1,024 个 token（约 7,400 字节），三臂列表长度无系统差异（chemo 1,013.7 均值 / combo 1,024 / pd1 1,024）。

### 1.5 程序支持度与极性标定

- 10 个程序（`code/scripts/pipeline/signatures.json`）：`ifng_18`(18)、`cytolytic`(5)、`exhaustion`(7)、`antigen_presentation`(8)、`t_cell_inflamed`(9)、`tgfb_exclusion`(8)、`proliferation`(6)、`chemotherapy_damage`(7)、`apoptosis`(7)、`emt`(7)。
- 列表（`+G/−G`）对程序的**有符号支持度**：`Σ_{g∈s} sign_list(g) / rank(g)`（rank 从 1 起，列表中第 i 个基因 rank=i）。
- 极性：用 `cellline_ho` 在留出条件上跑 `polarity_eval.py` 标定（`micro_pairs` + `gen_micro`，patients `P12,P13,P16`，n=565）：**as-listed r_listed = 0.0282 / flipped = 0.0682**（r_top5 反而 as-listed 0.0329 > flipped 0.0219）。两个指标冲突，但列表级（也是支持度所在的口径）支持 `flip=True`，主分析取 **flip=True**（`polarity_arms.json`），并在 §3.4 给 `flip=False` 的敏感性结果。
- 注意：全局符号翻转只会让**所有**配对差整体反号，因此「方向」结论完全依赖这次标定；而标定本身很弱（r≈0.07），见 §4。

### 1.6 统计

对每个条件 `cond`、每个程序 `p` 取三臂支持度 `s_arm(cond,p)`，做配对差 `d(cond) = s_pd1 − s_chemo`：

- 均值差、中位差；
- **符号一致率** = `#{d>0}/n`（并列剔除）；
- 单侧精确二项检验 `P(X ≥ k | n, 0.5)`（方向按假设：PD-1 更高），并列记为不成功；同时给双侧。

评估脚本 `code/scripts/pipeline/arms_eval.py`（纯 CPU，numpy + `Decoder`/`signatures.json`），输出 `projects/zuominglei/qc/arms_eval.json`。

---

## 2. 结果

### 2.1 三臂 × 10 程序的支持度均值（flip=True，n=14）

| 程序 | chemotherapy | chemo_pd1 | pd1 | pd1 − chemo | 符号一致率 | 单侧 p |
|---|---:|---:|---:|---:|---:|---:|
| ifng_18 | −0.0075 | −0.1120 | −0.0127 | −0.0052 | 0.50 (7+/6−) | 0.500 |
| cytolytic | −0.0023 | −0.0984 | −0.0171 | **−0.0147** | 0.29 (4+/7−) | 0.887 |
| t_cell_inflamed | −0.0046 | −0.0456 | −0.0055 | −0.0009 | 0.29 (4+/7−) | 0.887 |
| exhaustion | −0.0737 | −0.0263 | −0.0144 | +0.0593 | 0.42 (5+/7−) | 0.806 |
| antigen_presentation | −0.0022 | −0.0133 | −0.0157 | −0.0136 | 0.50 (7+/7−) | 0.605 |
| tgfb_exclusion | −0.0017 | −0.0042 | −0.0021 | −0.0003 | 0.69 (9+/4−) | 0.133 |
| proliferation | +0.0000 | +0.0000 | −0.0002 | −0.0002 | 0.00 (0+/1−) | 1.000 |
| chemotherapy_damage | −0.0021 | +0.0069 | −0.0011 | +0.0010 | 0.62 (8+/5−) | 0.291 |
| apoptosis | +0.0056 | +0.0119 | −0.0018 | −0.0074 | 0.30 (3+/7−) | 0.945 |
| emt | +0.0071 | +0.0037 | +0.0058 | −0.0013 | 0.64 (9+/5−) | 0.212 |

`hypothesis.verdict = not supported`：三个目标程序**没有一个**满足「PD-1 臂更高」（`n_programs_supported = 0/3`），也没有任何条件同时三项为正（`0/14`）。

### 2.2 假设三程序的逐条件明细

| 条件 | ifng_18 (chemo → pd1) | cytolytic (chemo → pd1) | Δpd1−Δchemo (ifng / cyt / tci) |
|---|---|---|---:|
| P12__Bcell | +0.0161 → −0.0923 | −0.0000 → −0.0970 | −0.1085 / −0.0970 / −0.0013 |
| P12__Epithelial | −0.0000 → −0.0212 | −0.0000 → −0.0274 | −0.0212 / −0.0274 / −0.0260 |
| P12__Myeloid | −0.0100 → −0.0701 | −0.0044 → −0.0000 | −0.0601 / +0.0044 / +0.0020 |
| P12__Stromal | −0.0000 → −0.0000 | −0.0000 → −0.0017 | +0.0000 / −0.0017 / −0.0017 |
| P12__Tcell | −0.0103 → +0.0027 | −0.0000 → −0.0000 | +0.0130 / +0.0000 / +0.0000 |
| P13__Bcell | −0.0124 → +0.0003 | −0.0095 → −0.0103 | +0.0126 / −0.0008 / −0.0026 |
| P13__Epithelial | −0.0000 → +0.0316 | −0.0000 → −0.0000 | +0.0316 / +0.0000 / +0.0000 |
| P13__Myeloid | −0.0047 → −0.0044 | −0.0102 → −0.0893 | +0.0004 / −0.0790 / −0.0057 |
| P13__Tcell | +0.0025 → −0.0074 | −0.0000 → −0.0061 | −0.0099 / −0.0061 / −0.0105 |
| P16__Bcell | −0.0131 → −0.0029 | −0.0066 → −0.0045 | +0.0102 / +0.0021 / −0.0045 |
| P16__Epithelial | +0.0049 → −0.0023 | −0.0015 → −0.0000 | −0.0072 / +0.0015 / +0.0015 |
| P16__Myeloid | −0.0717 → −0.0087 | −0.0000 → −0.0037 | +0.0630 / −0.0037 / +0.0365 |
| P16__Stromal | −0.0072 → −0.0000 | −0.0000 → −0.0000 | +0.0072 / +0.0000 / +0.0000 |
| P16__Tcell | +0.0010 → −0.0031 | −0.0000 → +0.0012 | −0.0041 / +0.0012 / +0.0003 |

要点：**没有任何一致性**。负向均值主要由 3–4 个条件撑起（P12__Bcell 的 ifng/cytolytic、P13__Myeloid 的 cytolytic、P12__Myeloid 的 ifng），其余条件下两者都在 0 附近抖动、正负参半；同一细胞类型跨病人也不一致（P12__Tcell 正、P13/P16__Tcell 近零或负）。

### 2.3 化疗+PD-1（combo）臂更"负"，但不是可解释的程序信号

`combo_vs_chemo` 的配对差：ifng_18 −0.105、cytolytic −0.096、t_cell_inflamed −0.041、antigen −0.011，而 exhaustion +0.047、chemotherapy_damage +0.009。表面上像「combo 压制 T 细胞程序、抬高耗竭」的故事，但：

- 幅度同样集中在少数条件（P12__Bcell combo ifng −0.092）；
- 三个假设程序在 combo 臂上**全部为负**，即"程序整体下调"，这与"免疫治疗增强 IFN-γ/细胞毒"的生物学预期相反；
- 该臂同样只有单 seed 单列表、无重复，无法与"某个 seed 下模型恰好写出了带负号的基因"区分。

### 2.4 稳健性

| 变体 | n | ifng_18 (pd1−chemo, p) | cytolytic | t_cell_inflamed | 结论 |
|---|---:|---|---|---|---|
| 主分析（flip=True, ≥3 KB） | 14 | −0.0052 (0.500) | −0.0147 (0.887) | −0.0009 (0.887) | not supported |
| 全量（flip=True, 含 217 B 退化文件） | 15 | −0.0050 (0.605) | −0.0141 (0.927) | −0.0017 (0.927) | not supported |
| as-listed 极性（flip=False, ≥3 KB） | 14 | +0.0052 (0.709) | +0.0147 (0.274) | +0.0009 (0.274) | not supported |

- `flip=False` 时配对差整体反号（符合预期，flip 是全局符号），但**仍不显著**（最小 p=0.27，符号一致率 0.43–0.50）；且此时有 3/14 条件三项全正，说明"个例支持、整体不支持"。
- 三臂列表长度一致（中位 1,024 token），所以差异不是"列表长短"造成的伪影。

### 2.5 三臂到底差多少？（离散度）

| 对比 | 基因集 Jaccard 均值 | 同号率均值 |
|---|---:|---:|
| chemotherapy vs pd1 | 0.102 | 0.673 |
| chemotherapy vs chemo_pd1 | 0.114 | 0.728 |
| chemo_pd1 vs pd1 | 0.088 | 0.717 |

- **列表内容确实随用药描述改变**：三臂共享基因只有约 9–11%（Jaccard），远低于"同一模型输出近似相同"的水平。
- 但**符号一致性 0.67–0.73**，即大多数共享基因方向一致 → 三臂的差别主要是"选哪些基因、排什么名次"，而不是"方向翻转"。
- 每个程序的基因覆盖率只有 **0.11 / 0.15 / 0.13**（chemo / combo / pd1，列表命中程序基因的比例）；结合 1,024 基因 / 36,129 基因的随机期望 2.8%，程序基因确有 3–5 倍富集，但**有符号支持度几乎全部相互抵消**（|均值| ≤ 0.11，多数 ≤ 0.01），这正是"支持度≈0"的原因。

---

## 3. 结论

1. **H1 不成立，且方向与假设相反**：PD-1 臂的 IFN-γ / 细胞毒 / T 细胞炎症支持度不低于化疗臂（配对差为负，p ≥ 0.5），在换极性、换条件集后结论不变。
2. **三臂确实产生不同列表**（Jaccard ≈ 0.09–0.11），但差异停留在"基因身份/排序"，没有汇聚成程序层的方向性差异。
3. **程序层支持度整体≈0**（|均值| ≤ 0.11，多数 0.00–0.02），意味着"这一套 Stage-1 列表 + cellline_ho 解码"在本队列上**给不出可解释的程序层陈述**——这与 docs/73–76 的多次阴性结果同向（decoder 幅值偏小、列表残差信息覆盖率低）。

---

## 4. 局限（必须与结论一起读）

1. **没有反事实 ground truth**。真实世界只有"每个病人实际接受的那一种方案"，不可能同时观测三臂；本实验检验的是"生成结果是否与生物学预期一致"，不是"预测是否准确"。任何"支持/不支持"都只是与先验知识的一致性，不是准确性。
2. **极性标定本身很弱且指标冲突**：留出条件上 as-listed r=0.028 vs flipped r=0.068（列表级），而 top-5% |Δ| 口径又反向（0.033 vs 0.022）。翻转是全局符号操作，方向结论完全依赖它；若极性判断错了，H1 的差值符号会整体反号（但仍不显著，见 §2.4）。
3. **支持度对符号自相消**：`Σ ±1/rank` 会把同一程序内正负成员相互抵消，程序基因覆盖率仅约 10–15%，单条列表里命中 1–2 个基因即可决定该程序的分值 → 方差极大、对单个 seed 极敏感。本实验每条件每臂只有 1 条列表。
4. **生成脆弱**：seed=0 下 47%（21/45）立即 EOS 塌缩，靠多 seed 重采样补到 44/45；这说明该 prompt 分布下"生成质量"本身就是随机变量，被重采样选中的列表可能偏向"更长/更正常"的子分布（选择性偏差），且 `chemo_pd1/P13__Stromal` 至今无可用输出。
5. **截断**：`max_new_tokens=2048`，列表普遍在 1,024 token 左右（约 7.4 KB）被截断，长尾基因缺失，rank 权重因此只覆盖列表前段。
6. **规模**：15 个条件（14 可用）、3 臂、1 seed ≈ 45 条生成，配对检验的统计功效很低（n=14 时单侧 0.05 需要 ≥11/14 同号）；不显著既可能是"没有效应"，也可能是"效应小于本设计的检出下限"（本设计对 |Δ|≈0.01 量级基本无功效）。
7. **未做条件内重复**：没有 per-condition 多 seed 平均，无法把"采样噪声"与"臂效应"分离；若要做，最小可行设计是 3 seed × 3 臂 × 15 条件 = 135 条（约 2.5 h GPU）。

---

## 5. 复现

```bash
# 生成（容器内，GPU；--min-bytes/--attempt-seeds 用于塌缩重采样）
python code/scripts/pipeline/gen_arms.py \
  --pairs /work/datasets/atlas-zuominglei/pairs/micro_pairs.npz \
  --model /work/model/weights --decoder /work/model/decoders_local/zuominglei/cellline_ho \
  --out /work/projects/zuominglei/runs/gen_arms --batch 2 --seed 0 --max-new-tokens 2048

# 极性标定（复用既有脚本）
python code/scripts/pipeline/polarity_eval.py \
  --pairs /work/datasets/atlas-zuominglei/pairs/micro_pairs.npz \
  --gen-dir /work/datasets/atlas-zuominglei/pairs/gen_micro \
  --decoders /work/model/decoders_local/zuominglei/cellline_ho \
  --patients P12,P13,P16 --out /work/projects/zuominglei/qc/polarity_arms.json

# 评估（CPU）
python code/scripts/pipeline/arms_eval.py \
  --signatures code/scripts/pipeline/signatures.json \
  --polarity /work/projects/zuominglei/qc/polarity_arms.json \
  --min-bytes 3000 --out /work/projects/zuominglei/qc/arms_eval.json
```

产物：`projects/zuominglei/runs/gen_arms/{chemotherapy,chemo_pd1,pd1}/`（44 条可用）、`runs/gen_arms/_resample_manifest.jsonl`（重采样记录）、`projects/zuominglei/qc/{polarity_arms.json, arms_eval.json, arms_eval_all15.json, arms_eval_rawpol.json}`；脚本 `code/scripts/pipeline/{gen_arms.py, arms_eval.py}`。
