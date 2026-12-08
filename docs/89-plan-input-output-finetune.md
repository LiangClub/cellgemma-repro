# 89 · 方案（输入 / 输出 / decoder 微调）：草案（已被 docs/90 取代）

> 四项定案：S=聚合伪 bulk 中位≈6,210；cap150 主；M=3 先评、M=10 补充；fresh init 主。**最终执行版见 `docs/90-plan-final.md`。**

> 生成日期 2026-12-08。**本文件只做整理，不执行任何命令**；执行清单在 §6，逐条对应 `docs/87`、`docs/88`。
> 一句话结论：**按论文口径走**（1 epoch、batch 4,096、α=50、task 7、81 条件级），第三方「1,000 步 / 256k 行」的量对我们是**无效放量**（条件数只有 81），只作为「实例对齐」敏感性保留。

---

## 1. 三个口径的对照（已核对原文）

| 维度 | 论文（p28） | 第三方（brain / op3） | 我们（拟执行） |
|---|---|---|---|
| 训练样本 | ground-truth 差分序列，**条件级** | brain 1,536 样本 / op3 781 strata | **81 条件级** |
| 训练行数 | 未公开（按数据集 10⁴–10⁵ 量级） | brain 256,000 / op3 183,546 | **≈40,000** |
| 更新步数 | 1 epoch，batch 4,096 → **行数/4,096** | brain 1,000 步（batch 256） | **≈10 步** |
| 结构 | 13→BN→3×(32,ReLU)→Linear | 同（op3 input_dim=12） | 同（13 维） |
| 损失 | 非对称 MSE α=50 | brain 同；op3 overpredict 50 | **MSE α=50（主）** |
| task | 未明说，官方 engine 写死 7 | op3 用 7 | **7** |
| 评估 M | 10 | 自定 | **10** |

**判断**：第三方把 1 epoch 拆成 1,000 步（batch 256），本质是**同一批 81–781 个条件反复采样 1,000 次**——增加的是重复次数，不是新信息。我们的限制是 **81 个条件**，不是行数。因此：**按论文口径执行**；第三方量级只做 `--epochs 6/15` 的敏感性对照，用来证明「放量不涨分」，不作为主口径。

---

## 2. 输入方案（定稿，来自 docs/80 §1 + 本轮核对）

| 项 | 定稿 | 依据 / 备注 |
|---|---|---|
| 推理单元 | 条件（病人 × 时间点 × 细胞类型）的**微伪 bulk** | 论文 M.2.2：balanced k-means（k=3，每簇 3 细胞）、簇内 raw counts 求和、定深、log1p |
| 定深 S | **聚合伪 bulk 中位（本队列 ≈6,210）**；敏感性 10,000 与 3×单细胞中位 | 论文 M.2.2「dataset-specific median library size」；未写清单细胞还是聚合值 —— 两种都跑，主口径取聚合 |
| 基因空间 | 36,129 → **18,238**（k562 映射表） | 论文 G=19,881；模型按数据集 vocab |
| Source | 定深后 log1p，表达降序 **top-1000**，空格拼接 | 论文 Fig M.1(c) |
| 先验 | 主：`global`（数据集均值）；敏感性：`cellline`（训练折内）、`perturbation`、`unconditioned` | 论文 Table M.2 四种 regime；`Mean Global prediction:` 默认 |
| 三臂字段 | `Gene knockdown: GENE` / `Drug name+SMILES+Concentration(单位)` / `Cell name+Cell line description` | 论文 M.1.2；缺 SMILES 时给 `--drug-smiles` |
| 生成 | bf16、T=0.7、seed=0、**max_new_tokens 8,192**、**M=10（评估）/ M=1（训练）**、batch 4 | 论文 p16；不要降 8,192 |
| 切分 | 外层留出 **P12/P13/P16**（15 条件）；内层 14 病人 5 折；效应量 LOOCV | 病人级，禁止细胞级 |
| 自检 | 7 条（长度=1000、无重复、全大写、先验同序、token≤16k、无非法字符、sha256） | docs/80 §1.9 |

---

## 3. 输出方案（定稿，来自 docs/80 §2 + docs/88 §B）

**公式**：`x̂_post = clip(x_pre + Δ̄ + δ̂, 0)`；未列基因 `δ̂ = 0`；`Δ̂ = x̂_post − x_pre`。

每个条件一个目录，六个文件：

```
run_<date>_<P_ID>_<celltype>/
├─ input.json        # 五段字段 + sha256
├─ stage1.txt        # 原始生成文本
├─ stage1.parsed.tsv # gene / sign / rank
├─ prediction.npz    # genes(18238) / pred_post / delta_pred / delta_prior / delta_model / masks
├─ prediction.csv    # 人读：gene, x_pre, delta_prior, delta_model, x_post
└─ meta.json         # decoder 路径 + provenance sha + M + task + regime
```

三层交付：**L1 数据包（上表）**、**L2 图（9 张，一图一脚本一 JSON）**、**L3 交互（单文件 HTML：条件选择 → 火山图 + 签名条 + 闸门徽章）**。

---

## 4. decoder 微调方案（定稿，详见 docs/87）

```bash
python code/scripts/train_decoder.py \
  --pseudobulk datasets/atlas-zuominglei/pairs/cohort_pairs.npz \
  --outputs   datasets/atlas-zuominglei/pairs/gen_micro \
  --out       model/decoders_local/zuominglei_final \
  --task-index 7 --epochs 1 --batch 4096 --lr 1e-3 --alpha 50 \
  --cap 150 --prior global --prior-mode train_only --x-base prior \
  --split-by patient --holdout-patients P12,P13,P16
```

- 数据形状已核对：`cohort_pairs.npz` 有 `genes(36129)`、`x_ctrl`、`ctrl_pb(82,36129)`、`conds(82)`、`pert_pb(82,1,36129)`、`pre_pb(82,1,36129)` —— 与 `train_decoder.py` 的读取接口一致（82 条件含 1 个无配对样本）。
- 四条敏感性（只改一行）：`--cap 0`（无截断）、`--alpha 0 --loss huber`、`--epochs 6/15`（实例对齐）、`--init model/decoders/k562/model.safetensors`（论文外初始化）。
- 产物 `provenance.json` 九字段：train_source / loss / overpredict_weight / min_abs_res / cap / n_rows / n_conditions / seed / revision。

---

## 5. 判定（G1–G5，只允许 PASS / NOT SHOWN）

| 闸门 | 判据 | 现状预期 |
|---|---|---|
| G1 | 留出 15 条件 `r_model > r_prior`（配对 bootstrap 下界 >0） | 大概率 NOT SHOWN（历史 0.02–0.12 vs 先验 0.33–0.43） |
| G2 | `r_all` 差值 CI 下界 > −0.01（不拖累全体） | 待测 |
| G3 | `sign_acc ≥ 0.52` 且 `overlap100 ≥ 0.05` | 待测 |
| G4 | 跨条件 Spearman(δ̂, δ) ≥ 0.1 | 待测 |
| G5 | Track-B（真值列表）`r ≥ 0.5`，证明列表质量是唯一瓶颈 | 已知 oracle 0.907 |

---

## 6. 执行清单（确认后才跑；全部在 212 容器内）

| 步 | 动作 | 产物 | 预计 |
|---|---|---|---|
| T0 | 输入自检 50 条件 | `qc/input_selfcheck.json` | 2 min |
| T1 | 主口径训练（§4 命令） | `model/decoders_local/zuominglei_final/` | 1–2 min |
| T2 | 四条敏感性训练 | 四个 decoder 目录 | 5–8 min |
| T3 | 留出 15 条件 × M=10 生成 | `runs/zuominglei/gen_final/` | 2.7 h GPU |
| T4 | 解码 + 四基线并列 + G1–G5 | `reports/decoder_final.json` | 5 min |
| T5 | 出图 9 张 + HTML | `docs/figures/`、`deliverables/` | 10 min |
| T6 | 写 `docs/90-decoder-results.md` + 推送 | 文档 + commit | 10 min |

---

## 7. 与论文的偏离（逐条理由，写进报告时附上）

| # | 偏离 | 理由 | 缓解 |
|---|---|---|---|
| D1 | cap 150/侧（论文无规定） | 第三方 S4 在 13/13 decoder 尾部符号翻转；cap 后只到基线 | 并列 `--cap 0` 敏感性 |
| D2 | 先验用 fold-local Δ̄ | 论文用数据集全局；我们留出病人若进全局即泄漏 | `--prior-mode train_only`，`full` 作敏感性 |
| D3 | 定深 S 取聚合伪 bulk 中位 | 论文未明确对象 | 并列 10,000 与 3×单细胞中位 |
| D4 | 每队列一个 decoder（论文按数据集） | 我们只有一个数据集 | — |

---

## 8. 待你确认的四件事

1. **定深 S**：主口径用聚合伪 bulk 中位（≈6,210），还是直接 10,000？我倾向 6,210（贴论文「dataset-specific median」）+ 10,000 敏感性。
2. **cap150**：保留（主）+ 无 cap（敏感性），还是只跑无 cap？
3. **评估 M**：M=10 全跑（2.7 h GPU），还是先 M=3 出中间结论、M=10 只补进最终表的 5 个条件？
4. **初始化**：fresh init（论文）为主，`--init k562` 只作敏感性——是否同意？

确认后我按 §6 执行，出 `docs/90-decoder-results.md` + 九图 + HTML。
