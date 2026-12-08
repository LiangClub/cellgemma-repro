# 90 · 执行方案（最终版）：输入 / 生成 / decoder 微调 / 评估

> 状态：**待你确认后执行**（本文件不触发任何命令）。
> 日期 2026-12-08。四项已定案：**S = 聚合伪 bulk 中位（≈6,210）**；**cap150 保留（主）**；**M=3 先出结论、M=10 补充**；**fresh init 为主、k562 仅敏感性**。

---

## 0. 定案表

| 编号 | 事项 | 定案 | 备注 |
|---|---|---|---|
| ① | 定深 S | **聚合伪 bulk 中位（本队列 ≈6,210）** | 与论文「dataset-specific median library size」一致；10,000 仅敏感性 |
| ② | 列表截断 | **cap 150/侧（主）** | 论文无此规定（已通读）；无 cap 仅敏感性 |
| ③ | 评估采样 | **先 M=3，再 M=10 补充** | M=10 全量 ≈2.7 h GPU |
| ④ | 初始化 | **fresh init（主）** | `--init k562` 仅敏感性 |

---

## 1. 输入方案（每个条件一份，逐字段）

### 1.1 数据与切分

- 来源：`datasets/atlas-zuominglei/pairs/cohort_pairs.npz`（82 条件 → 去掉 1 个无配对 = **81 训练条件**；`pre_pb(82,1,G)`、`pert_pb(82,1,G)`、`x_ctrl(36129)`、`genes(36129)`）。
- 训练病人 14 个；**留出 P12/P13/P16 × 5 细胞类型 = 15 个条件**（已确认：`P12__Bcell`、`P12__Epithelial`、`P12__Myeloid`、`P12__Stromal`、`P12__Tcell`，P13/P16 同）。
- 内层：14 病人 5 折（选超参/早停用，不参与最终判定）。

### 1.2 预处理（与论文 M.2.2 对齐）

| 步 | 参数 | 校验点 |
|---|---|---|
| 微伪 bulk | k=3，簇内 raw counts 求和（balanced k-means，50-PC） | 每条件 ≥3 细胞；簇数 = ⌊N/3⌋ |
| 定深 | **S = 聚合伪 bulk 中位 = 6,210**（库大小归一 → ×S） | 每个伪 bulk 总和 = 6,210 |
| 变换 | log1p | 与 `controls_sample.json` 同尺度（>0 占比 ≈3%） |
| 基因空间 | 36,129 → **18,238**（k562 映射） | 映射率 ≥99%；未命中丢弃 |

### 1.3 Source 与先验

- Source：定深 log1p 后表达降序 **top-1000**（恰好 1000、全大写、无重复）。
- 先验（主）：`Mean Global prediction:` = 训练折内其它条件的平均 δ 加到 x_pre 上（`--prior global --prior-mode train_only`）。
- 敏感性：`cellline`（训练折内）、`perturbation`（需要配对药）、`unconditioned`。

### 1.4 Prompt 三臂（逐字模板见 docs/80 §1.6）

```
使用者 turn：
[Drug name / Drug SMILES / Concentration / Drug description]
[Cell name / Cell line description]
Source: <top-1000 空格拼接>
Mean Global prediction: <同序的 x_base top-1000>
Target:
```

- 药物：`chemotherapy + tislelizumab`，`Concentration: clinical standard dose`（剂量单位按论文要求写清）。
- 细胞：`Cell name: <celltype>`、`Cell line description: NSCLC patient-derived <celltype> cells, pre-treatment`。

### 1.5 生成参数（Stage-1 冻结，不微调）

| 参数 | 训练用 | 评估用 |
|---|---|---|
| max_new_tokens | **8,192** | **8,192** |
| M（每条件采样） | **1** | **3 → 10** |
| temperature / seed | 0.7 / 0 | 0.7 / 0 |
| batch | 4 | 4 |
| dtype | bf16（fp16 出 NaN） | bf16 |

- 单条件耗时：≈65 s（M=1）；15 条件 × M=3 ≈ **50 分钟**；× M=10 ≈ **2.7 h**。
- 验收：短列表（<50 条）比例 >10% 判该批无效；每条 sha256 入 `meta.json`。

---

## 2. decoder 微调（Stage-2）

### 2.1 主口径命令（待执行）

```bash
python code/scripts/train_decoder.py \
  --pseudobulk datasets/atlas-zuominglei/pairs/cohort_pairs.npz \
  --outputs    datasets/atlas-zuominglei/pairs/gen_micro \
  --out        model/decoders_local/zuominglei_final \
  --task-index 7 --epochs 1 --batch 4096 --lr 1e-3 --alpha 50 \
  --cap 150 --prior global --prior-mode train_only --x-base prior \
  --split-by patient --holdout-patients P12,P13,P16
```

### 2.2 三条敏感性（只改一项）

| 编号 | 改动 | 目的 |
|---|---|---|
| S1 | `--cap 0` | 验证「cap 是不是在掩饰问题」 |
| S2 | `--epochs 6` 与 `--epochs 15` | 实例对齐（≈6 万/15 万行），证明放量不涨分 |
| S3 | `--init model/decoders/k562/model.safetensors` | 第三方常用做法，看是否 +0.05 以上 |

### 2.3 产物

```
model/decoders_local/zuominglei_final/
├─ model.safetensors     # 2,619 参数
├─ config.json           # input_dim 13, hidden [32,32,32]
├─ baseline.npz          # fold-local Δ̄ + S=6,210
└─ provenance.json       # 9 字段（见 docs/87 §5）
```

---

## 3. 评估（G1–G5）

- 条件：15 个留出条件（§1.1）；**先 M=3 出结论，M=10 补充**。
- 指标：`r_listed`（主）、`r_all`、`NR`、`sign_acc`、`overlap100`；配对 bootstrap 1,000 次。
- 并列基线：mean-shift、`cellline` 先验、频率（drug-blind）、打乱标签、恒 up。
- 闸门：G1 `r_model > r_prior`（CI 下界>0）；G2 `r_all` 不拖累（差值 CI 下界 > −0.01）；G3 `sign_acc ≥ 0.52` 且 `overlap100 ≥ 0.05`；G4 跨条件 Spearman ≥ 0.1；G5 Track-B（真值列表）r ≥ 0.5。
- 输出：`reports/decoder_final.json` + `docs/90a-decoder-results.md`（G1–G5 表、敏感性四行、provenance）。

---

## 4. 执行序列与资源

| 步 | 动作 | 时长 | 显存 |
|---|---|---|---|
| E1 | 训练主口径 | 1–2 min（CPU） | — |
| E2 | 三条敏感性 | 6–10 min（CPU） | — |
| E3 | M=3 生成（15 条件） | ≈50 min | 17–18 GiB |
| E4 | 解码 + 评估 + 基线 | 5 min（CPU） | — |
| E5 | M=10 补充（仅进最终表条件） | ≈2.7 h（或按需子集） | 17–18 GiB |
| E6 | 九图 + HTML + 文档 + 推送 | 10 min | — |

---

## 5. 失败与回退

| 现象 | 处理 |
|---|---|
| G1 NOT SHOWN | 照实写「未复现」；用 G5（oracle 0.907）说明瓶颈在 Stage-1；不调参硬凑 |
| 生成短列表 >10% | 该批作废重跑；记录到 `meta.json.qc` |
| M=3 与 M=10 结论相反 | 以 M=10 为准，同时报告方差（同条件 10 条的 δ̂ std） |
| cap0 明显更好 | 主口径改为无 cap，并在偏离表更新理由 |

---

## 6. 与论文 / 第三方的偏离（逐条）

| # | 偏离 | 理由 | 缓解 |
|---|---|---|---|
| D1 | cap150 | 论文无规定；第三方 S4 报 13/13 decoder 尾部符号翻转 | S1 无 cap 敏感性 |
| D2 | fold-local Δ̄ | 论文用数据集全局；留出病人会泄漏 | `train_only`，`full` 仅敏感性 |
| D3 | S=6,210（聚合伪 bulk 中位） | 论文未写对象；与「dataset-specific median」一致 | 10,000 敏感性 |
| D4 | 每队列一个 decoder | 论文按数据集/细胞系 | 已在报告注明 |
| D5 | M=3 先行 | 论文 M=10 | M=10 补充后以 M=10 为准 |

---

## 7. 确认清单（你勾选后我开跑）

- [ ] 输入：微伪 bulk k=3、S=6,210、18,238 基因、top-1000 Source、global 先验（train_only）
- [ ] 生成：8,192 token、M=1 训练 / M=3 首评 / M=10 补充、T=0.7 seed 0 batch 4
- [ ] 训练：1 epoch、batch 4,096、lr 1e-3、α=50、task 7、cap150、fresh init
- [ ] 敏感性：cap0 / epochs 6&15 / k562 init
- [ ] 评估：15 个留出条件（P12/P13/P16 × 5 类型）、四基线并列、G1–G5
- [ ] 交付：`reports/decoder_final.json` + 九图 + HTML + `docs/90a-decoder-results.md`
