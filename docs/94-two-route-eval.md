# 94 · 双路线评估方案：Route 1 零样本 vs Route 2 微调

> 2026-12-08 定。目标：**同一切分、同一指标、同一外部队列**，把「直接用官方 decoder（零样本）」与「队列微调 decoder」并排比较；外部验证两条路线都做，做不了的写明理由。

## 1. 两条路线定义

| 路线 | Stage-1（生成列表） | Stage-2（解码） | 训练 | 现状 |
|---|---|---|---|---|
| **R1 零样本** | 官方 CellGemma 权重，prompt 不变 | **官方 13 个 decoder** 任选 + 「不解码」直读 | 无 | 本方案启动 |
| **R2 微调** | 同 R1（Stage-1 冻结） | 队列自训 decoder | 81（A 轨）/ 333（B 轨） | 进行中（decoder-eval / gen-runner） |

两线共用：输入（微伪 bulk → S=6,210 → 18,238 → top-1000）、切分（P12/P13/P16 留出）、生成参数（8,192 token、T=0.7、seed 0）。

## 2. R1 的四个变体（都要报）

| 变体 | 解码方式 | 说明 |
|---|---|---|
| R1-a | 官方 `k562` decoder | 官方 CRISPRi 数据训练的「最干净」的一个 |
| R1-b | 官方 `tahoe` decoder | 药物数据训练（与我们的化疗场景最近） |
| R1-c | 官方 13 个全跑，报 top-3 | 选型敏感性 |
| R1-d | **不解码**：直接读列表（sign × 1/rank 或 sign × 1） | 对照「decoder 是否必要」 |

## 3. 指标（与 R2 完全一致）

`r_listed`（主）、`r_all`、`NR`（相对 mean-shift）、`sign_acc`、`overlap100`；配对 bootstrap 1,000；五基线（mean-shift、cellline、频率、打乱、恒 up）。

## 4. 外部验证

| 队列 | 类型 | 可行性 | 做法 |
|---|---|---|---|
| GSE343205 | NSCLC 新辅助免疫+化疗 **bulk** TPM，128 例（MPR 20） | **可做** | 训练前 TPM → 基因空间映射（18,238 覆盖率报出）→ CP10K 近似 → top-1000 → 生成 → R1/R2 解码 → 签名位移/检索指标；疗效指标走 L0（不进本次 R1/R2 比较） |
| GSE207422 | NSCLC 单细胞 + bulk | **单细胞部分不可用**：治疗前且带 MPR 标签只剩 2 样本 0 MPR | 只用 bulk（24 例）做同样的 R1/R2 解码；单细胞部分写「不可验证及原因」 |
| 内部留出（A/B 轨） | 单细胞 | 可做 | 15 / 55 条件，作为「内域」对照 |

外部验证的差别要写清楚：**外部队列是 bulk（非微伪 bulk），细胞类型信息缺失** → R1/R2 只能用「病人级」条件，与内部「病人×细胞类型」不同粒度；报告要单列。

## 5. 委派与依赖

| ID | 任务 | 执行体 | 依赖 | 产物 |
|---|---|---|---|---|
| R1-i | 内部 R1 评估（15 留出条件，四个变体） | **route1-agent（CPU）** | gen_a_hold `_DONE` | `reports/route1_internal.json`、`docs/95-route1-internal.md` |
| R1-e | 外部 R1 评估（GSE343205 / GSE207422 bulk） | **external-agent** | GPU 空闲（B 轨生成后） | `reports/route1_external.json`、`docs/96-external.md` |
| R2-i | 内部 R2 评估（A/B 轨） | decoder-eval（进行中） | gen_a_hold / gen_b_* | `reports/decoder_a.json`、`decoder_b.json` |
| R2-e | 外部 R2 评估（同一批外部条件） | external-agent | R2 训练完成 + GPU | `reports/route2_external.json` |
| 汇总 | 双线对照表 + 图 | 主控 | 以上全部 | `docs/97-route-comparison.md` |

## 6. 判定

- 主判定：**R2 优于 R1** 需在内部留出上 `r_listed(R2) − r_listed(R1) ≥ +0.05` 且配对 bootstrap CI 下界 > 0。
- 外部判定：只报「可验证/不可验证 + 数值」，不做显著性结论（样本量不足）。
- 若 R1 与 R2 都低于 mean-shift：结论写「两条路线均未复现论文幅度优势」，并给出「列表层强/幅度层弱」的证据链。

## 7. 资源

- R1-i：CPU，分钟级（列表已有）。
- 外部生成：每条件 65 s（M=1）～3.3 min（M=3）；GSE343205 128 例 → M=1 约 2.3 h；M=3 约 7 h。**排在 B 轨之后**。
- 显存：与 gen-runner 串行，避免 PLE 卸 CPU。

---

## 5.4 控制组（与 R1 并列，不可省）

「模型列表有信息」只有相对控制组才成立。四类控制组全部从**同一批真实列表**离线构造，不额外花 GPU：

| 控制组 | 构造 | 回答的问题 |
|---|---|---|
| **C-rankonly** | 丢掉基因身份，只按位次构造 `+01,+02,…`（或对给定种子生成的名次序列），用同一 decoder | 信息在「名次形状」还是在「基因身份」？ |
| **C-signonly** | 保符号、名次全 1（即 sign×1） | 符号本身有信息吗？ |
| **C-shuffle** | 打乱列表内基因名、保留符号与名次 | 基因身份是否可替换？（与 ours 比 Δr） |
| **C-meanrev** | 只用 `clip(x_pre+Δ̄,0)` 作为预测，不解码 δ̂ | 我们是否只是复现了回均值？（meanrev 全基因 0.525 vs 官方 k562 0.074，必须并列） |

**判读规则**：
- `R1 > C-meanrev` 才算「模型给了超出先验的信息」；
- `R2 > max(R1, C-meanrev)` 才算「微调有增益」；
- `R2 > C-shuffle` 才算「decoder 真的在用基因身份」；若 `R2 ≈ C-shuffle`，结论只能是「decoder 学到的是名次/符号分布，不是基因特异」。

## 5.5 外部队列必须的对照（给 external-agent）

GSE343205/GSE207422 上除「CellGemma 列表→签名」外，必须并列三个基线：

1. **B-clinical**：年龄/性别/吸烟/组织学/方案/PD-L1 的 logistic（我们内部已测：临床 22 维 CV 0.633）；
2. **B-signature**：预处理签名（cytolytic/proliferation 等）logistic，**不使用 CellGemma**；
3. **B-random-list**：随机基因列表 → 同一管线。

「CellGemma 路线」只有在 **AUROC 高于 B-signature 至少 0.05 且 DeLong p<0.05** 时才能写成「有增量」；否则只能写「与预处理签名等效/更低」。
