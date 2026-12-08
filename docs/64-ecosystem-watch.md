# 64 · CellGemma 生态巡检（官方 + 第三方）

> 定时任务 `schedule-25b0067e`（每天 09:00 / 21:00）追加条目；每条 ≤5 行，只记有量化结论或方法可复用的。
> 规则：不写「有个新仓库」，只写「它给出了什么数字 / 什么方法 / 是否打赢 mean-shift / 对我们哪条实验有启示」。

---

## 2026-12-08 09:55（Asia/Shanghai）

### 1. `TimeLordRaps/cellgemma-plus`（12-08 00:30，HF adapter + Space）
- **首个公开声称在 K562 上打赢 mean-shift 的**：零拟合 Empirical-Bayes **Wiener SNR 收缩** + `effective_len_floor=550`。
- 公式（论文 §5.3，原文已存 `research/cellgemma_plus_paper.md`）：
  `w_i = μ_i² / (μ_i² + τ σ_i² + ε)`，`r̂_i = μ_i · w_i`，`Δ̂ = max(−x_ctrl, Δ̄_global + 0.5·r̂)`；默认 `τ=1.0, ε=1e-8, residual_weight=0.5`。
- 数字：K562 N=50 unseen **0.2965 vs raw 0.2282**（配对 +0.0684，CI[0.0475, 0.0895]），**41/50 vs mean-shift**（+0.0549，CI[0.0308, 0.0803]）；零拟合 38/50 vs MS；PIE_tahoe 19/20。
- 启示：**零训练成本**的幅度收缩杠杆；与我们的「δ 幅度被低估（0.0047 vs 真值 0.085）」互补，可立即在我们 15 个留出条件上试。

### 2. `cwlachap/cellgemma-ranking-ood`（12-08 00:25 更新）
- 标题即结论：「CellGemma fails silently: **Source 构造约定**（而非细胞身份）决定不终止」；Kendall τ 构造筛 + BICR6 L1000 弱化合物排序信号。
- 启示：我们的「42% 短列表」与它的 non-termination 是同一现象的两端；其 `two_arm/PROTOCOL.md` 的预注册写法可直接抄。

### 3. `sunpunggi1/auditcell`（12-08 00:49）
- 13/13 decoder 数学审计（rank 截断最高 −62.6%）、SMILES vs Name **12/12 `SMILES_WINS`**、芳香 vs Kekulé r=0.291、随机合法 SMILES 致 **73.3% 符号翻转**、bf16 vs NF4 r=0.851。
- 启示：**药名 → SMILES 是一个被独立验证的强杠杆**（我们当前只传药名）；化疗药可用代表分子（培美曲塞/卡铂）做敏感性分析。

### 4. 其它新仓库（无量化结果，仅登记）
`bryanquocle/cellgemma-audit`、`longswordinhand/cellgemma-audit`、`yangsitaoasprin/cellgemma-lactylation-audit`、`james-lopez/astrocytoma`、`DeshengKong/cellgemma-glioma-bridge`、`Helya-zeighami/cellgemma-platform`、`recepsirin/vitiligo-initiative`、`chloeeweyer/cannabinoid-perturbation-modeling`。

### 5. 与我们实验结果的对齐检查
- 我们昨日在 15 个留出条件上的结论（Wiener 未测、δ 幅度偏小、`N_up/N_down` 改训练统计量无差异）与 cellgemma-plus 的机制解释**不冲突**：他们的增益主要来自「截断列表 → 补 floor → SNR 收缩」这条链，而我们列表未经截断（中位 512），所以只应吃到 Wiener 那一半。
- 下一步（今天）：在 `eval_micro_v2.py` 里加 `--wiener tau,rho`，对 `micro_ho` 的每条件多列表（M=3）做逐基因 SNR 收缩，再算留出 r。
