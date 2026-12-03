# 生态扫描（2026-12-03）与基于公司产品定位的最优思路 / 预实验

> 扫描口径：GitHub Search API（经 212 执行，`q=cellgemma`，sort=updated，2026-12-03 09:36），
> 逐个读 README（API `/repos/{r}/readme`）。上一次同类扫描是 2026-12-02 上午（16 个仓库）。
> 本文分三块：**A 生态事实**、**B 对我方定位的含义与最优思路**、**C 预实验清单（可直接派工）**。

---

## A. 生态事实（截至 2026-12-03 09:36）

### A1 数量与趋势
- `q=cellgemma` 命中 **41 个仓库**（24 小时前 16 个，**2.6×**）；其中 2026-12-02 之后新建 **27 个**。
- 仍然 **0 个**仓库完整复现论文的 32-setting 基准；**0 个**给出可复现的 NR/benchmark 脚本 + 预注册。
- 重心从「跑起来」转向**审计**：24 小时内出现 4 个独立审计（xray、audit、microglia-eval、chemistry-bench），全部是「单点深挖 + 发现缺陷」，没有一个是「端到端可复现评测」。

### A2 分类清单（只列对我们有用的）

| 类型 | 仓库（创建/更新） | 一句话结论 | 对我们有用的一条 |
|---|---|---|---|
| 审计·decoder | `antoine-olivier/cellgemma-xray`（12-02） | **13/13 个 decoder 在列表尾部把 `+GENE` 解成负残差**；根因是 α=50 的非对称 MSE + 「DEG 入选口径 vs 残差符号口径」错配（Table M.4 vs Eq. M.8）；给 drop-in 补丁 | 我们的 E9（residual）与 rank 改善方向一致；**符号补丁必须做**，且要在 decoder 层做 |
| 审计·模态 | `pranay7863/cellgemma-audit`（12-02，Zenodo DOI） | 665 次模拟：A549 药物域内机制聚类 **AUROC 0.96**（mTOR），但**跨模态 CRISPR→药物靶点塌到随机 0.50**；12×12 Ridge 线性子空间可部分救回 | **别在基因扰动上学药物**；产品场景①（药效排序）应先用药物域 |
| 审计·失败模式 | `raphaelhauser/cellgemma-microglia-eval`（12-02，L4/vLLM） | 零样本小胶质细胞：能排序但会幻觉、串系、**依赖药名词法而非 SMILES** | 输入必须强制 SMILES + 规范化；输出要过「谱系合理性」检查 |
| 基准·化学 | `dsugurtuna/cellgemma-chemistry-bench`（12-02，772 次 8192-token GPU 跑） | SMILES 规范化（RDKit 芳香 vs Kekulé）显著影响结果；8192 有 EOS 失控；组合**对 prompt 顺序敏感**；29 候选湿实验 | 组合场景必须先做「顺序敏感性」测试；SMILES 统一到一种规范化 |
| 基准·aging | `edmundman/cellgemma-age`（12-02，3090 16.3 GB 峰值） | 虚拟扰动让线性 aging clock 爆炸（−20.8~+72.6 岁），根因是 810 个 SD<0.001 的基因；秩归一化修复 | **峰值显存与我们完全一致（16.3 GB）**，说明我们的 G1 数字可对外引用；下游指标要先做稳健性 |
| 复现·硬件 | `karton101712-star/cellgemma-apple-silicon-reproduction`、`bespokeontology/cellgemma-e4b-tpu`、`lhemerly/cellgemma-webgpu`、`tinhnhatpham/cellgemma-8gb-immunotherapy` | BF16 Apple Silicon / TPU 3432 tok/s / WebGPU Q4 / 8 GB 4-bit | 部署不是壁垒；**8 GB 4-bit 的存在意味着客户侧轻量演示可行** |
| 负结果 | `di-omics/cellgemma-knockdown-check`、`luffy-2606/cellshift-drug-response`、`shravan1996/generative-ai-cellgemma-screen` | 20 个 K562 敲低：模型 0.110 vs 自带先验 0.152 vs 其它扰动均值 **0.170**；sci-Plex3 未见细胞系：Ridge 2.36 vs 全局均值 2.50，**bootstrap 无法区分**；「均值打败七个模型」 | **与我们 G3 同构**：mean-shift 是真正对手；这不是我们做错了，是领域现状 |
| 应用·同质化 | `TheMemeticist/…-open-repurposing`（2,440 老药）、`nminusonee/…-experiments`（agentic 递归 5 轮）、`edmundman/…-media`、`difflabai/osteoporosis-perturb-gan`、`orimur22/*`、`radutanasa/…-lusc-bench`、`GMGloeb/myelin-…` | 12-02 一天内冒出十来个「某病 + 某药 + in silico 筛选」 | 这条赛道已拥挤；**再做一个筛选没有差异化** |
| 工具 | `samctensen/cellgemma-kit`、`Fazmin/cellgemma-workbench`、`ayushgml/cellscreen`、`kaznaritanaka-ctrl/Gemma-Research` | prompt/解析工具、桌面壳、自然语言→spec→Colab 管道 | 工具层也被占了；我们的差异只能在**评测方法与可复现性** |

### A3 五条生态结论
1. **审计已取代「跑通」成为热点**，但都是单点（decoder / 模态 / 下游指标），**没有端到端、带预注册、能复跑全部 32 setting 的评测**——这是空位。
2. **模型的能力边界已由多方独立确认**：药物域内强（AUROC ~0.96）、跨模态弱（0.50）、基因扰动弱（输 mean-shift）、组合对顺序敏感、SMILES 敏感、decoder 尾部符号反转。
3. **mean-shift 是所有人的共同对手**：我们（0.185 vs 0.439）、cellshift（Ridge vs 全局均值）、shravan（均值打败 7 模型）三家独立得到同一结论。
4. **硬件不再是壁垒**：3090 16.3 GB、8 GB 4-bit、Apple Silicon、TPU 全部有人跑通；壁垒在**数据与评测**。
5. **应用层同质化**：一天内十来个「某病某药筛选」，说明「能跑出候选」不稀缺；稀缺的是「候选可信度与可证伪性」。

---

## B. 基于公司产品定位的最优思路

公司定位（答辩 PPT）：**肿瘤科研端的「假设证伪」引擎**；三场景 = ①药效/联合用药排序、②耐药机制推演、③标志物生成排序；数据 = 公共 8000 万 + 自有 2000 万单细胞；G0.5 四判据。

### B1 我方证据（截至今天）
| 门 | 结论 | 数字 |
|---|---|---|
| G0 契约 | PASS | 18,238/18,238 单 token；`tokens≈231+4n` |
| G1 吞吐 | PASS | 峰值 16.3 GiB；4 并发 58.6、8 并发 72.2 tok/s |
| G2 召回 | FAIL | 靶基因 rank 2,225、符号反；4K/6K/8K 无改善 |
| G3 NR | **FAIL（n=40 已坐实）** | 40 setting：r 0.185 vs 基线 0.439，配对 −0.254，CI[−0.309,−0.188]，胜基线 **1/40** |
| G4 自训 decoder | TODO | 40 条件已就绪 |
| G5 方向 | 需重定义 | 符号 0.215、top-100 0.794 |

> 40-setting 的意义：**不是样本量问题**。昨天 12 个 setting 还能说「n 小」，今天 40 个、CI 上界仍为负，说明在「Norman CRISPRa + norman decoder + global 先验」这条链路上，模型系统性输给 mean-shift。

### B2 三条路线对比
| 路线 | 做法 | 预期 | 判断 |
|---|---|---|---|
| **A 端到端直出** | 模型生成列表 → 直接当预测 | 现在全面输基线 | **放弃**（生态三家同结论） |
| **B 模型 + 收缩 + 校准** | `α·pred + (1−α)·mean-shift`，只给 top-k + CI | α=0.4 时 0.305 vs 0.269（n=12，不显著；n=40 待出） | **作为交付形态保留**，不作为能力主张 |
| **C 领域内自训 decoder + 口径修正** | 自训 2.5k 参数 decoder（1 epoch/<1h）；DEG 口径、SMILES 规范化、符号补丁 | 外部证据指向「误差主要在 decoder 与口径，不在 backbone」 | **推荐主线**（见 B3） |
| D 定向解码 | logits 约束到合法基因 token + 符号 | 工程量大、收益未知 | 作为 C 的增强，不单独上 |

### B3 推荐方案：**「领域内校准的排序器」，而不是「虚拟细胞预测器」**
一句话：**用 CellGemma 出候选，用自训 decoder + 口径修正 + 收缩校准把候选变成「可证伪的排序」，对外只承诺排序与不确定性，不承诺表达倍数。**

四条支撑：
1. **模型在药物域内是有效的**（AUROC 0.96，xray/audit 双证），所以场景①先做药物、后做基因；
2. **decoder 是主要失灵点**（13/13 尾部反转、DEG 口径错配、我们 rank 8,000/33,694），自训成本极低（<1h），是投入产出比最高的一步；
3. **mean-shift 必须并列**（生态三家 + 我们），否则任何结论都不可信；这也正好是「假设证伪」的产品语言；
4. **组合场景对顺序敏感**（chemistry-bench），所以场景②必须排在①③之后，且先做敏感性测试。

### B4 场景顺序（建议改答辩顺序）
原答辩：① 药效/联合 → ② 耐药 → ③ 标志物。
建议：**① 药效排序（药物域，模型主场，1–2 周可出对标数字）→ ③ 标志物（跨模态，靠外部先验 + 统计兜底）→ ② 联合/耐药（顺序敏感，最后做）**。
理由：先用模型最强的域建立「可信」叙事，再用统计兜底做「证伪」叙事，最后才碰组合。

---

## C. 预实验清单（P0–P4，可直接派工）

> 全部在 212 容器跑；每个实验先落 `PREREGISTRATION.md` 段落（判据 + 停止条件 + 日期），再跑。

| 编号 | 目的 | 数据/配置 | 成本 | 判据（先写死） | 停止条件 |
|---|---|---|---|---|---|
| **P0** | 40-setting 收尾：确认「收缩」是否真有用 | `runs/20261203-0909-g3-norman-40` + `analyze_blend.py` | 已完成，读结果 | α*∈[0.3,0.5] 且配对 CI 下界 **>0** | 若 CI 下界 ≤0 → 收缩不作为能力主张，只作交付形态 |
| **P1** | 药物域对标：模型在「已知 MoA」上能否排序 | Tahoe-100M A549 子集（gated，需申请）+ `tahoe`/`emeraldbay` decoder；任务：已知 MoA 药物聚类 AUROC + 已知药效对 top-k | 2 天（数据申请另计） | **AUROC ≥0.80**；top-10 命中 ≥3/10；mean-shift 并列 | AUROC <0.65 → 药物域也不成立，回到 B 路线 |
| **P2** | G4 自训 decoder：套用 vs 自训 | Norman 40 条件（已有）→ 扩到 200；1 epoch、batch 4096、α=50、lr 1e-3 | <1 h/次 | r 提升 **≥0.03** 且 NR 提升 **≥0.05**（配对 bootstrap） | 两轮无提升 → decoder 不是瓶颈，转 P3/定向解码 |
| **P3** | 口径与规范化敏感性 | ①DEG 掩码（已有）②SMILES：RDKit 芳香 vs Kekulé ③prompt 顺序（组合正反） | 1 天 | ①②差异 <0.02；③差异 <0.05 | 任一 >0.10 → 该因素必须进产品输入校验 |
| **P4** | 穿刺队列自训（G0.5④） | 自有 200 条件（>200 细胞/条件）+ 1 epoch | 数据 5–7 天 + 训练 1 h | 自训后 r ≥0.69 且 优于套用 ≥0.03 | 达不到 → 队列条件数不足或 QC 不达标 |

### C1 与答辩 G0.5 的映射
- 判据①（mean-shift 稳定增益）→ P0/P2；
- 判据②（跨背景留出、禁随机分）→ P2/P4 的切分（按扰动/按细胞系留出）；
- 判据③（3090 吞吐/显存对照 A10G OOM）→ 已有 G1（16.3 GiB、72.2 tok/s）；
- 判据④（自训穿刺 decoder 工程闭环）→ P4。

### C2 风险
- Tahoe-100M 是 gated 数据集，申请周期不可控 → 可先用公开 SciPlex3（cellshift 用过，非 gated）做 P1 的替代；
- 共享 3090（192 容器在跑）→ 长任务用 `nohup` + 断点续跑（已有）；
- 合规：研究用途、禁临床诊断，输出一律标 in silico。

---

## D. 一页结论（可直接进汇报）
1. 生态 24 小时翻 2.6 倍，但**没人做端到端可复现评测**——空位仍在，但窗口在收窄。
2. 模型边界已被四方独立确认：**药物域强、跨模态弱、基因扰动输 mean-shift**。
3. 我方 40-setting 坐实 G3 失败（胜基线 1/40），**不是样本量问题**。
4. 最优思路：**不做预测器，做「领域内校准的排序器」**——自训 decoder + 口径修正 + 收缩 + 只承诺排序与不确定性。
5. 预实验按 **P0→P1→P2→P3→P4** 推进，每步先写死判据与停止条件。
