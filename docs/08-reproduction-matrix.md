# 论文成果对照表：要复现什么、我们到哪一步

> 目标：把 CellGemma 论文里**每一个可验证的产物**列成清单，标注「怎么复现 / 需要什么 / 当前状态」。
> 编号沿用论文：Figure 1–6、Table M.1–M.4（Methods 附录）、以及正文提到的 32 个 benchmark setting。
> 状态口径：`✅ 已完成`、`🟡 部分`、`⬜ 计划`、`⛔ 不可复现`（并写明原因）。

---

## 一、正文图

### Figure 1 — Overview of CellGemma（架构示意）
| 子图 | 内容 | 复现方式 | 需要 | 状态 |
|---|---|---|---|---|
| 1a | 输入（baseline cell sentence + perturbation + 可选先验）→ LM → 有符号残差 | 用我们的 prompt 契约 + decoder 语义还原，画成数据流图 | 无（我们已有 docs/02） | ✅ 已用 `docs/01-input-contract.md`+`docs/02-decoder-semantics.md` 复述，架构图待画 |
| 1b | 两段式：Gemma-4-E4B → 残差列表 → dataset-specific decoder | 同上 | 权重（已有） | ✅ |
| 1c | 13 个 decoder 覆盖的数据集与模态 | 从 `weights/decoders/` 枚举 + config | 权重 | ✅ 已核对 13 个目录 |

### Figure 2 — Benchmark framework & aggregated performance（核心图）
| 子图 | 内容 | 复现方式 | 需要 | 状态 |
|---|---|---|---|---|
| 2a | 32 setting 的 raw PearsonΔ 热图（方法 × setting） | `code/figures/make_figures.py fig2`，输入 `data/figures/benchmark.json` | 10 个数据集的公开数据 + 各 baseline 复算 | ⬜ 框架已建，待数据 |
| 2b | Benchmark Score / Normalized Recovery 两列汇总 | 同 `metrics.normalized_recovery` + `benchmark_score` | 同上 | 🟡 指标实现+单测已完成（`test_replication.py`） |
| 2c | 前瞻验证（GPNMB 靶点-药物一致性） | 需要 19,880 个敲低 + 15,000 化合物的虚拟筛选 | 完整推理预算（约 900 GPU·h） | ⛔ 规模不可行；只做小规模复演 |

### Figure 3 — 生物学信号（DEG R²、相关性散点）
| 子图 | 内容 | 复现方式 | 需要 | 状态 |
|---|---|---|---|---|
| 3a | 预测 delta vs 真实 delta 散点（每点一个扰动） | `fig3_scatter`，从 `runs/*/settings.jsonl` + 预测矩阵画 | 一个可跑 setting 的预测 | ⬜ 等 G3 首个 setting |
| 3b | DEG R²@k=20/100 | `metrics.deg_r2` | 同上 | 🟡 已实现 |
| 3c | 与 baseline 的逐基因对比（top DEG 的符号/幅度） | `fig3_scatter --topk` | 同上 | 🟡 已实现指标，待出图 |

### Figure 4 — 数据广度消融（5%/10%/25%/50%/100% 训练数据）
| 内容 | 复现方式 | 需要 | 状态 |
|---|---|---|---|
| 五个不同训练比例 checkpoint 在同一 benchmark 上的曲线 | 用官方发布的 **ablation checkpoints**（若发布）复算 | 论文未声明公开这 5 个中间 checkpoint | ⛔ 需权重；拿不到就只能用 100% 版本复现端点 |

### Figure 5 — 虚拟基因/药物筛选（GPNMB 提名）
| 内容 | 复现方式 | 需要 | 状态 |
|---|---|---|---|
| 19,880 敲低 × 10 采样 + 15,000 化合物，按「同时上调 GPNMB」排序 | `replicate.py --labels <全基因组>` 的批量版 | 约 900 GPU·h + Tahoe 化合物 SMILES 表 | ⛔ 全量不可行；🟡 抽 200 个基因复演排序逻辑 |

### Figure 6 — 湿实验验证（CAR-T 杀伤）
| 内容 | 复现方式 | 需要 | 状态 |
|---|---|---|---|
| 5 个化合物实测 + CAR-T 杀伤曲线 | **不可能复现**（需细胞实验） | 湿实验 | ⛔ 明确写入报告 |

---

## 二、Methods 表（可直接复现的部分）

| 表 | 内容 | 我们的实现 | 状态 |
|---|---|---|---|
| M.1 | 元数据字段顺序（Drug/Gene/Cell/Source/Prior/Target） | `code/cellgemma_qa/prompt.py` 的 5 种 regime + 契约检查 | ✅ |
| M.2 | 5 种条件化 regime 的指令文本与先验标签 | 同上，`REGIMES` dict；`check_prompt_contract` 单测 | ✅ |
| M.3 | 基因扰动块（kind + STRING KG + description + cell） | `build_gene_text(strict=...)`；缺 KG 时显式降级 | ✅ |
| M.4 | 各数据集预处理参数（k 邻域 / 目标深度 / DEG 阈值） | `replication/dataset.py::load_h5ad` + `_maybe_log1p`；参数表待固化进 `configs/datasets.yaml` | 🟡 |
| 式 M.9 | decoder 有界变换（非对称指数 + ε） | `decoder.bounded_shift`，与官方差 3.3e-07 | ✅ |
| 8 维 task one-hot | 7 = mean_global 残差 | `TASK_ONEHOT_GUESS`，bn 统计量反推验证 | ✅ |

## 三、32 个 benchmark setting（逐项）

论文口径：10 个数据集 × 7 种泛化 regime（unseen cell context / novel MoA / combinatorial …）= 32 个可评估 setting；跑不了的 setting 记 0 分。

| # | 数据集 | 模态 | 复现所需数据 | 可得性 | 状态 |
|---|---|---|---|---|---|
| 1–3 | Tahoe-100M | 药物 × 细胞系 | `tahoebio/Tahoe-100M`（HF，gated，需同意条款） | 需申请 | ⬜ |
| 4 | EmeraldBay | 药物 | scPerturb / 原论文附表 | 公开 | ⬜ |
| 5 | SciPlex | 药物（A549/K562/MCF7） | scPerturb `SciPlex3` | 公开 | ⬜ |
| 6 | L1000 | 药物（跨细胞系） | LINCS L1000（CLUE API） | 公开但需申请 key | ⬜ |
| 7 | Parse PBMC | 细胞因子 | scPerturb `Parse2022` | 公开 | ⬜ |
| 8–9 | Nadig & Replogle K562 | 遗传（CRISPRi） | scPerturb `Nadig2023` / `Replogle2022` | 公开 | 🟡 下载中（g3-data） |
| 10–11 | Norman 2019 | 遗传（CRISPRa，组合） | scPerturb `Norman2019` | 公开 | 🟡 下载中 |
| 12 | VCC | 遗传（Arc challenge） | `arcinstitute/vcc` | gated | ⬜ |
| 13 | TISCH2 TME | 临床队列 | TISCH2 网站导出 | 需申请 | ⬜ |
| 14 | Dong PBMC | 临床 TME | 原文附表 | 公开 | ⬜ |
| 15–32 | 上述数据集的 7 种切分组合 | — | 由 1–14 派生 | — | ⬜ |

> 说明：32 个 setting 不是 32 份独立数据，而是「数据集 × 切分方式」。只要拿到 1–14 的原始矩阵，切分逻辑在 `replication/splits.py`（待写）。

## 四、工程契约（论文没画图，但复现必须过）

| 项 | 数值 | 出处 | 状态 |
|---|---|---|---|
| 基因 token 覆盖率 | 18,238/18,238 = 100%（K562）；tahoe 19,720 同 | `docs/01-input-contract.md` | ✅ |
| prompt 长度 | tokens ≈ 231 + 4.0×n；16K ≈ 4,036 基因 | 同上 | ✅ |
| Source 硬闸门 | `k_source=1000`（传 8,000 仍 4,231 token） | 同上 | ✅ |
| 吞吐 | 65 s/细胞，4 并发 58.6 tok/s，峰值 15.9 GB | `docs/03-throughput.md` | ✅ |
| 输出契约 | 唯一率 89.2%，长尾重复 14.2%，靶基因 1/28 | `docs/04-output-contract.md` | ✅ |
| decoder 修复 | 双 BN 去重后 r: −0.96 → +0.30 | `docs/02-decoder-semantics.md` | ✅ |
| 官方一致性 | 与官方 forward 差 3.3e-07 | 同上 | ✅ |

## 五、优先级（按「信息量 / 成本」排序）

1. **F3a + F3b（DEG 相关性与 R²）**：只要一个公开数据集 + 真实样本，产出最有说服力，且能回答「49% 是否可复现」。
2. **F2b（NR 汇总）**：在 1 的基础上扩到 3–5 个 setting，得到可比的 NR 区间。
3. **F1/契约/吞吐**：已完成，作为工程证据。
4. **F5 小规模复演**：抽 200 个基因，验证「排序逻辑」而非「全基因组提名」。
5. ⛔ F4（缺 checkpoint）、F6（湿实验）、F2c 全量（900 GPU·h）：在报告里明确写「不可复现及原因」。

## 六、当前阻塞

- 真实数据：`g3-data` 正在 212 上下载 scPerturb（Norman/Nadig），完成后即可跑第一个 F3 setting。
- 基线复算：mean-shift 我们自己算；其他 7 个模型（scGPT/C2S/TxPert/STATE/GEARS/Tx1/MLP/Rhaister）不重训，引用论文数值并在图里标注来源。
- 图 2 的 baseline 列：只画我们复算的 mean-shift + 论文报告的 CellGemma，不伪造其他模型。
