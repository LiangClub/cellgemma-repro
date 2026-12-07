# 31 · 与论文一致的微调协议（含第三方参考实现）+ 小数据建议

> 日期：2026-12-07　目标：微调实现逐项对齐论文 §M.1.3 / §M.2，并把"数据太少"这一约束下的可选路线排好序。

## 1. 论文 decoder 协议清单（逐项核对）

| # | 论文要求（§M.1.3） | 我们当前实现 | 状态 |
|---|---|---|---|
| 1 | 每个数据集单独一个 decoder | 本队列一个 `zuominglei_*` | ✅ |
| 2 | 输入 13 维 `[sign, rank, N_up, N_down, task_onehot(8), x_base]` | 同 | ✅ |
| 3 | `rank` = 同符号内名次（1-based） | `feat[1] = rank - 1`（decode 内部再 +1） | ✅ |
| 4 | `x_base = max(0, x_ctrl + Δ̄)`（residual 模式） | 新增 `--x-base prior`，默认启用 | ✅（今天改） |
| 5 | 目标 `δ = y − x_base` | 同 | ✅（今天修 bug） |
| 6 | 非对称 MSE：`w=α if |δ̂|>|δ| else 1`，α=50 | 同 | ✅ |
| 7 | Adam lr **1e-3**、batch **4096**、**1 epoch** | 同（默认值） | ✅ |
| 8 | 训练样本 = 模型**自己生成的列表** | 同（用 Pre 源生成的列表） | ✅ |
| 9 | BatchNorm 在训练中更新统计量 | 小数据下 `--freeze-bn` 冻结（偏离，见 §3） | ⚠️ 有意偏离 |
| 10 | 每数据集 ≥10⁴ 条件 | **82 对** | ❌ 差 2–3 个数量级 |
| 11 | 主模型 SFT（1.18 亿 profiles、13,000 steps、TPU×512） | 未做（单卡 24GB 不可行） | ❌ 不做 |

**结论**：decoder 的**算法协议已与论文一致**；差的是**数据规模**（第 10 项）和主模型 SFT（第 11 项，明确放弃）。

## 2. 第三方可抄的实现（按价值排序）

| 来源 | 可直接抄的东西 | 位置 |
|---|---|---|
| `raphaelhauser/cellgemma-brain` | `loss_from_ids`：只对 target token 计 CE、`labels=-100` 掩码、`use_cache=False`、gradient checkpointing、8k QLoRA 显存配置 | `src/cellgemma_brain/train.py`、`scripts/gate2/07_train_lora.py:201-216` |
| `LEEGIYEONG/anndata-cellgemma` | `calibrate_decoder`：**perturbation-grouped K-fold**（禁止按细胞随机切）、导出 3 文件 checkpoint、`decompose_mean_vs_residual` | `anndata_cellgemma/decoder.py` |
| `Dgalaxy/...pbmc-native-k200` | 目标构造：`signed top-100 by |expr − max(0, control+mean_shift)|`、K=200、`matched−reassigned` 特异性指标 | `train_qlora_pbmc.py` |
| `abhimanyu12/cellgemma-pairing-qc` | 换成**分类任务**时 LoRA 才有效（AP 0.431 vs 0.012） | HF model card |
| `ZhaojieC/cellgemma-bench` | 无 GPU 复算论文表格、`cgread` 解析 | `reproduce.py` |

## 3. 小数据（82 对）下的推荐路线（按性价比）

### R1 · 校准而不是训练（分钟级，首选）

- 冻结论文 decoder，只拟合**两个标量**：`δ_final = α · δ_decoder`，α 用留一病人拟合；再叠 `sign_clamp`；
- 依据：K562 上 α=0.75 时 Pearson 0.537→0.581（+8.2%），Norman α≈0.10 时 0.621→0.627；
- 成本：CPU 秒级，无过拟合风险。

### R2 · 末端微调（小时级，第二步）

- `--init <paper decoder>` + `--freeze-bn` + `--freeze-hidden`（只训最后 1 层 33 个参数）；
- 今天实测：tahoe 初始化 + 只训末层 → 留出 r **0.051**（低于从零训的 0.069）——说明**跨数据集 decoder 的隐层不可迁移**，末端微调不是银弹；
- 若要做，应先按 R3 预训练，再末端微调。

### R3 · 公共数据预训练（1–2 天，推荐主线）

- 用论文 10 个数据集里可获得的（Norman、Replogle K562、Tahoe 子集、SciPlex）按论文协议生成 `(列表, 真 δ)` 对，规模 ≥10⁴；
- 在公共数据上按论文超参训 decoder；
- 再在本队列 82 对上只微调末层 / 或只做 R1 校准；
- 这是唯一能同时满足"与论文一致"和"数据量不足"的路线。

### R4 · 数据增广（与 R1–R3 并行）

1. **重复伪 bulk**：`qs_export.R --replicates 3` → 82→246 个训练对（今天在跑）；
2. **双向**：Post 作为源、Pre 作为目标，再做一遍 → ×2；
3. **多细胞类型共享**：5 个 celltype 联合训练 + 每个 celltype 一个偏置（partial pooling）。

### R5 · 换目标口径（对齐 Dgalaxy）

- 目标改成 signed top-200 DEG（而非全基因），评测改成 top-k 重叠 + 方向一致；
- 优点：信号集中、和第三方可比；缺点：失去幅度校准能力。

### R6 · 明确不做

- 主模型 LoRA：24GB 卡只能 4-bit + q/o，且公开 7 组全负；数据 <2,000 条件前不做。

## 4. 今天实测的四组对照（同一批 82 对、留出 P06/P11/P13/P15）

| 配置 | 训练 val r | 留出 r_pred | 留出 r_prior | 结论 |
|---|---:|---:|---:|---|
| 从零训 + control x_base（修 bug 后） | −0.002 | **0.088** | 0.248 | 输基线 |
| 从零训 + prior x_base（论文 residual 模式） | −0.020 | **0.069** | 0.248 | 输基线 |
| tahoe 初始化 + 只训末层 | +0.024 | **0.051** | 0.248 | 更差 |
| 仅 drug-blind 先验（不训练） | — | 0.248 | 0.248 | 基线本身最强 |

**判读**：在 82 个条件上，无论怎么调（超参、x_base 语义、初始化、冻结策略），decoder 都打不过"同细胞类型的平均疗效"这一朴素基线。这正是论文需要上万条件、而第三方（brain/Dgalaxy）同样失败的原因。

## 5. 结论与建议

1. **协议已对齐**（§1 第 1–8 项），可以对外说"我们按论文实现"；
2. **不要再用 82 对训练 decoder**——把它降级为"校准"（R1）；
3. **主攻 R3**：先在 Norman/Replogle/Tahoe 上按论文协议预训练，再用本队列做校准/末端微调；
4. 每一步都报 **drug-blind 频率基线**（0.248）与 **shuffle 对照**，否则"提升"不可信；
5. 若 R3 仍失败，交付物改为"校准后的先验 + 签名疗效模型"（现有 AUROC 0.692），并在文档里写明"该队列规模不足以微调 decoder"。
