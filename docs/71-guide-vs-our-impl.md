# 71 · 对照《CellGemma_Research_and_Finetuning_Guide.md》

对照时间：2026-12-08。来源文件：`C:\Users\User\AppData\Local\Temp\MicrosoftEdgeDownloads\3e20b068-f8aa-4845-a10d-0b3ebbae60f0\CellGemma_Research_and_Finetuning_Guide.md`（319 行）。

## 1. 与实测一致的部分（可信）

| 指南说法 | 我们的实测/官方原文 |
|---|---|
| 8B 总参 / 4.5B 有效 / 16K 上下文 | 一致（7,730,531,370 参数 BF16；4.5B effective / 8B total） |
| 残差式预测（相对群体平均基线） | 一致（`y = x_base + δ`，`x_base = max(0, x_ctrl + Δ̄)`） |
| 5.64 亿细胞 / 500B tokens；10 数据集 / 235 细胞系 / 15,905 扰动 | 与论文 §M.3 一致（CPT 564M 细胞 / 500B tokens；SFT 118M profiles） |
| 32 setting 恢复 49%，群体均值 33%，TxPert 31%，唯一全胜 | 与 Figure 2 / Table A.1 一致 |
| GPNMB 甲状腺癌湿实验 | 与论文一致（5 化合物，NVP-BHG712 上调 GPNMB） |
| 两阶段解耦（Stage-1 列表 + Stage-2 解码器） | 一致 |

## 2. 与实测不一致的部分（需修正）

| 指南 | 实测 |
|---|---|
| 基因 token 20,256 | **19,881** 个基因 token（282,240 词表 = 262,144 句点 + 19,881 基因 + 215 其它 special） |
| 「24GB 单卡可跑百万级虚拟筛选」 | 单流 14–16 tok/s、**65 s/细胞**；4 并发 58.6 tok/s。100 万条件 ≈ **1,800+ GPU·小时**，不是「单卡可及」 |
| Stage-1 LoRA 挂 `q,k,v,o` | 已公开且跑通的 brain 只挂 **q,o**（`07_train_lora.py:67`）；k/v 增加 1/3 参数、收益未知 |
| §3.2 的 Stage-2 MLP：`3G → 1024 → 1024 → G` | **不是官方 decoder**。官方是**逐基因 13 维 → 2,619 参数 → 单个标量**，按数据集各训一个（12,100 B） |
| `r_pred` 用归一化名次 `1-(k-1)/K` | 官方特征为 `[sign, rank(同符号内 1-based), N_up, N_down, task×8, x_base]`，无全局归一化名次 |
| MSE + cosine（λ=0.5） | 论文用**非对称 MSE**（α=50，过冲惩罚 50×），无 cosine 项 |

## 3. 关键判断：§3.2 这条路我们已证伪

指南的核心主张是「冻结 Stage-1，只重训 Stage-2 decoder 以适配新平台/新队列」。我们在本队列（18 病人、2,891 条 micro-pseudobulk 配对）上按同一思路做了两轮：

| 实验 | 结果 |
|---|---:|
| v2：官方 13 维 decoder、5 折患者级 CV、1,000 updates | r **0.472** |
| v2 消融 `no_xbase`（去掉基线输入） | r **0.019** |
| v2 消融 `only_xbase`（只给基线） | r **0.473** |
| 免训练 `meanrev`（`−(pre − 同病人均值)`） | r **0.573** |
| 官方 k562 decoder vs meanrev（pair 级 n≈2,000） | 0.074 vs **0.525** |

即：指南的「3G 输入 + 按新批次重训」在**小样本临床队列**上会把 `x_ctrl` 的回均值关系当成信号学走；它的 MSE+cosine 也压不住这一点（cosine 在 2 万维稀疏向量上被均值结构主导）。这不是实现 bug，是「目标变量含回归均值」的结构性问题。

## 4. 可以采纳的三点

1. **显式残差目标**（指南 §3.1 的 `Y = Δx − μ_global` 是对的）：再把 `meanrev(pre)` 也从目标里减掉，`Y = Δ − μ_global − κ·(−(pre − mean(pre)))`，让 decoder 学「扣掉回均值后」的残差。
2. **按批次/数据集各训一个 decoder**（与官方一致），而不是跨队列共用一个。
3. **逐基因 13 维 + 非对称 MSE** 作为基线，把 §3.2 的 3G 网络当作「对照组」而非「推荐方案」。

## 5. 不采纳

- 3G 输入的全连接（20k 基因 ≈ 6,000 万参数，本队列样本数不足以拟合，且必然学走 `x_ctrl`）。
- cosine 作为主损失（无消融证据；先做 λ=0 与 λ=0.5 对照）。
- 「单卡百万级筛选」的成本叙事。
- §4 的 per-cell LFC 打分（我们的数据是 pseudobulk，没有可靠单细胞 LFC；且 per-cell 预测在 δ 幅度 0.005 时无意义）。

## 6. 附：指南的 §4 代码可用性

`CellGemmaEfficacyScorer` 逻辑自洽（通路均值 − 全局均值，除以全局 std），可作为**患者级签名打分**的实现参考；`resistant_clone_ratio` 需要逐细胞 LFC，我们不满足输入前提，暂不采用。
