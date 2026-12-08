# 88 · 输入/输出执行清单（基于 docs/80，2026-12-08 定稿）

## A. 输入（每个条件一份）

| 步骤 | 命令/文件 | 验收 |
|---|---|---|
| A1 微伪 bulk | `qs_micro_pseudobulk.R` → `micro_pb.rds`（已跑，3,011 对） | 每条件 ≥3 细胞、簇=3 |
| A2 定深 S | `S = median(聚合伪 bulk 库大小)`（本队列） | 与 docs/80 §1.1 一致 |
| A3 基因空间 | 36,129 → **18,238** | 映射率 ≥99%，未命中丢弃 |
| A4 Source | 定深后 log1p，表达降序 **top-1000** | 恰好 1000、全大写、无重复 |
| A5 先验 | `global`（默认）/`cellline`/`perturbation`/`unconditioned` | 长度 1000、与 Source 同序 |
| A6 prompt | `docs/80` §1.5 三臂字段 + §1.6 模板 | 7 条自检全过 |
| A7 生成 | bf16、T=0.7、seed=0、**8,192 token**、**M=10（评估）/M=1（训练）**、batch 4 | 短列表>10% 判该批无效 |

**落盘**：`input.json`（全部字段 + sha256）、`stage1.txt`（原始文本）、`stage1.parsed.tsv`（gene/sign/rank）。

## B. 输出（每个条件一个目录）

```
run_<date>_<P_ID>_<celltype>/
├─ input.json
├─ stage1.txt / stage1.parsed.tsv
├─ prediction.npz      # genes(18238) / pred_post / delta_pred / delta_prior / delta_model / masks
├─ prediction.csv      # 人读版：gene, x_pre, delta_prior, delta_model, x_post
└─ meta.json           # decoder 路径/provenance sha/M/task/regime
```

公式（定稿）：`x̂_post = clip(x_pre + Δ̄ + δ̂, 0)`；**未列基因 δ̂=0**；`Δ̂ = x̂_post − x_pre`。

## C. 图表（9 张，一图一脚本一 JSON）

A1 火山、A2 Top-20、A3 签名条、B1 病人×细胞类型热图、B2 MPR vs non-MPR 箱线、B3 ROC+校准、B4 UMAP、C1 列表长度分布、C2 δ̂ vs 真值、C3 与 mean-shift 一致性。

## D. 测试清单（T0–T7）

| 编号 | 内容 | 通过标准 |
|---|---|---|
| T0 | 输入自检 7 条（50 条件抽样） | 100% 通过 |
| T1 | decoder 单条件前向 | 输出 18,238 维、无 NaN、`ŷ≥0` |
| T2 | 留出病人泄漏检查 | 训练集不含 P12/P13/P16 |
| T3 | 四条基线并列 | 报表齐 |
| T4 | M=10 方差 | 同条件 10 条 δ̂ std/均值 < 0.5 |
| T5 | 复跑一致性 | 同 seed 同结果（bit 级） |
| T6 | provenance 完整 | 9 字段齐 |
| T7 | 闸门 G1–G5 | 只输出 PASS / NOT SHOWN |

## E. 与旧文档的关系

- 本清单是 `docs/80` 的**执行版**；`docs/80` 保留为详细定义（字段表、公式、陷阱）。
- 微调部分见 `docs/87`；方案依据见 `docs/86`；第三方对照见 `docs/85`。
