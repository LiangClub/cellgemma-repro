# A 轨结果（大群 celltype，论文口径）— 2026-12-08

> 状态：**方法节定稿，数字待 A_hold 生成完成后回填**。所有计算在 212 容器 `cellgemma` 内。

## 1. 方法（与论文对齐 + 8 处显式偏离）

### 1.1 数据
- 队列 zuominglei，42 病人 / 502,208 细胞；有 Pre+Post 的 **18 病人**；A 轨按 `P_ID × Group × celltype` 聚合（5 个大群）。
- 伪 bulk：条件内 50-PC balanced k-means（k=3）→ 簇内 raw counts 求和 → 定深 **S = 本队列聚合伪 bulk 中位（6,210）** → log1p。
- 切分：外层留出 **P12/P13/P16**（15 个条件），内层 14 病人 5 折（疗效用）。

### 1.2 Stage-1（冻结，官方权重）
- 输入：`Source:` = 该条件 Pre 伪 bulk 表达前 1,000 基因（空格分隔）；
- 提示词：官方 global 逐字句 + `Drug name: chemotherapy + tislelizumab` / `Concentration: clinical standard dose` / `Cell name: patient tissue` / `Cell line description: NSCLC ...` → `Source:` → `Mean Global prediction:`（训练 67 条件 Δ̄ + Pre，clip≥0 后前 1,000）→ `Target:`；
- 生成：T=0.7、seed=0、`max_new_tokens=8192`、`batch=4`、bf16；**`min_new_tokens=1000`（D7）**。

### 1.3 Stage-2（decoder）
- 训练行：13 维 `[is_up, rank(同符号内 1-based), N_up, N_down, task_onehot(8), x_base]`，目标 δ=真 Post−Pre，`x_base=clip(Pre+Δ̄,0)`；
- 训练列表：模型自生成（`gen_a_train`），**按首次出现去重**（D8）；
- 训练量：1 epoch × ceil(行数/4,096) updates（≈138），Adam lr 1e-3、非对称 MSE α=50、batch 4,096 行；fresh init 为主，k562 热启动仅敏感性；
- 评估：`gen_a_hold`（15 条件 × M=3），DEG 掩码（Wilcoxon p<0.05，|log2FC|>0.25），指标见 §2。

### 1.4 偏离清单
| 编号 | 内容 | 论文 | 我们 |
|---|---|---|---|
| D1 | 先验 regime | 默认 global | global（已对齐） |
| D2 | 药物字段 | 论文有 SMILES/浓度 | 缺失，用文本描述替代 |
| D3 | 停止条件 | 自然 EOS | `min_new_tokens=1000` |
| D4 | 列表去重 | 未规定 | 保留首次出现 |
| D5 | cap | 未规定 | 训练取每侧前 150 |
| D6 | 训练 epochs | 1 | 1 |
| D7 | 样本量 | ≥10⁴ 条件 | 81（A）/150（B） |
| D8 | 评估样本数 | M=10 | A 轨 M=3 / B 轨 M=1 |

## 2. 结果（待回填）

| 指标 | A 轨 | B 轨 |
|---|---|---|
| r_listed（列出基因） | TBD | TBD |
| r_prior（先验） | TBD | TBD |
| NR | TBD | TBD |
| r_model_only（δ̂ vs 真残差） | TBD | TBD |
| r_resid | TBD | TBD |
| sign_acc | TBD | TBD |
| G1–G5 | TBD | TBD |

## 3. R1 零样本（官方 13 decoder，待回填）

| decoder | r | Δ vs 先验 |
|---|---|---|
| k562 | TBD | TBD |
| tahoe | TBD | TBD |
| final_a（自训） | TBD | TBD |

## 4. 复跑命令

```bash
# R2（自训 decoder）
python code/scripts/pipeline/eval_final.py --pairs datasets/atlas-zuominglei/pairs/cohort_hold15.npz \
  --gen-dir runs/final/gen_a_hold --decoder model/decoders_local/final_a \
  --prior-from datasets/atlas-zuominglei/pairs/cohort_pairs.npz \
  --prior-exclude-patients P12,P13,P16 --out reports/decoder_a.json

# R1（官方 decoder）
python code/scripts/pipeline/eval_route1.py --pairs datasets/atlas-zuominglei/pairs/cohort_hold15.npz \
  --gen-dir runs/final/gen_a_hold --decoders-root model/decoders \
  --out reports/route1_internal.json
```
