# 生成端「短列表崩塌」：证据、判定与处置（2026-12-08）

## 1. 现象

Stage-1 生成的有符号基因列表，出现两类崩塌：

| 类型 | 表现 | 例 |
|---|---|---|
| 早停（短列表） | 生成 2–200 个 token 就 EOS | P01__Myeloid 3 行、P01__Epithelial 10 行、P01__Stromal 82 行 |
| 尾重复 | 列表尾部同一基因反复出现 | P12__Bcell_s0 中 BCL2L10 重复 310 次；P12__Myeloid_s0 DYNLT5×282；P13__Bcell_s0 SMIM6×163 |

两者都不是「采样抖动」：换 `unconditioned` → `global`（论文口径）后仍然复现，且按细胞类型聚集（Bcell 稳、Myeloid/Epithelial/Stromal/Tcell 易崩）。

## 2. 已知的公共证据

- `ZhaojieC/cellgemma-bench`：192 次运行只有 **42 次自然结束**（22%）。
- `cwlachap/cellgemma-ranking-ood`：非终止主要由 **Source 构造约定**决定，而非细胞身份。
- `alex00010/cellgemma-measured`：可信深度 tahoe 167 / k562 62；覆盖率随深度衰减。
- 我们自己的 A 轨（unconditioned）：45 文件里 17 个 <1,000 行（37.8%）、10 个 <50 条（22.2%），涉及 9/15 条件。

## 3. 判定规则（预注册，先于结果）

对每个 run 目录计算：

- `short_lt50` = 行数 < 50 的文件占比
- `short_lt1000` = 行数 < 1,000 的占比
- `tail_repeat` = 最高频基因重复次数 / 总行数 > 0.05 的文件占比
- `unique_ratio` = 唯一基因数 / 总行数（中位）

**闸门**：
- `short_lt50 ≤ 10%` 且 `short_lt1000 ≤ 15%` → 该 run 可直接用于训练/评估；
- 超过 → 该 run 的指标必须按 degenerate 标记过滤后报告，且不得与「干净 run」直接比较；
- `unique_ratio < 0.85` 的条件，解码前先做去重（保留首次出现）。

## 4. 处置（按优先级）

1. **重试**：对 <50 行的条件用 `seed+1000` 重生成，最多 3 次（`gen_pairs_bulk.py --retry-degenerate`）。重试仍失败 → 记入 `_degenerate.json`，不参与训练。
2. **不强行拉长**：`min_new_tokens` 只用于诊断（看模型是否有能力继续），**不作为正式结果**——论文口径是自然 EOS。
3. **报告口径**：所有表并列 `n_main`（非退化条件数）与 `n_total`；`r_*` 指标只在 `n_main` 上算，并给出退化率。
4. **训练集**：decoder 训练只用非退化条件；若 B 轨退化率 >40%，启用重试补丁后再训。

## 5. 与论文/第三方的一致性

论文没有报告退化率，但 `cellgemma-bench` 的 22% 自然结束率说明这是模型级问题，不是我们 pipeline 的 bug。我们的处置（重试 + 如实报告退化率）属于「工程修补」，需在方法节声明为偏离项 **D7**。

## 6. 当前状态（2026-12-08 16:55 UTC）

- A-train（67 条，global，M=1）正在跑，2.2 min/条件，首批 4 条中 3 条退化。
- 待 A-train 完成后统计全量退化率，再决定 B-train 是否启用重试补丁。
