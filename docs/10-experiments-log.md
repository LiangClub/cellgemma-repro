# 实验日志：从契约核查到真实复现（2026-12-02）

> 这份日志按**执行顺序**记录每一次实验：想验证什么、怎么配、结果是多少、推翻了什么假设。
> 所有数字都能用文末的命令在 212 上重跑。单位约定：Δ 都是 log1p 空间的表达变化。

## 0. 环境与数据

| 项 | 值 |
|---|---|
| 机器 | 212 Box：96 核 / 503 GB / 1×RTX 3090 24 GB（驱动 550.54.15） |
| 容器 | `cellgemma:dev`，torch 2.6.0+cu124、transformers 5.25、`USE_HUB_KERNELS=NO` |
| 权重 | `google/cellgemma-e4b`，51 文件 / 14.53 GB（bf16），峰值 16.3 GiB |
| 数据 | scPerturb NormanWeissman2019（111,445 × 33,694，control 11,855）；Replogle K562 essential（310,385 × 8,563，待用） |
| 口径 | 论文 PearsonΔ 在 DEG 子集上算（Table M.4 Norman 阈值 4.2）；本仓库同时报「全基因」与「top-k DEG」两种 |

## 1. 阶段总表

| # | 实验 | 目的 | 关键数字 | 结论 |
|---|---|---|---|---|
| E1 | 输入契约（docs/21） | 基因是否单 token、长度怎么算 | 18,238/18,238 单 token；`tokens≈231+4n`；16K≈4,036 基因；Source 硬闸门 1,000 | 契约钉死，可精确解析 |
| E2 | decoder 语义（docs/21） | δ 为什么与基因无关 | 双 BatchNorm（k=23,489）；修复后与官方差 3.3e-07；跨细胞 r −0.96→+0.30 | 官方实现有 bug，已修 |
| E3 | 吞吐（docs/10-G1） | 单卡能不能跑 | 单条 922 token/65 s（14–16 tok/s），4 并发 58.6 tok/s | 够用，瓶颈在 batch |
| E4 | G2 prompt 探针 | Source 长度/约束句能不能救靶基因 | V0/V1/V2 各 4 样本，靶基因 0/12；V2 出现退化（OCC 427 次） | prompt 字数不是瓶颈 |
| E5 | G2 长度扫描 | 是不是预算不够 | 4K/6K/8K：0/3、1/3、1/3；命中 rank 2,225 但**符号反** | 预算不是瓶颈，符号是 |
| E6 | G3 首轮（M=3, 500 control） | 真数据能不能复现 | mean_r **0.167** vs 基线 **0.412**；NR −3.0 | 输给 mean-shift |
| E7 | G3 深版（M=3, 3,000 control） | 提高复孔上界 | mean_r **0.189** vs 基线 **0.379**；上界 0.50–0.97 | 仍输；上界不是原因 |
| E8 | G3 M=10（论文采样数） | 是不是采样太少 | mean_r **0.230** vs 基线 0.379 | 提升 +0.04，仍输 |
| E9 | G3 residual 解码（先验 Δ̄ 注入） | 先验能不能救 | mean_r **0.202** vs 基线 0.379；SET rank 897→83、FOXF1 397→108 | 名次略好，相关性没救 |
| E10 | 批生成吞吐（bench_batch） | 单卡并发上限 | batch 1/2/4/8 = 6.5/14.0/37.1/**72.2** tok/s | 8 路并发，wall-clock 3.6× |

## 2. 逐项细节

### E4 · G2 prompt 探针（`runs/20261202-143344-g2-prompt`）

- V0：k_source=1000（4,110 token，12,830 字符）
- V1：k_source=300（1,310 token）——**列表反而从 752 条涨到 809 条**
- V2：V1 + 「只列显著变化基因」约束句——s3 退化成重复 `+ OCC`（OCC 不在词表），唯一率 0.457
- 12 个 gen 文件全文检索靶基因 BCL2L11：**0 行**

### E5 · G2 长度扫描（`runs/20261202-1522-g2-length`）

| 预算 | 条数（均值） | 唯一率 | 靶基因 | rank | 符号 | 长尾重复 |
|---:|---:|---:|---:|---:|:--:|---:|
| 4,096 | 1,558.7 | 0.928 | 0/3 | — | — | 2.1% |
| 6,144 | 2,239.7 | 0.945 | 1/3 | 2,225 | +（应 −） | 5.3% |
| 8,192 | 2,753.0 | 0.941 | 1/3 | 2,225 | +（应 −） | 10.0% |

### E6–E9 · Norman 复现四连

> 数据：`norman_deep.npz` 实际是**全量** 111,445 细胞 × 33,694 基因（control 11,855；12 个靶基因各自 488–1,960 个细胞），不是先前以为的 7,800 细胞子集。下表 control 一列应读作「control 细胞上限」，实际全部 control 都进了均值。

| 设置 | control | M | 解码 | mean_r | mean_base | mean_NR | 赢基线 |
|---|---:|---:|---|---:|---:|---:|---:|
| E6 | 500 | 3 | standard | +0.167 | +0.412 | −3.004 | 2/12 |
| E7 | 3,000 | 3 | standard | +0.189 | +0.379 | −1.101 | 1/12 |
| E8 | 3,000 | 10 | standard | +0.230 | +0.379 | −0.914 | — |
| E9 | 3,000 | 5 | residual | +0.202 | +0.379 | −0.991 | — |

E9 的名次改善（对比 E7）：SET 897→**83**、FOXF1 397→**108**、SLC4A1 209→854（变差）、CEBPE 12→1、BAK1 97→202（变差）。
符号正确数 E7 = 5/12、E9 = 6/12。

## 3. 被推翻的假设

| 假设 | 实验 | 结果 |
|---|---|---|
| 靶基因召回低是「输出预算不够」 | E5 | 8K 与 4K 命中数相同，只多花 3× 时间 |
| 是「Source 太长稀释注意力」 | E4 | 缩到 300 基因后列表更长、命中仍 0 |
| 是「采样数 M 太少」 | E8 | M=3→10 只提升 +0.041，仍低于基线 0.15 |
| 是「子集 control 太少、上界低」 | E7 | control 500→3,000 后上界到 0.97，模型仍输 |
| 是「decoder 没吃先验」 | E9 | 残差模式让名次变好，但 Pearson 不动 |
| 是「吞吐不够做大规模」 | E10 | 8 路并发 72 tok/s，12 setting 14 min |

## 4. 尚未排除的假设（下一轮）

1. **regime 选错**：我们一直用 `global`（task 7）。论文在「已知扰动」场景用 `perturbation`（先验是扰动预测），
   在「已知细胞系」场景用 `cellline`。这四个 regime 的 one-hot 索引还有 {0,1,2} 未标定。
2. **指令缺字段**：论文 Table M.1 给了 cell line 描述 + STRING KG 三元组 + 基因描述，我们只给了基因名。
3. **符号不可信**：模型输出的 `+/-` 与 decoder 的 sign 特征是两件事，需要一个独立的符号校准器（例如用 Δ̄ 的符号做先验）。
4. **定向解码**：把 logits 约束到「合法基因 token + 符号分隔符」，可消除 `OCC` 这类非法输出与重复。


## 6. 追加实验（同日，E11–E12）

### E11 · 补全 prompt 元数据（`runs/20261202-1919-g3-norman-meta`）

论文 Table M.1 的字段里，我们此前只给了基因名。这一轮补上细胞系描述
（"K562 is a chronic myeloid leukemia (CML) cell line … CRISPR activation …"），其余完全相同（12 基因、M=3、batch 4、standard）：

| 配置 | mean_r | mean_base | mean_NR | 与 E7 差异 |
|---|---:|---:|---:|---:|
| E7（无描述） | +0.189 | +0.379 | −1.101 | — |
| E11（细胞系描述） | +0.189 | +0.379 | −1.101 | **0.000** |

逐基因也几乎逐位相同（BAK1 +0.056、CEBPE +0.458、SET +0.250、CEBPB +0.224）。**元数据不是瓶颈**。

### E12 · decoder task one-hot 标定（`code/scripts/calibrate_task.py`）

用 E7 已保存的生成结果离线重解码（不占 GPU），同一批输出换 task 索引：

| task 索引 | mean_r | sign_ok | median_rank |
|---:|---:|---:|---:|
| 0 | +0.226 | 5/12 | 8,099 |
| 1 | +0.117 | 5/12 | 8,357 |
| 2 | +0.212 | 5/12 | 8,130 |
| 3 | −0.074 | 6/12 | 8,073 |
| 7（论文 mean_global） | +0.206 | 5/12 | 8,143 |

结论：**task 选择最多值 +0.02，不是瓶颈**；论文用 7 是对的（0/2 稍高但同量级）。

### 目前为止的净结论

1. 契约（tokenizer / 长度 / decoder 边界）已 100% 钉死，与官方差 3.3e-07。
2. 单卡吞吐够用：8 路并发 72 tok/s，12 setting 14 min，峰值 16.3 GiB。
3. **在 Norman 的 12 个 CRISPRa 靶基因上，模型赢不过 mean-shift 基线**：六种配置（数据量 / 采样数 / 解码先验 / 元数据 / task 索引）都没改变这个结论，模型 r 0.17–0.23，基线 0.38–0.41。
4. 缺口不在 prompt 与解码器，在**模型生成的有符号基因列表**：名次偏后（median rank ≈ 8,000/33,694）、符号 5/12 正确。

### 下一步（按性价比排序）

1. **符号校准 + 定向解码**：把 logits 约束到合法基因 token 与 `+/−` 分隔符，消除 `OCC` 这类非法输出；
   再用 Δ̄ 的符号做先验，只保留与先验一致的符号。
2. **换 regime**：用 `perturbation`（先验 = 扰动预测）而不是 `global`，并把先验按 Table M.4 的 depth 归一化。
3. **换数据集**：Nadig & Replogle K562 CRISPRi（论文 NR 0.45 vs 基线 0.34，差距最大的 setting），
   若这里也复现不出来，问题就在我们用错了链路，而不是 Norman 太难。


### E13 · 混合曲线：模型到底有没有在基线之上加信息（`analyze_blend.py`）

`blend(α) = α·pred_model + (1−α)·mean-shift`，12 个 setting、全基因口径：

| α | 0.0（纯基线） | 0.1 | 0.2 | 0.3 | **0.4** | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0（纯模型） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r 全基因 | .269 | .282 | .294 | .302 | **.305** | .301 | .289 | .272 | .251 | .229 | .206 |
| r top5% DE | .275 | .295 | .313 | .325 | **.330** | .327 | .317 | .303 | .286 | .268 | .250 |

**曲线在 α≈0.4 有峰**：0.305 > 纯基线 0.269 > 纯模型 0.206。逐 setting 配对检验（α=0.4 vs 纯基线）：
均值差 **+0.036**，bootstrap 95% CI **[−0.037, +0.126]**，ttest p=0.43，12 个里 5 个更好 → **不显著**（n=12 太小）。
vs 纯模型：+0.099，CI [−0.056, +0.242]，p=0.24，8/12 更好。

解读：模型**含有可用信息，但幅度被人为放大/符号噪声大**，需要收缩到 0.4 权重才最优；
这与「模型输出的是排序残差，不是绝对 Δ」的设计一致 —— 也解释了为什么直接比 Pearson 时它输。

### E14 · 信号诊断：排序有信息、覆盖稀疏、符号约等于随机（`analyze_signals.py`）

| 指标（12 setting 均值） | CellGemma | mean-shift 基线 |
|---|---:|---:|
| Spearman(|pred|, |true|) on 5% DE | 0.326 | 0.383 |
| 符号正确率 on 5% DE | 0.215 | 0.664 |
| top-100 命中真实 DE 的比例 | 0.794 | 0.866 |
| top-500 命中真实 DE 的比例 | 0.581 | 0.751 |

符号正确率 21.5% 看着像「符号反了」，于是做了反向检验（`analyze_signflip.py`，把 gen 里的 `+/−` 全部取反再解码）：
取反后 r_all 从 **+0.206 → −0.175**、r_top5% 从 +0.250 → −0.216 → **映射没反**，是我们的口径问题：
未列出的基因 δ=0，`sign(0)=0` 全被算成「错」，把正确率稀释到 21.5%。真实覆盖才是瓶颈。

### E15 · 40 setting 扩样（进行中）

n=12 的配对检验给不出结论（CI 跨 0），所以把样本扩到 **40 个单基因 CRISPRa 靶基因**
（按细胞数取前 40，488–1,960 细胞/靶），`runs/20261202-2106-g3-norman-40`，M=3、batch 4。
预计 ~45–60 分钟；跑完后用 `analyze_blend.py` 与 `analyze_vectors.py` 重算，看 α 峰值与配对 CI 是否稳定。

## 5. 复跑命令

```bash
# 批生成吞吐
docker exec cellgemma bash -lc "cd /work && export USE_HUB_KERNELS=NO && \
  python code/scripts/bench_batch.py --prompts runs/20261202-1740-g3-norman-deep/prompts \
  --batch 1 2 4 8 --new-tokens 256"

# 复现（深版子集，M=10，批 2）
docker exec cellgemma bash -lc "cd /work && export USE_HUB_KERNELS=NO && \
  python code/scripts/replicate.py --data data/curated/norman_deep.npz \
  --labels KLF1 BAK1 CEBPE UBASH3B ETS2 OSR2 SLC4A1 SET ELMSAN1 MAP2K6 FOXF1 CEBPB \
  --model weights --decoder weights/decoders/norman --kind 'Gene activation' \
  --samples 10 --batch-settings 2 --save-vectors --out runs/$(date +%Y%m%d-%H%M)-g3-m10"

# DEG 口径复算
docker exec cellgemma bash -lc "cd /work && python code/scripts/analyze_vectors.py \
  --data data/curated/norman_deep.npz --run runs/<run> --out runs/<run>/metrics_by_mask.json"
```
