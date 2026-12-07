# 32 · cellgemma-brain 的训练脚本 vs 我们的实现

日期：2026-12-07
对照源：`raphaelhauser/cellgemma-brain`（12-03 建），文件 `scripts/gate2/06_build_examples.py`、
`07_train_lora.py`、`08_generate.py`、`09_fit_decoders_and_ridge.py`、`src/cellgemma_brain/gate2.py`
（下载到 `research/brain/`）；我们的 `code/scripts/train_decoder.py`、`code/scripts/pipeline/{qs_export.R,cohort.py}`。

> 一句话：**brain 的训练是「交叉拟合的干净数据 + 长步数的 Stage-2」；我们是「同病人自生成 + 10 步的 Stage-2」**。
> 前者把 1,536 次抽样全部用在「学残差」上，后者把同样的算力花在「拟合噪声 + 泄漏」。

## 1. Stage-1（主模型 LoRA）：brain 做，我们没做

| 项 | brain | 我们 |
|---|---|---|
| 是否训练主模型 | 是，PEFT LoRA | 否（零样本生成） |
| LoRA 位置 | 仅 `q_proj` / `o_proj` | — |
| LoRA 超参 | r=16, alpha=32, dropout=0.05, bias=none | — |
| 冻结 | `embed_tokens`、`embed_tokens_per_layer`、`lm_head`、`.mlp.`、所有 `norm` | — |
| 优化器 | AdamW(FP32 状态), lr 1e-4, betas(0.9,0.999), wd 0.01, clip 1.0 | — |
| 调度 | 前 10 步线性升温，随后 cosine 到第 96 步**精确归零** | — |
| 步数 | microbatch 1 × 累积 16 = 96 步；1,536 次抽样（3 epoch × 512） | — |
| 长度 | 8,192 token，超长按 token 预算交替裁剪（不静默 truncation） | 2,048 token |
| loss | **只算 reply + terminator 的 token CE**（prompt 位置 `-100`） | — |
| 精度/显存 | bf16 + gradient checkpointing（`use_reentrant=False`） | bf16 |

brain 的 96 步 ≈ 1,536 条样本 ≈ 每步 16 条；换算成「每步 1 条」就是 1,536 条。我们若要做 LoRA，
在 24 GB 卡上按论文的 8,192 长度 + LoRA q/o，理论与 brain 的 8k QLoRA 配置同量级（22.09 GB 是 4-bit）。

## 2. 训练数据构造：brain 的目标是「干净残差列表」

| 项 | brain（`residual_reply_genes`） | 我们（`qs_export.R` + `train_decoder.py`） |
|---|---|---|
| 对照表达 | 只保留 `c > 0` 的基因 | 全部 36,129 基因 |
| 统计门槛 | 总 FDR < 0.05 且 \|r\| ≥ 0.05 | 无（用整个 delta 向量） |
| 每侧上限 | **up / down 各 cap 150** | 无 |
| reply 文本 | `interleave_signed(up,down)` 交替 `+A -B` + terminator | 生成时由模型自己写列表 |
| prompt 预算 | `fit_prompt_to_budget` 交替裁两个排名列表，记录 trim | 固定 top-1000 Source，2,048 token |
| **切分** | **cross-fitting**：列表在 inner held-out 半区生成，外区目标 purge | **同病人自生成**（训练集生成、训练集评估）→ 泄漏 |

这是最致命的一条：我们用同一批病人的 Pre 列表训练 decoder、又在同一批病人上算留出 r，
即使留出病人也共享「同队列同一套生成分布」，产生了乐观偏差；brain 用「没见过的病人的列表」训练，
再用完全外部的病人评估，这才是它 64 条判据里 30 条失败还能立得住的原因。

## 3. Stage-2 decoder：brain 1,000 步，我们 ~10 步

| 项 | brain | 我们（`train_decoder.py` 默认） |
|---|---|---|
| 初始化 | 从零（BN 统计重置） | 从零 / `--init` 热启动 |
| 优化器 | FP32 AdamW, **lr 1e-3, wd 1e-4** | Adam, lr 1e-3, wd 0.01 |
| batch | **256 条基因记录** | 4,096 行 |
| 步数 | **1,000 updates** | 1 epoch（43k 行 ≈ **10 步**） |
| 特征 | `[1_up, j, n_up, n_down, onehot8]` + `b_g`（13 维） | 同 13 维（`sign, rank-1, n_up, n_down, onehot8, x_base`） |
| 目标 | 每基因的残差 δ（用列表里的基因做记录） | 每条件全基因 δ 向量（按 panel 取） |
| 正则 | wd 1e-4 + 1,000 步早停 | `--freeze-bn`、`--weight-decay` |
| 对照 | fold-matched Ridge | drug-blind 先验 |

同样的数据量下，1,000 步 × 256 基因记录 = 256,000 条基因级样本；
我们 82 对 × 36,129 基因 = 2,963,000 条基因级样本，**样本量其实够**，但只用 10 步就停了，
等于只看了 1/100 的数据。这是「训练步数」而不是「数据量」的差异。

## 4. 评测口径

| 项 | brain | 我们 |
|---|---|---|
| 主指标 | 置换 z（`signed_z`）、`sign_acc`、`spearman`、`signed_score` | Pearson δ、NR、drug-blind 先验 r |
| 基线 | mean-shift / 每细胞类型频率基线 / Ridge | drug-blind 先验、mean-shift |
| 泄漏防护 | 外区 purge + inner held-out 交叉拟合 | 无 |
| 结论表达 | 64 条预注册判据，失败就写失败 | 单点 r 值 |

## 5. 对我们的三条直接修正（已排期）

1. **交叉拟合**：把 18 个配对病人切成 5 折；第 k 折的评估列表由其余折训练的模型生成（或至少由其余折的 decoder 解码），
   杜绝「同病人自生成」。
2. **目标过滤 + 封顶**：δ 目标只保留 `|δ| ≥ 0.05`（log 空间）且每侧 ≤150 个基因的记录，训练时按「基因记录」而不是「整行」取样。
3. **步数对齐**：decoder 训练改为固定 `--updates 1000`（batch 256 基因记录），而不是 1 epoch。

## 6. 我们暂时不跟的部分

- **Stage-1 LoRA**：24 GB 单卡 + 82 对配对数据，LoRA 只会学到「细胞类型条件」，Dgalaxy 已经验证（top-100 30.0% < 频率基线 35.7%）。
  等有 ≥2,000 条件再上。
- **8,192 token**：我们的 Source 只取 top-1000（≈4,110 token），2,048 足够放下「prompt + 列表」；除非把 Source 拉到 2,000。

## 7. 复跑

```bash
# 大群（celltype）与亚群（Anno）各跑一遍，交叉拟合 5 折
docker run --rm --gpus all -v $W:/work -w /work 172.16.50.43/liangyu/cellgemma:latest \
  python code/scripts/train_decoder.py --data data/curated/zuominglei_<level>_pairs.npz \
  --x-base prior --updates 1000 --batch 256 --lr 1e-3 --weight-decay 1e-4 \
  --split-by patient --task-index 2 --out model/decoders_custom/zuominglei_<level>
```
