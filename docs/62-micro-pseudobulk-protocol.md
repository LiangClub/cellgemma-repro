# 62 · 微伪 bulk 协议复现（E-N7–E-N11）：四个 regime 的最终对照

> 2026-12-08 凌晨。这一轮把训练数据按论文 M.2.2 重做成「方差保持的微伪 bulk」，再逐一排除样本量、配对方式、掩码口径三个技术解释。

## 1. 数据（论文协议）

| 项 | 值 |
|---|---|
| 微伪 bulk | 条件内 50-PC（irlba）+ balanced k-means（每簇 3 细胞），簇内 counts 求和 → 定深 6,210 → log1p |
| 配对 | 同病人 × 同细胞类型 post/pre 最近邻（PCA 距离），每条件 ≤40 对 |
| 规模 | 18 病人、3,011 对、36,129 基因（`datasets/atlas-zuominglei/pairs/micro_pairs.npz`） |
| 训练行 | 535,477 行（|δ|≥0.05、每侧 cap 150、不可逆配对 306） |
| 留出 | P12/P13/P16，565 对（训练病人 → 留出对齐，避免了 12-07 的样本外误评） |

## 2. 训练（论文超参 + brain 的步数）

`--updates 1000 --batch 256 --lr 1e-3 --weight-decay 1e-4 --min-delta 0.05 --cap 150 --x-base prior --prior cellline`

- **val r 0.438–0.456**（此前 82 对时 0.098），说明「数据量 × 18」确实让 decoder 学到了东西。

## 3. 留出评估：三种口径、同一结论

| 口径 | r_model | r_prior | r_shuffled | wins |
|---|---:|---:|---:|---:|
| 最近邻配对 + 全局 Wilcoxon 掩码（565 对） | 0.085 | 0.201 | 0.081 | 111 |
| OT 配对 + 同一掩码 | 0.081 | 0.225 | 0.074 | 106 |
| NN 配对 + 条件级 Wilcoxon（15 条件、中位 1,362 DEG） | 0.115 | 0.152（mean-shift） | — | 172/405 |
| NN + top-5% \|Δ\| 掩码 | — | — | — | 45.6% |
| NN + 全基因 | — | — | — | 45.7% |

**三个掩码的 NR 一致落在 −0.02 ~ −0.04**；三种配对/掩码下 model 都只比 shuffled 高 0.005–0.04，**低于先验 0.05–0.12**。

## 4. 四个 regime 汇总

| regime | r_model | 先验 | NR |
|---|---:|---:|---:|
| unconditioned + cellline 先验 | 0.115 | 0.152 | −0.044 |
| perturbation（Δ̄_pert 进 prompt） | −0.087 | 0.358 | −0.694 |
| cellline（Δ̄_cell 进 prompt） | 0.250 | 0.382 | −0.35 |
| global（Δ̄_global 进 prompt） | 0.298 | 0.296 | +0.003（持平） |

**四个 regime 没有一个把留出 r 推过先验。**

## 5. 排除解释

| 解释 | 检验 | 结论 |
|---|---|---|
| 数据太少（82 对） | 微伪 bulk 3,011 对、训练行 ×12 | 训练 r 0.10→0.44，**留出仍 0.09** → 不是样本量 |
| 配对方式（全局随机 vs OT） | 最近邻 vs 全局 OT | 0.085 vs 0.081 → 不是配对 |
| 掩码太宽/太窄 | 全局 Wilcoxon / top-5% |Δ| / 全基因 | NR 都在 −0.02~−0.04 → 不是掩码 |
| prompt regime | 四种指令全跑 | perturbation 最差、global 持平 → 不是指令 |

## 6. 与第三方一致

brain（24 人脑 cohort、64 判据失败 30、正确/打乱同分）、Dgalaxy（top-100 30% < 频率基线 35.7%）、subho004（修完 13/13 decoder 尾部翻转后仍只是持平 MS）、radutanasa（同域 2.09× 但跨域 0.166 vs MS 0.576）——**五家独立复现的结论相同：Stage-1 的细胞水平预测在留出数据上不优于先验。**

## 7. 这意味着什么（给项目的判断）

- 这不是「我们复现错了」，而是**在现有 18 病人、单一药物、bulk 级训练样本下，CellGemma 的 Stage-1 无法给出可迁移的残差**。
- 仍然成立的是：①decoder 有能力（oracle 0.907，训练 r 0.44）②列表头部的符号/排序信息真实存在（G-I +0.1375）③**疗效预测要走表达签名路线**（0.69 / 外部 0.73–0.85）。
- 若要继续投 Stage-1：需要**多队列、多药物**（≥200 条件、≥10 病人/药物），且按 brain 的交叉拟合 + 置换检验做；单队列数据量再怎么加只会让训练 r 涨、留出不涨。

## 8. 复跑

```bash
# 数据
docker run --rm -v $W:/work -w /work 172.16.50.43/geneclaw/scop:latest \
  Rscript code/scripts/pipeline/qs_micro_pseudobulk.R ...
# 训练 + 评估
docker exec cellgemma bash -lc 'cd /work && python code/scripts/train_decoder.py --pseudobulk datasets/atlas-zuominglei/pairs/micro_pairs.npz \
  --outputs datasets/atlas-zuominglei/pairs/gen_micro --out runs/zuominglei/decoders/micro_ho \
  --updates 1000 --batch 256 --split-by patient --holdout-patients P12,P13,P16 --x-base prior --prior cellline'
```
