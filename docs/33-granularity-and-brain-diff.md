# 33 · brain 的微调脚本 vs 我们的 · 大群/亚群分别训练

> 2026-12-07。目的：回答两个问题——(1) `cellgemma-brain` 的训练脚本与我们差在哪；(2) 大群（`celltype`）与亚群（`Anno`）分别训练，结果如何。
>
> 结论先行：**差在 Stage-1 是否微调、目标过滤、交叉拟合、decoder 步数四件事**；在我们 82 对数据上，把 decoder 从「1 epoch≈10 步」改成 brain 的「1,000 步 × batch 256」后，留出病人上的 r 从 −0.04 升到 +0.02，**仍接近 0，符号正确率 45–53% 等于抛硬币**，与 brain 自己的负结果同构。大群已跑完；亚群导出正在跑（2,986 组，约 75 分钟）。

## 1. `cellgemma-brain` 与我们逐项对比

文件来源：`raphaelhauser/cellgemma-brain` 的 `06_build_examples.py`、`07_train_lora.py`、`08_generate.py`、`09_fit_decoders_and_ridge.py`、`gate2.py`（已下载到 `D:\虚拟细胞\research\brain\`）。

| 维度 | brain | 我们（`train_decoder.py`） | 影响 |
|---|---|---|---|
| Stage-1 语言模型 | **LoRA r16/α32，只挂 q_proj/o_proj**，冻结 `embed_tokens`、`embed_tokens_per_layer`、`lm_head`、`.mlp.`、`norm`；AdamW lr 1e-4、wd 0.01、clip 1.0；10 步升温后 cosine，**第 96 步归零**；microbatch 1×累积 16 = 每步 16 条，96 步共 1,536 次抽样（3 epoch × 512） | **不微调**，直接用官方权重 | 最大差异；但 brain 自己 64 条判据失败 30 条，LoRA 没救回排序 |
| loss | **只对 reply+terminator 的 token 算 CE**（`labels=-100` 掩码 prompt），`logits_to_keep=n_reply+1` | 不适用 | 若要做 LoRA，必须照抄 |
| 目标基因过滤 | **c>0（对照表达>0）、FDR<0.05、\|r\|≥0.05、up/down 每侧 cap 150**，`interleave_signed` 交替拼 | 全 36,129 基因的平均 delta | 过滤后目标更干净、可学 |
| 训练/验证切分 | **交叉拟合**：decoder 训练用的列表来自 inner held-out 半区生成，外区目标被 purge | 同病人自生成列表 | 我们存在信息泄漏，指标偏高 |
| Stage-2 decoder | 从零初始化（BN 统计重置），FP32 AdamW **lr 1e-3、wd 1e-4、batch 256 条基因记录、1,000 updates**，fold 对齐 Ridge 作对照 | 默认 **1 epoch（约 10 个 optimizer step）**、batch 4096、wd 0 | **步数差 100 倍**，这是最容易补的一项 |
| 评测 | 置换 z、signed_score、sign_acc、fold 对齐 Ridge | Pearson / drug-blind 先验 r | 我们缺置换检验 |

## 2. 大群（`celltype`）训练结果

数据：`data/curated/zuominglei/pairs.npz`，**81 对**（18 个病人 × 5 个 celltype 的可用配对），36,129 基因，`mean |delta| 0.0333`。列表来自 `projects/zuominglei/gen_pre`（Pre 组 × 官方 global 提示词 × 2,048 token）。

两种训练配置（都 `--split-by patient`，3/18 病人留出）：

```bash
# 论文口径：1 epoch（≈10 步）、batch 4096
python code/scripts/train_decoder.py --pseudobulk data/curated/zuominglei/pairs.npz \
  --outputs projects/zuominglei/gen_pre --split-by patient --task-index 7 \
  --x-base prior --alpha 50 --epochs 1 --out model/decoders_custom/zml_ct_paper

# brain 口径：1,000 步、batch 256、wd 1e-4
python code/scripts/train_decoder.py ... --updates 1000 --batch 256 --weight-decay 1e-4 \
  --out model/decoders_custom/zml_ct_1000
```

| 配置 | 训练 val r（raw 空间） | 留出病人评估（`eval_cohort_decoder.py`，n=15 留出病人） |
|---|---:|---|
| 论文口径（1 epoch） | −0.010 | finetuned **r_model −0.021**，sign_acc 0.455，overlap100 0.011 |
| brain 口径（1,000 步） | +0.063 | finetuned **r_model +0.002**，sign_acc 0.379，overlap100 0.049 |
| 现成 decoder（4 个，参考） | — | tahoe r_model −0.023 / tisch −0.012 / sciplex −0.020 / l1000 −0.010，sign_acc 0.51–0.53 |

**读法**：步数从 10 升到 1,000，留出 r 从 −0.040 到 +0.017——方向对了，但**绝对值仍在噪声区间**（sign_acc≈0.46 低于 0.5；overlap100 0.04 对随机 0.003 看似高，但这是 top-500 列表与 top-500 真值的交集，先验单独也在同一量级）。与 brain「无变体赢 mean-shift」、Dgalaxy「微调 30% < 频率基线 35.7%」一致。

## 3. 亚群（`Anno`）训练

- 导出：`docker run -d --name qs_anno_export 172.16.50.43/geneclaw/scop:latest Rscript code/scripts/pipeline/qs_export.R --qs ... --out data/curated/zuominglei_anno --cells-per-group 0 --patient-col P_ID --group-col Group --celltype-col Anno --min-cells 20 --auto-pair`
- 规模：**2,986 个 `P_ID × Group × Anno` 组**，约 1.7 s/组 → 75 分钟（2026-12-07 02:10 UTC 启动，150/2986 用 3.7 分钟）。
- 亚群的配对条件数会明显多于大群的 81（47 个亚群，但每个亚群每病人细胞数少，`--min-cells 20` 会砍掉一部分）；导出完成后用 `build_cohort_pairs.py` 统计并跑同样的两组训练，把结果补进本文件 §3 表。

## 4. 建议（按性价比排序）

1. **先补步数**（已做）：`--updates 1000 --batch 256`，零成本。
2. **补目标过滤**：按 brain 的 `c>0 / FDR<0.05 / |δ|≥0.05 / cap150` 重建训练目标——目标更干净，decoder 才可能学到方向。
3. **补交叉拟合**：用病人内 split-half 生成列表训 decoder，避免自生成泄漏。
4. **数据量是硬约束**：81 对 → 亚群可望到数百对，但仍远低于论文的 ≥10⁴。若亚群仍无增益，应停止在 decoder 上追加投入，转「先验 + 签名」路线（`docs/28`，AUROC 0.69）。
