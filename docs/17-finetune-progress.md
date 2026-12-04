# 17 · 第三方复现 / 微调 / decoder 重训进展（截至 2026-12-04）

> 检索窗口：2026-12-02 之后新增或更新的公开工作。检索源：GitHub Search API（`q=cellgemma` 及 `+finetune`/`+lora`/`+decoder`/`+reproduction`，按 updated 排序）、HuggingFace models API、`google/cellgemma-e4b` 的 20 条 discussion。
> 已确认的既有信息（`raphaelhauser/cellgemma-brain`、`LEEGIYEONG/anndata-cellgemma`、`edmundman/cellgemma-media`）本文不重复调研，只在需要对照时引用。
> 凡未在公开代码/文档中找到的数字，标「未找到」，不做推测。

---

## ① 结论摘要

1. **窗口内没有出现第二个"系统级"微调复现。** GitHub 仓库检索 `cellgemma+finetune` 命中 **0** 个、`+lora` 命中 1 个（仅 `raphaelhauser/cellgemma-brain`）、`+decoder` 命中 1 个（仅 `LEEGIYEONG/anndata-cellgemma`）、`+reproduction` 命中 2 个（[链接](https://github.com/search?q=cellgemma&type=repositories&s=updated)）。除已知三家外，真正在正文/脚本里落地的微调工作只有 4 处：`LiangClub/cellgemma-repro`（decoder 重训，G4 仍是 TODO）、`TheMemeticist` 的 `CELLGEMMA_FAST_RECIPE`（主模型 LoRA 蒸馏超参）、HF 上的 `abhimanyu12/cellgemma-pairing-qc`（唯一给出完整 LoRA 配置 + 能力保持检验）、`frankmorales2020` 的 gov-mask 持续学习（**全参**，非 LoRA）。
2. **两条独立路线都得出同一个负结论：重训 decoder / 改解码方式打不过 mean-shift 先验。** LiangClub 在 Norman 上把先验 0.688–0.709 提到 0.712（**+0.02**，论文声称 +0.49），在 Replogle 上 0.469→0.478（**+0.009**，论文 +0.45）；raphaelhauser 的 LoRA r16 则是 64 判据败 30、打乱靶基因得分不变。差别只在——**失败的位置是解码链路，不是模型容量**。
3. **唯一被公开、可复现的正向微调证据是"换任务"而不是"换细胞"**：`abhimanyu12` 把 CellGemma 当特征提取器做 17-antibody panel 四分位分类，留出 144 个植入错配样本上 adapter AP **0.431** vs base **0.012**（全 ridge 0.138）；同时用 next-token KL 证明能力几乎不掉（Tahoe **0.010** / K562 **0.020** nats/token，贪心 token 一致率 86%/89%）。
4. **社区最后的共识是"免重训补丁"**：`antoine-olivier/cellgemma-xray` 用 PAVA 单调投影消掉 13/13 个 Stage-2 符号反转、8/13(+GENE)/5/13(−GENE) 单调性违背，Top-25 MAE 畸变 0.00000；`symmetrize.py` 用 logits 配对平均让 `[A,B]` 与 `[B,A]` 100% 一致。两者都可直接套在我们现有推理链上。
5. **decoder 重训的"配方"已经齐了，缺的是数据不是代码**：精确架构 = **2,619 个可训参数**（2,593 Linear + 26 BN 仿射，18 个 safetensors 键）；`radutanasa` 给 lr 1e-3 / batch 4096 / 5 epoch / early-stop 2 + LOSO/LOCO 严格零泄漏 CV；`LEEGIYEONG` 给 lr 5e-3 / 40 epoch / MSE / 按 condition 分 K-fold，在 Adamson2016 上 PearsonΔ **0.366→0.529**（97.5% 符号正确）。

---

## ② 新增 / 更新的仓库表

| 仓库 / 模型 | 最近更新 | 做了什么 | 代码可用性 | 结论 |
|---|---|---|---|---|
| [LiangClub/cellgemma-repro](https://github.com/LiangClub/cellgemma-repro) | 2026-12-04 01:29（`chore(layout)` 拆分 model/data/code/projects/docs） | 全链路契约复现 + 数据闭环 + **decoder 重训脚本**；G3 四配置全败、G4 自训 decoder 仍 TODO | ✅ 完整（`train_decoder.py`/`build_pseudobulk.py`/`replicate.py`），Apache-2.0，单卡 3090 可跑 | **负**：40 setting r 0.185 vs 先验 0.439；两数据集上 decoder 增量仅 +0.02/+0.009 |
| [radutanasa/cellgemma-lusc-bench](https://github.com/radutanasa/cellgemma-lusc-bench) | 2026-12-03 19:45 | LUAD/LUSC（Tahoe SW900）迁移；**逐键核对官方 decoder 架构**、写严整 CV 配置、三档归一化消融 | ✅ 有 `configs/decoder_cv.yaml` + 精确 `ExpressionDecoder` 实现（15.6 KB）+ 完整测试 | **方法学价值最高**：给出可抄的训练/防泄漏模板，结果尚无 |
| [antoine-olivier/cellgemma-xray](https://github.com/antoine-olivier/cellgemma-xray) | 2026-12-03 19:39 | 机制可靠性审计 + **drop-in 补丁**：`monotone_decoder.py`（PAVA）、`symmetrize.py`（顺序不变） | ✅ 两个自包含模块 + 测试，可直接 import | **正（零重训）**：13/13 符号反转消除，MAE 畸变 0 |
| [TheMemeticist/cellgemma-open-repurposing](https://github.com/TheMemeticist/cellgemma-open-repurposing) | 2026-12-03 16:00 | 多组实验数据 + `docs/CELLGEMMA_FAST_RECIPE.md`：**主模型 LoRA 蒸馏到 Top-19**、S1 掩码、解析式 1-step 打分 | ⚠️ 方法文档齐全，但无独立可跑的 train 脚本（只在 notebook/文档里） | **正（限定场景）**：unseen 27-evo fidelity r 0.824→0.9475，训练 32 秒 |
| [abhimanyu12/cellgemma-pairing-qc](https://huggingface.co/abhimanyu12/cellgemma-pairing-qc) | 2026-12-03 | 单 H200、1,301 s、LoRA r32/α64 全线性层，**answer-only loss**，下游做 17-antibody 四分位 | ✅ adapter + `adapter_config.json` + `recipe.yaml` + 数据 4,954 行全公开 | **正**：AP 0.431 vs base 0.012；KL 0.010/0.020 |
| [frankmorales2020/gov-mask-…-adamson-stream](https://huggingface.co/frankmorales2020/gov-mask-cellgemma-e4b-adamson-stream) | 2026-12-03 | **冻结 backbone + gov_mask 门控在线持续学习**，5 seeds × 6 task × 4 class；10 个 `.pt` 全记录 | ✅ 权重 + notebook + 结果 json | **中**：有 task id 时 ACC 80.35 / FGT 0.00；无 task id 掉到 66.9–73.8 |
| [LEEGIYEONG/anndata-cellgemma](https://github.com/LEEGIYEONG/anndata-cellgemma) | 2026-12-03 08:29 | 已知：AnnData 桥 + `calibrate_decoder()`；本轮补充其 **CV 结论**（4 扰动/折 → 0.3658 vs 0.2997，Fold1 过拟合 0.333→0.147） | ✅ 15.4 KB decoder.py + 17.8 KB calibrate.py | **正（小数据）**：Adamson 3-fold 0.366→0.529；但小样本跨 assay 会过拟合 |
| [nminusonee/cellgemma-experiments](https://github.com/nminusonee/cellgemma-experiments) | 2026-12-04 01:21 | 11 轮 5,730 次生成，Tahoe 药物×IFN-γ / K562 CRISPR / 肿瘤↔CD8 三轮闭环，含 ER 应激 QC | ✅ 推理脚本 | 纯推理，无微调；QC 口径可借鉴 |
| [vvchung/ReGemma](https://github.com/vvchung/ReGemma) | 2026-12-03 18:33 | TNBC/HER2+/Luminal A 药物重定位 notebook | ⚠️ 仅 notebook | 应用向，无训练 |
| [ZhaojieC/cellgemma-bench](https://github.com/ZhaojieC/cellgemma-bench) | 2026-12-03 19:29 | bench harness + `cgread` 工具 + 已存答案 | ✅ | 评测向，方便对标 |
| [dsugurtuna/cellgemma-chemistry-bench](https://github.com/dsugurtuna/cellgemma-chemistry-bench) | 2026-12-03 19:28 | 900 run 化学审计：RDKit SMILES 脆弱、Stage-2 符号反转、药物对顺序敏感 | ✅ | 与 xray 互相印证；顺序敏感 +0.054 Norman Δ |
| [chrispatil/cellgemma-mlx-tuned](https://github.com/chrispatil/cellgemma-mlx-tuned) | 2026-12-03 04:08 | MLX/Metal kernel 加速 | ✅ | 名字里的 "tuned" 是 kernel，**不是微调** |

> 一句话：窗口内 61 个 `cellgemma` 仓库里，**只有 4 个**真正动了权重（1 个 decoder 重训脚本、1 个 LoRA 蒸馏配方、1 个 HF LoRA adapter、1 个全参持续学习），其余是推理加速、评测、应用 demo。

---

## ③ 可复用的微调代码片段

### 3.1 LoRA 配置（唯一"开箱即跑"的一份）

来源：[abhimanyu12/cellgemma-pairing-qc](https://huggingface.co/abhimanyu12/cellgemma-pairing-qc)（单 H200，1,301 s，1,600 step）。

```json
// adapter_config.json
{
  "r": 32, "lora_alpha": 64, "lora_dropout": 0.05, "bias": "none",
  "target_modules": ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
  "task_type": "CAUSAL_LM", "use_dora": false, "use_rslora": false,
  "base_model_name_or_path": "google/cellgemma-e4b"
}
```

```yaml
# recipe.yaml
max_steps: 1600
max_length: 2048
per_device_train_batch_size: 8
gradient_accumulation_steps: 2
learning_rate: 2.0e-4
lr_scheduler_type: cosine
warmup_steps: 20
seed: 44
packing: false
force_chat_template: true
eos_token: "<turn|>"
assistant_message_template: "<|turn>model\n"
test_size: 0.01
eval_strategy: "no"
```

注意三点与常规不同：
- `eos_token` 是 `<turn|>`（不是 `<eos>`），模板前缀 `<|turn>model\n` 必须与推理侧一致；
- `packing: false` + `max_length: 2048`——CellGemma 的 1,000 基因 Source 就有 ~4,110 token，packing 会把多细胞拼进一条，破坏"一细胞一 loss"的口径；
- 显存：H200 单卡 1,301 s 跑完 1,600 step；**24GB 上必须 4-bit + batch 1×grad_accum 16**，或改用 3.2 的蒸馏路线。

### 3.2 主模型 LoRA：只挂 Top-19 的 rank-32 蒸馏

来源：[CELLGEMMA_FAST_RECIPE.md](https://github.com/TheMemeticist/cellgemma-open-repurposing)（B5-Align Top-19 蒸馏）。比全层 LoRA 省一个数量级算力，**训练 ≈32 秒**，合并后 0% 推理开销。

```python
# 结构事实（决定 LoRA 挂哪）：42 层 = L0..22 (20 sliding W=512 D=256 + 3 full {5,11,17} D=512)
# + L23 full + L24..41 共 18 层 KV-shared（15 sliding 复用 L22、3 full {29,35,41} 复用 L23）
TARGET = [f"layers.{i}.self_attn.{p}" for i in range(23, 42)
          for p in ("q_proj","o_proj")] + \
         [f"layers.{i}.mlp.{p}" for i in range(23, 42)
          for p in ("gate_proj","up_proj","down_proj")]

LoraConfig(r=32, lora_alpha=64, target_modules=TARGET, task_type="CAUSAL_LM")

# 训练：360 step AdamW, lr 3e-4 -> 1e-5, batch 16（与 DMSO 配对）
# loss = 2.5 * L_tail_signed + 0.5 * MSE(dh_top) + 0.25 * L_JeffreysKL
# L_tail_signed: 对 19,720 基因差分响应的 Top-2% 外层给 5x 权重（符号敏感）
# 合并：dW = (alpha / r) * B @ A，in-place 写回 + 刷新 fused w_gate_up
```

效果：unseen 27-evo fidelity **r 0.824→0.9475**（ρ 0.386→0.9115，MAE 8.10→1.15）。前提是**你得先有 Δh_top 目标**（他们是从更强模型蒸馏的），自数据微调没有这个 teacher。

### 3.3 数据构造：13 维 decoder 特征（唯一被两份独立代码交叉验证的格式）

来源：[radutanasa/cellgemma-lusc-bench](https://github.com/radutanasa/cellgemma-lusc-bench) `expression_decoder.py` + [LEEGIYEONG](https://github.com/LEEGIYEONG/anndata-cellgemma) `build_decoder_features`。

```python
# feat (N, 12) = [is_up, rank, eff_up, eff_down] + task_one_hot(8)
#   is_up:  +GENE -> 1.0 ; -GENE -> 0.0
#   rank :  该基因在同符号列表内的序号（0-based；LiangClub 用 1-based，差一位）
#   eff_up/eff_down: 未截断时=列表长度；截断时用 max(len, 550)
#   task :  [0]*7 + [1]  = mean_global（唯一在预训练权重里被验证的槽位）
#           [1,0,...] = unconditioned / [0,1,..] = mean_cell_line / [0,0,1,..] = mean_perturbation
#           槽 4/5/6 在全部审计过的官方 decoder 里 running_mean=0, var=0（= 未训练通道）
X = torch.cat([feats, ctrl.unsqueeze(1)], dim=1)   # 进网络时是 13 维
Y = obs - baseline,  baseline = max(0, ctrl + mean_delta_global)
```

关键坑（都已踩过）：
- 官方 decoder **`bn0` 与 `mlp.0` 是同一个 BatchNorm**（`num_batches_tracked` 都是 23,489，五个张量逐元素相同）。照原实现会把它过两次，把 rank/N 的输入压到 1e-5~1e-6；**只过一次**后与论文 Eq. M.1.3 差 3.3e-07，跨细胞 PearsonΔ 从 −0.96 翻到 **+0.30**。
- `mean_delta_global` 必须用**训练集内**留一均值，否则先验比模型还强（LiangClub §8 因此作废过整批 NR）。
- 数据集深度必须重标定：Tahoe S=1,543、Replogle S=12,142、Norman S=12,441，`log1p(count/S*1e4)` 后再喂 decoder。

### 3.4 训练循环 + loss mask

两份独立实现，按数据量选：

```python
# A. 小数据（<5,000 条件，LEEGIYEONG calibrate_decoder）
#    lr=5e-3, epochs=40, batch=128, AdamW(wd=1e-4), MSE, seed=42
#    按 condition 分 K 折（绝不随机切细胞），每折内重估 mean_delta_global
#    BatchNorm1d 需 >=2 样本 -> 尾批只有 1 条时并进上一批
#    Adamson2016: 3-fold PearsonDelta 0.366 -> 0.529

# B. 大数据（radutanasa decoder_cv.yaml）
training:
  optimizer: adam
  lr: 1.0e-3
  batch_size: 4096
  max_epochs: 5
  early_stopping_patience: 2
  seed: 42
  alpha_grid: [1, 5, 10, 25, 50]      # 收缩系数扫描
  target_sources: [ground_truth_ranked, cellgemma_generated]
```

非对称 MSE（惩罚"预测幅度超过真值"，LiangClub `train_decoder.py`）：

```python
loss = ((pred - y) ** 2 * torch.where(pred.abs() > y.abs(), 50.0, 1.0)).mean()
```

answer-only loss mask（SFT 必须）：

```python
# prompt 段 [-100]，只有 answer 段参与 loss
labels = [-100] * len(prompt_ids) + answer_ids
# 或按 chat template 定位 "<|turn>model\n" 之后
```

### 3.5 评测口径（三家交叉后剩下的最小集）

| 指标 | 定义 | 出处 |
|---|---|---|
| **NR**（normalized residual） | (model_r − prior_r) / (1 − prior_r)，prior=mean-shift Δ̄ | LiangClub `analyze_vectors.py` |
| 跨细胞 PearsonΔ | 每个扰动内跨细胞算 Pearson 再平均 | LEEGIYEONG / LiangClub |
| 符号正确率 | 仅对 DEG 掩码内基因 | 同上 |
| **能力保持 KL** | 原生 32 个扰动 prompt 上 adapter vs base 的 next-token KL | abhimanyu12 |
| 符号/单调一致性 | `+GENE` 应非增、`−GENE` 应非正 | xray `monotone_decoder.py` |

```python
# 免重训的单调/符号投影（可直接套在现有 decoder 输出上）
from cellgemma_xray.monotone_decoder import VerifiedMonotoneDecoder
decoder = VerifiedMonotoneDecoder(pretrained_decoder)     # 13/13 符号反转消除，MAE 畸变 0
```

```python
# 组合扰动顺序不变（[A,B] 与 [B,A] 一致，代价 2x 前向）
from cellgemma_xray.symmetrize import SymmetrizedComboLogitsProcessor
out = model.generate(**inputs, do_sample=False,
                     logits_processor=LogitsProcessorList([SymmetrizedComboLogitsProcessor()]))
```

---

## ④ HF discussion 中与微调相关的条目

`google/cellgemma-e4b` 共 20 条 discussion（2026-12-01 ~ 12-03），与微调/重训直接相关的 5 条：

| # | 作者 / 时间 | 内容 | 对我们的意义 |
|---|---|---|---|
| [19](https://huggingface.co/google/cellgemma-e4b/discussions/19) | rhsr，2026-12-03 20:19 | "Fine-tuning on human brain Perturb-seq gives no gene-specific skill on held-out studies" | **最直接的负结果**：自数据微调学到的是 study 级偏移，不是基因特异技能；与 raphaelhauser「打乱靶基因得分不变」同构 |
| [17](https://huggingface.co/google/cellgemma-e4b/discussions/17) | Crollo00 | 持续预训练是否造成测试集泄漏 | 我们做自数据微调时必须先做泄漏检查（LiangClub 的门槛是 <0.15） |
| [5](https://huggingface.co/google/cellgemma-e4b/discussions/5) | — | 未处理对照如何定义 Pearson Δ | 评测口径歧义，直接决定 NR 正负；我们必须固定"对照=同 plate DMSO" |
| [2](https://huggingface.co/google/cellgemma-e4b/discussions/2) | — | 建议把供体年龄作为显式变量训练 | 药物反应预测里病人分层 > 细胞系分层 |
| [12](https://huggingface.co/google/cellgemma-e4b/discussions/12) | — | bundled sample controls 只覆盖 13 个 decoder 中的 2 个 | 自训 decoder 后没有官方对照包可对，得自己做 pseudobulk 对照 |

> 说明：discussion 正文 API（`/discussions/{n}`）对这批帖子只返回标题/作者/时间，`events[].data.raw` 为空，**未能读到 19 号帖的正文与回复**，此处结论仅基于标题措辞，未做推断。

---

## ⑤ 对"24GB 3090 + 药物反应预测"的具体建议

**结论先行：不要把预算花在主模型微调上；先把 decoder 链路修对，再用两阶段小模型做药效。**

1. **立刻能做、零训练成本的两件事**（半天）：
   - 套 `VerifiedMonotoneDecoder` 修 Stage-2 符号反转（13/13 消除，MAE 畸变 0）；
   - 确认 `bn0` 只过一次（否则跨细胞 PearsonΔ 是负的），以及 `mean_delta_global` 在折内估计。
   这两条一旦错，后面所有评测数字都是噪声——LiangClub 就是因为 `balanced_kmeans` 参数写反导致整批 NR 作废。

2. **decoder 重训值得做，但只当"归一化适配器"，别指望涨大幅**：成本是分钟级（2,619 参数、秒级收敛、pseudobulk 105 条件≈3 min）。预期收益按两份独立复现是 **+0.01~+0.03 NR**，真实价值在于**把本实验室的深度/基因集对齐**（否则 tahoe decoder 吃我们的 log1p 会系统性偏）。数据门槛：≥200 条件、每条件 ≥10 细胞；<50 条件直接放弃，用官方 decoder + 本数据集 Δ̄ 先验。

3. **药物反应预测走两阶段，不要端到端**：CellGemma 输出谱（top-k 特征/通路）→ LR/GBDT/Cox 小模型（n=50–200），按病人分层 CV，报 Brier + 校准斜率。理由：单条预测 16 GB / 2–3 min，2,048 token 下幅度被 decoder 压掉（残差相关仅 0.15），端到端不可训；两阶段还能在 n 很小时保持可解释。

4. **如果一定要微调主模型，24GB 上只有两条路**：
   - **按 3.2 只挂 Top-19 的 r32/α64**（q/o/gate/up/down，360 step，lr 3e-4→1e-5，batch 16）——但这是**蒸馏配方**，需要 teacher 的 Δh_top，自数据没有；退化成普通 LoRA 后预期就是 raphaelhauser 的结果（64 判据败 30）。
   - **按 3.1 的 pairing-QC 式轻任务 SFT**（r32/α64 全线性层、lr 2e-4、1,600 step、answer-only loss）：把任务改成"从表达谱预测药物敏感性分级/panel 读数"，而不是"预测扰动后的全转录组"——这是目前唯一有正结果的路子（AP 0.431 vs base 0.012）。24GB 需 4-bit + batch1×accum16，`packing=false`。
   无论哪条，**必须做能力保持检验**（原生 32 prompt 的 KL 应 <0.05 nats/token，abhimanyu12 是 0.010/0.020）；超了就是灾难性遗忘，权重不可用。

5. **验收门（照抄 LiangClub 的 PREREGISTRATION，别自己发明）**：NR ≥ mean-shift+0.05 且 ≥1.3×mean-shift；bootstrap 下界 >0；按扰动/病人切分、泄漏检查 <0.15；`train_log.json` 与模型同目录。达不到就写负结果——窗口内的独立复现里，凡是"预测扰动后全转录组"这一口径的（LiangClub、raphaelhauser、HF #19）全部为负，正结果只出现在"换任务"的改造上。负结果本身是可信度的来源。

---

### 附：本文数字的来源一览

| 数字 | 来源 |
|---|---|
| 检索命中 0/1/1/2 | [GitHub Search API](https://github.com/search?q=cellgemma&type=repositories&s=updated) |
| Norman +0.02 / Replogle +0.009、r 0.185 vs 0.439 | [LiangClub docs/13](https://github.com/LiangClub/cellgemma-repro/blob/main/docs/13-paper-protocol.md) |
| LoRA r32/α64、AP 0.431 vs 0.012、KL 0.010/0.020 | [HF abhimanyu12](https://huggingface.co/abhimanyu12/cellgemma-pairing-qc) |
| 2,619 参数、lr 1e-3 / bs 4096 / 5 epoch | [radutanasa configs/decoder_cv.yaml](https://github.com/radutanasa/cellgemma-lusc-bench/blob/main/configs/decoder_cv.yaml) |
| 0.366→0.529、lr 5e-3 / 40 epoch | [LEEGIYEONG README](https://github.com/LEEGIYEONG/anndata-cellgemma) |
| 13/13 符号反转、MAE 畸变 0 | [cellgemma-xray monotone_decoder.py](https://github.com/antoine-olivier/cellgemma-xray/blob/main/src/cellgemma_xray/monotone_decoder.py) |
| r 0.824→0.9475、32 秒 | [CELLGEMMA_FAST_RECIPE](https://github.com/TheMemeticist/cellgemma-open-repurposing) |
| ACC 80.35 / FGT 0.00 | [frankmorales2020 HF](https://huggingface.co/frankmorales2020/gov-mask-cellgemma-e4b-adamson-stream) |
