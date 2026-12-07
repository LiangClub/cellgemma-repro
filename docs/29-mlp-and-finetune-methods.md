# 29 · 疗效预测用的 MLP、提示词与微调方法（可复现说明）

对应问题：①现有 MLP 预测疗效用的是什么、怎么用的；②微调怎么做的；③谷歌有没有开源微调代码；④第三方最新微调复现；⑤优化空间。

---

## 1. 用到的 MLP：官方 ExpressionDecoder（13 个）

不是疗效分类器，而是 CellGemma 的**第二阶段解码器**：把模型输出的「有符号基因列表」变成逐基因的 Δ 向量。

| 项 | 规格 |
|---|---|
| 结构 | `BatchNorm1d(13)` → `Linear(13→32)+ReLU` → `Linear(32→32)+ReLU` → `Linear(32→32)+ReLU` → `Linear(32→1)` |
| 参数量 | **2,619**（`model.safetensors` 12,100 B） |
| 输入 13 维 | `[sign, rank, N_up, N_down, task_one_hot(8), x_base]` |
| 训练过的 task 位 | 0、1、2、6、7（3/4/5 恒为 0）；**7 = mean_global 残差** |
| 输出 | 单基因 δ；`y = x_base + δ` |

rank 是**同符号内的名次**（1-based，`encode` 内部减 1），N_up/N_down 是该列表里上/下调的条数。

官方针对 13 个数据集各训一个：`tahoe, sciplex, l1000, emeraldbay, norman, k562, hepg2, jurkat, rpe1, vcc, parse, dong, tisch`。

## 2. 疗效预测的流程（我们实际跑的）

### 2.1 输入数据
`qs_export.R` 把 502,208 细胞按 `P_ID × Group × celltype` 做 balanced k-means（k=3）→ 簇内 counts 求和 → 定深 12,441 → log1p → 组内均值（396 组）。每个病人取 **Pre** 谱作为输入。

### 2.2 生成（容器 `cellgemma`）

```bash
python code/scripts/pipeline/cohort.py gen \
  --pseudobulk data/curated/zuominglei_pb --group Pre \
  --prior-json model/decoders/tahoe/mean_delta_global.json \
  --regime global --samples 1 --max-new-tokens 2048 --batch-size 4 \
  --out projects/zuominglei/gen_pre
```

采样：`do_sample=True, temperature=0.7, top_p=0.95, bf16, seed=0`；`max_new_tokens=2048`（训练分布 8192，但 2048 已能自然收尾）。

### 2.3 提示词（逐字）

外层对话格式（tokenize 时 `add_special_tokens=False`）：

```
<bos><|turn>user
{prompt}<turn|>
<|turn>model
```

`{prompt}` 的 `global` regime：

```
Using the details below, predict the gene expression changes in the single-cell sample,
as represented by the cell sentence in 'Source:', following treatment with the specified
perturbation. You are given the dataset-wide average prediction in 'Mean Global prediction:'
and you need to predict the residual from that mean to the true final expression.

Drug name: chemotherapy + tislelizumab
Drug SMILES: N/A
Concentration: clinical standard dose
Drug description: platinum-based chemotherapy plus anti-PD-1 (tislelizumab)
Cell name: <celltype or patient>
Cell line description: treatment-naive tumor tissue, pre-treatment biopsy

Source: <top-1000 expressed genes, space separated, descending>

Mean Global prediction: <top-1000 genes of x_base = max(0, x_ctrl + Δ̄)>

Target:
```

要点（都是硬约束，`check_prompt_contract()` 会校验）：
- 指令句必须与论文 Table M.2 的对应 regime **逐字一致**（改写会掉点）。
- `Concentration` 不能为空且**必须带单位**；未知填 `N/A` 或 `clinical standard dose`。
- `Source` 的基因数默认 **1,000**（训练分布；改 300 会掉，我们实测把 1,000→300 后列表反而变长、无收益）。
- `Mean Global prediction` 是 `x_base` 的 top-1000；`unconditioned` 时整行不要出现。
- 顺序：指令 → 扰动块 → `Source:` → 先验 → `Target:`；不要加 system prompt / think token。

词表侧：基因必须用**裸符号**（`TP53`），带前缀（`+TP53`）会变成 2 token 且分布外。

### 2.4 解码成 δ，再抽特征

对每条生成文本：

1. 解析 `+GENE/-GENE`（`parse_gene_list`）；
2. 13 个 decoder 分别 `reconstruct(items, gene_index, x_base, task_index=7, rank_scope="sign", sign_clamp=True)`；
3. 每个 decoder 产出 4 个特征：`n_listed`、`pred_l2`、`n_up`、`n_down`，再加 `prior_corr`；
4. 141 个条件 × 13 decoder → `features.csv`（1,833 行）。

疗效模型：`LogisticRegression(C=1, class_weight=balanced)` / RF / GBDT，**按病人分组 CV**，pooled AUROC **0.534**（13 decoder 特征）。

对照：治疗前表达签名 logreg **0.692**（10 次重复×4 折，CI 0.40–1.00，见 docs/28）。

## 3. 微调怎么做的

### 3.1 只训 decoder（我们实际跑的，2,619 参数）

- 数据：81 对 `(patient, celltype)` 的 `x_base = Pre 伪 bulk`、`target = Post − Pre`；特征同上；42,987 行。
- 训练：Adam，lr 5e-4，2 epoch，batch 4096，`--split-by patient`（P06/P11/P13/P15 留出）。
- 结果：训练 loss 57.82→57.60；val（raw 空间）r 0.714（尺度拟合假象）；**留出病人 r = −0.021**，低于先验 0.04–0.10。
- 命令：

```bash
python code/scripts/train_decoder.py --pseudobulk data/curated/zuominglei/pairs.npz \
  --outputs projects/zuominglei/gen_pre --out model/decoders/zuominglei_ft \
  --task-index 7 --epochs 2 --lr 5e-4 --split-by patient --val-frac 0.2
```

结论：单条生成列表 + 81 对，**没有可学的靶基因特异性**，decoder 只能拟合尺度。

### 3.2 LoRA（写好方案，未跑）

- 目标模块：`q_proj, o_proj`（9M 可训），次选 all-linear（37M）；**PLE 表冻结**（3.03B 稀疏查表，`--ple-cpu` 省 5.65 GiB）。
- 超参：r=16、α=32、lr=1e-4、bf16、grad checkpointing、`use_cache=False`、只算 target logits。
- 上下文：4096 下 `k_source≈700`、target ≤300，**禁止 `truncation=True` 静默截断**（超长样本丢弃并计数）。
- 数据：2,000 条件（Tahoe 1,200 + SciPlex 300 + Norman/Replogle 300 + 自有 200，自有 10× 上采样）。
- 闸门（先过再谈效果）：`r_real − r_shuffled ≥ +0.05`、KL ≤ 0.05；否则判定「无靶基因特异性」。
- 代码：`code/scripts/{build_sft_jsonl.py, train_lora.py, gen_lists.py}`，方案见 `docs/18-finetune-playbook.md`、`docs/19-finetune-plan.md`。

## 4. 谷歌是否开源了微调代码

**没有。** 官方 HF 仓库 `google/cellgemma-e4b` 的完整文件树（2026-12-07 拉取，51 项）只有：

- `model-0000{1,2,3}-of-00003.safetensors`（14.5 GB）、`model.safetensors.index.json`
- `tokenizer.json`、`tokenizer_config.json`、`config.json`、`generation_config.json`
- `decoders/{13 个数据集}/model.safetensors + config.json + mean_delta_global.json`
- `controls_sample.json`、`kg_sentences.json`、`README.md`

**没有任何训练脚本、数据构造脚本、SFT/LoRA 配置**；也没有 google 名下的 CellGemma GitHub 仓库。论文 §M.2 描述了 SFT（1.18 亿 profiles、13,000 steps、TPU v5p 512），但代码未发布。所以任何微调都只能按论文描述自行重建——这正是第三方复现全负、且各家口径不一致的原因之一。

## 5. 第三方最新微调复现（2026-12-07 检索）

| 项目 | 方法 | 数据 | 结果 |
|---|---|---|---|
| `raphaelhauser/cellgemma-brain` | LoRA + 脑训练 decoder | 24 个人脑 Perturb-seq cohort | 64 条预注册判据 **失败 30 条**；**没有变体打赢 mean-shift**；对正确/打乱靶基因得分相同 |
| `Dgalaxy/cellgemma-pbmc-native-k200`（HF + GitHub） | 4-bit QLoRA r16/α32，K=200，165 步 | Open Problems PBMC，药留出 | top-100 重叠 30.0% vs 零样本 3.7%，**但低于 drug-blind 频率基线 35.7%**（配对差 −5.60%，CI[−10.15,−0.75]），只学到细胞类型条件 |
| `abhimanyu12/cellgemma-pairing-qc`（HF） | LoRA adapter | CITE-seq 配对 QC | 分类 AP 0.431 vs base 0.012（换任务才有效） |
| `frankmorales2020/gov-mask-...-adamson-stream` | 冻结特征 + head / 持续学习 | Adamson 流式 | 关注灾难性遗忘，未报告超越基线 |
| `LEEGIYEONG/anndata-cellgemma` | Stage-2 decoder 校准工具包 | 分组 K 折 | dry-run 0.366→0.529；真模型零样本 4/6 赢 k562 基线，但 4 个训练扰动时校准**过拟合**（0.366→0.300） |
| `jonugos/flash-cellgemma`、`cwlachap/cellgemma-ranking-ood`、`Obed-Ababio/calibrated-virtual-cell` | 审计/推理加速 | — | OOD 下静默不终止、校准与噪声上限问题 |

**共同结论**：凡是以「全转录组 PearsonΔ / NR」衡量，公开微调 **0 次**打赢 mean-shift；能赢的都是换任务（分类/QC）或换指标（top-k 重叠且仍未超频率基线）。

## 6. 优化空间（按性价比排序）

1. **先修评测，再谈微调**：加 shuffle 对照（我们实测 real 0.249 < shuffled 0.278）+ drug-blind 频率基线 + 病人/扰动分组 CV。否则微调只会拟合先验。
2. **目标口径**：只学 signed top-k DEG（k=100–500），在残差空间算 loss，按论文 α=50 非对称加权；不要全基因 MSE。
3. **数据量**：我们 89 updates vs 官方 13,000；LoRA 至少 2,000 条件 × 2 epoch，否则只是「小样本拟合」。
4. **上下文**：4096 下 `k_source≈700` + target ≤300，超长丢弃并计数（禁静默截断）。
5. **可训参数**：q/o 起步（9M），PLE 冻结；若 24 GB 吃紧用 `--ple-cpu`，注意 offload 在 `.to("cuda")` 之后。
6. **decoder 校准**：每数据集单独拟合 α（K562 +8.2%）、`sign_clamp=True`（+0.07 r）——这些是零训练成本的确定收益。
7. **task one-hot**：只有 0/1/2/6/7 有效，7=global 残差；换 regime 时要同步换 task（我们实测 task 选择最多 +0.02，不是主要矛盾）。

## 7. 相关文件

- 提示词与契约：`code/cellgemma_qa/prompt.py`（`REGIMES`、`build_prompt`、`check_prompt_contract`）
- decoder：`code/cellgemma_qa/decoder.py`（`reconstruct`, `sign_clamp`, `rank_scope`）
- 生成与特征：`code/scripts/pipeline/cohort.py`
- 微调：`code/scripts/train_decoder.py`、`code/scripts/train_lora.py`、`code/scripts/build_sft_jsonl.py`
- 方案与结果：`docs/16`、`docs/18`、`docs/19`、`docs/24`、`docs/26`、`docs/27`、`docs/28`
- 仓库：https://github.com/LiangClub/cellgemma-repro
