# 85 · 最新第三方 CellGemma 微调实例（逐条核实，2026-12-08 14:10）

> 需求对齐：要的是**真正动过权重的微调实例**（代码 + 超参 + 数字），不是所有 cellgemma 仓库。
> 核实方式：直接读 HF 模型卡与 GitHub raw README（`api.github.com` 当时被限流，改用 raw/镜像）。
> 证据等级：**A** = 有代码 + 有数字 + 有对照基线；**B** = 有卡/有数字但代码未跑通；**C** = 仅声明。


> **口径澄清（2026-12-08 14:20 追加）**：本文第 1、2 条的「Stage-1 LoRA / QLoRA」是**第三方在已发布的 CellGemma 基模上再做的第二轮 SFT**；我们的方案（`docs/79` §0、`docs/82`）是**冻结 Stage-1、只训 Stage-2 decoder**。两者不冲突：发布版 CellGemma 本身就是官方 SFT 的结果（1.18 亿 profiles / 13,000 步），我们把它当固定基模；第三方再微调是为了注入「新背景」（人脑 Perturb-seq / PBMC-药物），结果全为负。**注意**：PBMC 并非全新——官方 SFT 里就有 Parse 10M PBMC 细胞因子筛选与 Dong PBMC（10× 上采样），但**只有细胞因子、没有药物**；人脑基线表达在 CPT 语料（CZ CELLxGENE & HCA、scBaseCount）里也有，真正没训过的是**人脑 Perturb-seq**（brain 用的 GSE335887 等）——这恰好支持我们「不动 Stage-1」的选择。

| # | 时间 | 实例 | 动了什么 | 关键超参（原文） | 数据 | 结果（原文数字） | 证据 |
|---|---|---|---|---|---|---|---|
| 1 | 12-03（12-08 更新） | [`raphaelhauser/cellgemma-brain`](https://github.com/raphaelhauser/cellgemma-brain) | Stage-1 **LoRA** + 脑专用 Stage-2 decoder | LoRA `r=16, α=32, dropout=0.05`，**只挂 `q_proj, o_proj`**；冻结 `embed_tokens / embed_tokens_per_layer / lm_head / .mlp. / norm`；AdamW lr `1e-4`, wd `0.01`, clip `1.0`；**microbatch 1 × 累积 16 = 96 步（1,536 样本）**，`max_seq 8,192`；decoder：**fresh init、lr 1e-3、wd 1e-4、batch 256 条基因记录、1,000 updates** | 24 个公开人脑 Perturb-seq cohort，**352,002 细胞** | **64 条预注册判据失败 30 条**；无变体赢 mean-shift；**正确基因与随机换靶基因同分**；IFN-γ 响应保留；三个留出 cohort 上对 non-targeting 仍报数百基因变化 | **A** |
| 2 | 12-05 建 / 12-07 更新 | [`Dgalaxy/cellgemma-pbmc-native-k200`](https://huggingface.co/Dgalaxy/cellgemma-pbmc-native-k200)（GitHub `Dhinakarg/…`） | Stage-1 **4-bit NF4 QLoRA** | `r=16, α=32`, lr `2e-4` cosine, **165 步 / 2.5 epoch**，batch `8×2`，`K=200`，13,690 个单 token 基因；bf16 计算（fp16 在 T4 出 NaN、`lora_B` 恒 0） | Open Problems PBMC：146 化合物 × 6 细胞类型，125 训练药 / 525 行，drug-held-out `seed=42` | **top-100 重叠 30.0%** vs 零样本 **3.7%**；但**输 drug-blind 细胞类型频率基线 35.7%**（配对差 **−5.60%**，CI `[−10.15%, −0.75%]`）；符号一致 60.1% 但**双峰**（5 行 1.0、5 行 <0.06）；best checkpoint = 最后一步 | **A** |
| 3 | 12-05 v2 / 12-07 v3 | [`abhimanyu12/cellgemma-pairing-qc`](https://huggingface.co/abhimanyu12/cellgemma-pairing-qc) | **LoRA 分类头式微调**（换任务，不是预测全转录组） | LoRA `r=32, α=64`，挂 `q,k,v,o,gate,up,down` 全部投影；**1,600 步**，batch `8×2`，lr `2e-4` cosine + 20 warmup，`max_len 2,048`，只算 answer token | CITE-seq 配对 QC（17 抗体 CLR 四分位） | **AP 0.5060 vs full-RNA CLR Ridge 0.4689**；相对 base CellGemma 4/144 巨大提升（73/144 捕获、288 次试验 143 次） | **A** |
| 4 | 12-04 | [`priyamthakar55/cellgemma-op3-checkpoints`](https://huggingface.co/priyamthakar55/cellgemma-op3-checkpoints) | **只训 Stage-2 decoder** + QLoRA 因子实验 | `input_dim 12`, `hidden [32,32,32]`；loss `asymmetric`（`overpredict_weight 50`）、`min_abs_res 0.05`、`max_target_genes 256`；**训练列表用真值**（`ground_truth_eq_m8`）、`mean_source fold_local`；`n_train_strata 781`、`n_gene_instances 183,546`、final MSE `0.1429`；另含 `{4bit_off,4bit_qlora}×{op3_local,tahoe}` 因子 | Open Problems 三 donor | 基线表：`FoldLocal_MeanShift` Pearson **0.3865**、`GroupedCV_Ridge` **0.4475**、`residual_lift` 0.0609、`ifng_drug_spearman` 0.307 | **A**（399 文件含 provenance，但卡无 README，结论需自算） |
| 5 | 12-04 | [`frankmorales2020/gov-mask-cellgemma-e4b-adamson-stream`](https://huggingface.co/frankmorales2020/gov-mask-cellgemma-e4b-adamson-stream) | **完全冻结** LM，只用 `final_mean` 特征 + 任务无关 router | 每任务 152 训练/48 val/48 test；5 seed | Adamson 流式任务 | 「certified」= 末任务 acc ≥85 且遗忘 ≤10，5/5 seed 达标（router v1） | **A**（但不是生成式微调） |
| 6 | 12-07 | [`TimeLordRaps/cellgemma-plus`](https://huggingface.co/TimeLordRaps/cellgemma-plus) | **零 SGD 的纯线性权重编程 adapter（21.02 MB）** | 把 5 步收缩型 Neumann GRN 编译进权重，零 SGD、零 embedding 修改 | K562 | 论文称 Pearson **+0.0684**、**41/50 赢 mean-shift**（+0.0549，CI `[0.0308, 0.0803]`）；我们复现其 Wiener 收缩在 15 留出条件上 **全部为负**（最好 +0.0004） | **B** |
| 7 | 12-06 | [`Mateooo93/NeuroCellGemma-Finetune`](https://github.com/Mateooo93/NeuroCellGemma-Finetune) | 计划版（只有 `AGENTS.md` + `prep/`） | 契约写死：`Source` top-1,000、`Mean Global prediction`、`<bos><|turn>user` 包装、`add_special_tokens=False`、bf16 | 人脑 | **无代码、无结果** | **C** |

## 结论（对我们有用的部分）

1. **没有任何一个公开实例在「预测扰动后全转录组」上打赢 mean-shift。** 六个里两个是「换任务」（#3 分类、#5 冻结特征+router），两个是负结果（#1、#2），一个是真值列表训练的 decoder 上限（#4），一个是未经独立验证的权重编程（#6）。
2. **最接近「配方」的是 #1 与 #4**：
   - Stage-1：`q,o` 两处 LoRA、`r16/α32`、`lr 1e-4`、`wd 0.01`、`clip 1.0`、**96 步 × 累积 16 = 1,536 样本**、`max_seq 8192`、**目标过滤 FDR<0.05 & |r|≥0.05 & 每侧 cap 150**、**交叉拟合**（生成列表与训练目标不重叠）；
   - Stage-2：**k562 初始化 + Huber 回归 + 1,000 updates × batch 256**、`min_abs_res 0.05`、`max_target_genes 150–256`、**fold-local mean**、**provenance JSON 落盘**（#4 的 `decoder_provenance.json` 可直接抄格式）。
3. **评测必须照 #2 的口径**：并列 drug-blind 频率基线、Tanimoto 1-NN、mean-shift；**行级 + 药物级双层 bootstrap**；符号一致率要看**是否双峰**（不是均值）。
4. **落地建议**：我们的数据（81 对、单药）不足以让 Stage-1 学会药物特异性——#2 在 125 个药上也只有「细胞类型条件化」。所以：
   - 想交「可交付结果」→ 走 #3 的换任务路线（分类/打分），或我们已有的签名路线（AUC 0.692–0.827）；
   - 想交「微调成果」→ 只训 decoder（#4 口径 + provenance），并明确报「留出 vs 先验」的差值，不做过度承诺。

## 复跑命令（brain 的 Stage-2 口径，最小版）

```bash
# 1) 生成训练列表（k_source 700，cap 150/侧，FDR<0.05）
python code/scripts/gen_pairs_bulk.py --pairs ... --out runs/... --k-source 700
# 2) k562 初始化 + 1,000 updates
python code/scripts/train_decoder.py --init model/decoders/k562/model.safetensors \
  --updates 1000 --batch 256 --min-delta 0.05 --cap 150 --split-by patient
# 3) 留出评估（并列 mean-shift / 频率 / Tanimoto）
python code/scripts/pipeline/eval_custom.py --decoder ... --patients P12,P13,P16
```
