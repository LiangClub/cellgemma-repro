# 24 · 第三方 CellGemma 微调 / 复现成果盘点（2026-12-06 快照）

> 目的：找出 CellGemma（`google/cellgemma-e4b`，2026-12-01 发布）之后所有公开的微调/复现成果，尤其是**真正动过权重**与**训过 ExpressionDecoder** 的那几个，提炼可照抄的实现细节。
> 扫描时间：2026-12-06 15:30–16:10（Asia/Shanghai）。仓库镜像在 `D:\虚拟细胞\refs\`，全量清单在 `repro-repo\docs\data\github_cellgemma_2026-12-06.csv`。

## 0. 方法与口径

| 通道 | 查询 | 结果 |
|---|---|---|
| GitHub Search API（未认证） | `cellgemma+in:name,description,readme&sort=updated&per_page=100`，翻 2 页 | **total_count = 179**（page1 100 + page2 79） |
| 同上 + 时间过滤 | `created:>2026-12-04` / `created:2026-12-04..2026-12-06` | 15 / 29 |
| 仓库名去噪 | 名字里含 `cellgemma|cellgym|cell-gemma` | **63 个**，其中 60 个创建于 2026-12-01 之后 |
| GitHub 关键词 | `cellgemma+lora`=1、`+qlora`=0、`+adapter`=0、`+decoder`=2、`+training`=1 | 命中的都是本报告 §2 的同一批仓库 |
| HuggingFace | `api/models?search=cellgemma&limit=100&full=true` | **27 个**，2 个是 2025 年的 MedGemma 旧作（`Eliot04/CellGemma-3B-*`） |
| 本地 clone | `git clone --depth 1` | 14 个仓库（含 3 个 12-05/12-06 新仓库：lusc-bench、cellgemma-lab、xray），HF 卡片落到 `refs\_hf\` |

对比基准：2026-12-04 同一查询记录为 61 个仓库。今天 179 的数字里混进了大量 `in:readme` 噪声（`moritztng/tt-bio` 140★、`awesome-*` 清单等），**去噪后真正与 CellGemma 相关的仓库名只有 63 个**，其中 60 个是 12-01 之后新建。所以"61 → 63"才是有效增量；那 116 个差额来自 readme 里顺带提到 CellGemma 的无关仓库。

一个重要的整体观察：**增量几乎全是"审计 / 应用 / 量化 / 移植"，只有 3 个仓库真的训了 LLM 权重（LoRA/QLoRA），4 个训了 ExpressionDecoder，1 个只训 head。** 生态的注意力集中在"测它哪里坏"，而不是"把它调好"。

---

## 1. 全量清单表

### 1.1 动过权重的（LoRA / adapter / head / decoder）

| repo | updated | ★ | 动权重 | 一句话结论 |
|---|---|---|---|---|
| `raphaelhauser/cellgemma-brain` | 12-03 | 2 | ✅ LoRA r16 q/o | 唯一带预注册的 LoRA 实验，结论明确 **FAIL**：fine-tune 后残差相关 = mean-shift |
| `priyamthakar55/cellgemma-op3-checkpoints`（HF） | 12-04 | – | ✅ QLoRA r16 + 自训 decoder | 45.3 GB、523 文件、无 README；3 donor × adapter on/off × 5 decoder，**全部 < mean-shift**，却是唯一有 24 GB 级显存实测的 LoRA 日志 |
| `abhimanyu12/cellgemma-pairing-qc`（HF） | 12-04 | – | ✅ LoRA r32 全线性 | RNA↔蛋白错配 QC 分类；base 3/144 → adapter 68/144（AP 0.483），但只与 Ridge（67）打平 |
| `frankmorales2020/gov-mask-…-adamson-stream`（HF） | 12-04 | – | ⚠️ 冻结特征 + heads | 5 seed 的 gov-mask 门控；80.35% vs 线性探针上限 91.7%，**没打赢线性探针** |
| `LEEGIYEONG/anndata-cellgemma` | 12-03 | 0 | ✅ ExpressionDecoder | 唯一把"decoder 校准能不能赢 mean-shift"写进代码并给出实测：**0.2997 vs 0.3658，输了** |
| `radutanasa/cellgemma-lusc-bench` | 12-06 | 0 | ✅ 计划训 decoder | 最严谨的 leakage-free LOPO/LOCO + α grid 方案，代码齐全，**尚未发布任何结果** |
| `cweekiat/cellgemma-lab` | 12-03 | 0 | ✅ decoder + 预注册门 | 把 `MIN_IMPROVEMENT=0.02 / MIN_WIN_RATE=0.60` 写死在代码里；**results/ 为空**，没有跑出数 |
| `petadimensionlab/cellGemma` | 12-05 | 0 | ✅ head + 末 2 层 | Geneformer 风格流水线；`06_finetune.py` 解冻最后 2 层 + 线性 head，但 **results/ 未提交** |
| `Sandeep-Hipparagi/cellgym` | 12-06 | 0 | ⚠️ 只训 PPO 策略 | RL 虚拟实验室，学的 numpy 策略头（151 KB），**不动 CellGemma 权重** |
| `antoine-olivier/cellgemma-xray` | 12-04 | 0 | ⚠️ 给 decoder 打 patch | `monotone_decoder.py` + 13 个官方 decoder 的深度审计（`audit_13_decoders_deep.py`），不是训练 |

### 1.2 有代码、但只做评测/审计/移植的（决定"该不该微调"的证据来源）

| repo | updated | ★ | 结论 |
|---|---|---|---|
| `ZhaojieC/cellgemma-bench` | 12-04 | 1 | 复现 32/32 headline；16 draws 里答案自终止仅 42/192；CD47 敲低 6 次上调/9 次下调；3090 上 16 draws = 2532 s |
| `nminusonee/cellgemma-diagnostics` | 12-04 | 0 | 7,561 次生成、零 GPU 复算：CD274 在 94.71% 跑次塌到 mean-shift；top-5 极值压缩 23.18×；`repetition_penalty` 1.05–1.10 触发 +/− 死循环 |
| `di-omics/cellgemma-knockdown-check` | 12-02 | 0 | 20 个 K562 敲低，**明确写"没有打赢 mean-shift"** |
| `LEEGIYEONG/CellGemma-StressTest` | 12-04 | 0 | 化学泛化压力测试（177 文件），推理侧 |
| `tinhnhatpham/cellgemma-8gb-immunotherapy` | 12-02 | 2 | 4-bit NF4 + 零 RAM offload，8 GB 消费卡可跑 |
| `bespokeontology/cellgemma-e4b-tpu` / `-mi50-p150a` | 12-03 | 1/1 | JAX/Pallas TPU v6e 与 MI50 C++ 运行时移植 |
| `chrispatil/cellgemma-mlx-tuned` | 12-03 | 1 | MLX/Metal kernel 加速（correctness-gated），不动权重 |
| `lhemerly/cellgemma-webgpu`、`-wasm-wgpu` | 12-04 | 1/0 | 浏览器 WebGPU/WGSL 推理 |
| `edmundman/cellgemma-age`、`-media` | 12-05 | 0 | 单卡 PBMC 衰老 / 培养基优化 in-silico 压力测试 |
| `dsugurtuna/cellgemma-chemistry-bench` | 12-03 | 1 | 900 次 RDKit SMILES 片段化审计 |
| `jagritvats/ag2-cellgemma-mechanistic-audit` | 12-05 | 0 | training-free 机理审计 |
| `irshad0819/cellgemma-name-vs-structure` | 12-05 | 0 | 药名 vs 化学结构的行为审计 |
| `shravan1996/generative-ai-cellgemma-screen`、`vivmuk/cellgemma-nerve-repair` | 12-01/12-03 | 0 | 预注册筛选 / 湿实验回顾性对照 |
| `TheMemeticist/cellgemma-open-repurposing` | 12-03 | 15（最高★） | 只放实验数据，代码目录为空 |

### 1.3 其余（无训练代码，按类归并，全名单见 CSV）

| 类别 | 数量（约） | 代表 |
|---|---|---|
| 本地推理/桌面/移动端封装 | 14 | `Fazmin/cellgemma-workbench`、`jerryyao46-ux/cellgemma-desktop`、`robert-mcdermott/cellgemma-mlx`、`1-CellBio/astra-cellgemma` |
| 单病种应用/筛选（多为 README + notebook） | 13 | `nickm135/cellgemma-prostate-drug-sensitivity`、`lgonzalezpaz/cpeb4-cellgemma-asd`、`GMGloeb/*`、`yairchaveze/cellgemma-tamizaje-cart` |
| prompt 工具/解析器 | 3 | `samctensen/cellgemma-kit` |
| 空仓库 / 占位 | 6 | `ahplshelpIdontknowhowtodoanything/CellGemmaShenanigans`（README 26 B）、`jwtiyar/CellGemma`（已 404） |
| 我们的镜像 | 1 | `LiangClub/cellgemma-repro`（本项目自建，非第三方） |

### 1.4 HuggingFace 27 个 `*cellgemma*` 模型

| repo id | 创建 | 下载 | 类型 | 备注 |
|---|---|---|---|---|
| `galinilin/cellgemma-e4b-GGUF` | 12-01 | 18,469 | 量化 | 生态里下载量最高的派生物 |
| `google/cellgemma-e4b` | 09-27 | 12,619 | 基座 | lastMod 12-01；600 likes |
| `Omega-Factory/CellGemma-E4B-Turbo-GGUF` | 12-02 | 2,531 | 量化 | |
| `Sandeep4235/cellgemma-e4b-GGUF` | 12-04 | 2,404 | 量化 | |
| `tenzro/*-gguf`、`Akkermansia/*-gguf` | 12-02/03 | 2,141 / 1,988 | 量化 | |
| `lhemerly/*-q4-webgpu`、`bsisduck/*-mlx-*`、`pratikgx/*-MLX-*`、`joeynyc/*-MLX-*`、`galinilin/*-MLX-8bit` | 12-01~12-04 | 58–701 | 量化 | Apple/WebGPU |
| `kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4` | 12-02 | 526 | 量化（Walsh-Hadamard） | 纯推理加速 |
| `Jinsern/`、`introvoyz04/`、`DDD1980/`、`ArchiveStudio/cellgemma-e4b` | 12-02~03 | 63–391 | 直传副本 | 无改动 |
| `nnopt-dev/cellgemma-e4b-LiteRT` | 12-04 | 0 | 格式转换 | |
| **`abhimanyu12/cellgemma-pairing-qc`** | 12-03 | 65 | **PEFT LoRA** | base=e4b，data=`…-pairing-qc-data`，v2 于 12-05 覆盖 |
| **`priyamthakar55/cellgemma-op3-checkpoints`** | 12-02 | 0 | **QLoRA + decoder** | 45.3 GB / 523 文件 |
| **`frankmorales2020/gov-mask-…`** | 12-03 | 0 | **heads（冻结主干）** | 3,128 MB，5 seed |
| **`Hazqeel/CellGemma-Arah-E4B-ZeroTrain-v1`** | 12-05 | 0 | **闭式解 heads** | FP64 零 SGD（closed-form），不是 SGD 微调；1.96 GB heads |

---

## 2. 微调实现对照表

| 项目 | 训练目标 / loss | 数据与样本量 | 切分 | 参数（LoRA r/α/targets、lr、bs、epoch） | 显存 / 时长 | 评测口径与结果 | 失败记录 |
|---|---|---|---|---|---|---|---|
| **brain**（LoRA） | 下一 token CE，**只算 reply+终止符**，逐样本 mean 后再 mean | 352,002 cells / 24 cohorts / 12 GEO；513 targets 中 151 active；每 cohort pseudobulk 一条 profile，target=log2FC vs 自身 NTC | 按 **accession + target 双重 purge**（同一 accession 与同一 target 不进训练）；GSE272093 全隔离；MYC/IFNG 禁训；80/20 inner | **r=16, α=32, dropout 0.05, targets=正则 `.*\blayers\.\d+\.self_attn\.(q_proj\|o_proj)`（只有 q/o！）**；冻结 `embed_tokens, embed_tokens_per_layer, lm_head, .mlp., norm`；AdamW lr 1e-4（前 10 步线性 warmup，余弦到第 96 步归零）、wd 0.01、clip 1.0 | 80 GB+，Slurm；**96 updates × 16 draws = 1,536 样本**；`FIT_BUDGET_HOURS=1.5` | 残差 Spearman（对 mean-shift+control 的残差）：Split A mean-shift 0.069 vs joint 0.069；Split B 0.036 vs 0.036；**64 项检查 FAIL 30**；打乱标签胜率 49%/23%；NTC 仍吐 884–956 个基因；8.5% 预测基因在 control 不表达 | 明确写"no gene-specific predictive skill"；一次 dry-run 暴露、非盲 |
| **priyamthakar55**（QLoRA + 自训 decoder） | 下一 token CE，`equal_microbatch_mean_token_ce`，`logits_to_keep`；target 格式 `eq_m8_interleaved_top_abs_with_majority_tail`（min_abs_res 0.05、max 256 基因、majority 尾） | 每 donor 763–784 个训练样本；donor 分 seen/unseen 药；13,691 基因、28 药、104 strata | 按 **donor + seen/unseen 药** 切；decoder 用 fold_local（同折内训） | **r=16, α=32, dropout 0.05, 7 个线性层（q,k,v,o,gate,up,down）**；lr 2e-4、bs 1×grad_accum 16、**2 epoch**、max_seq_len 8192、seq 4,104–4,198 tok、target 109–513 tok | **peak_vram 22.09–22.14 GB**（正好卡 24 GB）；steps 96/97/95；loss 4.83→3.25 | Stage2 用 4-bit + temp 0.7/top_k 64，对 mean-shift、matched、reassigned 三方比：donor1 unseen matched **0.2228（QLoRA）vs 0.2261（off）vs MeanShift 0.3251**；donor2 0.1973/0.1847/0.2843；donor3 0.1137/0.0989/0.1347；matched−reassigned 仅 +0.0015/−0.0075 → 判定 `NO_DRUG_SPECIFIC_STAGE1_SIGNAL` | QLoRA 只把 sign_acc 抬了 +0.06~0.14、Pearson 抬 +0.013（donor1 甚至 −0.003）；**从未接近 mean-shift**；45 GB 无文档 |
| **abhimanyu12**（LoRA，分类） | 答案 token CE（`loss on answer tokens only`） | 4,954 训练细胞（CITE-seq RNA↔蛋白错配） | 按细胞/批次切；CLR 四分位边界只在训练集上拟合 | **r=32, α=64, 7 个线性层**；lr 2e-4 cosine + 20 warmup、bs 8×2、1,600 steps、max_len 2,048、seed 44、`eos_token=<turn\|>` | 1× Modal B200（80 GB），1,600 步约数小时 | 1% 审核预算：base 3/144（AP 0.0141）→ adapter 68（**0.4832**）、Ridge 67（0.4527）、adapter+Ridge 71（0.4999）；3 seed 69/65/68 | 只赢 Ridge 1 个；任务不是 expression 回归；v2 直接覆盖 v1 |
| **frankmorales2020**（冻结） | 分类 CE + gov-mask 门控 | Adamson 24 KD、6 task × 4 class；152/48/48；样本 = 10 个细胞 pool 的文本（+GENE/−GENE top100） | 按 task 内切 | 不训主干；feature=layer-normed pooled `final_mean`；5 seed（123–127） | 单卡小时级 | gov_mask 80.35±3.32（FGT 0.00）；full 76.88；router v1 66.88；**线性探针上限 91.7%** | 所有配置都低于线性探针，等于证明"这个特征上分类瓶颈不在 LLM 端" |
| **anndata-cellgemma**（decoder） | MSE（可选非对称），**Stage1 残差回归** | 单扰动 Stage1 输出 → 每基因 12 维特征；4 个训练扰动做 3 折 | 按扰动留一 | `ExpressionDecoder(12,[32,32,32])`、40 epoch、lr 5e-3、bs 128、AdamW | CPU/单卡分钟级 | 3 折真实 Stage1：**calibrated 0.2997 vs mean_shift 0.3658**（Fold0 0.3414→0.3461，Fold1 0.3331→0.1471 过拟合）；oracle 残差上 0.366→0.529；zero-shot k562 decoder 6 个里 4 个优于 k562 mean-shift | 真实 Stage1 输出里 mean-shift 成分占主导，decoder 无 residual 可学 |
| **lusc-bench**（decoder，计划） | 非对称 MSE `L_recon(α)`（Eq. M.10，α∈{1,5,10,25,50}） | LUSC bulk（LOSO/LOCO）+ 临床 scRNA GSE207422（LOPO）+ GSE243013 anti-PD-1+chemo 151 细胞 zero-shot | **LOSO / LOCO / LOPO 三层嵌套**，`fit_mean_shift_inside_fold_only` | 2,619 参数 decoder；Adam lr 1e-3、bs 4096、≤5 epoch、patience 2、seed 42 | CPU 数小时（无 GPU） | **无结果**：仓库只有 config/code/execution-plan | 计划文档自引 CellGemma 报告：α=50 对稀疏 scRNA 有用、对 bulk L1000 反而 0.38 vs 0.41；Residual MLP 在 TISCH 上 0.31 vs CellGemma 0.28 |
| **cweekiat/cellgemma-lab**（decoder） | MSE + 预注册门 | 复合淋巴瘤 PMBCL+NScHL 两群体 | 留出扰动 | `ExpressionDecoder(d,[32,32,32])`、300 epoch、lr 1e-3、bs 4096、wd 1e-5 | CPU | 预注册：`improvement ≥ 0.02` 且 `win_rate ≥ 0.60` 才 KEEP | **无结果**（results/ 空） |
| **petadimensionlab**（head+2 层） | 分类 CE（class weight） | 默认 1,000 cells/任务 | 随机 | 解冻末 2 层 + final norm（lr 1e-5），线性 head（lr 1e-3），bs 2、3 epoch | <24 GB 可跑 | **无结果**；README 建议先 head-only | 作者自述"官方微调代码未发布" |
| **我们（参照）** | 下一 token CE，只算 target | 病人配对/扰动数据（见 docs/17-19） | 按病人 | 待定（`train_lora.py` 支持 all/attn/自定义） | 峰值 16.3 GiB（G1）；72.2 tok/s @1 并发 | G3 NR FAIL：r 0.185 vs 基线 0.439，paired −0.254，40 例中 1 例赢 | 与 brain / priyamthakar 同向 |

三条跨项目一致的事实，比任何单点结果都重要：

1. **LoRA 改的是"方向准确率"，不是"幅度相关性"。** priyamthakar 三 donor 的 sign_acc：0.528/0.563/0.516（on）vs 0.431/0.425/0.452（off），+0.06~0.14；但 Pearson 只从 0.2261→0.2228、0.1847→0.1973、0.0989→0.1137。
2. **mean-shift（`max(0, ctrl + mean_delta_global)`）是所有项目的天花板，目前 0/7 独立尝试越过。**
3. **"matched − reassigned"（药物特异性）在所有 LoRA 臂里都 ≈ 0（+0.0015 / +0.0024 / +0.0014，CI 全跨 0）。** 模型学的是"这批细胞长什么样"，不是"这个药做什么"。

---

## 3. 可直接复用的代码片段

### 3.1 只对 target 段算 loss + 不缓存 KV（brain，80 GB 与 24 GB 通用）

`refs/cellgemma-brain/scripts/gate2/07_train_lora.py:201-216`

```python
def loss_from_ids(model, ids, n_prompt: int, device) -> torch.Tensor:
    n_reply = len(ids) - n_prompt
    assert n_reply >= 1 and len(ids) <= G.TOKEN_BUDGET, (n_reply, len(ids))
    inp = torch.tensor([ids], device=device)
    attn = torch.ones_like(inp)
    out = model(input_ids=inp, attention_mask=attn, logits_to_keep=n_reply + 1, use_cache=False)
    logits = out.logits[0, :-1, :].float()  # positions predicting reply tokens
    tgt = torch.tensor(ids[n_prompt:], device=device)
    assert logits.shape[0] == tgt.shape[0], (logits.shape, tgt.shape)
    return torch.nn.functional.cross_entropy(logits, tgt, reduction="mean")
```

配套的 tokenize（`refs/cellgemma-brain/src/cellgemma_brain/gate2.py:598-602`）：

```python
def tokenize_example(tok, prompt: str, reply: str) -> Tuple[List[int], List[int]]:
    """Token ids and labels: prompt (wrapped, BOS supplied by the wrapper) masked with -100."""
    p_ids = tok(wrap_gemma4_turn(prompt), add_special_tokens=False)["input_ids"]
    r_ids = tok(reply, add_special_tokens=False)["input_ids"]
    return list(p_ids) + list(r_ids), [-100] * len(p_ids) + list(r_ids)
```

> 为什么值得抄：`logits_to_keep=n_reply+1` 让 4B 模型在 8k 上下文下只物化几十个位置的 logits，是 24 GB 能跑 8,192 token 的关键之一；`use_cache=False` 避免训练时 KV cache 与 activation 叠加。

### 3.2 冻结清单（把 PLE 挡在 LoRA 之外）

`refs/cellgemma-brain/scripts/gate2/07_train_lora.py:69`

```python
FROZEN_PATTERNS = ("embed_tokens", "embed_tokens_per_layer", "lm_head", ".mlp.", "norm")
```

`refs/cellgemma-brain/src/cellgemma_brain/gate2_audit.py:71-73` 的实际 LoRA 契约（注意：**只挂 q_proj/o_proj 两个投影**，既不是全部 attention，更不含 MLP —— 96 步、r=16、两层的容量，几乎注定学不到东西）：

```python
LORA_TARGET_REGEX = r".*\blayers\.\d+\.self_attn\.(q_proj|o_proj)"
LORA_CONFIG = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
               "bias": "none", "target_modules": LORA_TARGET_REGEX}
```

### 3.3 22 GB 显存跑通的 QLoRA 配置（priyamthakar，唯一有 24 GB 实测的日志）

来源 `refs/_hf/priyamthakar55/…/checkpoint_meta.json` 与 `adapter_config.json`：

```json
r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM", peft_version="0.22.0",
target_modules=["v_proj","up_proj","q_proj","o_proj","k_proj","gate_proj","down_proj"],
epochs=2, batch_size=1, grad_accum=16, lr=2e-4, seed=42,
max_seq_len=8192, use_logits_to_keep=true,
target_format="eq_m8_interleaved_top_abs_with_majority_tail",
min_abs_res=0.05, max_target_genes=256,
peak_vram_gb=22.09
```

训练曲线：loss 4.83 → 3.25（donor1，96 steps）。这组数字是"24 GB 卡上 8k 序列 + 7 层 LoRA"的**显存上界证据**；再往上加 r 或加 max_len 就会 OOM。

### 3.4 官方 ExpressionDecoder 的**精确**结构（2,619 参数，`strict=True` 可加载官方权重）

`refs/cellgemma-lusc-bench/src/cellgemma_lusc/decoder/expression_decoder.py:61-105`

```python
class ExpressionDecoder(nn.Module):
    """Exact Stage 2 MLP reconstructing continuous residual expression deltas.
    - self.bn0 = nn.BatchNorm1d(input_dim + 1) shared as self.mlp[0]
    - 3 hidden Linear(d, 32) + ReLU layers + Linear(32, 1) output head
    - 2,593 Linear + 26 BatchNorm1d(13) affine = 2,619 trainable params
    """
    def __init__(self, input_dim: int = 12, hidden_dims: Sequence[int] = (32, 32, 32), max_exp_arg: float = 88.0):
        super().__init__()
        self.bn0 = nn.BatchNorm1d(self.input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = self.input_dim + 1
        for h in self.hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps
```

> `bn0` 接的是 `input_dim + 1`（把 control 表达也喂进 BatchNorm），输出层做非负 soft-clamp（Eq. M.9）保证 `baseline+delta ≥ 0`。照抄这两点，才能 `load_state_dict(strict=True)` 吃官方 `decoders/tahoe/model.safetensors`。

### 3.5 非对称损失（Eq. M.10）—— 但对 bulk 要调小 α

`refs/cellgemma-lusc-bench/src/cellgemma_lusc/decoder/expression_decoder.py:322-339`

```python
def asymmetric_mse_loss(pred_delta, target_delta, alpha: float = 50.0) -> torch.Tensor:
    """CellGemma Stage 2 L_recon(alpha) (Eq. M.10): overpredictions weighted by alpha."""
    pred = pred_delta.view(-1)
    target = target_delta.view(-1)
    weights = torch.where(pred.abs() > target.abs(),
                          torch.full_like(pred, float(alpha)),
                          torch.ones_like(pred))
    return torch.mean(weights * (pred - target) ** 2)
```

训练入口 `:342-355`：`train_expression_decoder(features, base_expression, target_residuals, alpha=50.0, val_data=None, lr=1e-3, batch_size=4096, max_epochs=5, early_stopping_patience=2, seed=42, device="cpu")`，内部 `optimizer = torch.optim.Adam(...)`（`:370`），并跳过 `idx.numel() < 2` 的尾批（`:384-385`，BatchNorm 约束）。

### 3.6 预注册的"值不值得留"判据（建议直接搬进我们的 CI）

`refs/cellgemma-lab/src/cglab/train_decoder.py:256-302`

```python
MIN_IMPROVEMENT = 0.02   # mean gain in correlation over the mean-shift baseline
MIN_WIN_RATE = 0.60      # fraction of held-out perturbations it must actually win

@property
def improvement(self) -> float:
    return self.retrained_mean - self.meanshift_mean

@property
def paired_differences(self) -> np.ndarray:
    return np.array([v["retrained"] - v["meanshift"] for v in self.per_perturbation.values()
                     if np.isfinite(v["retrained"]) and np.isfinite(v["meanshift"])])

@property
def worth_keeping(self) -> bool:
    return (np.isfinite(self.retrained_mean)
            and self.improvement >= MIN_IMPROVEMENT
            and self.win_rate >= MIN_WIN_RATE)
```

### 3.7 我们自己的 SFTDataset / collate（跨 tokenizer 复用）

`refs/cellgemma-repro/code/scripts/train_lora.py:61-105`

```python
class SFTDataset(Dataset):
    """Pre-tokenise prompt/target; labels are -100 on the prompt and padding."""
    ...
        labels = [-100] * len(p_ids) + ids[len(p_ids):]
        self.items.append({"ids": ids, "labels": labels, "p_len": len(p_ids), "t_len": len(ids) - len(p_ids)})

def collate(batch, pad_id: int = 0):
    ...
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    ...
    labels[i, :L] = torch.tensor(b["labels"])
    ...
    return {"input_ids": ..., "attention_mask": ..., "labels": labels}
```

训练段（`:235-253`）：`txt(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state` → 只取 target 段 logits → `F.cross_entropy(logits.float(), labels[i, p:p+L], reduction="sum")`；`gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` 与 `model.config.use_cache = False` 在 `:205-206`；`offload_ple_to_cpu`（实例级覆写 `ple.forward`，把 PLE 放 CPU）在 `:115-125`。

---

## 4. 对我们（24 GB 3090 / 病人配对 scRNA / 化疗+替雷利珠单抗）的 3 条建议

### 建议 1：把"患者内配对 Δ + mean-shift"做成硬基线，先于任何 LoRA —— 预计成本 0 GPU-day

**做法**：对每个病人，用"同一患者治疗前 vs 治疗后（或配对病灶）"构造配对 Δ 作为 target，输入是 pseudobulk 表达 + 药物/免疫文本；先跑 `max(0, ctrl + mean_delta_global)`，再跑 Ridge/残差 MLP（特征 = 表达 + 通路分数）。评测用 `paired_differences` 的 bootstrap CI 与 win-rate，门限照抄 `MIN_IMPROVEMENT=0.02 & MIN_WIN_RATE=0.60`（§3.6）。

**理由**：7 组独立评测（brain、priyamthakar 3 donor、anndata、我们自己的 G3、di-omics 20 KD）没有一次越过 mean-shift；CellGemma 技术报告自己的 TISCH 消融里 Residual MLP 也以 **0.31 vs 0.28** 赢过模型。在病人配对数据上，μ（患者/药物特异的平均位移）本身就是最强信号，而 CellGemma 的 LoRA 恰恰学不到 μ——它只改 sign。先量出 μ 能解释多少方差，才知道后面所有模型该往哪加分。

**成本**：CPU 单机数十分钟到 2 小时（几千基因 × 几十~几百个配对样本）；不需要 3090。产出是一张"我们能达到的 Pearson/Spearman 上限表"，直接决定是否值得再花 GPU。

### 建议 2：若要动权重，照抄 22 GB 配方，但把目标从"提升 Pearson"改成"提升 sign_acc + 药物特异性"，预算 3–6 GPU·h

**做法**：`r=16, α=32, dropout=0.05, 7 个线性层, lr 2e-4, bs 1×16, 2 epoch, max_seq_len 8192, logits_to_keep, use_cache=False, grad ckpt(use_reentrant=False)`，冻结 `embed_tokens / embed_tokens_per_layer / lm_head / norm`（PLE 若显存紧可仿 `train_lora.py:115-125` 挂到 CPU）。评测必须三分：`matched`、`reassigned`（随机换药）、`mean-shift`。

**理由**：priyamthakar 是唯一在 24 GB 级显存上跑通 8k 序列 LoRA 的公开日志（22.09 GB），比我们的 G1（16.3 GiB @ 4k）更贴边；而它的结果给出了**收益上限**——sign_acc +0.06~0.14、Pearson +0.01、药物特异性 ≈0。照抄它能让我们在一个周末内复现"最好情况也就这样"，从而把预算从"追相关性"转向"追匹配/特异性"。另外 brain 的教训是 r=16 只挂 q/o 两个投影容量太小，若要试就挂满 7 层（abhimanyu12 的 r=32 全线性是另一个可选项，但那是分类任务）。

**成本**：3090 上 8,192 token、bs 1、grad-accum 16，粗估 15–25 s/step × 96 step ≈ **25–40 min/donor**，3 个病人 3 卡时内；加评测（4-bit 生成 104 strata × 2,048 tok）约 2–3 h/臂。合计 **≤6 GPU·h**，可在一晚跑完。风险：显存 22 GB + 评测缓存容易 OOM，需 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。

### 建议 3：只训 ExpressionDecoder，并按数据密度选 α；用 LOPO + cross-cohort 协议对齐"化疗+anti-PD-1"

**做法**：冻结主干，训 2,619 参数 decoder（§3.4），特征用 12 维（cf. anndata），损失 §3.5：**稀疏 scRNA α=50，pseudobulk/bulk α=1**（lusc 计划文档引用官方消融：α=50 让 L1000 从 0.41 掉到 0.38）。切分照 `cellgemma-lusc-bench` 的三层：`LOSO`（留一研究）/`LOCO`（留一细胞系）/`LOPO`（留一病人，GSE207422 式），并且 `fit_mean_shift_inside_fold_only`（mean-shift 只能在训练折内估）。跨队列验证用"治疗前 untreated 作基线、anti-PD-1+化疗队列作 zero-shot"的结构（该仓库对准的正是 GSE243013 的 151 个 anti-PD-1+chemo 细胞 + GSE154826 未治疗基线）。

**理由**：decoder 是唯一被证明"在有 residual 时有效"的部件（anndata 在 oracle 残差上 0.366→0.529），但同一份代码在真实 Stage1 输出上 **0.2997 < 0.3658**，说明瓶颈不在 decoder 容量而在 Stage1 输出里 mean-shift 占主导。α 与切分是我们能控制的两个杠杆，且都不需要 GPU；把 LOPO 写死可以避免"病人泄漏"造成的虚高（我们的病人配对场景里这是头号陷阱）。

**成本**：训练 CPU 分钟级（2,619 参数、bs 4096、≤5 epoch，α grid 5 档 × 3 折 = 15 次拟合，<30 min）；只有生成 Stage1 输出需要 GPU（3090 上按 16 draws/扰动 ≈ 42 min 的实测，20 个扰动约 **12–15 GPU·h**，可分批夜跑）。

---

## 5. 仍然没有任何人做到的空白点

1. **没有一次公开的"打赢 mean-shift"**：brain（LoRA）、priyamthakar（QLoRA×3 donor）、anndata（decoder）、我们（G3）、di-omics（20 KD）合计 7 组独立评测，全部 ≤ mean-shift；cellgym 的 +7.87 是 reward 尺度，不是表达相关性，不能算。
2. **没有"adapter + decoder 联合端到端训练"的公开实现**：brain 名义上 joint，但 decoder 是预训练后单独拟合；priyamthakar 是"先 QLoRA、再在 adapter 输出上训 decoder"的两段式，且没有把 decoder 梯度回传到 adapter。这条路线无人验证。
3. **没有病人配对（同患者治疗前后）微调**：现有全部是 cell line / cohort pseudobulk（Adamson、Tahoe、K562、Replogle、LUSC bulk），"patient-paired Δ"这个设定在 179 个仓库里 0 命中。lusc-bench 的 GSE207422 LOPO 最接近，但仍是横断面分层，不是配对。
4. **没有化疗 + anti-PD-1 组合扰动的评测**：CellGemma 的公开 drug 词表是单药；`cweekiat` 问的是"同一肿瘤里两类淋巴瘤对同一化疗/免疫信号是否不同"，`lusc-bench` 用 anti-PD-1+chemo 队列但只做 zero-shot 迁移，**没有人把"化疗 + 替雷利珠单抗"作为组合 perturbation 训过或评过**。
5. **没有公开的 bulk/临床 assay 校准 decoder 权重**：lusc-bench 计划发布 LUSC bulk + 临床 scRNA decoder，但仓库里目前只有 config 和 code；官方只给了 tahoe/k562/dong 三个。
6. **没有负结果登记处**：失败记录散落在 README、`results/*.csv`（priyamthakar 连 README 都没有）、issue 里；没有任何仓库汇总"哪些配方在什么数据上无效"。这直接导致生态里 7 次重复踩同一个坑。
7. **没有 24 GB 以下的 LoRA 可复现日志**：22.09 GB（priyamthakar）是唯一数据点，且只有 checkpoint 元数据、没有训练代码；把底座换成 4-bit NF4 再挂 LoRA（真正给 24 GB 卡用的形态）在 CellGemma 上**无人公开尝试**——abhimanyu12 的 r=32 LoRA 是在单张 B200（80 GB）上训的。
8. **没有人做 PLE 冻结/offload 的消融**：`embed_tokens_per_layer` 是 Gemma 4 的新结构，官方微调代码未发布；brain 直接冻结、我们的 `train_lora.py:115-125` 把它挪到 CPU，但**没有任何论文/仓库报告"冻 vs 不冻 vs offload"对显存和效果的影响**。

---

## 6. 结论（≤200 字）

**没有。** 7 组公开微调均未打赢 mean-shift：brain 的 r16 LoRA（仅 q/o）FAIL 30/64；priyamthakar 三 donor QLoRA 0.22/0.20/0.11 vs 基线 0.33/0.28/0.13，药特异性 ≈0；anndata decoder 0.30 < 0.37；我们 G3 亦负。

**最接近 priyamthakar**：22 GB 跑通 8k QLoRA，sign_acc 0.43→0.55；差在只改方向不改幅度、无药特异性。
