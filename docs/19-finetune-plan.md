# 19 · 微调方案（本项目版）：从「能跑」到「能判定」

> 归纳自：`docs/16`（Gemma 4 / CellGemma 训练机制）、`docs/17`（第三方复现与微调进展）、`docs/18`（代码级执行手册），
> 以及我们自己在 212 上的实测（E16–E19、`docs/13` §16–18）。
> 目标：药物反应预测（治疗前单细胞图谱 + 药物 → 扰动后表达/响应），单卡 RTX 3090 24 GB。

---

## 一、五条先记住的结论

| # | 结论 | 证据 |
|---|---|---|
| 1 | **生成的基因列表有真信号，但没有靶基因特异性** | Norman 10 靶：真实 r 0.249 vs **打乱靶基因 0.278**（sign clamp 后）；符号准确率 0.95、corr(符号,Δ) 0.75 |
| 2 | **decoder 只决定幅度，不决定「选谁」** | 往返标定：把真实 DEG 列表喂 decoder，k=500 时 r 0.5、slope≈1；喂模型列表则幅值偏大约 8× |
| 3 | **论文的幅度优势在独立复现里没出现** | Norman：模型 0.19 vs mean-shift 0.38；K562：+0.009；40 setting 里 1/40 赢 |
| 4 | **社区唯一一次系统微调是负结果** | `cellgemma-brain`：352k 细胞、LoRA r16、96 updates，64 判据败 30，「打乱靶基因得分不变」 |
| 5 | **24 GB 能做的只有两条**：decoder 重训（分钟级）、LoRA（12–30 GPU·h）；全参 SFT 需要 8 卡 | 见 `docs/18` §0 |

**推论**：微调的目标不是「把 NR 从 −1 拉到 +0.5」，而是**先让真实 r 显著大于打乱 r**。过不了这一关，NR 的提升都是基线结构撑出来的。

---

## 二、我们上次为什么没出增益（更新步数账）

| 配置 | 行数 | micro-batch × accum | optimizer updates |
|---|---:|---|---:|
| H2（475 条件 × 3 样本） | 1,425 | 1 × 16 | **≈ 89** |
| cellgemma-brain | 1,536 draws | 1 × 16 | **96** |
| 官方 SFT | 118M profiles | 256 序列/步 | **13,000** |

89 步和 96 步是同一个量级——**这就是为什么两边都只得到「噪声级」增益**。要在 24 GB 上做出可判定结论，至少需要 **500–1,000 updates**，对应 8,000–16,000 条训练样本（约 2,000–4,000 个条件 × 3–4 样本）。

---

## 三、三条路线与预算（3090 实测锚点）

| 路线 | 改什么 | 数据门槛 | 显存 | 墙钟 | 能修什么 |
|---|---|---|---|---|---|
| **A. decoder 重训** | 2.5k 参数 MLP | ≥200 条件、每条件 ≥10 细胞 | <2 GiB | 分钟级（生成训练集另需小时级） | 幅度/符号校准，不增加新能力 |
| **B. LoRA（attn: q/o）** | 约 8–10M 参数 | ≥1,000 条件 | 12–16 GiB | 2,000 条件 × 2 epoch ≈ 12–18 h | 有机会学到数据集特有的响应 |
| **C. LoRA（all-linear）** | 约 37M 参数 | ≥2,000 条件 | 14–20 GiB | 2,000 条件 × 2 epoch ≈ 20–30 h | 同上，容量更大、更易过拟合 |

实测锚点：H2（475 条件、all-linear、1 epoch）峰值 **14.0 GiB**、4.6 s/step、90 min；生成峰值 16.2 GiB。
→ 结论：**B 是 24 GB 上的性价比拐点**，C 只在数据 ≥2,000 条件时才值得。

---

## 四、方案（按顺序执行，不要跳步）

### 第 0 步：把评测闸门装上（半天）

在 `sign_clamp_eval.py` 基础上固定三条判据，任何微调 run 都必须报：

```bash
# 真实 vs 打乱对照（核心）
python code/scripts/sign_clamp_eval.py --run <run> --decoder model/decoders/norman --task-index 0
```

| 判据 | 阈值 | 说明 |
|---|---|---|
| `r_real − r_shuffled` | **≥ +0.05** | 靶基因特异性，最重要的闸门 |
| `r_real` | ≥ mean-shift 基线 | 否则只是基线复述 |
| 符号正确率 | ≥ 0.95（不退化） | 微调不能把已会的弄丢 |

另加一条**能力保留**检查（来自 `abhimanyu12` 的做法）：在原生 prompt 上比较微调前后每 token KL 与贪心一致率，KL < 0.05 nats/token 视为安全。

### 第 1 步：只训 decoder（1 天，先跑这条）

```bash
# 1) 自有数据 → pseudobulk（k=3、定深、log1p）
python code/scripts/build_pseudobulk.py \
  --h5ad data/raw/ours.h5ad --labels "drugA_0.1uM,drugA_1uM,..." --control DMSO \
  --k 3 --control-cells 300 --out projects/drug-response/pb_ours.npz

# 2) 官方 decoder 生成 signed 列表（M=5）
python code/scripts/paper_repro.py --pb projects/drug-response/pb_ours.npz \
  --decoder model/decoders/tahoe --samples 5 --out projects/drug-response/runs/<ts>-pb-ours

# 3) 训自家 decoder（1 epoch、Adam 1e-3、bs 4096、非对称 MSE α=50）
python code/scripts/train_decoder.py --pb projects/drug-response/pb_ours.npz \
  --gen projects/drug-response/runs/<ts>-pb-ours/gen \
  --mode from_scratch --epochs 1 --out model/decoders_custom/ours
```

验收：5 折**按化合物分组** CV，`Δ_pred Pearson ≥ mean-shift + 0.05` 且 std < 0.1。达不到就说明「基座列表 + 线性校准」这条路的上限已到，直接进第 2 步。

### 第 2 步：搭 2,000 条件的 SFT 集（1 天）

```bash
# 单条件一行 jsonl，target 只含有符号基因（不含 prompt）
python code/scripts/build_sft_jsonl.py --h5ad data/raw/tahoe_sub.h5ad \
  --condition-col condition --perturbation-col perturbation --control DMSO \
  --out data/curated/sft_tahoe.jsonl --split-by perturbation --val-frac 0.1
```

要点：
- **target = 残差 δ_res 的 top-k 有符号列表**（k≈400，按 |δ| 排序），不是 total delta；
- 自有数据**上采样 10×**（论文做法）；
- Source 用 top-700（`--max-len 4096` 装不下官方 k=1,000，见 `docs/18` §1.4）；
- 混合物：Tahoe 药物 1,200 + SciPlex 300 + Norman/Replogle 300 + 自有 200。

### 第 3 步：LoRA（12–18 h，B 路线）

```bash
docker exec cellgemma bash -lc 'cd /work && export USE_HUB_KERNELS=NO && \
python code/scripts/train_lora.py \
  --model model/weights --data data/curated/sft_all.jsonl \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --target-modules attn \
  --lr 1e-4 --epochs 2 --micro-batch 1 --grad-accum 16 --max-len 4096 \
  --grad-ckpt --out projects/finetune/runs/<ts>-lora-attn'
```

与 `cellgemma-brain` 对齐的关键点：**只挂 `q_proj`/`o_proj`**、冻结 embeddings / PLE / lm_head / MLP / norm、10 步预热后 cosine 到 0、bf16、`use_cache=False`。

### 第 4 步：双切面评测（半天）

| 切面 | 训练时留出 | 判定 |
|---|---|---|
| 留出扰动（未见化合物/基因） | 10% | r_real − r_shuffled ≥ +0.05 |
| 留出细胞系（未见背景） | 1–2 个系 | 不出现负迁移（Δ ≥ −0.02） |

---

## 五、代码地图

| 文件 | 作用 |
|---|---|
| `code/scripts/build_pseudobulk.py` | h5ad → pseudobulk npz（k 簇、定深、log1p） |
| `code/scripts/build_sft_jsonl.py` | h5ad → SFT jsonl（prompt/target 分段、split 标记） |
| `code/scripts/paper_repro.py` | 论文协议生成 + 解码 + DEG 评估 |
| `code/scripts/train_decoder.py` | 训 2.5k 参数 decoder（`--mode from_scratch`） |
| `code/scripts/train_lora.py` | LoRA 训练（PELE 冻结、label mask、bf16、grad ckpt） |
| `code/scripts/replicate_lora.py` | 用微调后的 adapter/merged 权重跑同一评测管道 |
| `code/scripts/sign_clamp_eval.py` | 符号钳制重打分 + 打乱靶基因审计 |
| `code/scripts/predict_drug.py` | 推理入口（`--lora-merged` 可加载微调权重） |

---

## 六、风险与未验证项（写清楚，别到时候背锅）

1. **4096 截断**：官方训练用 16,384 packing；我们 4,096 会把 Source 从中间截断。若增益全部来自长上下文，这条路会系统性低估——需要一次 `--max-len 8192` 的对照（显存 +4 GiB 左右，bs 降到 1）。
2. **新基因 token 行不被 LoRA 训练**：LoRA 只改线性层，新增的 19,881 个基因 token 的 embedding/PLE 行冻结。若学的是「新基因方向」，需要 `trainable_token_indices` 或解冻 PLE 行——**24 GB 上未验证**。
3. **PLE 扩表 OOM**：官方 best-practice 明确「不要解冻 PLE」，否则 +22 GB。任何扩表尝试先在 1 层上做 smoke test。
4. **过拟合到单一数据集偏置**：小数据 LoRA 学到的是「这个 assay 的均值结构」，不是生物学；必须留出细胞系切面。
5. **评测口径**：NR 依赖先验强度，我们的 Δ̄_cell 重建比论文强（0.69 vs 0.46），所以 NR 会系统性偏负——**报 NR 时必须同时报先验强度**。

---

## 七、判定模板（预注册写法）

```
H4：在留出化合物上，LoRA 微调后的 r_real − r_shuffled ≥ +0.05，且 r_real ≥ mean-shift。
    否则记 NOT SHOWN，不解释为「接近成功」。
H5：微调不损伤原生能力：原生 prompt 上 KL ≤ 0.05 nats/token、贪心一致率 ≥ 85%。
```

结论只允许 `PASS` / `NOT SHOWN` 两种写法（沿用 `cellgemma-brain` 的 64 判据风格）。

---

## 7. 基于现有复现结果的三项优化（2026-12-04 实测）

这一节只做一件事：把复现过程中发现的**可立刻落地的三处改动**量化，并写死在脚本里。

### 7.1 符号钳制（sign clamp）

`Decoder.reconstruct(..., sign_clamp=True)`：解码出的 δ 若与生成 token 的符号相反，直接归零。
Norman 十个 CRISPRa 靶上（`runs/20261203-1630-paper-norman`，同一批 gen 文件离线重解码）：

| | r（DEG 掩码） |
|---|---:|
| 不钳制 | 0.181 |
| 钳制 | **0.249** |

代价为零、不动权重，默认开启。

### 7.2 每数据集幅度校准 α（`code/scripts/fit_calibration.py`）

校准方程只有两个数：`delta' = alpha × sign_clamp(delta)`。α 用**留一靶基因**拟合，存到 decoder 目录下的 `calibration.json`；`predict_drug.py` 会自动读取（可用 `--alpha` 覆盖）。

| 数据集 | 先验 r | α=1 r | 校准 α | 校准后 r | 相对先验 |
|---|---:|---:|---:|---:|---:|
| Norman（CRISPRa，10 靶） | 0.6206 | 0.5381 | 0.10 | 0.6210 | +0.0004 |
| K562（CRISPRi essential，10 靶） | 0.5370 | 0.5789 | **0.75** | **0.5807** | **+0.044（+8.2%）** |

K562 是本项目**第一个模型稳定超过 mean-shift 先验**的配置（10/10 折的 LOO α 落在 0.5–1.0）。Norman 上 α≈0.1 说明模型的正向增益被噪声淹没——与 7.3 的结论一致。

### 7.3 排序打分：不要用 decoder 做「哪些基因响应」

`code/scripts/optimize_mlp.py --scorings delta,pava,rank` 比较三种打分（留一靶基因拟合 α）：

| 打分 | Norman 最优 r | K562 最优 r | 残差相关（Norman / K562） |
|---|---:|---:|---:|
| decoder δ | 0.6214 | 0.5807 | 0.065 / 0.275 |
| δ + PAVA 单调化 | 0.6214 | 0.5797 | 0.066 / 0.274 |
| 纯 rank 打分（1/r） | **0.6273** | 0.5631 | 0.108 / 0.219 |

但换成「检索响应基因」的口径（`code/scripts/rank_metrics.py`，AUROC vs Wilcoxon DEG）就不成立了：

| | AUROC | recall@100 |
|---|---:|---:|
| 先验 \|Δ̄\| | **0.844** | 0.140 |
| 模型列表 | 0.468 | 0.092 |
| 融合 | 0.836 | 0.133 |

结论：**幅度预测用「先验 + α 校准后的 δ」；基因检索只用先验**。把两者混在一起是本轮最容易犯的错。

### 7.4 自建数据到位后要重跑的三条命令

```bash
python code/scripts/build_pseudobulk.py --h5ad data/raw/mine.h5ad --k 3 --target-depth 12441 --out data/curated/mine.npz
python code/scripts/paper_repro.py --pseudobulk data/curated/mine.npz --decoder model/decoders_custom/mine --targets ... --samples 5 --out projects/finetune/runs/<ts>-mine
python code/scripts/fit_calibration.py --run projects/finetune/runs/<ts>-mine --decoder model/decoders_custom/mine --dataset mine
```

`fit_calibration.py` 会把 α 写进 `model/decoders_custom/mine/calibration.json`，之后所有预测自动带上校准。
