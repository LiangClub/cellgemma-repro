# 18 · 微调执行手册：单卡 24 GB 把 CellGemma 跑起来

> **结论先行**
>
> 1. **24 GB 能训的只有 LoRA 或 decoder，全参 SFT 不可能。** bf16 权重 14.4 GiB，全参还要梯度 14.4 GiB + Adam 状态 ~57.6 GiB，合计 >100 GiB。
> 2. **能不能出增益不取决于显存，取决于数据。** 475 个条件、batch 1×accum 16、1 epoch 只有 **30 次 optimizer update**；我们实测 +0.016（未达 +0.03 门限）更像“数据/步数不够”，而不是“LoRA 方法不行”。官方 SFT 是 13,000 steps、118M profiles。
> 3. **三个硬约束**：必须 bf16（fp16 必 NaN）；`use_cache=False`（否则 gradient checkpointing 报 `Only Tensors of floating point...`）；loss 和 logits 只算 target 段（282,240 词表 × 4,096 位置的全量 logits 就要 ~2.3 GiB bf16，CE 再翻倍）。
> 4. **`--max-len 4096` 装不下官方 k=1,000 的 Source。** 官方 Source 约 4,110 token，加 target 后约 5,000–5,500。4096 必须把 `k_source` 降到 ~700、target 降到 ~300；否则要么样本被静默丢弃，要么 Source 被从中间截断。详见 §1.4。

本手册的命令与路径以容器 `cellgemma`、项目根 `/work` 为准；宿主机对应 `/mnt/ssd/genecloud_wushan/liangyu/03.虚拟细胞/00.cellgemma`。

---

## 0. 路线图：先选目标，再谈显存

| | A. 只训 decoder | B. LoRA 主模型 |
|---|---|---|
| 训练对象 | 每数据集 2.5k 参数的 MLP（13 维特征） | 37.3M 参数（r=16 全 linear） |
| 是否改基座 | 否 | 是，只改 attention/MLP 的低秩旁路 |
| 数据门槛 | 已有生成的 signed list + 真实 delta | ≥200 条件、每条件 ≥10 细胞 |
| 显存 | <2 GiB（CPU 也能跑） | 12–20 GiB |
| 墙钟 | **分钟级**（但生成训练集是小时级） | 12–30 GPU·h |
| 预期收益 | 校准幅度/符号，不增加新能力 | 有机会学到数据集特有的扰动响应 |
| 风险 | 上限被基座生成质量锁死 | 小数据过拟合、能力遗忘 |
| 本项目状态 | 已有 `train_decoder.py`，G4 未完成 | 我们 475 条件 1 epoch +0.016，未过门限 |

**先做 A 再决定要不要 B**：A 能在一天内告诉你“基座生成 + 线性校准”离 mean-shift 有多远；如果 A 都过不了门限，B 的 12–30 GPU·h 大概率是烧钱。两条线的验收都按 §5。

环境基线（已核验）：

| 项 | 值 |
|---|---|
| GPU | RTX 3090 24 GB（Ampere，无 bf16 硬件问题，SDPA 可用） |
| PyTorch / transformers / peft | 2.6 / 5.25 / ≥0.14 |
| 基座 | `google/gemma-4-E4B-it`（CellGemma 权重 `google/cellgemma-e4b`） |
| 总参数 / 有效参数 | 7.73B / 4.5B（PLE 表 3.03B 是稀疏查表） |
| bf16 权重 | 14.4 GiB |
| bf16 生成峰值 | 16.2 GiB |
| 上下文 | 16K（但 Source 有 1,000 基因硬闸门） |
| 必须的环境变量 | `USE_HUB_KERNELS=NO`（否则联网拉 `kernels-community/activation` 失败） |

---

## 1. 数据构造：h5ad → 训练 jsonl

### 1.1 一条训练样本的解剖

CellGemma 是“细胞句 → signed 基因列表”的因果 LM。一条 SFT 样本由**三段**组成，只有第三段算 loss：

```text
<bos><|turn>user\n
{instruction}\n\n
{perturbation block}\n\n
Source: {top-k 基因，空格分隔}\n\n
Target: <turn|>\n
<|turn>model\n
+UP1 +UP2 ... -DOWN1 -DOWN2 ...<eos>
└─────────────── prompt（labels = -100）───────────────┘└──── target（算 loss）────┘
```

硬约束（来自 [01 输入契约](01-input-contract.md)）：

- `tokenizer(..., add_special_tokens=False)`；`<bos>` 由 `wrap_turns()` 显式加，重复加会多一个 bos。
- turn 模板逐字为：`<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n`。
- 基因符号是**独立 token**：`TP53` = 1 token；`+TP53` = 2 token（`+` 与基因分开）；` +TP53` = 3 token（空格 + `+` + 基因）。
- 所以 target 里的每个 `±GENE` 实际占 **2–3 token**；规划长度按 3 token/基因留余量。
- target **只含有符号基因 token**：不要放数值、不要放逗号、不要放解释；模型输出契约就是单行空格分隔的 `+GENE/-GENE`（见 [04 输出契约](04-output-contract.md)）。

### 1.2 target 怎么选：可复现的 DE 规则

对每个条件（perturbation × cell line）：

1. **伪批（pseudobulk）**：同一条件的细胞先按 cell 做 library-size 归一（1e4）+ `log1p`，再按基因求均值；对照取**同一 cell line** 的 control 细胞，同样处理。
2. `delta = mean_treated - mean_control`（log 空间）。
3. 逐基因 Welch t 检验（不假设方差齐），Benjamini–Hochberg 校正。
4. 选 `padj < 0.05` 且 `|delta| >= 0.25` 的基因；上调按 delta 降序、下调按 delta 升序（最负在前）。
5. 上下调各取前 `max_target/2`，总数 ≤300。**顺序必须确定**：decoder 的 rank 特征按“同符号内第几名”计算，打乱顺序等于给模型加噪声。
6. 少于 5 个 target 基因的条件直接跳过——这种条件的信息量低于噪声。

为什么 cap 在 300：模型在约 922 token 处自然收尾（≈460 个基因对），训练 target 超过 460 会教它“继续列”，而推理时只会更啰嗦；300 是 4096 预算下的安全值。

> **不要**把 target 基因按字母序排、**不要**在 target 里重复 gene、**不要**把 Source 里没表达的基因写进 target。这三件事都会让 loss 看起来正常但评测必挂。

### 1.3 可运行脚本（核心逻辑）

完整 CLI 版在 [`code/scripts/build_sft_jsonl.py`](../code/scripts/build_sft_jsonl.py)，支持 `prompt_block`、药物浓度校验、按扰动分组切分、跳过统计。下面是去掉 CLI 的核心，可直接改路径运行：

```python
# code/scripts/build_sft_jsonl.py（核心）
import hashlib, json
import numpy as np, scipy.sparse as sp
from scipy import stats
import anndata as ad
from cellgemma_qa.prompt import build_prompt, check_prompt_contract, wrap_turns

def log_norm(X, target_sum=1e4):
    X = X.tocsr().astype(np.float64)
    lib = np.asarray(X.sum(1)).ravel()
    X = sp.diags(target_sum / np.maximum(lib, 1.0)) @ X
    X.data = np.log1p(X.data)
    return X.tocsr()

def mean_var(X):
    m = np.asarray(X.mean(0)).ravel()
    sq = np.asarray(X.multiply(X).mean(0)).ravel()
    return m, np.maximum(sq - m * m, 0.0)

def bh_fdr(p):
    p = np.asarray(p, float); ok = np.isfinite(p); out = np.ones_like(p)
    q = p[ok]; order = np.argsort(q)
    ranked = q[order] * q.size / np.arange(1, q.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty_like(q); adj[order] = np.clip(ranked, 0, 1); out[ok] = adj
    return out

def welch_p(mt, vt, nt, mc, vc, nc):
    se2 = np.maximum(vt / nt + vc / nc, 1e-12)
    t = (mt - mc) / np.sqrt(se2)
    df = se2 ** 2 / ((vt / nt) ** 2 / (nt - 1) + (vc / nc) ** 2 / (nc - 1))
    return 2 * stats.t.sf(np.abs(t), np.maximum(df, 1.0))

def split_of(pert, val_frac=0.1, test_frac=0.1, salt="42"):
    u = int(hashlib.sha1(f"{salt}:{pert}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if u < test_frac else ("val" if u < test_frac + val_frac else "train")

def build(h5ad, out, k_source=700, max_target=300, min_cells=10):
    adata = ad.read_h5ad(h5ad, backed="r"); obs = adata.obs
    raw = adata.var["gene_symbol"] if "gene_symbol" in adata.var.columns else adata.var_names
    genes = [str(g).upper() for g in raw]
    conds = obs["condition"].astype(str).values
    perts = obs["perturbation"].astype(str).values
    cells = obs["cell_line"].astype(str).values
    is_ctrl = obs["pert_type"].astype(str).str.lower().eq("control").values
    rows = []
    for cond in dict.fromkeys(conds):
        it = np.where(conds == cond)[0]
        if len(it) < min_cells:
            continue
        cell = cells[it[0]]
        ic = np.where(is_ctrl & (cells == cell))[0]
        if len(ic) < min_cells:
            continue
        Xt, Xc = log_norm(adata[it].X), log_norm(adata[ic].X)
        mt, vt = mean_var(Xt); mc, vc = mean_var(Xc)
        delta = mt - mc
        padj = bh_fdr(welch_p(mt, vt, len(it), mc, vc, len(ic)))
        up = np.where((delta >= 0.25) & (padj < 0.05))[0]
        dn = np.where((delta <= -0.25) & (padj < 0.05))[0]
        up = up[np.argsort(-delta[up])][: max_target // 2]
        dn = dn[np.argsort(delta[dn])][: max_target // 2]
        if len(up) + len(dn) < 5:
            continue
        target = " ".join([f"+{genes[i]}" for i in up] + [f"-{genes[i]}" for i in dn])
        block = f"Perturbation: {perts[it[0]]}\nCell name: {cell}"
        prompt = build_prompt(block, genes, mc, prior_expr=None,
                              regime="unconditioned", k_source=k_source)
        assert not check_prompt_contract(prompt, "unconditioned")
        rows.append({
            "id": cond, "condition": cond, "cell_line": cell,
            "perturbation": perts[it[0]], "split": split_of(perts[it[0]]),
            "prompt": wrap_turns(prompt), "target": target,
            "n_up": len(up), "n_down": len(dn),
        })
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows -> {out}")

if __name__ == "__main__":
    build("data/raw/your.h5ad", "runs/sft/train.jsonl")
```

> 真实数据里 `pert_type` 可能是 `gene/drug/cytokine`，药物必须带 `concentration`（如 `0.5 uM`），基因扰动最好带 STRING KG 句。完整脚本对缺失字段会报错并指出哪一行，不会静默生成坏 prompt。

### 1.4 长度预算：4096 的真相

按 [01 输入契约](01-input-contract.md) 的拟合式 `tokens ≈ 231 + 4.0 × n`（n = Source 基因数）：

| 组成 | k=1,000（官方） | k=700（4096 配方） |
|---|---:|---:|
| prompt 整体（instruction + 扰动块 + Source，`231 + 4n`） | ~4,110 | ~3,031 |
| `Target:` + 300 个 signed 基因（3 token/个） | ~900 | ~900 |
| 特殊 token / 换行 | ~10 | ~10 |
| **合计** | **~5,020** | **~3,940** |

结论：

- `--max-len 4096` 下，**k_source=700 + max_target=300 刚好卡进**；k=1,000 必须 `--max-len 6144`（显存仍够，见 §3）。
- 如果数据集/任务要求官方 `global` regime，它还要再加一段 `Mean Global prediction:` 的 Source（又一个 ~4k token），总长 ~9k；**4096 绝对放不下**，要么改用 `unconditioned`，要么把 max_len 提到 9216 并接受吞吐腰斩。
- 训练和推理必须用**同一个** regime、同一个 k_source；训练 700、推理 1000 是分布外。
- 不要开 `tokenizer(..., truncation=True)` 后不检查。截断可能发生在 Source 中间，prompt 仍然“合法”，loss 也正常，但模型学到的是“残缺细胞句 → 完整 target”，评测会莫名其妙掉点。正确做法：样本超长就丢掉并计数，或从数据构造端把 k_source 降下来。

`global` vs `unconditioned` 的取舍：

| regime | prompt 长度 | 优点 | 缺点 |
|---|---|---|---|
| `unconditioned` | 短（1 段 Source） | 4096 可训、吞吐高 | 与官方默认推理分布不同 |
| `global` | 长（2 段 Source） | 对齐官方默认 | 4096 放不下；9k 训练慢 2× |
| `cellline` | 长（2 段） | 有细胞系先验 | 需要留一法算先验，易泄漏 |

本项目默认 **`unconditioned`**：先保证训得动、评得准，再谈对齐官方。

### 1.5 切分与审计

切分单位是**扰动**，不是细胞：

- `train / val / test` 按 perturbation 的 hash 分组；同一 perturbation 的所有 cell line 必须落在同一侧。
- 额外做一次 **leave-cell-line-out**：选 2–3 个 cell line 整个进 test，模拟“新细胞系”。
- 绝对不能随机切细胞：同一条件的细胞高度相关，随机切会让 val 泄漏，指标虚高 0.1 以上。

审计脚本（训练前必跑）：

```python
import json, collections
rows = [json.loads(l) for l in open("runs/sft/train.jsonl", encoding="utf-8")]
print(collections.Counter(r["split"] for r in rows))
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    A = {r["perturbation"] for r in rows if r["split"] == a}
    B = {r["perturbation"] for r in rows if r["split"] == b}
    assert not (A & B), (a, b, A & B)

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/work/weights", trust_remote_code=True)
bad, lens = [], []
for r in rows:
    ids = tok(r["prompt"] + r["target"], add_special_tokens=False).input_ids
    lens.append(len(ids) + 1)  # + eos
    for g in r["target"].replace("+", " ").replace("-", " ").split():
        if len(tok(g, add_special_tokens=False).input_ids) != 1:
            bad.append(g)
print("len p50/p95/max:", sorted(lens)[len(lens)//2], sorted(lens)[int(len(lens)*.95)], max(lens))
print("multi-token genes:", sorted(set(bad))[:20], len(set(bad)))
assert not bad and max(lens) <= 4096, "fix k_source/max_target before training"
```

还要查：

- 同一 `Source` 文本对应多个不同 target（条件混淆）——按 `prompt` hash 去重。
- target 里出现 `-100` 个基因（空 target）——训练脚本必须跳过。
- control 细胞被 train 和 val 共享：如果 val 的 control pseudobulk 用了 val 细胞，属于泄漏。严格做法是 val 条件只用 **train 侧 control** 算 Source。

---

## 2. 训练脚本骨架

### 2.1 四件必须做对的事

**（1）`use_cache=False`，否则 gradient checkpointing 直接崩。**

报错原文：

```text
RuntimeError: Only Tensors of floating point and complex dtype can require gradients
```

原因：`use_cache=True` 时 forward 会把 `past_key_values` 存下来；这些 cache 是整型/不需要梯度的张量，reentrant checkpoint 在 backward 重算时会对它们调 `requires_grad_()`。修法不是改 checkpoint 实现，而是训练时关 cache：

```python
model.config.use_cache = False
# 并且每次 forward 显式传：
out = transformer(input_ids=..., attention_mask=..., use_cache=False)
```

**（2）bf16，绝不能 fp16。**

Gemma 的 attention/softcap 在 fp16 下会溢出成 NaN；模型卡和 [01 输入契约](01-input-contract.md) 都明确写了。加载用 `dtype=torch.bfloat16`，autocast 用 `torch.autocast("cuda", dtype=torch.bfloat16)`。不要用 `torch.float16`，也不要 `--fp16`。

**（3）只在 target 段算 logits 和 loss。**

`lm_head` 输出是 `[B, S, 282240]`。B=1、S=4096、bf16 就是 **2.3 GiB**；CE 再 upcast 到 fp32 又是 4.6 GiB 的瞬时峰值。虽然 `labels=-100` 会让这些位置不贡献 loss，但**它们仍然被算出来、仍然占显存**。正确做法是先把 hidden states 切到 target 段，再乘 `lm_head`：

```python
hidden = transformer(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
# prompt 长度 p，target 长度 L；位置 p-1 的 hidden 预测第 p 个 token
logits = lm_head(hidden[i, p - 1 : p - 1 + L])   # [L, V]，而不是 [S, V]
```

**（4）PLE 表：冻结，必要时放 CPU。**

`model.embed_tokens_per_layer.weight` 是 `[282240, 42*256]` ≈ 3.03B 参数（bf16 5.65 GiB）。它是“每层一个小 embedding”的稀疏查表，**不参与 LoRA，也不应该训练**。24 GB 下有两种放法：

- 留在 GPU：权重总计 14.4 GiB，4096 仍能跑（§3 #8），但余量小。
- 放 CPU：省 5.65 GiB；每次 forward 把 `input_ids` 送 CPU 查表再把结果搬回 GPU。4096×42×256×2 B ≈ 84 MiB/次，PCIe 开销 ~10–20 ms，可接受。

CPU offload 的实现（训练脚本已内置 `--ple-cpu`）：

```python
ple = next(m for n, m in model.named_modules() if n.endswith("embed_tokens_per_layer"))
ple.to("cpu")
orig = ple.forward
def forward(ids, *a, **kw):
    return orig(ids.cpu(), *a, **kw).to(ids.device)
ple.forward = forward   # 实例级覆盖；orig 已是绑定方法
```

注意：offload 必须在 `get_peft_model()` 之前或之后都可以，但**必须在 `model.to("cuda")` 之后**，否则又被搬回去。保存 adapter 不受影响；合并回全量权重时要先把 PLE 搬回 GPU 或直接用 CPU 合并。

### 2.2 完整骨架（约 150 行）

完整可运行版（含 CLI、日志、early stop、best checkpoint）在 [`code/scripts/train_lora.py`](../code/scripts/train_lora.py)。下面是去掉日志/CLI 的骨架，行数约 150，逻辑与完整版一致：

```python
import os
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import json, math, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

MAX_LEN, MICRO, ACCUM = 4096, 1, 16
tok = AutoTokenizer.from_pretrained("/work/weights", trust_remote_code=True)
tok.pad_token_id = 0
tok.padding_side = "right"

class DS(Dataset):
    def __init__(self, path):
        self.items = []
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("split", "train") != "train":
                continue
            p = tok(r["prompt"], add_special_tokens=False).input_ids
            t = tok(r["target"], add_special_tokens=False).input_ids
            joint = tok(r["prompt"] + r["target"], add_special_tokens=False).input_ids
            assert joint[:len(p)] == p, "prompt 不是联合序列的前缀"
            ids = joint + [tok.eos_token_id]
            if len(ids) > MAX_LEN or not t:
                continue
            self.items.append({"ids": ids, "labels": [-100] * len(p) + ids[len(p):],
                               "p": len(p), "L": len(ids) - len(p)})
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

def collate(batch):
    n = max(len(b["ids"]) for b in batch)
    ids = torch.full((len(batch), n), 0, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    msk = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["ids"])
        ids[i, :L] = torch.tensor(b["ids"]); lab[i, :L] = torch.tensor(b["labels"]); msk[i, :L] = 1
    return {"ids": ids, "labels": lab, "mask": msk,
            "p": [b["p"] for b in batch], "L": [b["L"] for b in batch]}

model = AutoModelForCausalLM.from_pretrained(
    "/work/weights", dtype=torch.bfloat16, low_cpu_mem_usage=True,
    attn_implementation="sdpa", trust_remote_code=True).to("cuda")
for p in model.parameters():
    p.requires_grad_(False)          # 先全冻，PEFT 只开 LoRA
model = get_peft_model(model, LoraConfig(
    task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"]))
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.config.use_cache = False
model.enable_input_require_grads()
model.print_trainable_parameters()

base = model.get_base_model()
lm_head = base.get_output_embeddings()
txt = base.model
if hasattr(txt, "language_model"):
    txt = txt.language_model
softcap = getattr(base.config, "final_logit_softcapping", None)

def loss_fn(b):
    ids, mask, labels = b["ids"].cuda(), b["mask"].cuda(), b["labels"].cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = txt(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        total, ntok = 0.0, 0
        for i in range(ids.shape[0]):
            p, L = b["p"][i], b["L"][i]
            logits = lm_head(h[i, p - 1 : p - 1 + L])
            if softcap:
                logits = torch.tanh(logits / softcap) * softcap
            total = total + F.cross_entropy(logits.float(), labels[i, p : p + L], reduction="sum")
            ntok += L
    return total / max(ntok, 1)

loader = DataLoader(DS("runs/sft/train.jsonl"), batch_size=MICRO, shuffle=True,
                    collate_fn=collate, pin_memory=True)
trainable = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.01, betas=(0.9, 0.999))
steps = math.ceil(len(loader) / ACCUM) * 3
sched = get_cosine_schedule_with_warmup(opt, min(10, steps // 10), steps)

model.train()
step = 0
for epoch in range(3):
    for it, b in enumerate(loader):
        loss = loss_fn(b)
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True); continue
        (loss / ACCUM).backward()
        if (it + 1) % ACCUM == 0 or it == len(loader) - 1:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            print(f"e{epoch} s{step} loss={loss.item():.4f} "
                  f"peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB")
model.save_pretrained("runs/lora-r16/last")
tok.save_pretrained("runs/lora-r16/last")
```

几个容易写错的点：

- `labels` 的 target 段必须包含 **eos**；不含 eos 模型学不会停，推理会一直列到 `max_new_tokens`。
- `p-1 : p-1+L` 是因果移位；写成 `p : p+L` 会整体错一位，loss 看起来能降但生成全错。
- `loss / ACCUM` 再 backward；不要先 `loss.backward()` 再除，梯度会被放大 16 倍。
- 最后一个不完整 accum 窗口也要 step，否则每个 epoch 丢 15 个 micro-batch。
- `model.train()` 要在 `get_peft_model` 之后调用；PEFT 的 dropout 只在 train 模式生效。

### 2.3 packing 的取舍

**默认不 packing。** 理由：

1. batch=1 时 padding 为 0，packing 省不了多少；真正的瓶颈是 3090 的算力，不是 padding。
2. 把多条样本拼进一个 4096 序列，必须用 block-diagonal attention / varlen attention；Gemma 4 是混合注意力（每 6 层一个 full attention，其余 sliding window 512），自定义 mask 很容易写错，错了 loss 仍然降但模型学到跨样本泄漏。
3. 3090 上 FlashAttention-2 对 `head_dim=512` 的 full attention 层不支持，varlen 路线直接堵死；SDPA 的 `attn_mask` 是 dense，packing 反而更慢。

如果一定要提高吞吐：按长度分桶（长度相近的样本放一个 epoch）、`--micro-batch 2` 只在 2048 且 PLE 在 CPU 时尝试、或减少 `k_source`。不要用 packing 换那 10%。

---

## 3. 24 GB 显存预算

### 3.1 估算公式

```text
峰值 ≈ 权重 + 激活 + logits + 优化器/梯度 + CUDA context/碎片
权重 = 14.4 GiB（PLE 在 GPU） 或 8.8 GiB（PLE 在 CPU）
激活（grad ckpt 开）≈ 42 × B × S × 2560 × 2 B + 重算峰值
logits（只算 target）≈ L × 282240 × 4 B（分块后可压到 <0.2 GiB）
优化器（r=16 全 linear）≈ 0.5 GiB（fp32 adapter + Adam m/v）
CUDA context/碎片 ≈ 1.0–2.0 GiB
```

说明：

- 42 层、hidden 2560 来自 `config.json`；激活的主要项是每层输入（checkpoint 只存这个），重算峰值出现在 full attention 层（每 6 层一个，`head_dim=512`）。
- 不开 checkpoint 时，每层还要存 q/k/v、attn 输出、MLP 中间态；4096 长度下约 11.5 GiB，直接吃掉半张卡。
- 表内数字已含 **+1.2 GiB** 的 context/碎片预留；实际会有 ±15% 波动，按 `nvidia-smi` 的 `used` 而不是 `max_memory_allocated()` 做决策。

### 3.2 配置表

| # | r | max_len | batch | grad ckpt | PLE | 权重 | 激活+logits | 优化器 | 估计峰值 | 24 GB 可用性 |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 1 | 8 | 2048 | 1 | 开 | CPU | 8.8 | 1.2 | 0.3 | **11.5** | ✅ 宽裕 |
| 2 | 16 | 2048 | 1 | 开 | CPU | 8.8 | 1.2 | 0.5 | **11.7** | ✅ 宽裕 |
| 3 | 32 | 2048 | 1 | 开 | CPU | 8.8 | 1.2 | 1.0 | **12.2** | ✅ |
| 4 | 16 | 4096 | 1 | 开 | CPU | 8.8 | 1.8 | 0.5 | **12.3** | ✅ 推荐默认 |
| 5 | 16 | 4096 | 2 | 开 | CPU | 8.8 | 3.1 | 0.5 | **13.6** | ✅ 但更慢 |
| 6 | 32 | 4096 | 2 | 开 | CPU | 8.8 | 3.1 | 1.0 | **14.1** | ✅ |
| 7 | 16 | 8192 | 1 | 开 | CPU | 8.8 | 3.8 | 0.5 | **14.3** | ✅ 接近实测 14.0 |
| 8 | 16 | 4096 | 1 | 开 | GPU | 14.4 | 1.8 | 0.5 | **17.9** | ✅ 余量 6 GiB |
| 9 | 16 | 4096 | 2 | 开 | GPU | 14.4 | 3.1 | 0.5 | **19.2** | ✅ 余量 4.8 GiB |
| 10 | 16 | 6144 | 1 | 开 | GPU | 14.4 | 2.9 | 0.5 | **19.0** | ✅ 推荐 k=1000 |
| 11 | 16 | 8192 | 1 | 开 | GPU | 14.4 | 3.8 | 0.5 | **19.9** | ⚠️ 长样本会尖峰 |
| 12 | 16 | 8192 | 2 | 开 | CPU | 8.8 | 7.0 | 0.5 | **17.5** | ✅ 慢 |
| 13 | 16 | 2048 | 1 | 关 | CPU | 8.8 | 5.8 | 0.5 | **16.3** | ✅ 快 1.8× |
| 14 | 16 | 4096 | 1 | 关 | CPU | 8.8 | 11.5 | 0.5 | **22.0** | ⚠️ 极易 OOM |
| 15 | 16 | 4096 | 1 | 关 | GPU | 14.4 | 11.5 | 0.5 | **27.6** | ❌ 必 OOM |
| 16 | 16 | 2048 | 2 | 开 | CPU | 8.8 | 2.3 | 0.5 | **12.8** | ✅ |
| 17 | 8 | 4096 | 1 | 开 | CPU | 8.8 | 1.8 | 0.3 | **12.1** | ✅ 小数据更稳 |

怎么读这张表：

- **默认选 #4**（r=16、4096、batch1、ckpt 开、PLE 在 CPU）。它比 #8 多省 5.6 GiB，代价是 PLE 查表的 PCIe 开销；在 3090 上约 5–10% 吞吐。
- **k_source=1,000 必须 6144**：选 #10。4096 的 #4 只适合 k=700。
- **#7 是我们实测 14.0 GiB 的位置**：如果当时 PLE 在 CPU、max_len≈8192，估算 14.3 GiB，和实测吻合。如果你在 4096 就测到 14.0，差额来自 CUDA context、pinned memory、日志/评测缓存，预算时统一按 **+2 GiB** 留余量。
- **#5/#9 的 batch=2 不建议**：4096 下 attention 是 O(S²)，batch 2 的每 token 时间通常比 batch 1 高 10–20%；用 grad accum 换有效 batch 更划算。
- **#13 是“关 ckpt 的唯一合理场景”**：2048 + PLE 在 CPU，16.3 GiB，速度约 1.8×。但一旦有 4096 样本就掉进 #14 的 22 GiB 悬崖，必须按长度过滤。
- **#15 不要试**：14.4 + 11.5 + 0.5 + 1.2 = 27.6，PyTorch 分配器会在第一个 backward 就 OOM。

### 3.3 显存不够时的降级顺序

1. `--ple-cpu`（省 5.6 GiB，几乎不影响收敛）。
2. `--max-len 2048` 或把 `k_source` 从 700 降到 500（省激活，但改变分布，要和推理一致）。
3. `r=8`、`target_modules=attn`（省优化器/梯度，但容量下降）。
4. `--no-grad-ckpt` **只在 2048** 且确认没有长样本时用。
5. 最后才是 `batch=1` + 更小 `max_len`；不要用 fp16/8bit 换显存，bf16 是质量底线。

---

## 4. 超参表与依据

### 4.1 两张配方的主表

| 参数 | A. decoder | B. LoRA | 依据 |
|---|---|---|---|
| 可训练参数 | 2.5k | 37.3M（r=16 全 linear） | r=16 时每层约 0.88M，42 层 |
| 学习率 | 1e-3 | **1e-4**（备选 5e-5 / 2e-4） | brain 仓库 1e-4；LoRA 常用 1e-4–2e-4；我们 2e-4 + 30 updates 只得 +0.016，不能归因于 lr |
| 调度 | 无 | cosine → 0，warmup 10 steps | brain：10 步预热后 cosine |
| epochs | 1 | 3–10，按 val 早停 | 475 条件 ×1 epoch 只有 30 updates；官方 13,000 steps |
| batch | 4096 行 | micro 1 × accum 16 | 24 GB；有效 batch 16 |
| LoRA r | — | 16（小数据 8，大数据 32） | brain 与我们的实测都用 16；r=8 更稳，r=32 需要 ≥5k 条件 |
| LoRA α | — | 32（α/r=2） | brain；α/r=2 是常用比例，r=8 时 α=16 |
| dropout | 0 | 0.05（小数据 0.1） | brain 0.05 |
| target modules | — | 全 linear：q/k/v/o/gate/up/down | 我们实测配置；brain 只挂 q/o 以抗遗忘 |
| bias | — | none | brain |
| weight decay | 0 | 0.01 | brain |
| grad clip | — | 1.0 | brain |
| max_len | — | 4096（k=700）/ 6144（k=1000） | §1.4 / §3 |
| 精度 | fp32 | bf16 | 模型卡；fp16 会 NaN |
| seed | 0 | 42 | 可复现 |

### 4.2 每个参数为什么是这个值

**lr = 1e-4，不是 2e-4。**
brain 仓库在“只挂 q/o、96 updates”的设置下用 1e-4；我们全 linear、2e-4、30 updates 得到 +0.016。两个变量同时变了（模块数、步数、数据量），不能得出“2e-4 更好/更差”。建议：

- 第一次跑 **1e-4**，作为可复现基线；
- 如果 train loss 在前 100 updates 几乎不动（下降 <0.05），再试 2e-4；
- 如果出现 loss 尖峰/NaN，降到 5e-5。
LoRA 的 lr 对 r 和 α 敏感；换 r 时重新扫，不要直接继承。

**r=16、α=32。**
α/r=2 让 LoRA 旁路的有效缩放约为 2；r=16 在 42 层上共 37.3M 参数，只占总参数 0.48%，24 GB 完全放得下。r=8 的容量约一半，适合 <200 条件；r=32 参数量翻倍，≥5k 条件才值得。

**target modules：全 linear vs 只 q/o。**
全 linear 给模型更大的改写空间，我们实测 +0.016 就是全 linear；brain 只挂 `q_proj/o_proj`，把 MLP/norm/embedding/PLE/lm_head 全冻，目的是**抗遗忘**。选择逻辑：

- 数据 ≥1k 条件、目标是涨点 → 全 linear；
- 数据 <500 条件、还要保留通用能力 → q/o；
- 先跑全 linear，若 §6 的 KL/贪心一致率不过门限，退回 q/o。

**epochs / steps：这是最容易被忽略的参数。**
475 条件、batch1×accum16 → 每 epoch 约 `ceil(475/16)=30` 次 update。3 epochs = 90 updates，10 epochs = 300 updates。官方是 13,000 steps；brain 的 96 updates 是**冒烟测试**，不是收敛配置。想把 12–30 GPU·h 花在“更多 step”上，不如花在“更多条件”上：

| 数据 | 1 epoch updates | 1 epoch 墙钟（3090 估算） | 5 epochs |
|---|---:|---:|---:|
| 475 条件 | 30 | ~1.5 h | 7.5 h |
| 2,000 条件 | 125 | ~6.3 h | 31 h |
| 5,000 条件 | 313 | ~15.8 h | 79 h |

所以“12–30 GPU·h”对应的现实组合是：**475 条件 × 8–20 epochs**，或 **2,000–5,000 条件 × 1–2 epochs**。前者容易过拟合，后者更可能真正涨点。

**warmup = 10 steps 或 3%。**
LoRA 初期梯度方向噪声大，10 步足够把 adapter 从 0 拉起来；长跑（>1k steps）用 3% 更稳。

**max_len 与 k_source 绑定。**
见 §1.4。不要把 `max_len` 当成“模型上下文”，它只是本轮的 token 预算；CellGemma 的 16K 是上限，不是训练默认。

**dropout = 0.05。**
小数据（<500 条件）可提到 0.1；全 linear + r=16 时 0.05 是 brain 的默认，先沿用。

**weight decay = 0.01、clip = 1.0。**
都是 brain 的配置；LoRA 参数少，wd 主要防止 adapter 数值膨胀，clip 防止个别长 target 的梯度尖峰。

---

## 5. 评测协议

评测的目标不是“loss 降了”，而是“比 mean-shift 多解释了多少”。本项目已经踩过一次“指标全错”的坑（[13 论文协议](13-paper-protocol.md) §9：`balanced_kmeans_groups` 的 k/簇大小写反，导致所有 NR 作废），所以协议要固定、可审计。

### 5.1 切分

| 切分 | 训练 | 验证/测试 | 用途 |
|---|---|---|---|
| leave-perturbation-out | 80% 扰动 | 10% val + 10% test | 主指标；测“新扰动” |
| leave-cell-line-out | 除 2–3 个 cell line | 这 2–3 个 cell line | 测“新细胞系” |
| double-held-out | 两者都不在 | 新扰动 + 新细胞系 | 最严格，样本少时只报描述统计 |

要求：

- 切分按 `perturbation` 分组，同一扰动的所有 cell line 同侧。
- val 只用于早停/选超参；test 只在最后看一次。
- 报告 `n_train_conditions / n_val / n_test`，以及每侧的 cell line 列表。

### 5.2 指标

对每个条件，把模型输出的 signed list 还原成 `delta_hat` 向量（未出现的基因记 0），与真实 `delta` 比：

| 指标 | 定义 | 说明 |
|---|---|---|
| Pearson r | `corr(delta, delta_hat)`，在表达基因上 | 主指标；对幅度敏感 |
| Spearman ρ | 秩相关 | 对幅度不敏感，测排序 |
| sign accuracy | 输出基因中符号与真实 delta 同号的比例 | 测方向；我们的文本层基线 0.946 |
| top-100 recall | 真实 `abs(delta)` 前 100 的基因被输出覆盖的比例 | 测“有没有漏掉关键基因”；基线 0.658 |
| NR | `(r_model - r_base) / (r_upper - r_base)` | 归一化提升；`r_upper` 用同一 decoder 的 oracle，没 decoder 时用 1.0 并在表头注明 |

NR 的 `r_upper` 必须写清楚。本仓库 [09](09-first-replication.md) §6 用的是“decoder 在验证集的最好可达 r”，不是论文原式；两者不可跨表比较。

### 5.3 基线：mean-shift 是必须打的

至少报三个基线：

1. **global mean-shift**：训练集所有条件的平均 delta，加到 control 表达上。
2. **cell-line mean-shift**：同 cell line 的训练条件平均 delta（如果 test 是新 cell line，则退回 global）。
3. **per-perturbation mean**：只对“见过该扰动”的设置有效；leave-perturbation-out 下不可用，不能用它冒充基线。

我们的经验值（[13](13-paper-protocol.md)）：Norman 的 mean-shift r 约 0.688–0.709，模型最好 0.712（+0.02）；Replogle K562 先验 0.469，模型 0.478（+0.009）。**+0.03 的绝对增益已经超过论文里多数数据集的提升幅度**，所以门限要按数据集难度分层，不能一刀切。

### 5.4 真实 vs 打乱靶基因审计

三类审计，缺一不可：

**(a) 输出 vs 打乱 target（测“是否真的在预测这个条件”）**

```python
r_real = pearson(pred_delta, true_delta)
r_shuf = []
for _ in range(200):
    other = rng.integers(0, n_conditions)
    r_shuf.append(pearson(pred_delta, true_delta[other]))
# 要求 r_real > percentile(r_shuf, 95)
```

如果 `r_real` 落在打乱分布里，说明模型输出与输入条件无关（在背均值/背细胞系）。

**(b) 输入侧打乱（测“是否看 Source/扰动”）**

- 把 Source 的基因顺序随机打乱：输出应基本不变（r > 0.99）；如果明显变化，说明模型有位置偏置，训练时要注意基因排序。
- 把 perturbation 换成随机基因/随机药：输出应显著变化（r 下降 > 0.05）；如果不变，模型忽略了扰动描述。
- 把 cell line 换掉：输出应变化；不变说明只学了 cell line 均值。

**(c) 标签侧审计（测“是否泄漏”）**

- 用“打乱 target”做负对照：正常 val loss 应显著低于打乱 target 的 val loss；若两者接近，说明模型只学到“输出一堆基因”而没学到条件对应关系。若打乱 target 后 val loss 仍然异常低（例如 <8），优先查 prompt/target 是否重叠泄漏。
- 检查 `prompt` 是否包含 target 基因：`set(target_genes) & set(prompt_genes)` 应该只是 Source 里的高表达基因，不能是“target 全集”。

### 5.5 配对 bootstrap

不要只报均值；用**条件配对**重采样：

```python
def paired_bootstrap(r_model, r_base, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    N = len(r_model)
    idx = rng.integers(0, N, size=(n_boot, N))
    d = r_model[idx].mean(axis=1) - r_base[idx].mean(axis=1)
    return d.mean(), np.percentile(d, [2.5, 97.5]), float((d > 0).mean())
```

报告：`n`、`mean Δr`、95% CI、win rate（`Δr>0` 的条件比例）。配对的意义是消除“条件难度”方差；不配对会把 CI 拉宽一倍。

样本量：

- n=40 时，Δr 的 95% CI 半宽约 0.06；只能检测 >0.06 的效应。
- 想声称 +0.03，需要 n≥150–200 个 test 条件。
- 如果 test 只有 12 个条件（我们早期 Norman 的设置），任何 +0.03 的结论都不显著，只能当 pilot。

### 5.6 门限

分三层（冒烟 / pilot / 交付），另加一条能力保留线，避免“自己给自己发奖”：

| 层级 | 指标 | 门限 | 用途 |
|---|---|---|---|
| 冒烟 | val loss | 30 updates 内 <12.0（随机基线 ln(282240)=12.55） | 确认标签对齐、模型在学 |
| pilot（n≥40） | Δr vs mean-shift | ≥ +0.03 且 bootstrap 下界 >0 | 决定要不要加数据/加卡 |
| 交付（n≥150） | NR | ≥ +0.05 且 ≥1.3× mean-shift；CI 下界 >0 | 对外声称“有效” |
| 能力保留 | KL / 贪心一致率 | KL <0.05 nats，agreement >0.95 | 防止把通用能力训没 |

本项目 G3 的实测是反面教材：n=40，r_model 0.185 vs 基线 0.439，配对差 −0.254，CI [−0.309, −0.188]，胜率 1/40——不是“差一点”，是方向反了。任何新配方先过 G3 同款审计，再谈 +0.03。

### 5.7 评测报告模板

| 字段 | 示例 |
|---|---|
| 切分 | leave-perturbation-out，train 380 / val 47 / test 48 |
| 数据 | 475 条件、235 cell line、18,238 基因 |
| 模型 | CellGemma + LoRA r16 all-linear，best step 90 |
| 主指标 | r 0.31 [0.27, 0.35] vs mean-shift 0.29 [0.25, 0.33] |
| Δr | +0.02 [−0.01, +0.05]，win rate 0.58 |
| NR | 0.06（r_upper=0.62，注明 decoder oracle） |
| 审计 | real 0.31 > shuffled 95th 0.12；输入打乱 Δr −0.08；无 target 泄漏 |
| 能力 | KL 0.021，greedy agreement 0.97 |
| 结论 | 未过 +0.03 门限；建议加条件而不是加 epoch |

---

## 6. 常见失败模式

| 现象 | 最可能原因 | 立即检查 | 修复 |
|---|---|---|---|
| 第一个 step 就 OOM | PLE 在 GPU + 4096 + 全量 logits | `nvidia-smi`、`max_memory_allocated` | `--ple-cpu`；切 target logits；`max_len 2048` |
| 跑几十步后 OOM | 某个长样本尖峰 / 碎片 | 打印每个 batch 的 seq_len | 长度分桶；`expandable_segments:True`；过滤超长 |
| loss=NaN | fp16 / lr 太大 / 空 target / 全 -100 | 看第一个 NaN 的 batch | bf16；lr 降 5×；跳过空 target；断言 `(labels!=-100).any()` |
| loss 卡在 12.55 | 标签没对齐 / 全被 mask / lr=0 | `labels` 的 target 段是否非空；`p_len` 是否等于 prompt 长度 | 修 collator；打印第一条样本的 `input_ids/labels` |
| loss 很快降到 0.1 | target 泄漏进 prompt / 标签错位 | 检查 prompt 是否包含 target | 重建数据；`p-1` 移位 |
| train loss 降、val loss 升 | 小数据过拟合 | 参数量、epoch、dropout | r=8、dropout 0.1、早停、更多数据 |
| val r ≈ mean-shift | 模型没利用条件 | 真实 vs 打乱审计 | 检查扰动块是否为空/被截断；换 q/o 或全 linear |
| 生成重复 | target 太长 / 训练教了“列到 460+” | 输出长度分布 | cap 300；eos 必须训练；推理 `max_new_tokens 2048` |
| 通用能力下降 | 全 linear + 太多 epochs | KL / 贪心一致率 | 退回 q/o；降 lr/epochs；加 10% replay |
| adapter 保存了但推理没效果 | 加载时没 `PeftModel.from_pretrained` / 合并错 | 对比 base 与 adapter 的 logits | 用 PEFT 加载；合并后校验 logits |
| 合并后 logits 变了 | tie_word_embeddings / PLE 被搬动 | 合并前后同一 prompt 的 logits | 合并时保持 dtype/device；只 merge LoRA |

### 6.1 OOM：按顺序排查

1. `torch.cuda.max_memory_allocated()` 与 `nvidia-smi` 差多少？差 >2 GiB 说明是 context/碎片，不是模型。
2. 是否在算全量 logits？`lm_head` 的输入是 `[B,S,H]` 还是 `[B,L,H]`？
3. 是否开了 `use_cache=True`？训练时必须关。
4. PLE 是否在 GPU？3.03B 参数就是 5.65 GiB。
5. 是否 `batch=2` 且 `max_len=4096`？先降 batch，不要先降精度。

### 6.2 NaN：bf16 也会 NaN

bf16 的动态范围比 fp16 大，但不是免疫：

- lr 太大（>5e-4）会让 LoRA 输出爆掉；
- target 为空 / 全 `-100` 会让 `cross_entropy` 对 0 个 token 求平均 → NaN；
- 数据里有 `inf`/`nan` 表达值（log1p 前没清）；
- `softcap` 与 fp16 组合会溢出（bf16 下一般安全）。

训练脚本的 guard：

```python
if not torch.isfinite(loss):
    opt.zero_grad(set_to_none=True)
    continue
```

同时记录跳过次数；如果 >1%，不是“偶发”，要查数据。

### 6.3 loss 不降：先区分“没学”与“学错”

- 初始 loss 应接近 `ln(282240)=12.55`。如果第一条就是 0.5，说明标签/移位错了。
- 30 updates 后 loss 应 <12.0；否则检查：
  - `labels` 的 target 段是不是全 `-100`（mask 写错）；
  - `p_len` 是不是 0（prompt 为空）；
  - LoRA 是否真的挂上（`print_trainable_parameters()` 应显示 0.4–0.5%）；
  - 是否所有参数都被冻住（`requires_grad` 全 False → backward 报 “element 0 does not require grad”）。
- loss 降但 val r 不涨：过拟合或评测错位，先跑 §5.4 审计。

### 6.4 过拟合：475 条件的天花板

475 条件、37M adapter，1 epoch 就能记住训练集。判断：

- train r 与 val r 的差 >0.15；
- val loss 在 1–2 epochs 后回升；
- 生成对训练扰动很准、对留出扰动接近 mean-shift。

处理顺序：更多数据 > r=8 > dropout 0.1 > 早停 > weight decay 0.05。不要用“更多 epoch”硬扛。

### 6.5 能力遗忘：用 KL 和贪心一致率量化

准备两个 probe 集（各 200 条，训练时不可见）：

- **通用 prompt**：任意 instruct 数据（或模型卡示例），测语言能力；
- **细胞 prompt**：其他数据集/细胞系的 CellGemma 任务，测领域能力。

对同一 prompt，比较 base 与 tuned 的 next-token 分布：

```text
KL(base || tuned) = mean_t sum_v p_base(v) log(p_base(v) / p_tuned(v))
greedy agreement = mean_t 1[argmax p_base == argmax p_tuned]
```

门限：KL <0.05 nats、agreement >0.95。超过就：

1. 只挂 q/o（brain 的做法）；
2. 降 lr 到 5e-5、epochs 减半；
3. 加 10% 通用/领域 replay 数据；
4. 用 LoRA 而不是全参（全参遗忘更严重，见 [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673)）。

### 6.6 静默截断：最隐蔽的坑

`tokenizer(..., truncation=True, max_length=4096)` 不会报错，只会把 Source 从中间切断。表现：训练 loss 正常、val r 比 mean-shift 还低、生成对短 Source 样本正常对长样本崩。防御：

- 数据构造时就按 §1.4 预算，训练脚本对超长样本 **drop + 计数**，不 truncate；
- 记录长度直方图，p95 应 <max_len 的 90%；
- 训练/推理用同一个 `k_source`。

---

## 7. 两个具体配方

### 7.1 配方 A：只训 decoder（分钟级）

**做什么**：不碰基座，把 CellGemma 的 signed list + 13 维特征（sign、rank、N_up、N_down、task one-hot、x_base）映射到表达残差。decoder 是每数据集 2.5k 参数的 MLP，训练本身几分钟。

**前置**：

1. `build_pseudobulk.py` 生成 `pseudobulk.npz`（control 表达 + 每条件 delta）。
2. 用基座对**训练条件**生成 signed list（`gen_<cond>_s*.txt`）。这一步是 GPU 大头：475 条件 × 1 sample × ~60 s ≈ 8 GPU·h；3 samples 就是 24 GPU·h。
3. 用 `train_decoder.py` 拟合。

```bash
# 0) 生成 SFT jsonl（这里只借用它的 train/val/test 条件和 split；target 由 §1 的 DE 规则得到）
python code/scripts/build_sft_jsonl.py \
  --h5ad data/raw/your.h5ad --out runs/sft/train.jsonl \
  --k-source 700 --max-target 300 --val-frac 0.1 --test-frac 0.1

# 1) 伪批
python code/scripts/build_pseudobulk.py \
  --h5ad data/raw/your.h5ad --control-label control \
  --k 3 --depth 12441 --out runs/pb-mine

# 2a) 从训练 jsonl 取 train 侧条件名（逗号列表，和 pseudobulk 的 conds 对齐）
mkdir -p runs/gen-mine
python - <<'PY' > runs/gen-mine/conditions.txt
import json
seen = []
for line in open("runs/sft/train.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r.get("split") == "train":
        seen.append(r["condition"])
print(",".join(dict.fromkeys(seen)))
PY

# 2b) 只生成、不加载 decoder；写 gen_<cond>_s*.txt
python code/scripts/gen_lists.py \
  --pseudobulk runs/pb-mine/pseudobulk.npz \
  --conditions runs/gen-mine/conditions.txt \
  --model weights --samples 1 --max-new-tokens 2048 \
  --regime cellline --k-source 700 --out runs/gen-mine

# 3) 训 decoder（分钟级）
python code/scripts/train_decoder.py \
  --pseudobulk runs/pb-mine/pseudobulk.npz \
  --outputs runs/gen-mine --out weights/decoders/mine \
  --task-index 7 --epochs 1 --lr 1e-3 --alpha 50
```

**预期**：decoder 能把幅度校准到接近 mean-shift 的水平；它不增加新生物学，上限由基座生成质量决定。若 decoder 都过不了 §5 的 pilot 门限，不要上 LoRA。

**坑**：`--outputs` 里的文件名必须是 `gen_<cond>_s*.txt`，条件名要和 `pseudobulk.npz` 的 `conds` 完全一致；不一致会静默跳过，最后只用了一半数据。

### 7.2 配方 B：LoRA 主模型（12–30 GPU·h）

**预算怎么花**：

| 方案 | 数据 | epochs | updates | 3090 估算 |
|---|---|---:|---:|---:|
| B1 小数据多轮 | 475 条件 | 8–20 | 240–600 | 12–30 h |
| B2 中数据少轮 | 2,000 条件 | 1–2 | 125–250 | 6–13 h |
| B3 大数据一轮 | 5,000 条件 | 1 | 313 | ~16 h |

推荐先跑 **B2/B3 的 1 epoch** 看 val 曲线，再决定是否加轮次；B1 的 20 epochs 很可能在 3–5 epoch 后就过拟合。

```bash
# 数据（k=700, target<=300, 4096 可容纳）
python code/scripts/build_sft_jsonl.py \
  --h5ad data/raw/your.h5ad --out runs/sft/train.jsonl \
  --k-source 700 --max-target 300 --val-frac 0.1 --test-frac 0.1

# 训练（默认 r16 全 linear, bf16, ckpt, PLE 在 CPU）
python code/scripts/train_lora.py \
  --model /work/weights --data runs/sft/train.jsonl \
  --out runs/lora-r16 --max-len 4096 \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --lr 1e-4 --epochs 5 --micro-batch 1 --grad-accum 16 \
  --ple-cpu --patience 2
```

**预期**：我们 475 条件 ×1 epoch 的实测是 +0.016、峰值 14.0 GiB、90 min；5 epochs 约 7.5 h，能否过 +0.03 取决于数据而不是卡。不要因为“LoRA 只训了 0.5% 参数”就期待小数据奇迹。

**合并与推理**：

```bash
python - <<'PY'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("/work/weights", dtype=torch.bfloat16,
                                             device_map={"": 0}, trust_remote_code=True)
m = PeftModel.from_pretrained(base, "runs/lora-r16/best")
m = m.merge_and_unload()
m.save_pretrained("weights/cellgemma-lora-r16")
AutoTokenizer.from_pretrained("/work/weights", trust_remote_code=True).save_pretrained(
    "weights/cellgemma-lora-r16")
PY
```

合并需要 ~14.4 GiB 权重 + 临时缓冲，24 GB 够；合并后一定用同一 prompt 对比 base 与 merged 的 logits（应几乎一致，差异只来自 dtype 舍入）。

---

## 8. 容器内可执行命令序列

以下命令在**容器内**执行；宿主机先 `docker exec -it cellgemma bash`。

```bash
set -euo pipefail
cd /work

# 0) 环境（每次新 shell 都要设）
export USE_HUB_KERNELS=NO
export HF_HOME=/work/.cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

python - <<'PY'
import torch, transformers, peft
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("transformers", transformers.__version__, "peft", peft.__version__)
print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2**30)
PY

# 1) 数据：h5ad -> jsonl（k=700 才能进 4096）
python code/scripts/build_sft_jsonl.py \
  --h5ad data/raw/your.h5ad \
  --out runs/sft/train.jsonl \
  --k-source 700 --max-target 300 \
  --min-cells 10 --min-logfc 0.25 --padj 0.05 \
  --val-frac 0.1 --test-frac 0.1

# 2) 审计：长度、切分、单 token、空 target
python - <<'PY'
import json, collections
from transformers import AutoTokenizer
rows = [json.loads(l) for l in open("runs/sft/train.jsonl", encoding="utf-8")]
print("rows", len(rows), collections.Counter(r["split"] for r in rows))
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    A = {r["perturbation"] for r in rows if r["split"] == a}
    B = {r["perturbation"] for r in rows if r["split"] == b}
    assert not (A & B), (a, b, list(A & B)[:5])
tok = AutoTokenizer.from_pretrained("/work/weights", trust_remote_code=True)
lens, bad = [], []
for r in rows:
    ids = tok(r["prompt"] + r["target"], add_special_tokens=False).input_ids
    lens.append(len(ids) + 1)
    for g in r["target"].replace("+", " ").replace("-", " ").split():
        if len(tok(g, add_special_tokens=False).input_ids) != 1:
            bad.append(g)
lens.sort()
print("len p50/p95/max", lens[len(lens)//2], lens[int(len(lens)*.95)], lens[-1])
print("multi-token genes", len(set(bad)))
assert not bad and lens[-1] <= 4096, "fix k_source/max_target"
PY

# 3a) 冒烟：10 个 update 验证显存/标签，不写正式目录
mkdir -p runs/lora-smoke
python code/scripts/train_lora.py \
  --model /work/weights --data runs/sft/train.jsonl \
  --out runs/lora-smoke --max-len 4096 --max-steps 10 \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --lr 1e-4 --micro-batch 1 --grad-accum 16 --ple-cpu \
  2>&1 | tee runs/lora-smoke/train.log

# 3b) 正式训练
mkdir -p runs/lora-r16
python code/scripts/train_lora.py \
  --model /work/weights --data runs/sft/train.jsonl \
  --out runs/lora-r16 --max-len 4096 \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --lr 1e-4 --epochs 5 --micro-batch 1 --grad-accum 16 \
  --ple-cpu --patience 2 \
  2>&1 | tee runs/lora-r16/train.log

# 4) 冒烟检查：日志里 loss 应从 ~12.5 降到 <12.0，peak < 20 GiB
python - <<'PY'
import json
log = json.load(open("runs/lora-r16/train_log.json"))
print("first", log[0], "last", log[-1], "best_val", min(
    [x["val_loss"] for x in log if "val_loss" in x], default=None))
PY

# 5) 评测（按 §5 的协议；这里只演示加载，指标计算用你的 eval 脚本）
python - <<'PY'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained("runs/lora-r16/best", trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained("/work/weights", dtype=torch.bfloat16,
                                             device_map={"": 0}, trust_remote_code=True)
m = PeftModel.from_pretrained(base, "runs/lora-r16/best").eval()
print("adapter loaded:", sum(p.numel() for p in m.parameters() if p.requires_grad))
PY
```

宿主机侧（不进容器）的等价入口：

```bash
docker exec -it cellgemma bash -lc '
  cd /work && export USE_HUB_KERNELS=NO && \
  python code/scripts/train_lora.py --model /work/weights \
    --data runs/sft/train.jsonl --out runs/lora-r16 --max-len 4096 --ple-cpu
'
```

---

## 附录 A · 开跑前检查清单

- [ ] `USE_HUB_KERNELS=NO` 已设，`transformers` 没有联网拉 kernel。
- [ ] `dtype=torch.bfloat16`，全脚本没有 `float16`/`--fp16`。
- [ ] `use_cache=False`，gradient checkpointing `use_reentrant=False`。
- [ ] `print_trainable_parameters()` 显示 0.4–0.5%，PLE/embed/lm_head 的 `requires_grad` 为 False。
- [ ] 第一条样本的 `labels` 在 prompt 段全 `-100`，target 段非空且以 eos 结尾。
- [ ] `max_len` ≥ p95 长度；超长样本是 drop 而不是 truncate。
- [ ] 训练/推理的 `k_source`、regime、turn 模板完全一致。
- [ ] val 的 control 没有用 val 细胞算（泄漏检查）。
- [ ] 先跑 `--max-steps 10`，确认 peak <20 GiB、loss 从 ~12.5 开始下降，再开正式任务。
- [ ] 训练日志、`run_config.json`、`train_log.json` 与 adapter 同目录保存（项目交付要求）。

## 附录 B · 文件与证据索引

| 内容 | 位置 |
|---|---|
| 输入/tokenizer 契约 | [01-input-contract.md](01-input-contract.md) |
| 输出解析契约 | [04-output-contract.md](04-output-contract.md) |
| 首次复现（负结果） | [09-first-replication.md](09-first-replication.md) |
| 实验日志 E1–E15 | [10-experiments-log.md](10-experiments-log.md) |
| 论文协议/文本层指标 | [13-paper-protocol.md](13-paper-protocol.md) |
| decoder 细节 | [14-drug-response.md](14-drug-response.md) |
| 微调数据门槛/验收 | [projects/finetune/README.md](../projects/finetune/README.md) |
| 数据构造脚本 | [code/scripts/build_sft_jsonl.py](../code/scripts/build_sft_jsonl.py) |
| 批量生成脚本（无 decoder） | [code/scripts/gen_lists.py](../code/scripts/gen_lists.py) |
| LoRA 训练脚本 | [code/scripts/train_lora.py](../code/scripts/train_lora.py) |
| decoder 训练脚本 | [code/scripts/train_decoder.py](../code/scripts/train_decoder.py) |
| 公开超参参考 | [raphaelhauser/cellgemma-brain](https://github.com/raphaelhauser/cellgemma-brain) |
| LoRA 原论文 | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) |
| QLoRA（显存参考） | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) |
| LoRA 遗忘研究 | [arXiv:2405.09673](https://arxiv.org/abs/2405.09673) |

---

*本手册的显存/时间是 3090 24 GB + bf16 + PyTorch 2.6 的估算与实测混合；标“实测”的数字来自本项目 475 条件运行，其余为按参数量/序列长度推导，误差 ±15%。任何新配方先按 §5.6 的冒烟门限跑 30 updates，再决定是否值得 12–30 GPU·h。*
