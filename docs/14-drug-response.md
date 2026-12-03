# 药物反应预测：用哪个 MLP、要准备什么文件、怎么微调

> 结论先行：CellGemma 本体只输出「一串带符号的基因」。把基因列表变成表达谱/药效排序的是**每个数据集一个小 MLP（ExpressionDecoder，约 2.5k 参数、11.8 KB）**。所以「药物反应预测」= 选对 decoder + 准备好 5 个输入文件；「微调 MLP」= 用你自己的数据训练这一个小网络，**不需要动 77 亿参数的主模型**。

## 1. 选哪个 decoder

decoder 与「数据模态 × 细胞背景」绑定，不是按药名选。`weights/decoders/` 下现成 13 个：

| 你的场景 | decoder 目录 | 训练数据 | 数据集内 k / 深度 / DEG 阈值 |
|---|---|---|---|
| 小分子 × 50 个肿瘤细胞系（大 screen） | `tahoe` | Tahoe-100M | 20 / 1,543 / 4.2 |
| 小分子 × A549 / K562 / MCF7（剂量） | `sciplex` | SciPlex3 | 10 / 1,063 / 3.7 |
| 小分子 × 只做 bulk（LINCS 风格） | `l1000` | LINCS L1000 | 无 pseudobulk / \|LFC\|≥2.0 |
| 小分子 × iPSC/类器官 | `emeraldbay` | EmeraldBay | 20 / 1,988 / 3.0 |
| 药物 × PBMC / 临床外周血 | `dong` | Dong PBMC | 3 / 2,856 / 3.0 |
| 细胞因子 × PBMC | `parse` | Parse 10M PBMC | 3 / 52,998 / 3.7 |
| 临床肿瘤微环境（TISCH2 风格） | `tisch` | TISCH2 | 无 pseudobulk / 3.7 |
| 遗传扰动（CRISPRa 组合） | `norman` | Norman 2019 | 3 / 12,441 / 4.2 |
| 遗传扰动（CRISPRi，K562） | `k562` | Nadig & Replogle | 3 / 12,142 / 3.7 |
| 遗传扰动（HepG2 / Jurkat / RPE1） | `hepg2` / `jurkat` / `rpe1` | Nadig 三细胞系 | 3 / — / 3.7 |
| 遗传扰动（VCC 挑战赛） | `vcc` | Arc VCC | 3 / 52,343 / 3.7 |

**药物反应的首选顺序**：`tahoe`（覆盖最广、剂量信息最全）→ `sciplex`（A549/K562/MCF7 剂量响应）→ `dong`/`parse`（免疫细胞）→ `l1000`（只有 bulk 时）。

没有匹配的细胞背景时有两个选择：① 用最接近的 decoder 并把 `task_index` 当作「背景偏置」使用（我们实测 task 0/2/7 差异在 ±0.02 内，说明它对背景不敏感）；② 用自己的数据训一个（见 §3）。

## 2. 需要提供哪些输入文件

5 个必需 + 3 个可选，全部是纯文本/JSON，命令一条：

| 文件 | 必需 | 格式 | 说明 |
|---|---|---|---|
| 对照表达谱 | ✅ | `gene<TAB>expression`（log1p 尺度，覆盖 decoder 的基因空间） | 对照组的平均表达；决定 prompt 的 `Source:`（按表达降序取前 1000 个） |
| 药物描述 | ✅ | 命令行或 JSON | `--drug-name`（必需）、`--smiles`、`--concentration`（**必须带单位**，如 `1 uM`）、`--drug-description` |
| 细胞系描述 | ✅ | 命令行 | `--cell-name`（如 `A549`）、`--cell-line-description`（一句话，例如 "A549 is a lung adenocarcinoma cell line."） |
| decoder 目录 | ✅ | 目录 | `weights/decoders/<dataset>`，含 `model.safetensors` + `mean_delta_global.json` |
| 先验 Δ̄ | 自动 | JSON | 默认读 `<decoder>/mean_delta_global.json`；也可用 `--prior-json` 换成你自己的 Δ̄ |
| 基因列表 | 可选 | 一行一个基因 | 不传则用对照表达谱里的基因 |
| STRING/KG 注释 | 可选 | JSON 缓存 | 遗传扰动才用；药物不需要 |
| 任务编号 | 可选 | 整数 0–7 | `--task-index`，药物场景常用 0/2/7 |

一条命令（在 212 容器里）：

```bash
docker exec cellgemma bash -lc 'cd /work && python code/scripts/predict_drug.py \
  --control-tsv data/samples/A549_control.tsv \
  --decoder weights/decoders/sciplex \
  --drug-name Dexamethasone --smiles "C1CC2=CC(=O)C=CC2(C)C1" \
  --concentration "1 uM" --drug-description "synthetic glucocorticoid" \
  --cell-name A549 --cell-line-description "A549 is a lung adenocarcinoma cell line." \
  --regime cellline --samples 5 --out runs/20261203-drug-demo'
```

输出（`runs/20261203-drug-demo/`）：

- `prompt.txt` —— 实际送进模型的完整 prompt（可复核）
- `gen_0..4.txt` —— 5 条采样
- `predicted.csv` —— 变化最大的 5,000 个基因：`control / prior_delta / model_delta / predicted`
- `top_up.csv` / `top_down.csv` —— 各 50 个
- `summary.json` —— 解析质量（条数、唯一率、重复率、截断率）与输入文件清单

耗时参考（RTX 3090）：加载 20 s，5 条 × 2,048 token ≈ 2–3 min。

## 3. 微调 MLP：用自己的数据训 decoder

### 3.1 什么时候值得训

| 条件 | 判断 |
|---|---|
| 自己的数据 ≥ 200 个「扰动 × 剂量 × 时间」条件 | 值得训；论文每个数据集只训 1 epoch |
| 每个条件 ≥ 10 个细胞 | 能做 k=3 pseudobulk；<10 细胞只能用现成 decoder + 细胞系匹配 |
| 与已有 decoder 的数据模态/细胞背景差异大 | 更值得训（例如自有类器官、穿刺样本） |
| 只有 <50 个条件 | 不要训，改用现成 decoder + 先验校准 |

### 3.2 五步流程（每一步都有脚本）

1. **建 pseudobulk**：`code/scripts/build_pseudobulk.py`
   条件内 50 维 PCA → balanced k-means（k=3）→ 簇内 counts 求和 → 归一到目标深度 → log1p。
   ```bash
   python code/scripts/build_pseudobulk.py --h5ad mydata.h5ad --control-cells 360 \
     --k 3 --depth 12441 --out runs/pb-mydata/pseudobulk.npz
   ```
2. **跑模型拿列表**：`code/scripts/paper_repro.py --pseudobulk ...`（会自动读 pseudobulk、按条件生成 `gen_<cond>_s*.txt`）。
   每个条件建议 M=5–10 条，采样温度 0.7。
3. **训练 decoder**：`code/scripts/train_decoder.py`
   把「列表 + 目标 δ」转成 13 维特征行，用论文的**非对称 MSE（α=50）**、Adam 1e-3、batch 4096、1 epoch 训 2.5k 参数的小网络，输出 `model.safetensors` + `config.json`。
   ```bash
   python code/scripts/train_decoder.py \
     --pseudobulk runs/pb-mydata/pseudobulk.npz \
     --outputs runs/20261203-paper-mydata \
     --out weights/decoders/mydata --task-index 7 --epochs 1
   ```
   特征顺序与官方一致：`[sign, rank(方向内 1-based), N_up, N_down, task_one_hot(8), x_base]`；目标用 `bounded_shift` 的逆变换回到 raw 空间（脚本已实现）。
4. **验证**（这一步不能省）：用留出的扰动算 NR：
   ```bash
   python code/scripts/replicate.py --data mydata.npz --decoder weights/decoders/mydata \
     --labels <留出基因/药> --samples 5 --out runs/val-mydata
   python code/scripts/analyze_vectors.py --run runs/val-mydata --pseudobulk mydata.npz
   ```
   验收门（写进预注册，避免事后调参）：**NR ≥ mean-shift + 0.05 且 ≥ 1.3× mean-shift**；配对 bootstrap 95% 下界 > 0；按扰动切分（不能随机切细胞）。
5. **上线**：`predict_drug.py --decoder weights/decoders/mydata`。

### 3.3 成本

| 步骤 | 单卡 3090 成本 |
|---|---|
| pseudobulk（2,000 条件、30 万细胞） | ~4 min |
| 生成列表（200 条件 × 5 条 × 2,048 token） | 200 × 3 min ≈ 10 GPU·h（batch=8 可降到 3–4 h） |
| 训 MLP | 秒级（2M 行 × 1 epoch） |
| 验证（20 个留出条件） | ~1 GPU·h |

## 4. 你有「治疗前后」或「只有治疗前」的数据，怎么做

### 4.1 有治疗前 + 治疗后配对

这是最理想的：**治疗后 − 治疗前 = 真实 δ**，直接当训练目标。

1. 每个病人/样本：治疗前细胞做 control，治疗后细胞做 perturbed；
2. 按 §3 建 pseudobulk（k=3，若细胞太少 k=1 并跳过 balanced k-means）；
3. 把「药物 + 剂量 + 时间」写进 prompt（`Concentration: 2 uM`、`Drug description` 里写 `24 h`）；
4. 训 decoder 时 `x_base = 治疗前表达`（不是留一均值），目标 δ = 治疗后 − 治疗前；
5. 验证按**病人留出**，不能按细胞随机切——否则同一病人的细胞会泄漏。

### 4.2 只有治疗前

两条路，建议先做第一条：

- **A. 先验驱动（无需训练）**：用现成 decoder（如 `tahoe`/`sciplex`）+ 你自己的 Δ̄（同类药物在公共数据上的平均响应），`--prior-json` 指定；模型只负责「这个背景下的残差」。这条路线当天就能出结果。
- **B. 自训 decoder（需要疗效标签）**：把「治疗前表达 + 药物」作为输入，把「疗效分组（响应/不响应）」变成弱监督：
  - 若你有部分样本的治疗后数据 → 先用 §4.1 训 decoder，再用它给无治疗后数据的样本生成预测谱；
  - 若完全没有治疗后数据 → 不要训 decoder，改为「预测谱 + 疗效标签」的二阶段模型（见 §5）。

## 5. 药效（临床结局）预测和「表达谱预测」是两件事

CellGemma + decoder 给的是**转录组响应**，不是 ORR/PFS。推荐的二阶段：

```
治疗前表达谱 ──CellGemma+decoder──> 预测响应谱（Δ 向量）
                                        │
                          特征工程（通路活性 / 响应签名打分 / top-k 基因）
                                        │
                          小模型（逻辑回归 / GBDT / Cox）──> 疗效概率、风险比
```

- 样本量：二阶段的小模型在 n=50–200 时通常比端到端微调更稳；
- 评估：按病人分层交叉验证 + 校准曲线（Brier、校准斜率），不要只报 AUC；
- 红线：任何结论都要标注「研究用途，非临床诊断」。

## 6. 已知风险（来自我们自己的复现）

- 模型列表层信号强（符号正确率 0.95、top-100 DE 召回 0.66），但 **decoder 把列表压成幅度后会损失大部分信息**（残差相关仅 0.15）。所以自训 decoder 的收益上限取决于你能把「列表 → 幅度」这一步校准到什么程度。
- 我们在两个公开数据集上都没能复现论文相对 mean-shift 的幅度优势（Norman +0.02、Replogle +0.009）。上生产前请用你自己的留出集重复 §3.4 的验证，不要直接引用论文数字。
- 单条预测的显存/时延：16 GB / 约 2–3 min（2,048 token、batch 5）；批量筛选请用 `replicate.py` 的批生成（batch=8 时 72 tok/s）。
