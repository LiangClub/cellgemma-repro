# 104 · TranscriptFormer 微调：官方/第三方参考 + 本项目实现

> 2026-12-10。用户要求「用我们的单细胞图谱，pre + 疗效做 TF 的微调，先去官方或者第三方看看有没有微调可供参考的内容」。

## 1. 参考调研（先查再写）

| 来源 | 是否提供微调 | 关键内容 |
|---|---|---|
| 官方仓库 [czi-ai/transcriptformer](https://github.com/czi-ai/transcriptformer) v0.6.1 | **否** | `cli/` 只有 `inference`/`download`/`download-data`；`src/transcriptformer/` 无训练循环、无 `train.py`；只发推理权重。第三方 repo-notes 同样确认（[Linus: transcriptformer.md](https://github.com/dbrowneup/Linus/blob/main/docs/repo-notes/transcriptformer.md)）。 |
| 官方 PR **#61**（open，`lidanwu:train`） | **是（未合并）** | 新增 `transcriptformer train` 子命令：`--freeze-transformer`、`--unfreeze-last-n-transformer-blocks`、`--train-aux-only`、`--freeze-gene-embeddings`、`--freeze-count-head`、`--freeze-gene-head`、`--expanded-assay-vocab` + `--assay-init-map`（新 assay token 用旧 token 初始化）、`--use-oom-dataloader`、多阶段冻结策略、`--resume-mode {weights,lightning}`。issue #61 正文即其说明。 |
| [Helical](https://helical.readthedocs.io/en/stable/model_cards/transcriptformer/)（helicalAI） | **否（coming soon）** | 已集成 TF 做嵌入（`TranscriptFormerConfig` → `get_embeddings`），模型卡明确写 “Example Fine-Tuning: Coming soon!”。同包对 Geneformer/scGPT/UCE 有 fine-tune 实现，TF 没有。 |
| Science 2026 论文 | 否 | 只描述预训练与零样本下游（cell type / disease state / TF-target），未发布微调配方。 |

结论：**没有官方微调代码；唯一可参考的实现是社区 PR #61**。它的冻结策略语义（全冻 / 解冻最后 N 块 / 只训 aux）就是我们实现的蓝本。

## 2. 本项目实现

脚本：`code/scripts/pipeline/tf_finetune.py`（跑在镜像 `172.16.50.43/liangyu/transcriptformer:v0.6.0` 内）。

### 2.1 结构
- 主干：TF-Sapiens v0.6.0 权重，不改架构。
- 读出：在 `model.transformer_encoder` 注册 forward hook 拿 `(B, L, D)` 输出 → 用 `model._pad_mask(...)` 去掉 aux token 与 pad → **masked mean pool**（与官方 `emb_type=cell` 一致）→ LayerNorm → Linear(2048, 1)。
- 监督：细胞级 BCE（标签是病人级，属弱监督/多示例），病人概率 = 该病人细胞概率均值。
- 冻结策略：`--freeze-transformer`（只训头）/ `--unfreeze-last-n N`（解冻最后 N 个 `encoder_layers` + 头）/ 默认全量。gene embedding 表始终冻结（ESM-2 预训练）。
- 评估：按病人分组 K 折（默认 4 折），报每折 AUC、折间 mean±sd、跨折 pooled AUC。

### 2.2 关键实现细节（踩坑）
- checkpoint `config.json` **没有** `model.inference_config` 段 → 必须像 `cli/inference.py` 那样 merge 包内 `conf/inference_config.yaml`，并补 `aux_vocab_path`/`esm2_mappings_path` 指向 `checkpoint/vocabs`，否则 `ValueError: No vocabularies found`。
- `BatchData` 是 dataclass，**没有 `.to(device)`** → 必须手动搬 `gene_counts`/`gene_token_indices`/`aux_token_indices`。
- 编码器层属性是 `model.transformer_encoder.encoder_layers`（不是 `layers`）。
- `batch.obs[...]` 是 `(B,1)` 数组 → 取 label/patient 要 `reshape(-1)`。
- 训练前把 `model.loss_config.gene_id_loss_weight = 0` 跳过 gene-id 头，省算力。**但 `loss_config`/`data_config` 是模型与 cfg 共享的同一 dataclass 实例**，改运行期配置会回流污染 `cfg`：第 0 折把权重置 0 后，第 1 折构造模型时不再创建 `gene_id_head`，`load_state_dict` 报 `Unexpected key(s) in state_dict: "gene_id_head.layers.0.weight" ...`。修法是 `build_model` 里 `copy.deepcopy` 后再传给模型。
- 环境变量 `TORCHDYNAMO_DISABLE=1`（镜像无 gcc，inductor 不可用）。
- 数据里 X 是环境 RNA 校正后的非整数计数，TF 会警告 “does not appear to be raw counts”，不影响前向。
- **基因子集必须按队列选，不能靠 `max_len` 硬截**：`dataloader.py:117` 的 `ids_batch = ids_batch[:, :max_len]` 在 `sort_genes=False`（官方 config 就是 null）时，顺序是「非零基因按 var 原序在前」，截断等于随机取基因子集。改为先算 HVG（detection ≥30% + log1p(CP10K) 方差 top-1024，`/work/mk_hvg.py` → `/work/tf_sub24k_hvg1024.h5ad`，23,166 细胞 × 1,024 基因），再 `--max-len 1024` 全量送入。

### 2.3 算力预算（3090 24 GB，实测）
- 1,024 基因/细胞、batch 2、解冻最后 2 块：**约 0.22 s/细胞**（前向+反向；fold0 两 epoch 共 507 s）。
- cell-cap 100/病人 × 12 训练病人 = 1,200 细胞/折/epoch → 约 4.5 min/epoch。
- 4 折 × 2 epoch ≈ 35 min/配置；real + shuffle（1 epoch）≈ 50 min。

### 2.4 运行命令
```bash
docker run --rm --gpus all -v /work:/work --entrypoint python -e TORCHDYNAMO_DISABLE=1 \
  172.16.50.43/liangyu/transcriptformer:v0.6.0 /work/tf_finetune.py \
  --h5ad /work/tf_sub24k_hvg1024.h5ad --ckpt /work/tf_ckpt/tf_sapiens \
  --folds 4 --epochs 2 --cell-cap 100 --batch-size 2 --max-len 1024 \
  --unfreeze-last-n 2 --out /work/ft_u2_hvg.json
```
对照：同命令加 `--shuffle-labels --epochs 1`。评估同时报「每折最优 epoch」与「最后一 epoch」两套 pooled AUC，后者不含 epoch 选择偏差。

## 3. 结果

### 3.1 无权重 BCE 会塌到多数类（第一轮，失败但必须记录）

配置：4 折、2 epoch、cell-cap 100、max-len 1024、解冻最后 2 块、`head_lr=1e-3`、`BCEWithLogitsLoss()` 无 `pos_weight`。

```
[fold0] ep0 loss=0.8405 val_auc=0.0000  ep1 loss=0.6527 val_auc=0.3333
[fold1] ep0 loss=0.7667 val_auc=0.5000  ep1 loss=0.6330 val_auc=0.5000
[fold2] ep0 loss=0.9398 val_auc=0.3333  ep1 loss=0.7807 val_auc=0.0000
[fold3] ep0 loss=0.9525 val_auc=nan     ep1 loss=0.7991 val_auc=nan
SUMMARY pooled_auc=0.34375  pooled_auc_final=0.16667
```

16 个病人的最终得分全部落在 0.542–0.999（`P13` 0.542、`P20` 0.754，其余 >0.88），**预测几乎是常数**。12 MPR : 4 non-MPR 的类别失衡下，细胞级 BCE 直接学到“全部判 1”，此时 pooled AUC 只由小数点后第三位的抖动决定，0.34/0.17 没有任何生物学含义。

结论：**细胞级弱监督必须做类别平衡**，否则 AUC 是伪指标；后续所有结果都加 `pos_weight = n_neg/n_pos`（=0.273）并同时打印病人得分的 spread 作为塌缩检查。

### 3.2 三种配置全部失败（n=16）

统一设置：4 折按病人分组、cell-cap 100（1,600 细胞）、max-len 1024（HVG）、batch 2、`pos_weight=n_neg/n_pos`。pooled AUC 是把 4 折的留出病人得分拼起来、对 16 个病人算一次 AUC；`final` 指最后一 epoch（不做 epoch 选择）。

| 配置 | 折间 AUC (mean±sd) | pooled（best epoch） | pooled（final） | 病人得分范围 |
|---|---|---:|---:|---|
| 解冻最后 2 块，无 `pos_weight` | 0.042 ± 0.605 | 0.344 | **0.167** | 0.54–0.999（近常数） |
| 解冻最后 2 块，`pos_weight=auto` | 0.042 ± 0.605 | 0.406 | **0.229** | 0.84–0.996（P13 0.41、P20 0.55） |
| 同上 + 打乱病人标签（对照） | 0.042 ± 0.650 | 0.344 | 0.500 | — |
| 冻结主干 + 只训头 | 0.188 ± 0.703 | 0.438 | **0.292** | 0.60–0.98（近常数） |

- 折间 AUC 的 mean 被「整折只有一类」的第 4 折拉成 nan/哨兵值，不能单独看；**以 pooled 为准**。
- 三个真实配置的 pooled 全部 **低于 0.5**，与打乱标签的对照（0.344 / 0.500）无法区分。
- 每个配置的 16 个病人得分都挤在 0.6–0.99（或 0.54–0.999），spread 0.006–0.032，说明**模型没有学到可迁移的方向，只是把 logit 推到饱和**；此时 AUC 由小数点后第三位决定，0.17–0.44 都不代表“反向预测”。

### 3.3 为什么失败：头容量 vs 样本量

同一批数据、同一批嵌入，docs/101 的「冻结嵌入 → PCA(10) → LogisticRegression」拿到 **0.646**（上皮子集，n=16，p=0.18），而这里 2048→1 的线性头只有 0.29–0.44。差别不在表征，在**参数量**：

- 线性头 2,049 参数 / 1,600 细胞 / 4 折 → 每折 1,200 个样本拟合 2,049 个参数，必然拟合病人特异的 nuisance 方向（文库大小、细胞类型构成、批次），留出病人上直接反号。
- PCA(10) 把 2,048 维压到 10 维（≈20 个自由度），才是这个样本量能支撑的容量。
- 解冻主干只是把可训练参数从 2k 抬到 ~10M，结果更差（0.167 vs 0.229），符合“样本量决定上限”的判断。

**结论：在 n=16 上，TF 微调不是一个可用的方案。** 可用的只有「冻结嵌入 + 强降维 + 正则化分类器」，而它也没有过显著性（p=0.18）。要把微调变成有意义的实验，样本量至少要 40–60 例（见 §5）。

### 3.4 复现命令

```bash
# 真实标签（类别平衡）
bash /work/run_ft_bal.sh          # → /work/ft_bal.json
# 打乱标签对照（同脚本内 RUN2）    # → /work/ft_bal_shuf.json
# 冻结主干
bash /work/run_ft_frozen.sh       # → /work/ft_frozen.json
```
### 3.5 对照

| 参考 | pooled AUC | 说明 |
|---|---:|---|
| 冻结嵌入 + PCA + LogReg（docs/101） | 0.646 | 上皮子集，n=16，置换 p=0.18 |
| 4 签名 LOOCV（docs/98） | 0.604 | T/NK 签名，n=16 |
| 本节微调（最好一档） | 0.438 | 冻结主干 + 头，n=16 |

## 4. 已知局限
1. 只有 16 例有疗效标签，病人级 K 折每折仅 4 例验证，AUC 只能取 0/0.33/0.67/1 等离散值，单折 AUC 基本没有信息量（故以 pooled 为准）。
2. 细胞级弱监督：同一病人所有细胞共享一个标签，模型可能学到病人特异批次而非疗效；`pos_weight` 只缓解类别失衡，不消除 nuisance 学习。
3. 用 1,024 个 HVG 而非官方 2,047 基因（算力所限），长尾基因未参与。
4. 单卡 3090，无超参搜索；lr/epoch 是先验设定，未做嵌套 CV。
5. 只跑了「解冻最后 2 块」与「全冻」两种策略；PR #61 的多阶段冻结（先 aux、再顶层、再全解冻）未实现。

## 5. 下一步（要有意义的最小实验）

1. **扩样本到 40–60 例**：当前 16 例（12 MPR / 4 non-MPR）连 4 折都撑不满。目标 40 例以上、两类各 ≥10，才谈得上病人级 CV 和显著性。
2. **对齐 PR #61 的训练语义**：多阶段冻结（先只训 aux → 再解冻顶层 → 最后全解冻）、`--expanded-assay-vocab`、OOM dataloader；我们现在的两档冻结只是它的子集。
3. **头容量必须受控**：2048→1 线性头在 1,600 细胞上必然过拟合。可行做法是瓶颈头（2048→16→1）或先 PCA 再线性，与 docs/101 的口径对齐后才可比。
4. **评价要 pooled + 置换**：4 例/折的单折 AUC 是离散噪声，必须 pooled 到全部病人，并跑 ≥200 次标签置换给 p 值。
5. **不要指望微调带来机制**：TF 是观察性图谱模型，没有扰动/药物条件化接口；即便微调出分类器，它给的是相关性打分，不能替代 CellGemma 的扰动预测。
