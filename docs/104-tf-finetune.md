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

（运行中，落盘后回填）

| 配置 | 折间 AUC (mean±sd) | pooled AUC | 备注 |
|---|---|---|---|
| 解冻最后 2 块 + 头 | | | 真实标签 |
| 同上 + 打乱标签 | | | 对照 |
| 参考：冻结嵌入 + PCA + LogReg（docs/101） | — | 0.646（上皮子集） | n=16 |
| 参考：4 签名 LOOCV（docs/98） | — | 0.604 | n=16 |

## 4. 已知局限
1. 只有 16 例有疗效标签，病人级 K 折每折仅 4 例验证，AUC 方差极大（4 例时 AUC 只能取 0/0.33/0.67/1 等离散值）。
2. 细胞级弱监督：同一病人所有细胞共享一个标签，模型可能学到病人特异批次而非疗效。
3. 512 基因截断（官方用 2,047），为省算力牺牲了长尾基因。
4. 单卡 3090，无法做真正的超参搜索；学习率/epoch 数是先验设定。
