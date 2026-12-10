# 103 · TranscriptFormer：能否微调 + 似然打分实测

> 回答用户 2026-12-10 提问「TF可以微调吗？似然打分同步做一下」。
> 代码事实基于 `/work/transcriptformer-0.6.0`（镜像 v0.6.0 内置）。

## 1. 能不能微调：能，但 v0.6.0 没有现成训练入口

| 问题 | 代码事实 |
|---|---|
| 有 train CLI 吗 | **没有**。`cli/` 只有 `download_artifacts.py`、`download_data.py`、`inference.py`。 |
| 模型可训练吗 | 可以。`model/model.py:39` 的 `class Transcriptformer(pl.LightningModule)`，`forward(batch: BatchData, embed: bool = False) -> dict`（`model.py:250`），输出 logits + counts。 |
| 损失 | `model/losses.py`：`ZTP_NLL`（基因计数 NLL）+ `CrossEntropyLoss`（基因身份），预训练是「按给定表达预测下一个基因的身份与计数」。 |
| 官方立场 | 只发布推理权重与推理 CLI；微调需自己接训练循环（写 `Trainer.fit` 或手写 torch loop，复用模型 forward + criterion）。 |

三种可行接法（按本项目样本量排序）：

1. **冻结主干 + 新分类头**（推荐先用）：`run_inference` 取 `obsm["embeddings"]`（2048 维）→ 病人级聚合 → LOOCV 线性头。等于已做过的「探针」，不是微调。
2. **LoRA / 只解冻顶层**：在 `transformer.layers[-2:]` 加 LoRA，接 2–4 分类头，配对 pre/post 或疗效标签做有监督训练；抗过拟合、可回退。
3. **全量 SFT**：对 16 例（12/4）几乎必过拟合；需要 ≥40–60 例配对病人 + 嵌套 CV 才有意义。

> 关键限制：本队列只有 16 例有疗效标签、18 例有 pre/post 配对，且 TF 词表是基因身份+计数，不是疗效 token；疗效监督只能加在池化后的读出层，不能当「下一个基因」直接喂进去。

## 2. 似然打分：能算，但不能当「真实性分数」用

### 2.1 开启方法（踩坑）
- 输出键是 `model.inference_config.output_keys`，只能改 hydra 实际读取的 yaml：`/opt/transcriptformer/src/transcriptformer/cli/conf/inference_config.yaml`，加 `- llh`。
- `--config-override 'model.inference_config.output_keys=[embeddings,llh]'` 变成字符串 → `KeyError: '['`，无效。
- 结果在 **`adata.uns["llh"]`**（DataFrame），不是 obs。
- `ZTP_NLL.forward()`（`losses.py:95-132`）：`nll = -counts*log(mu) + log_norm(mu) + lgamma(count+1)` → **名字叫 llh，实际是 NLL，越低越符合模型预期**。

### 2.2 对照实验（GSE343205 129 个 bulk 伪细胞）

| 变体 | NLL 均值 ± std |
|---|---|
| 真实谱 real | 1.3240 ± 0.1047 |
| 基因列打乱 shufgene | 1.9084 ± 0.2077 |
| counts 在基因间打乱 scramble | 1.9135 ± 0.2083 |
| dropout50 | 1.2871 ± 0.0896 |
| poisson 重采样 | 1.8200 ± 0.1011 |
| 全体均值谱 meanprof | **0.6083 ± 0.0000** |
| lognorm 乘性噪声 | 1.9689 ± 0.1290 |

real vs shufgene 的 AUC ≈ 0.007（模型能完美识别基因错配）。但 **meanprof 的 NLL 最低** → NLL 主要度量「计数序列的可预测性/平滑度」，平滑均值谱得分最高，**不等于生物真实性**。

### 2.3 生成列表的相对打分（本轮新做）
- 输入：`repro-repo/runs/20261202-1522-g2-length/gen/b4096_s0.txt`（`+gene/-gene`，2048 token，映射出 959 up / 885 down）。
- 构造：取 `/work/tf_pre_16.h5ad` 中 P12 的 pre 伪 bulk（48,480,500 counts），up ×2、down ×0.5 → `gen`；同数量随机基因同样处理 → `rand`；原谱 → `real`；counts 全打乱 → `shufcnt`。
- batch=1、3090 单卡，4 次推理：

| 变体 | NLL |
|---|---|
| gen（生成列表扰动） | **6.0977** |
| rand（随机基因扰动） | 6.1307 |
| real（原 pre 谱） | 6.1261 |
| shufcnt（计数打乱） | 7.7287 |

- gen 比 rand 低 0.033（约 0.5%），远小于 shufcnt 的 +1.60（26%）。
- 10 个随机种子对照（rand11–rand20）已完成（日志 `/work/logs/rand_llh.log`）：

| 统计 | 值 |
|---|---|
| gen NLL | 6.0977 |
| rand NLL（11 个对照，含原始 rand） | mean 6.1373 ± sd 0.0162（range 6.1066–6.1614） |
| Z | −2.447 |
| 置换 p（含自身 (r+1)/(n+1)） | **0.083** |

- gen 低于全部 11 个随机对照，方向上是「生成列表的 NLL 系统性偏低」，但 p=0.083 未过 0.05 门槛（11 个对照的分辨率下限就是 1/12≈0.083）；**只能算趋势，不能判定显著性**。
- 即便显著，方向也需谨慎解读：NLL 更低 = 计数序列更「可预测/平滑」，不等于生物更真实（见 2.2 meanprof 反例）。
- 注意：×2/×0.5 是近似模拟，**不是 decoder 的真实 δ̂**；212box 上 decoder 权重已清。严格评估须用 decoder 产出 delta 再重跑。

## 3. 结论
1. 微调可行但无官方入口，首推「冻结主干 + LoRA/顶层解冻 + 疗效读出层」；n=16 只够做探针，不够全量微调。
2. 似然打分能跑通，NLL 对基因身份错配极敏感（AUC≈0.007），对「表达谱是否真实」不敏感（平滑均值谱得分最低）。适合相对一致性检验，不适合做疗效判据。
3. 生成列表的 NLL 比 11 个随机对照低（p=0.083，趋势但未过门槛），且幅度仅 0.65%；不能说生成列表「更真实」，只能说其基因选择不是随机的。
4. 把 TF 用于疗效，扩队列到 40–60 例比调模型更重要。
