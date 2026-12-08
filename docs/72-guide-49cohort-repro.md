# 72 · 对照《CellGemma_49Cohort_Finetune_And_Eval_Guide.md》并实测其方案

来源：`D:\虚拟细胞\CellGemma_49Cohort_Finetune_And_Eval_Guide.md`（407 行，v2.0）。它显然是基于我们前几天的结论写的（明确引用了「r=0.472 回均值伪信号」），方向与我们一致；本文记录**差异**与**按它的方案实测的结果**。

## 1. 与我们实现一致的部分（无需改）

| 指南 | 我们现状 |
|---|---|
| 剔除 `Normal` | `qs_export.R --auto-pair` 只取 Pre/Post，`cohort.py` 里 Normal 不参与 |
| 患者级 5 折切分 | `v2_decoder_cv.py`、`deploy_eval.py` 均按 `P_ID` 切 |
| 条件级评估 + 三基线（模型/先验/回均值） | `meanrev_cond.py`、`docs/65` |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`、`USE_HUB_KERNELS=NO` | 已是容器默认环境变量 |
| 目标残差化（减 `ct_prior`） | `train_decoder --x-base prior --prior cellline` 已做 |

## 2. 与我们实现不一致、且指南有误的部分

| 指南 | 事实 |
|---|---|
| 「49 例肺癌新辅助队列」 | 我们的图谱是 **42 个病人、88 个样本**，其中 **18 个有 Pre+Post 配对**（13 Pre-only、11 Post/Normal-only）。「49 例」与 `P_ID` 实际取值不符 |
| `sc.read_h5ad` + `scanpy` 预处理 | 原始数据是 Seurat `.qs`（36,137 × 502,208），必须走 `qs_inspect.R`/`qs_export.R`；没有 h5ad |
| 「2,619 参数 MLP」 | 其代码 `Linear(8→32)+LN+ReLU ×2 + Linear(32→1)` 实际 **1,505 参数**；2,619 是官方 13 维 decoder 的数 |
| 「非对称 MSE + 余弦，α=10」 | 论文的非对称 MSE 惩罚的是**过冲**（`α=50 when |δ̂|>|δ|`），不是符号不匹配；余弦项论文没有 |
| 「`min_new_tokens=512`」 | 我们测过：模型自然 EOS 中位 512 token（≈512 条），强制下限只会让短列表变长、不增加信息（E-N1 头截断阴性） |
| 「CellMap 过滤低置信度细胞」 | 该工具/注释我们队列没有，无法执行 |

## 3. 按它的「去混淆 8 维 decoder」实测（E-N18）

实现：`code/scripts/pipeline/guide_deconf_cv.py`（5 折患者级 CV；特征 `[sign, 1/rank, 1−rank/L, L/1000, ct_mean_pre, ct_prior, sign×sign(prior), |prior|]`；目标 `Δ − ct_prior`；预测 `ct_prior + resid`；79 个条件、17 个病人、15 epochs 全批训练）。

| 指标 | 值 |
|---|---:|
| r_model | **0.2917** |
| r_prior（免训练先验） | 0.3290 |
| r_meanrev（免训练回均值） | **0.5449** |

结论：**按指南的输入端去混淆（用 `ct_mean_pre` 替换个体 `x_pre`）并不能救回模型**——它仍输先验 0.04、输回均值 0.25。原因不在输入，而在**目标**：`Δ = post − pre` 本身含 `−(pre − μ)` 的回归项，只把 `pre` 从输入里拿掉、目标里仍留着它，模型照样能从列表与先验的组合里拟合出这部分结构。

## 4. 因此需要补的一步（指南缺的）

目标端也要扣回均值：

```
Δ_clean = Δ − ct_prior − β·(pre − ct_mean_pre)
```

其中 `β` 用训练折内最小二乘估计（不是常数 1）。我们就此把 `meanrev` 从「对照基线」升级为「目标的一部分」，然后再训 decoder；若 `r_model` 仍不过 `meanrev`，则本队列的 CellGemma 幅度预测应正式判负。

## 5. 可采纳

- 患者级 5 折 + 三基线门禁（与 `docs/58` 一致）→ 已采纳；
- 免疫细胞因子 Prompt 模板（PD-1 无 SMILES 的问题）：值得试一次（`perturbation` regime 已有，可换文本）；
- 「禁止在全量数据上提前算 `ct_mean_pre`/`ct_prior`」的泄露铁律 → 已遵守。
