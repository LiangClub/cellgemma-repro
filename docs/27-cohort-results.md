# 27 · zuominglei 队列：疗效预测与 decoder 微调结果

数据：`all_cluster.qs`（14.96 GB，2026-12-06 从 test 机迁到 212，md5 `0d5825ec38bc2e0cb013cdfc53bd3d8f`）
脚本：`code/scripts/pipeline/{qs_inspect.R, qs_export.R, build_cohort_pairs.py, cohort.py, efficacy_v2.py, eval_cohort_decoder.py}`

## 1. 队列结构（qs_inspect.R）

| 项 | 值 |
|---|---|
| 细胞 × 基因 | 502,208 × 36,137 |
| 病人 / 样本 | 42 / 88 |
| Group | Pre 168,910 · Post 155,500 · Normal 177,798 |
| PEffect2（细胞级） | MPR 266,627 · non-MPR 140,133 · NA 95,448 |
| P_num=3（有前后配对） | 18 个病人，全部 Pre+Post |
| celltype | Myeloid 199,946 · Tcell 117,486 · Epithelial 101,258 · Bcell 54,249 · Stromal 29,269 |
| Anno（亚群） | 47 类 |

病人级标签（`labels.csv`）：**MPR 18 人 / non-MPR 9 人 / 无标签 15 人**；其中「既有前后配对、又有疗效标签」= **17 人（13 MPR + 4 non-MPR）**，这是所有疗效模型的有效样本量。

## 2. 伪 bulk 与配对

- `qs_export.R`：按 `P_ID × Group × celltype` 分组，组内 balanced k-means（k=3，50 PCA）→ 簇内 counts 求和 → 归一到深度 12,441 → log1p → 组内均值。
- 428 组、保留 396 组（min_cells=20），耗时 **14 min**，输出 `pseudobulk_mean.mtx`（36,129×396）、`paired_delta.mtx`、`pairs.csv`。
- `build_cohort_pairs.py` → `pairs.npz`：**81 对**（病人×细胞类型），mean |Δ| 0.033、中位 0.031。

## 3. 生成（CellGemma，全部在 212 容器内）

- 141 个 Pre 条件 × 1 条，prompt 用 `global` regime + tahoe 的 `mean_delta_global.json` 作先验，2048 token、batch 4；总耗时约 75 min（含 12 s 模型加载）。
- 产物 `projects/zuominglei/gen_pre/`，13 个 decoder 解码得到 `features.csv`（1,833 行 = 141×13）。

## 4. 结果一：现成 decoder 对「治疗前后真实变化」几乎无预测力

`eval_cohort_decoder.py`，top-500 变化基因上算 Pearson：

| decoder | r(prior, Δ) | r(model, Δ) | 符号一致率 | top-100 重叠 |
|---|---:|---:|---:|---:|
| tahoe | 0.054 | **−0.032** | 0.581 | 0.031 |
| tisch | 0.041 | −0.021 | 0.572 | 0.022 |
| sciplex | −0.008 | −0.026 | 0.576 | 0.028 |
| l1000 | 0.007 | −0.011 | 0.593 | 0.024 |
| k562 | 0.100 | −0.029 | 0.489 | 0.028 |
| norman | 0.053 | −0.030 | 0.487 | 0.033 |

（n=81 对；held-out 病人子集 n=19 上同样为负。）

## 5. 结果二：微调 decoder（病人留出）

`train_decoder.py`：配对模式（`x_base`=该病人 Pre 谱，target=Post−Pre），42,987 行 / 81 个列表，2 epoch、lr 5e-4、batch 4096，按病人留出 4/18。

- 训练：loss 57.82 → 57.60，val（raw 空间）rmse 7.87、r 0.714 —— 这个 r 是「拟合了目标尺度」的假象，不代表泛化。
- **留出病人（P06/P11/P13/P15）上评估**：微调 decoder **r_model = −0.021**，仍低于先验（0.04–0.10），top-100 重叠 0.036。
- 结论：**在 81 对、单条生成列表的条件下，微调 decoder 不能把「无特异性的列表」变成「有特异性的治疗反应」**，与 cellgemma-brain、anndata-cellgemma 的公开结论一致。

## 6. 结果三：疗效预测（MPR vs non-MPR，按病人留一）

`efficacy_v2.py`，17 人（13/4），pooled AUROC：

| 特征族 | logreg | RF | GBDT |
|---|---:|---:|---:|
| **表达签名（pre-treatment）** | **0.692** | 0.385 | 0.500 |
| 生成列表统计（gen） | 0.212 | 0.481 | 0.058 |
| 两者拼接 | 0.308 | 0.327 | 0.192 |
| 13 decoder 特征（v1, `efficacy.json`） | 0.534（20 次重复 4 折） | — | — |

单变量（in-sample）最强的基线表达特征：**cytolytic 0.769、proliferation 0.769、EMT 0.712、stromal 0.712、B-cell share 0.673、checkpoint 0.654**；抗原呈递反而 0.365。

图：`docs/figures/fig_cohort_efficacy.png`。

## 7. 判读与限制

1. **CellGemma 在本队列上不提供疗效信号**：生成列表 → decoder 特征 AUROC 0.534 ≈ 随机；gen-only 特征更差。
2. **有信号的是治疗前微环境表达**（细胞毒、增殖、间质），logreg 0.69，但 4 个 non-MPR 让 95% CI 极宽（bootstrap 下界约 0.35），不足以做产品承诺。
3. 单变量 AUC 是 in-sample 的，正式结论需嵌套 CV；当前样本量只支持「方向性证据」。
4. 未使用 post 组织、未做 PFS/OS（元数据里没有），也未区分化疗与免疫治疗贡献。

## 8. 下一步（按性价比）

1. 把 15 个无标签病人找回疗效记录（若能补到 ≥30 人，AUROC 的 CI 才收得住）。
2. 用「治疗前表达签名 → 浅模型」做基线（本仓库已可复跑），CellGemma 只在「生成假设」层面使用，不作为预测器。
3. 若要继续微调：把 81 对扩到「病人×细胞类型×伪 bulk 重复」（每条件 3 个伪 bulk），并改用配对 delta 的 top-500 基因做加权目标。

## 9. 复跑

```bash
# 212, container cellgemma
python code/scripts/pipeline/build_cohort_pairs.py --pseudobulk data/curated/zuominglei_pb --out data/curated/zuominglei/pairs.npz
python code/scripts/pipeline/cohort.py gen --pseudobulk data/curated/zuominglei_pb --group Pre \
    --out projects/zuominglei/gen_pre --prior-json model/decoders/tahoe/mean_delta_global.json \
    --regime global --samples 1 --max-new-tokens 2048 --batch-size 4
python code/scripts/pipeline/cohort.py features --pseudobulk data/curated/zuominglei_pb \
    --gen-dir projects/zuominglei/gen_pre --task-index 7 --out projects/zuominglei/features.csv
python code/scripts/pipeline/efficacy_v2.py --pseudobulk data/curated/zuominglei_pb \
    --gen-dir projects/zuominglei/gen_pre --labels projects/zuominglei/labels.csv \
    --out projects/zuominglei/efficacy_v2.json
python code/scripts/train_decoder.py --pseudobulk data/curated/zuominglei/pairs.npz \
    --outputs projects/zuominglei/gen_pre --out model/decoders/zuominglei_ft \
    --task-index 7 --epochs 2 --lr 5e-4 --split-by patient --val-frac 0.2
python code/scripts/pipeline/eval_cohort_decoder.py --pairs data/curated/zuominglei/pairs.npz \
    --gen-dir projects/zuominglei/gen_pre --decoders tahoe,tisch,sciplex,l1000 \
    --finetuned model/decoders/zuominglei_ft --patients P06,P11,P13,P15 \
    --out projects/zuominglei/decoder_eval_heldout.json
```
