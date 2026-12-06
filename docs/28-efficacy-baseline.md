# 28 · 疗效基线模型（治疗前表达签名，可部署）

目的：给队列项目一个**诚实、可复跑的基线**，后续任何 CellGemma 驱动的疗效预测都必须先超过它。

## 1. 输入特征

14 组表达签名（组内基因均值，log1p 空间）+ 5 个「分区占比」（签名基因和内 / 全基因和）：`t_cell_inflamed, ifng, cytolytic, checkpoint, antigen_presentation, proliferation, tgf_beta, emt, myeloid, t_cell, b_cell, stromal, epithelial, chemoresistance`，以及 `share_{t_cell, myeloid, epithelial, stromal, b_cell}`。

特征取自**治疗前（Pre）伪 bulk**：按 `P_ID` 汇总该病人所有 Pre 条件（按细胞数加权），所以一个病人一个向量。

## 2. 评估（病人级切分，不是细胞级）

- 模型：`LogisticRegression(C=1.0, class_weight="balanced")` + `StandardScaler`，固定超参，不做调参（17 人调参=过拟合）。
- **10 次重复 × 4 折病人级 CV**，每次把 17 个病人分成 4 折、汇总 OOF 后算一个 pooled AUROC：

| repeat | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| AUC | .692 | .788 | .558 | .577 | .712 | .731 | .769 | .808 | .635 | .654 |

- **均值 0.692 ± 0.082**；对 OOF 分数做 5,000 次病人 bootstrap：**95% CI [0.400, 1.000]**。
- 校准：Brier 0.189，校准斜率 0.74（偏保守/回归均值）。
- 参照：13 个 decoder 特征 0.534（20 次重复 4 折）、生成列表统计 ≤0.48。

样本量只有 17 人（13 MPR / 4 non-MPR），4 个阴性意味着 AUROC 的分辨率极限就是 0.25 一格；**结论只能表述为「方向性证据，CI 很宽」，不能做产品承诺**。

## 3. 部署产物

`projects/zuominglei/efficacy_baseline.json` 内含 `final_model`：`scaler_mean / scaler_scale / coef / intercept / median_fill`。对新的 Pre 伪 bulk 只需：

```python
f = expr_features(profile, gene2idx)          # code/scripts/pipeline/efficacy_v2.py
x = np.array([f.get(c, med[c]) for c in cols])
z = (x - mean) / scale
logit = z @ coef + intercept
p_mpr = 1 / (1 + exp(-logit))
```

注意：概率未做 Platt/isotonic 重标定（17 人做不了），只适合排序。

## 4. 结论与用法

1. 本队列的 MPR 信号主要来自**治疗前微环境表达**（cytolytic 0.769、proliferation 0.769、EMT/stromal 0.712）。
2. CellGemma 生成列表 → decoder 特征在该队列上无信号（0.534），**不能替代**这个基线。
3. 任何新方法（含微调）都应在同一套病人级 CV 下与 0.692（CI 0.40–1.00）比较，并报告配对 bootstrap 差值而不是单点 AUC。

## 5. 复跑

```bash
# 212, container cellgemma
python code/scripts/pipeline/efficacy_baseline.py \
    --pseudobulk data/curated/zuominglei_pb \
    --labels projects/zuominglei/labels.csv \
    --repeats 10 --folds 4 --bootstrap 5000 \
    --out projects/zuominglei/efficacy_baseline.json
```
