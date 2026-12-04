# 项目：自有数据微调（finetune）

**目标**：用自己的扰动/药物数据训一个数据集专属的 ExpressionDecoder（官方每个 decoder 只有 11.8 KB、约 2.5k 参数），让 CellGemma 的生成列表在**本数据集**的尺度上落成表达值。

**两种微调对象**：

| 对象 | 成本 | 适用 |
|---|---|---|
| ExpressionDecoder（本目录默认） | 单卡分钟级 | 数据 200–5,000 条件；只想让输出对齐本数据集 |
| 主模型 SFT（Gemma 4 E4B + PLE） | 数十 GPU·h 起 | 需要新任务格式/新物种；暂不做 |

## 数据门槛

- ≥ 200 个条件值得训；每条件 ≥ 10 细胞才能做 k=3 的 balanced k-means；
- < 50 个条件不要训，直接用官方最接近的 decoder + 本数据集 Δ̄ 先验；
- 治疗前后配对数据：`治疗后 − 治疗前 = 真实 δ`，`x_base = 治疗前表达`，按**病人**留出验证。

## 五步流程

```bash
# 1) pseudobulk：[条件, 3 个 pseudobulk, 基因]
python code/scripts/build_pseudobulk.py --h5ad data/raw/mydata.h5ad \
  --perturbation-key perturbation --control control \
  --k 3 --depth 12441 --control-cells 360 --out data/curated/mydata_pb.npz

# 2) 生成基因列表（每条件 5–10 条）
python code/scripts/paper_repro.py --pseudobulk data/curated/mydata_pb.npz \
  --model model/weights --decoder model/decoders/norman \
  --auto-targets 200 --samples 5 --out projects/finetune/runs/$(date +%Y%m%d-%H%M)-gen

# 3) 训 decoder（1 epoch、lr 1e-3、非对称 MSE α=50）
python code/scripts/train_decoder.py --pseudobulk data/curated/mydata_pb.npz \
  --outputs projects/finetune/runs/<上一步> --out model/decoders_custom/mydata \
  --task-index 7 --epochs 1

# 4) 留出扰动验证
python code/scripts/replicate.py --pseudobulk data/curated/mydata_pb.npz \
  --labels <留出条件> --model model/weights --decoder model/decoders_custom/mydata \
  --samples 5 --out projects/finetune/runs/$(date +%Y%m%d-%H%M)-val
python code/scripts/analyze_vectors.py --run <同上> --pseudobulk data/curated/mydata_pb.npz

# 5) 用新 decoder 做预测
python code/scripts/predict_drug.py --control-tsv <control.tsv> \
  --model model/weights --decoder model/decoders_custom/mydata \
  --drug-name X --concentration "1 uM" --cell-name Y --samples 5 --out <run>
```

`make pb / gen / train-decoder / eval-decoder` 是对上面的封装。

## 验收门（对齐 `PREREGISTRATION.md`）

1. **NR ≥ mean-shift + 0.05**，且 ≥ 1.3 × mean-shift；
2. bootstrap 下界 > 0；
3. 按扰动（或病人）切分，泄漏检查 < 0.15；
4. 训练日志 `train_log.json` 与模型同目录保存（数据版本、超参、验证指标）。

偏差超过门限时先查三件事：pseudobulk 的 k 与深度是否与官方一致（12,441）、`task_index` 是否与 prompt 的 regime 匹配、`x_base` 是否用同一 log1p 口径。

## 成本参考

| 步骤 | 时间（RTX 3090） |
|---|---|
| pseudobulk（105 条件 × 3） | ~3 min |
| 生成 200 条件 × 5 条 | 3–10 GPU·h（batch 8 时） |
| 训 MLP | 秒级 |
| 留出验证 20 条件 | ~1 GPU·h |
