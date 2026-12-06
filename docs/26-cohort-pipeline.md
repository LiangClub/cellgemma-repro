# 26 · 队列数据管线（zuominglei 图谱：疗效预测 + 微调）

> 目标：用 `all_cluster.qs`（14.96 GB，Seurat 对象）做两件事——
> ① 用现有 CellGemma decoder（MLP）预测「化疗 + 替雷利珠单抗」的疗效；
> ② 基于该图谱微调，再验证效果。
>
> 所有计算在 212 容器内（`172.16.50.43/liangyu/cellgemma:latest`，`/work` = 项目根）。本地只做编辑与镜像。

## 1. 数据与列含义（用户给定）

| 列 | 含义 | 用法 |
|---|---|---|
| `Anno` | 亚群细分注释 | 可选细胞类型层，用于分层 |
| `celltype` | 大群注释 | 主细胞类型层（pseudobulk 分组键） |
| `Group` | 治疗前后 | `pre` / `post` |
| `PEffect2` | 疗效 | 病人级标签（二分类/有序） |
| `P_num` | `3` = 前后配对 | 配对子集与微调目标 |

药物：**化疗 + 替雷利珠单抗**，剂量为统一临床标准（prompt 里写成
`chemotherapy + tislelizumab` / `clinical standard dose`）。

## 2. 管线（全部可复跑）

```
all_cluster.qs
   │  qs_inspect.R      （结构、列基数、交叉表 → 00..05）
   │  qs_export.R       （CP10K+log1p 或定深 → 按 patient×Group×celltype 求均值）
   ▼
pseudobulk_mean.mtx + genes.txt + groups.csv
   │  cohort.py build   → dataset .npz（conditions × genes）
   │  cohort.py gen     → CellGemma 生成「+GENE/-GENE」列表（每个 pre 条件 M 条）
   │  cohort.py features→ 多 decoder 解码 + 签名打分 → features.csv
   │  cohort.py efficacy→ 病人级分组 CV + 逻辑回归 → AUROC
   ▼
results：features.csv / auc.json / predicted.csv
```

命令（容器内）：

```bash
# 1) 导出 pseudobulk
Rscript code/scripts/pipeline/qs_export.R \
  --qs data/raw/zuominglei/all_cluster.qs --out data/curated/zuominglei_pb \
  --patient-col patient --group-col Group --pre pre --post post \
  --celltype-col celltype --min-cells 10 --target-depth 10000

# 2) 建数据集
python code/scripts/pipeline/cohort.py build \
  --pseudobulk data/curated/zuominglei_pb --out data/curated/zuominglei.npz --name zuominglei

# 3) 生成（每个 pre 条件；细胞系先验用 tahoe 的 mean_delta_global）
python code/scripts/pipeline/cohort.py gen \
  --pseudobulk data/curated/zuominglei_pb --out projects/drug-response/runs/zuominglei-gen \
  --group pre --samples 5 --max-new-tokens 2048 --batch-size 2 \
  --regime cellline --prior-json model/decoders/tahoe/mean_delta_global.json \
  --drug-name "chemotherapy + tislelizumab" --drug-concentration "clinical standard dose"

# 4) 特征（多 decoder + 免疫/化疗签名）
python code/scripts/pipeline/cohort.py features \
  --pseudobulk data/curated/zuominglei_pb --gen-dir projects/drug-response/runs/zuominglei-gen \
  --decoders tahoe,sciplex,l1000,dong,parse,tisch --task-index 7 \
  --out projects/drug-response/features.csv

# 5) 疗效模型（病人级切分）
python code/scripts/pipeline/cohort.py efficacy \
  --features projects/drug-response/features.csv --labels labels.csv \
  --out projects/drug-response/auc.json
```

## 3. 为什么这样设计（来自 docs/24、25 的证据）

1. **不许用行级随机切分**：同一病人的细胞/基因必泄漏。`cohort.py efficacy` 用
   `StratifiedGroupKFold(groups=patient)`，`train_decoder.py` 默认 `--split-by condition`。
2. **多重 decoder + 签名特征**：第三方复现显示没有任何微调稳定打赢 mean-shift，
   所以主特征是「δ 与已知响应签名（IFN-γ18、细胞溶解、耗竭、抗原呈递、TGF-β 排斥、
   增殖、化疗损伤、凋亡）× 多 decoder」的稳定性，而不是单点幅度。
3. **幅度不可信则用方向**：仓库实测符号正确率 0.95、幅度残差相关 0.15；因此特征以
   方向/覆盖率（`sigfrac_*`、`n_listed`、`pred_up/down`）为主，`pred_l2` 只做辅助。
4. **先验必须与 decoder 同源**：`--prior-json` 传的就是该 decoder 自带的
   `mean_delta_global.json`，避免「tahoe 权重 + norman 先验」这种错配。

## 4. 微调计划（数据只允许小样本）

- 若 `P_num=3` 的配对病人只有 3 例 → **不做全参/LoRA**（3 个条件拟合 2,619 参数必然过拟合），
  改为：
  - **decoder 微调**：按病人留一（3 折），训练集 2 个病人的 (patient×celltype) 配对
    Δ 作为目标，`train_decoder.py --split-by condition --epochs 1 --alpha 50`；
  - 报告必须同时给「零样本 decoder」与「微调 decoder」在同一折上的 NR/r，并给置换检验；
  - 用 docs/25 §1 的门槛：NR ≥ mean-shift + 0.05 且 ≥1.3× 才算「有效」。
- 若还有未配对但带 `PEffect2` 的病人（pre-only）→ 只进疗效预测，不进微调。

## 5. 已完成的工程验证（2026-12-06）

- `cohort.py` 全链路在合成数据上跑通：`build`（40 条件×60 基因）→ `gen`（真模型，2 条件×1 条，
  6–7 KB 列表）→ `features`（真 tahoe decoder + 9 组签名）→ `efficacy`（6 病人、3 折、AUC 0.26）。
- `infer.generate_batch` 支持 `batch_size` 分块（长队列不必一次性进显存）。
- `train_decoder.py` 修 4 个 bug：rank 减 1、按条件切分、`input_dim=13`、raw/log 空间断言。
- 传输：test(172.16.10.1) → 212 走 8 路自愈脚本（`tools/tx.sh`，staging 用 ASCII 路径
  `/mnt/ssd/genecloud_wushan/liangyu/tmp_zuominglei`，完成后 `finalize_transfer.py` 拼装并搬进
  项目树）。实测跨站点入口带宽 ~0.9 MB/s，14.96 GB 约 4–5 h；中断会自动从已写字节续传。
