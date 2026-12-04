# 项目：论文复现（reproduction）

**目标**：用论文协议（pseudobulk → 结构化 prompt → ExpressionDecoder）在公开数据上复现 CellGemma 的 Pearson Δ / Normalized Recovery，判断与论文的差距来自实现还是能力。

**数据**：`data/raw/scperturb/`（Norman 2019、Replogle 2022 K562）；pseudobulk 见 `data/curated/` 与各 run 内 `pseudobulk.npz`。

**代码**：`code/scripts/{paper_repro,build_pseudobulk,replicate,analyze_vectors,analyze_tasks,rescore}.py`，内核在 `code/cellgemma_qa/`。

## run 索引

| run | 内容 | 关键结果 |
|---|---|---|
| `20261202-1230-g1` | G1 吞吐与输出契约 | 922 token/65 s、14–16 tok/s、峰值 15.9 GiB |
| `20261202-143344-g2-prompt` | G2 prompt 变体（k_source 1000/300/300+约束） | 靶基因 0/12，V2 有害 |
| `20261202-1522-g2-length` | G2 输出长度扫描 4096/6144/8192 | 8K 命中 rank 2,225、符号反 |
| `20261202-1646-g3-norman` | 首轮 12 靶 Norman（旧协议） | mean_r 0.167、NR −3.00 |
| `20261202-1740-g3-norman-deep` | 深版 2,900 细胞 | 0.189 / −1.10 |
| `20261202-1812-g3-norman-deep-m10` | M=10 | 0.230 / −0.91 |
| `20261202-1835-g3-norman-resid` | 残差解码 | 0.202 / −0.99 |
| `20261202-1919-g3-norman-meta` | 加细胞系描述 | 与 deep 逐位相同 |
| `20261203-0909-g3-norman-40` | 40 个单基因 CRISPRa | mean_r 0.185 vs 基线 0.439 |
| `20261203-1145-paper-norman` | 首个论文协议跑（伪 bulk bug 未修） | 已作废，见 docs/13 §8 |
| `20261203-1620-pb360` | 修正后的 Norman pseudobulk（105 条件×3） | 条件间相关 1.000→0.337 |
| `20261203-1630-paper-norman` | 修正协议 + Norman 10 靶 | 模型 0.485（α=1）/0.712（α=0.09），先验 0.69–0.71 |
| `20261203-1730-pb-k562` | Replogle K562 pseudobulk（2,049 条件×3） | 231 s 建完 |
| `20261203-1800-paper-k562` | K562 论文协议 | 先验 0.469、模型 0.478（+0.009） |

## 当前判定

- 契约（G0/G1）已钉死；**列表层信号强**（符号正确率 0.946、top-100 DE 召回 0.658）；
- **幅度层未复现**：两数据集模型对先验的增益 +0.02（Norman）/ +0.009（K562），论文报 0.49/0.45；
- 结论与未排除假设见 [`docs/13-paper-protocol.md`](../../docs/13-paper-protocol.md)。

## 复跑

```bash
# 重建 pseudobulk（以 K562 为例）
python code/scripts/build_pseudobulk.py --h5ad data/raw/scperturb/ReplogleWeissman2022_K562_essential.h5ad \
  --perturbation-key perturbation --control control --k 3 --depth 12441 \
  --control-cells 360 --out data/curated/k562_pb.npz

# 跑 20 个条件、5 条样本
python code/scripts/paper_repro.py --pseudobulk data/curated/k562_pb.npz \
  --model model/weights --decoder model/decoders/k562 \
  --auto-targets 20 --samples 5 --out projects/reproduction/runs/$(date +%Y%m%d-%H%M)-paper-k562
```
