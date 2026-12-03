# 13 · 论文协议复现（paper-protocol reproduction）

这一份文档记录「严格按论文 Section M.1–M.3 的协议」跑一次复现的实现方式。
与 `docs/09-first-replication.md` 的区别：

| | 09 首轮复现 | 13 论文协议复现 |
|---|---|---|
| 输入表达 | 单细胞 library-size 归一 + log1p | **micro-pseudobulk**（k=3, 50-d PCA, balanced k-means）→ 目标深度 12,441 → log1p |
| 先验 | Δ̄_global（全数据集均值） | **Δ̄_cell**（同细胞系跨扰动，留一法） |
| prompt regime | `global` | **`cellline`**（`Mean Cell Line prediction:`） |
| 基因注释 | 无 | STRING 前 20 条 `A functional B` + mygene 摘要 + 细胞系描述 |
| decoder 模式 | standard | **residual**（`y = max(0, x_ctrl+Δ̄) + δ`） |
| 指标 | 全基因 Pearson、top-k 掩码 | **DEG 掩码**（Wilcoxon ≥4.2 / FDR<0.05）+ split-half 上界 + NR |

## 为什么必须这样跑

1. **Cell sentence 是 top-1000 表达基因的排序**，不是全部基因；伪 bulk 之后的 `x_ctrl` 与单细胞均值尺度不同。
2. **先验决定任务**：论文 Table M.2 四种先验对应不同的 decoder one-hot 槽位；用错先验再套 task 7，残差会被放大成噪声。
3. **Pearson Δ 只在 DEG 上算**：全基因口径会被「大量高表达但不变的基因」主导，mean-shift 基线虚高，NR 分母也失真。

## 一键运行（212 上，容器内）

```bash
docker exec cellgemma bash -lc 'cd /work && export USE_HUB_KERNELS=NO && \
  python -u code/scripts/paper_repro.py \
    --auto-targets 10 \          # 或 --targets CEBPA,TP73,...
    --control-cells 1200 \
    --samples 2 --max-new-tokens 2048 \
    --out runs/20261203-1145-paper-norman'
```

产物：

```
runs/<ts>-paper-norman/
  prompt_<GENE>.txt          # 完整 prompt（可人工核对 Source / 先验 / Target）
  gen_<GENE>_s{0,1}.txt      # 模型原始输出（空格分隔的 +GENE/-GENE 列表）
  vectors_<GENE>.npz         # x_ctrl / x_base / delta_cell / true_delta / pred_delta / DEG 掩码
  results.jsonl              # 逐靶：wilcoxon/fdr/all/top1000 的 r、upper、NR
  summary.json               # 汇总（mean_wilcoxon_r、mean_wilcoxon_nr、mean_upper）
```

## 离线诊断（不开 GPU）

```bash
python code/scripts/analyze_tasks.py --run runs/<ts>-paper-norman
```

回答三件事：

1. **task 索引**：同一批生成用 task 0/1/2/3/7 重解码，哪个 `r` 最高；
2. **模型是否加值**：`residual_r = corr(δ, true−Δ̄_cell)`，>0 说明超出先验；
3. **文本本身有没有信号**：`sign_acc`（列表符号 vs 真实符号）、`rank_rho`（列表顺序 vs |真实效应|），完全不经过 decoder。

## 已踩过的坑

- `balanced_kmeans_groups` 曾把 `groups` 初始化成 m 个空 list 后又 append → 返回 2m 个簇（一半全零），pseudobulk 行数翻倍。**修法**：初始化为 `[]`。
- 模型输出是**单行空格分隔**，按行解析会得到 0 条。
- 大小写：h5ad 里是 `C19orf26`，输入 `C19ORF26` 需要归一。
- baseline 用零向量算 Pearson 会触发 `constant vector` → 用 Δ̄_cell 与实际真值的相关。
- heredoc 上传大文件会静默截断 → 用 `box_ssh.put_dir` + md5 校验。

---

## 8. 首次端到端跑通（2026-12-03，run `20261203-1145-paper-norman`）

### 8.1 配置
- 数据：Norman（scPerturb），control 1,200 细胞；105 个单基因 CRISPRa 条件各 3 个 pseudobulk（50-d PCA balanced k-means，目标深度 12,441，log1p）。
- 协议：cell-line 先验（留一 Δ̄_cell）+ Table M.3 顺序 + STRING/mygene 注释；M=2，2,048 token，T=0.7，seed=0。
- 10 个靶：ARID1A CEBPA HES7 HOXA13 IKZF3 NIT1 PRDM1 SPI1 TP73 ZBTB10（按 mean|Δ̄| 自动选）。

### 8.2 解码口径是最关键的开关
| 口径 | mean r（DEG 上，delta 级） | mean NR |
|---|---:|---:|
| task 7 + 全局 rank（首跑） | 0.004 | −4.49 |
| task 0 + 符号内 rank | 0.619 | −0.96 |

同一批生成、只换解码参数。decoder 的 task one-hot 与 rank 口径必须按数据集 BN 统计反推（norman：offset 0/1/2/6/7 有效，offset 3/4/5 恒 0）。

### 8.3 与基线对照（delta 级 Pearson，DEG 掩码 = Wilcoxon ≥4.2）
| 指标 | 值 |
|---|---:|
| 模型 r（10 靶均值） | 0.619 |
| cell-line 先验 Δ̄_cell 单独 | 0.785 |
| mean-shift（Δ̄ 全局） | 0.798 |
| split-half 上界 | 0.983 |
| NR | −1.10 |

模型在其生成列表上符号正确率 0.95–1.00、与真实残差相关 0.22–0.55；但先验本身太强（Δ̄_cell 已达 0.785），模型加入的 δ 反而把总相关拉低。

### 8.4 结论与下一步
1. 模型没有坏：文本列表的符号与真实变化高度一致。
2. 我们的 Δ̄_cell 比论文报告的先验强得多（论文 mean-shift ≈0.46），说明先验构造与他们的不一致——最可能是 pseudobulk 把 105 个 CRISPRa 条件的共享批次效应放大了。
3. 下一步：① 用真实 Δ̄_global（全部 236 条件）替代 10 靶均值；② 对 Δ̄_cell 去共享分量（残差化）；③ 再跑 regime=perturbation 对照。
---

## 9. 修掉一个会推翻前面所有结论的 bug（2026-12-03 16:30）

`pseudobulk.balanced_kmeans_groups` 把 k 与簇大小写反了：论文要 **k 个簇、每簇 floor(N/k) 个细胞**，实现成了 **N//k 个簇、每簇 k 个细胞**。1200 个 control 细胞被切成 400 个「3 细胞伪 bulk」，每个伪 bulk 再被拉到 12,441 深度 —— 于是每条扰动与 control 之间的差异，主要由「3 细胞 vs 3 细胞」的抽样噪声和深度归一化伪影决定，所有扰动共享同一个假信号。

修前/修后（105 个单基因条件）：

| 指标 | 修前 | 修后 |
|---|---:|---:|
| 条件间 delta 的两两相关均值 | 1.000 | 0.337 |
| true delta 标准差（ARID1A/CEBPA/HES7/TP73） | 0.22–0.30 | 0.043–0.083 |
| `r(true delta, 留一均值)` | 0.69–0.90 | 0.55–0.71 |

因此 **§8 的所有 NR 数字作废**。同时把 control 细胞数改成与条件匹配的 360（簇均 120 细胞），否则 dropout 差异本身就会造出系统性 delta。

## 10. 修正后的 10 靶复现（`runs/20261203-1630-paper-norman`）

配置：control 360、k=3、深度 12,441、cell-line 先验、M=2、2,048 token、T=0.7。

| 指标（DEG 掩码 Wilcoxon≥4.2，delta 级 Pearson） | 值 |
|---|---:|
| 模型 r（task 0 + 符号内 rank，α=1） | 0.485 |
| 模型 r（最优收缩 α≈0.09） | **0.712** |
| cell-line 先验 Δ̄_cell | 0.688 |
| mean-shift Δ̄_global | 0.709 |
| split-half 上界 | 0.983 |
| NR（vs mean-shift） | −1.08 |

task 扫描（0–7 × rank 口径 sign/all）：`sign` 全部好于 `all`；task 0/2/7 最好（0.482–0.491），3/4/5 是未训练通道（δ 标准差 1.5–22.8，r≈0）。

## 11. 模型到底有没有信号（文本层，不经过 decoder）

对同一批生成（`gen_<target>_s0.txt`），只比对「模型列出的基因 + 符号」与真实 delta：

| 指标 | 均值 |
|---|---:|
| 符号正确率（|true Δ|>0.1 的已列出基因） | **0.946** |
| corr(符号, true Δ) | **0.746** |
| top-100 强 DE 基因召回 | **0.658** |

逐靶：HES7 1.000、HOXA13 0.999、TP73 0.993、CEBPA 0.983、SPI1 0.979、PRDM1 0.972、ARID1A 0.960、IKZF3 0.940、ZBTB10 0.887、NIT1 0.745。

**结论：模型的「排序 + 符号」很强，但 decoder 给出的「幅度剖面」很弱**（与真实残差相关仅 0.145）。用列表直接做 rank readout（`scripts/rank_readout.py`，α 由其余 9 个靶拟合）得 r=0.652，仍低于先验 0.688/0.709。

## 12. 下一步（不再盲调 decoder）

1. 换 regime：`perturbation`（Δ̄_pert 先验）——论文在未见扰动设置里用的是它；
2. 把评测换成「top-k 检索 + 符号」而不是全 DEG 的 Pearson，模型在这两项上是 0.95 / 0.66；
3. 若要复现论文 NR 0.49，需要先解释「为什么我们的 mean-shift 能到 0.71 而论文只有 0.46」——最可能是他们的 DEG 掩码更严（只留极少数强基因）或 Δ̄ 用了全 236 条件。
## 13. 分层检验：模型在哪些基因上有增益（`scripts/stratified.py`）

把每个靶的 DEG 按 |true delta| 分 10 层（第 1 层最强），比较「先验」与「先验 + α·δ_decoder」（α=0.09）：

| 层（强→弱） | n | r_prior | r_model | rmse_prior | rmse_model |
|---:|---:|---:|---:|---:|---:|
| 1 | 530 | 0.723 | 0.671 | 0.387 | 0.391 |
| 2 | 530 | 0.743 | 0.638 | 0.148 | 0.157 |
| 3 | 530 | 0.728 | 0.658 | 0.112 | 0.117 |
| 4 | 528 | 0.732 | 0.675 | 0.091 | 0.094 |
| 5 | 528 | 0.671 | 0.588 | 0.073 | 0.077 |
| 6 | 527 | 0.698 | 0.671 | 0.056 | 0.058 |
| 7 | 523 | 0.697 | 0.677 | 0.042 | 0.043 |
| 8 | 523 | 0.574 | 0.573 | 0.030 | 0.030 |
| 9 | 522 | 0.625 | 0.628 | 0.017 | 0.017 |
| 10 | 521 | 0.547 | 0.536 | 0.008 | 0.008 |

结论：**没有任何一层上模型稳定优于先验**（10 层里只有第 9 层略高 0.003），rmse 也全面略差。也就是说在这一版协议下，decoder 输出的 δ 对「同一个细胞系内的单基因 CRISPRa」没有可测增益，而 cell-line 先验本身已经能到 0.69。

这与 §11 的文本层证据并不矛盾：模型列出的基因符号和排序是准的（0.95 / 0.66），但 decoder 把它压成幅度后，幅度与真实残差的相关只有 0.145，落在先验已经解释过的那部分之外几乎没有新增信息。

## 14. 为什么我们的先验这么强（0.69–0.71 vs 论文 ≈0.46）

三个可能来源，按可疑度排序：

1. **伪 bulk 深度归一化留下的共同成分**：105 个条件的 delta 两两相关仍有 0.337，top 共享基因是 HBZ/MALAT1/NEAT1/ALAS2/GYPB/HBG2（红细胞系与高表达 lncRNA）。任何「平均 delta」都会复制这个共同成分，于是 r 被整体抬高。
2. **control 与条件的细胞数差异**：control 360 细胞，条件 146–1,960 不等；dropout 率不同会在 log1p 上留下系统性偏移。
3. **DEG 掩码只有几千个基因**，而先验在这些基因上的均值本身就被真实效应拉动了。

论文的数字是在 32 个 setting（含跨细胞系、未见扰动）上平均，本实验只覆盖 K562 单基因 CRISPRa 一种 setting，本来就不该直接对齐 0.49。

## 15. 当前判定

- **输入契约、吞吐、decoder 语义、文本层信号**：复现成立（G0/G1 通过，G2 的失败已被确认为「幅度映射」而非「模型不会」）。
- **论文的 NR 优势**：在本协议下**未复现**（NR −1.08）。原因不是模型崩塌，而是本实验的 mean-shift 先验过强、模型增益落在噪声里。
- 下一步：在 **Replogle K562 CRISPRi**（论文 NR 0.45 vs 基线 0.34）上跑同一协议 —— 如果那边的先验只有 0.4 左右、模型能赢，就说明「协议对、数据集敏感」；如果先验同样 0.7，则说明我们的协议把先验做过头了，需要回到单细胞级 delta（不聚合伪 bulk）再比。
## 16. 第二个数据集：Replogle K562 CRISPRi（2026-12-03 17:30）

数据：`data/raw/scperturb/ReplogleWeissman2022_K562_essential.h5ad`（310,385 细胞、2,049 个单基因条件、8,563 个基因、control 10,691）。
处理：control 360 细胞、k=3、深度 12,441 → `runs/20261203-1730-pb-k562/pseudobulk.npz`（2,049×3×8,563，耗时 231 s）。
生成：`runs/20261203-1800-paper-k562`，10 个效应最大的条件（GATA1、PSMD14、SNRPD2、RPL7A、AQR、POLR2K、MED9、MED27、RPS8、SUPT6H），cell-line 先验，M=2、2,048 token、decoder = `k562`。

| task | α=0（纯先验） | α=0.05 | α=0.1 | α=0.2 | α=1.0 | 最优 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.469 | 0.473 | 0.474 | 0.471 | 0.342 | 0.474 |
| 1 | 0.469 | 0.466 | 0.461 | 0.447 | 0.260 | 0.469 |
| 2 | 0.469 | 0.475 | **0.478** | 0.475 | 0.343 | **0.478** |
| 3 | 0.469 | 0.468 | 0.466 | 0.464 | 0.428 | 0.469 |
| 7 | 0.469 | 0.471 | 0.472 | 0.467 | 0.324 | 0.472 |

**在这里先验只有 0.469（Norman 上 0.69，论文报告 0.46），和论文的量级对上了；但模型 δ 只贡献 +0.009。**
也就是说：先验弱下来之后，模型仍然没有补上差额 —— 论文在 Nadig/Replogle 上报告 NR 0.45 vs 基线 0.34，我们没有复现出这个增益。

## 17. 两个数据集合起来的判定

| 数据集 | 先验 r | 模型最优 r | 增量 | 论文 NR |
|---|---:|---:|---:|---:|
| Norman K562 CRISPRa（10 靶） | 0.688–0.709 | 0.712 | +0.02 | +0.49 / +0.55 |
| Replogle K562 CRISPRi（10 靶） | 0.469 | 0.478 | +0.009 | +0.45 |

- 文本层（Norman）：符号 0.946、top-100 DE 召回 0.658 —— 模型知道「哪些基因动、往哪动」。
- 幅度层：无论 decoder 用哪个 task、α 收到多少，δ 都只是把先验往真实方向推一点点（+0.01~+0.02），远不足以改变排序结论。
- 结论：**「CellGemma 在单细胞扰动预测上显著优于 mean-shift」这一条，在我们的协议下没有复现出来**；能复现的是它的输入契约、吞吐、decoder 语义，以及「列表层有信号、幅度层弱」这个性质。

## 18. 还没排除的三个技术可能

1. **先验的构造**：论文的 Δ̄ 来自训练时的 same-perturbation 均值（跨细胞系），我们用留一法在 K562 内部算，先验与真值同源，天然偏强。
2. **DEG 掩码与 Pearson 的定义**：论文表 M.4 的阈值是 Wilcoxon Score ≥4.2，我们用的正态近似 z；掩码大小（500–3,000 基因）会显著改变基线。
3. **decoder 的 x_base 口径**：论文用残差模式（x_base = max(0, x_ctrl+Δ̄)）且先验按数据集深度归一化；我们只对 task/α 做了扫描，没有逐数据集重标定 x_base 尺度。

如果要把这条追到底，下一步应当是：拿论文的官方 eval 代码（若在 HF 仓库或附录里有链接）逐 setting 对齐，而不是继续自建近似。