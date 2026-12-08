# 工作记录（自 2026-12-07 起，持续追加）

规则：每做一步就追加一条，含「时间 / 做了什么 / 关键数字 / 产物路径 / 下一步」。所有计算在 212 容器 `cellgemma` 内完成。

## 2026-12-07

### 21:00 数据落地
- `all_cluster.qs` 14,964,369,454 B，md5 `0d5825ec38bc2e0cb013cdfc53bd3d8f`，位于 `$W/data/raw/zuominglei/`。
- 伪 bulk：`data/curated/zuominglei_pb`（396 组）、`data/curated/zuominglei/anno`（2,986 组，47 个 Anno 亚群）。

### 21:05 头截断实验（E-N1）
- 脚本 `code/scripts/pipeline/head_eval.py`（新），数据 `pairs/cohort_pairs_v2.npz`（79 条件）。
- 结果：全列表 r **0.0832**；前 167 条 0.0771；前 100 条 0.0713；前 50 条 0.0707；前 20 条 0.0758。
- 逐条件看，头截断在 43–47 个可评条件里「赢全列表」的次数 16–20 次（≈40%）。
- 结论：**measured 说的「可靠长度 167」不适用于我们的患者队列**；截断不提升，全列表略好。

### 21:10 符号口径核查（E-N2）
- 单条件 P01__Bcell：`+` 列表基因的真实 Δ 均值 **−0.099**，`−` 列表基因真实 Δ 均值 **+0.051** → **模型列表相对于「总 Δ」是反向的**。
- 全 79 条件：r vs 总 Δ 0.083、r vs 残差（真 Δ − 留一先验）0.100；符号准确率只有 0.006（因为 δ̂ 几乎为 0，符号判零）。

### 21:15 自定义 decoder 退化（E-N3）
- `cellline_ho` 在 79 条件上 δ̂ 的平均绝对值 **0.00065**（≈0）→ 解码器学成了「输出 0」。
- 同一批列表换 `model/decoders/norman` 或 `k562` 时 δ̂ 有量级；说明问题在**我们自训的 cellline_ho**（1,000 updates + cap150 + prior 模式），而非列表。
- 待查：训练集 target 是否被「prior 减两次」类 bug 污染、BN 是否塌缩、cap150 后残差均值是否接近 0。

## 待做（按优先级）
1. 诊断 `cellline_ho` 退化：打印训练 target 的 std / mean，检查 `--min-delta` 过滤后是否只剩噪声；换 `--updates 200` 与 `--lr 1e-4` 重训做对照。
2. 用 `prior + α·δ̂` 在**未退化**的 decoder（norman/k562）上重做 α 扫描，确认是否存在 α>0 的增益区间。
3. 把「符号反向」现象做成独立复现实验：随机 20 个条件，比较列表符号与总 Δ / 残差符号的一致率，写进 `docs/61`。
4. 等 `public-scan2`（docs/59）与 `monotone-conformal`（docs/60）两个子智能体结果，按结论改流程。

### 21:43 目录重组（用户 m07812）
- 按「模型 / 数据 / 过程 / 代码」四域重组：新增 `datasets/{atlas-zuominglei,public-scperturb,external}`，过程文件统一进 `runs/zuominglei/`。
- 迁移：raw zuominglei 14G、scperturb 16G、external 193M；curated 下 pseudobulk/pairs/sft/qc；projects/zuominglei/runs 与 eval_ho2_pretrained → runs/。
- 根目录 20 个 `_*.py/_*.sh` → `code/scripts/dev/`；`_mc` → `archive/2026-12-07-reorg/`。
- 建 15 个目录 README；旧路径用软链保留（`data/curated/zuominglei` 等）。
- 体积核对：model 15G / datasets 35G / runs 53M / projects 231M，与整理前一致。
- 产物：`STRUCTURE.md` v2（已推送）。

### 21:50 重组后的完整性核查（用户 m07867 提醒「可能影响运行中的任务」）
- 运行态：GPU 0%（3 MiB），容器 `cellgemma` 内无 python/R 任务；主机上只有与本项目无关的服务（GeneVis、supervisord 等）→ **重组没有打断任何在跑任务**。
- 发现并修复 3 处问题：
  1. `datasets/atlas-zuominglei/pairs/pairs/` 双层嵌套 → 已拍平（cohort_pairs.npz / cohort_pairs_v2.npz / gen_* 回到 `pairs/`）；
  2. `projects/zuominglei/runs` 软链指向多了一级（`../../../runs`）→ 改为 `../../runs/zuominglei`，42 个 run 可见；
  3. `datasets/atlas-zuominglei/{pseudobulk_anno,pseudobulk_rep,rep_npz,features.csv,labels.csv}` 未归位 → 依次移入 `pseudobulk/{anno,replicate}`、`replicate_npz/`、`qc/`。
- 旧路径全部可用：`data/curated/zuominglei/pairs/cohort_pairs_v2.npz` True、`pseudobulk/celltype` True、`data/raw/zuominglei/all_cluster.qs` True。
- 遗留：`datasets/atlas-zuominglei/sft/` 为空 —— 12-07 的 `zuominglei_sft_v2.jsonl` 只存在于当时的容器临时路径，未落盘到项目树（`build_sft_v2.py` 也不在仓库里）；需重建（用 `build_sft_jsonl.py` 的 zuominglei 版本）。已列入待办。

### 22:05 单调 decoder 在我们队列上的复测（E-N4）
- 脚本 `tools/_mono_eval.py`（临时），数据 `pairs/cohort_pairs_v2.npz` + `pairs/gen_cellline_queue`（79 条件），decoder `decoders_local/zuominglei/cellline_ho`，task 7、scope sign。
- 结果（全基因 / |true|≥0.05 掩码 / 命中符号率）：

  | 变体 | r_all | r_deg | sign |
  |---|---:|---:|---:|
  | raw | 0.041 | 0.057 | 0.540 |
  | sign_floor=zero | **0.061** | **0.070** | 0.118 |
  | sign_floor=flip | 0.020 | 0.030 | 0.479 |
  | monotone only（none） | 0.037 | 0.053 | 0.540 |

- 结论：Norman 上 `sign_floor_flip` 能把 r 从 −0.148 拉到 +0.327，但在我们队列上只值 +0.013；`zero` 的符号率掉到 0.118 是因为置 0 的基因按「符号不等」计入（口径问题，不是变差）。
- 根因仍是 `cellline_ho` 幅值塌缩：P01__Bcell δ̂ std **0.0047** vs 真实 0.085（≈18× 偏小），P11__Stromal 0.0039 vs 0.113。

### 22:08 全局缩放扫描（E-N5）
- `pred = prior + s·δ̂`，留出病人 P12/P13/P16，DEG 掩码 Pearson：
  - pure prior 0.296；s=1 **0.298**；s=2 0.293；s=4 0.273；s=8 0.230；s=16 0.184；s=32 0.148。
- 结论：δ̂ 方向基本正确但幅值无用，**加进来只值 +0.002**；单纯放大反而变差 → 不是「尺度」问题，是「信息量」问题。

### 22:10 重跑生成（GPU 不再空转）
- `gen_pairs_prior.py --prior queue --samples 3 --batch 2`，输出 `pairs/gen_cellline_m3`；22:03 已有 5/237 文件，ETA 约 3 h（batch 2 下 ~45 s/文件）。
- 首次两次失败已记录：`--prior cellline` 缺 `mean_delta_global.json`；旧进程占 22.7 GB 导致 OOM → `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + `--batch 2`。

### 22:10 下一步
1. 重训 `cellline_ho`：去掉 `--cap 150/--min-delta 0.05`，`--updates 200/1000`、`--lr 1e-3/1e-4` 四格对照，先修幅值（目标 δ̂ std ≈ 0.05–0.1）。
2. 生成完成后用新 decoder + `prior + α·δ̂` 重评，α 在训练折上拟合、留出病人只评。
3. 把 E-N4/E-N5 写进 `docs/61`。

### 22:35 四格重训对照（E-N6）
- 脚本 `tools/_retrain_grid.sh`（首次因 CRLF 失败：`set: -\r: invalid option`，`sed -i 's/\r$//'` 修好）；四组配置均 1,000/200 updates、batch 256、`--x-base prior --prior-mode train_only --holdout-patients P12,P13,P16`。
- 全 79 条件（含训练病人，**仅作趋势参考**）：noun_cap_up1000 best_r 0.348（s=2）、noun_cap_up200 0.344（s=2）、cap_up1000 0.345（s=1）、lr1e4 0.344（s=2）。
- **只评留出病人（P12/P13/P16，与 prior 可比）**：

  | decoder | best_s | hold_r | δ̂ std |
  |---|---:|---:|---:|
  | cellline_ho（原） | 1 | 0.2980 | 0.00299 |
  | noun_cap_up1000 | 1 | 0.2991 | 0.00228 |
  | noun_cap_up200 | 1 | 0.2979 | 0.00200 |
  | cap_up1000 | 1 | 0.2980 | 0.00299 |
  | lr1e4_up1000 | 1 | 0.2981 | 0.00193 |

- 纯 prior（s=0）0.296 → **四组重训全部只值 +0.001~+0.003**，且 δ̂ std 仍在 0.002–0.003（未修好幅值）。
- 结论：换超参/去掉过滤都救不了 decoder；瓶颈是 Stage-1 列表对残差没有信息量（E-N2/E-N4 同结论）。下一步转向**修列表**（min_new_tokens 防早停、头/全并报）而不是继续训 decoder。

### 22:35 进行中
- `gen_cellline_m3`：21/237 文件（20/79 条件），GPU 47%、19.8 GB，ETA 约 2.5 h。
- 待做：给 `generate_batch` 加 `min_new_tokens`；重生成后统计短列表比例与头 100/200 的 r。

### 22:58–23:05 按原文 M.2.2 改为微伪 bulk（E-N7）
- 新脚本 `code/scripts/pipeline/qs_micro_pseudobulk.R`：条件内 PCA(50) → balanced k-means（每簇 3 细胞）→ 簇内 raw counts 求和 → 定深（本队列中位 library size 6210）→ log1p → 同病人×细胞类型 post/pre 最近邻配对（论文 OT 的近似，已注明），每条件最多 40 对，`writeBin` 导出 float32。
- P01 实测：3,446 条 micro-pb / 10 条件 / 2.6 min / 0 跳过。
- 全量 18 病人已启动（`qs_micro_all`，`logs/micro_pb.log`）。
- 踩坑：`writeMM` 不接受 dense matrix；`irlba(t(Xn))` 取向导致 assign 长度=基因数 → 改 `sv$u`；归一化须 `X %*% Diagonal(1e4/lib)`。

### 23:40–23:52 M3（每条件 3 样本平均）重训 + 双基线对比
- 生成完成：`gen_cellline_m3` 79 条件 × 3 样本（GPU 空闲，进程已退出）。
- 训练：`train_decoder.py --updates 1000 --batch 256 --min-delta 0.05 --cap 150 --split-by patient --holdout-patients P12,P13,P16 --x-base prior --prior cellline` → rows 14,633 / 79 lists，val r 0.098，存 `runs/zuominglei/decoders/m3_ho`。
- 留出评估（15 条件）：**r_model 0.1916 / r_prior_loo 0.3820 / r_shuffled 0.1041**，sign_acc 0.683，wins 3/15。
- 换数据集级 mean-shift 作基线（论文 Δ̄_global 口径，DEG 用 top 5% |Δ| 近似）：r_meanshift 0.42–0.71，r_model 在强 DEG 上为负 → NR −1.0 量级。
- 结论：**M=3 并不能把留出相关拉过先验**；强 DEG 上模型方向与真实相反，问题不在采样数而在列表与强效应基因的对齐。

### 00:13–01:05 微伪 bulk 完成 + 万级对重训（E-N8）
- `qs_micro_all` 完成：raw counts 按条件 50-PC + balanced k-means（k=3）→ 簇内求和 → 定深 6210 → log1p，得 **~108k 条 micro-pseudobulk**（rds 2.47 GB）；随后同病人×同细胞类型 post/pre 最近邻配对，**3,011 对**，导出 `pairs_pre.bin`/`pairs_delta.bin`（各 435 MB，float32）。
- 构建训练包 `datasets/atlas-zuominglei/pairs/micro_pairs.npz`（3,011 对 × 36,129 基因）与 symlink 生成目录 `gen_micro`（每个 pair 指向其病人×细胞类型的 M3 列表）。
- 踩坑：R 导出的基因数 36,137 vs cohort 36,129（尾部多 8 个）→ 截断；`pairs_meta.csv` 带引号 → 用 csv.DictReader；`train_decoder` 要 `pre_pb/pert_pb/ctrl_pb` 为 3D `(n, reps, G)`、`x_ctrl` 为 2D `(n, G)`。
- 训练（1,000 updates、batch 256、cap 150、min-delta 0.05、留出 P12/P13/P16、prior cellline）正在跑，CPU 100%（单核解析 8,673 个 gen 文件是瓶颈）。

### 01:25–01:45 万级微伪 bulk 重训结果（E-N8 收尾）
- 训练：`micro_pairs.npz`（3,011 对 × 36,129 基因）→ `train_decoder --updates 1000 --batch 256 --cap 150 --min-delta 0.05 --split-by patient --holdout-patients P12,P13,P16 --x-base prior`；**rows 535,477（来自 2,891 个列表）**，val rmse 5.99、**val r 0.438**（此前 82 对时是 0.098）。
- 性能修复：`build_rows` 把 Δ̄ 先验放在 per-condition 循环里算，导致 2,446×36,129 的均值重复 2,891 次（跑了 1 小时）→ 提到循环外预计算一次，训练 3 分钟完成。
- 留出评估（565 对，micro-pair 级）：**r_model 0.085 / r_prior_loo 0.201 / r_shuffled 0.081 / sign_acc 0.574 / wins 111/565**。
- 论文口径 NR（数据集级 mean-shift，DEG=top 5% |Δ| 近似，421 对）：r_model 0.084 vs r_meanshift 0.114 → **NR −0.034**，192/421 赢（45.6%）。
- 结论：样本量 ×18 让 decoder 在训练集 val r 从 0.098 升到 0.438，但**留出仍略低于 mean-shift**；下一步应改用论文的 Wilcoxon DEG 掩码（不是 top-5%|Δ|），并核实 μ-伪 bulk 的 OT 配对 vs 最近邻配对差异。

### 01:45–01:55 全基因口径复核
- 同一批 558 对：全基因（无 DEG 掩码）r_model 0.0525 / r_meanshift 0.0742 → **NR −0.023**，255/558 赢（45.7%）。
- 与 top-5%|Δ| 掩码（NR −0.034、45.6%）一致 → 结论不依赖掩码口径；模型目前处于「与 mean-shift 打平略负」的位置。

### 02:20–02:35 OT 配对对照（E-N9）
- 跑 `qs_ot_pairs.R`：读 `micro_pb.rds$norm`（36,137 × 71,024），取方差 top-2000 基因标准化，病人×细胞类型内全局最小边贪心匹配（近似 OT），得 **3,011 对**。
- 训练 `ot_ho`：val r **0.456**（最近邻版 0.438）；留出评估（565 对）**r_model 0.0813 / r_prior_loo 0.2250 / r_shuffled 0.0744 / sign_acc 0.592 / wins 106/565**。
- 对照最近邻：0.0851 / 0.2010 / 0.0811 / 0.574 / 111。
- 结论：**配对方式（最近邻 vs OT）不改变结局**，两种都低于患者级 LOO 先验；样本量与配对质量两个解释都被排除。

### 03:05 真 Wilcoxon DEG 掩码（E-N10，排除第三个解释）
- `qs_deg_holdout.R`：Seurat Wilcoxon `FindMarkers(Post vs Pre)`，P12/P13/P16 × 各细胞类型，15 个条件、每条件中位 **1,362 个 DEG**（p_adj<0.05 且 |log2FC|>0.25），写 `micro_pb/degs_holdout.csv`（10.5 MB）。
- 用真 DEG 掩码重算（ot_pairs + ot_ho decoder，405 个可评对）：**r_model 0.1153 / r_meanshift 0.1523 → NR −0.0437**，172/405 赢（42.5%）。
- 对照：top-5%|Δ| 掩码 NR −0.034，全基因 −0.023 → **三种掩码一致，结论不依赖掩码口径**。
- 至此已排除三个解释：样本量（×18 无效）、配对方式（OT vs NN 无差）、掩码口径（Wilcoxon 无差）。

### 04:40–04:55 perturbation regime（E-N11，第四个 regime 也失败）
- `gen_pertreg.py`：按 Table M.2 的 perturbation 指令，`Mean Perturbation prediction:` = clip(pre + Δ̄_pert)，Δ̄_pert 用训练病人（排除 P12/P13/P16）算；15 个留出条件 × 1 条列表（`generate_batch` 扁平返回导致只落 s0，已记录 bug）。
- 解码（ot_ho decoder，x_base=clip(pre+Δ̄_pert)）在 Wilcoxon DEG 掩码上：**r_model −0.087 / r_prior 0.358 / NR −0.694 / wins 2/15**，列表中位 512 条。
- 对比：unconditioned+cellline 先验 r 0.115、mean-shift 0.152（NR −0.044）。**perturbation regime 更差**。
- 结论：论文 Table M.2 的四个 regime 在本队列上全部未能超过均值先验；Stage-1 列表的残差信息在留出病人上不可用。

### 07:20–07:35 残差层检验：信息在，但被覆盖率稀释
- 用 `micro_ho`（微伪 bulk 训练、留出 P12/P13/P16）对 1,974 对留出样本解码，量 δ̂ 与「真值 − 先验」的相关：
- **在模型列出的基因上 r = 0.349、符号准确率 0.636；全基因口径 r = 0.069**。
- 解释：δ̂ 在它点名的基因上确实携带残差信息（0.35 不算弱），但列表只覆盖约 5–10% 的基因，全剖面 Pearson 被稀释到 0.07，最终仍低于先验（0.20–0.23）。
- 含义：不是「模型完全瞎」，而是「命中率 × 覆盖率」不足；提升方向是**扩大有效覆盖**（更长/更稳定的列表）或**按置信度加权**，而不是继续调 decoder 超参。

### 07:55 缩放扫描（阴性，未采纳）
- 对 565 对微伪 bulk 留出样本做 δ̂ 缩放 α∈{1,2,4,8,16}：条件级 r 仍为负（−0.36 → −0.27），先验 0.17。
- 原因是微伪 bulk 的配对级 delta 噪声主导（单对只有 3 细胞/簇，delta std 远大于生物信号）；此前 0.085 是条件级均值口径，两者不可比。
- 结论：**缩放不是杠杆**，保持 α=1；后续提升只能来自覆盖/列表质量。

### 09:10 用户拍板 B+C，开工
- C：按 brain 配方重建 SFT 集（2,446 条：Source=Pre top-700、reply=δ 列表 cap150/侧、留出 P12/P13/P16）→ `zuominglei_sft_v3.jsonl`；train_lora（r16/α32 q,o、lr1e-4、96 步 × 累积16、max_seq 4096）。首跑因容器缺 `peft` 退出，`pip install peft` 后重启，GPU 100%/22.9 GiB 训练中。
- B：派子智能体 `productizer` 做 `code/scripts/product/{rank_report.py,efficacy_report.py}` + `docs/63-product-package.md`（排序+覆盖度+不确定性、疗效概率+CI+驱动特征）。

## 2026-12-08 10:04 · v2 主线启动：冻结 CellGemma + 5 折患者级 CV

- 新建 `code/scripts/pipeline/v2_decoder_cv.py`：pair 级训练（1,000 updates、batch 256、非对称 MSE α=50），5 折患者级 CV，同时报 r_model / r_prior_loo / A/B AUC。
- 数据：`micro_pairs.npz`（3,011 对）+ `gen_micro`（2,891 条列表，M=3 的 s0）。
- 已在容器 `cellgemma` 后台启动（`/tmp/v2cv.log`），CPU 训练，不占他人 GPU。
- 同步完成：`wiener_eval.py`（cellgemma-plus 的 Wiener 收缩）跑完 15 留出条件，**全部为负**（最好 +0.0004）→ 机制不适用我们（列表不截断）。
- 结论待 v2 出数：若 A/B AUC ≈ 0.5 且 r_model < r_prior，则「冻结模型 + 自训 decoder」在本队列无解，主线转「排序+不确定性」产品化。

## 2026-12-08 10:38 · v2 结果与「回均值」伪信号（docs/65）

- `v2_decoder_cv.py`：5 折患者级 CV，r_model **0.472** vs r_prior **0.287**，A/B AUC 0.920。
- `v2_ablate.py`：full 0.472 / **no_xbase 0.019** / **only_xbase 0.473** / meanrev（免训练）**0.573** → 模型只学到 x_base 的回均值，无列表信号。
- `meanrev_vs_model.py`：pair 级 k562 0.074 vs meanrev 0.525；micro_ho 0.267 vs 0.528。
- `meanrev_cond.py`：条件级（82 条件）prior 0.307 / meanrev 0.289（top5% 0.433/0.349）→ 条件级先验仍领先。
- 结论：pair 级（3-cell）评价被抽样噪声统治；所有后续比较必须并列 meanrev 基线。已推 `babfe41`。
- 同步启动 `handoff-writer` 子智能体撰写 `docs/70-handoff-summary.md`（供其他 agent 审核与新方向）。
- 2026-12-08 11:03 · docs/71-guide-vs-our-impl.md：对照外部指南，官方 decoder 13 维/2,619 参数 vs 指南 3G 网络；指南 §3.2 路线已被 v2+meanrev 证伪（0.472→no_xbase 0.019，meanrev 0.573）；采纳「残差目标+按批次各训+13 维基线」。

- 2026-12-08 11:13 · E-N18：按外部 49 例指南的去混淆 8 维 decoder 实测，r_model 0.2917 / prior 0.3290 / meanrev 0.5449（79 条件、5 折患者级）→ 输入端去混淆无效，须目标端扣 meanrev。docs/72。
- 2026-12-08 11:18 · E-N19：目标端去混淆（Δ−prior−β·(pre−cmean)，β 训练折内逐基因 LS）→ r_final 0.584（其中 β·x 基线贡献几乎全部；decoder 残差 vs 干净目标 r=0.044）。docs/72、docs/73（关键点底稿）。
- 2026-12-08 11:20 · E-N19 补充：残差 r 0.0435，bootstrap CI [0.011,0.079]、正占比 59.5%（n=79）→ 微正但远低于 0.05 门槛。巡检：GPU 空闲、无任务。
- 2026-12-08 11:21 · E-N19 补充：残差 r 0.0435，bootstrap CI [0.011,0.079]、正占比 59.5%（n=79）→ 微正但远低于 0.05 门槛。巡检：GPU 空闲、无任务。

## 2026-12-08 12:05 · E-76 · 程序层 M=3 与病人级交叉拟合（阴性，纠正 docs/73 的 +0.208）

- 数据核查：`gen_micro` 2,891 个文件全是软链，指向 `pairs/gen_cellline_m3`，而该目录**只有 79 个 s0**（51/79 >1KB，其余 2–40 字节退化），生成日志 23:08 中断 → **M=3 语料从未生成，M1 vs M3 对照不可做**（主 run `seeds>=2=0`）。
- 新脚本 `code/scripts/pipeline/program_eval_m3.py`（纯 CPU）：条件级聚合 Δ、5 折按病人、折内定极性 + 折内拟合线性映射、折内中心化 OOF Pearson、2,000 次折内置换 p，附带病人内/间相关分解。
- 主结果（79 条件 / 17 病人 / M=1）：**无一程序正显著**。`chemotherapy_damage` 0.152（p=0.154）最强；`t_cell_inflamed` 从 in-sample **+0.208 掉到 −0.084**（p=0.42，逐折 {−0.14,−0.41,−0.01,−0.69,+0.07}）；`ifng_18` −0.215（p=0.067，负号）。`emt` 0.121（p=0.26）。
- 机制：`t_cell_inflamed` 病人间 r=**−0.579** vs 病人内 **−0.085** → Simpson 反转，原 +0.208 由病人间差异撑起，按病人留出即崩。
- 纠正：极性 flip 在自由斜率下被代数吸收（`pred = a + |cov|/var·x`），`--polarity positive` 与默认两跑逐位相同 → **原「极性标定后 +0.208」只是 |r| 的事后取号**，方向不可解释。
- M=2 探针（`deploy_eval_celltype37_full/gen_test`，24 条件 ×2 seeds，另一套 prompt）：Δr 中位 ≈ +0.01、正负混合（chemo +0.079、antigen +0.386、prolif −0.135、cytolytic −0.110）→ 现有唯一多采样证据看不到「平均抬 r ≥0.05」。
- 产物：`projects/zuominglei/qc/program_eval_m3.json`、`_pos.json`、`_probe.json`；文档 `docs/76-program-level-m3-crossfit.md`。若要回答 M=3 必须补采样（79×3≈237 条）。

## 2026-12-08 12:05 — L2 降级（据 docs/76 交叉拟合结果）
- m3-crossfit 交付 docs/76：病人级 5 折交叉拟合后程序层无显著信号，最强 chemo 0.152（p=0.15）；t_cell_inflamed +0.208 → −0.084（p=0.42），原 +0.208 是 |r| 的事后取号；M=3 语料实际只有 s0，无法做 M 平均。
- 动作：docs/75 把 L2 从「谨慎可用」改为「探索性、不进对外报告」；§4 表把「M=3」改为需重跑（3 h GPU），§6 风险同步改写。
- 当前可交付：L1（候选列表，G-I Δ+0.1375）+ 疗效模块（基线签名 AUC 0.827）；L2 待重生成 M=3 后复核。

## 2026-12-08 12:35 · E-78 · 虚拟细胞报告可运行演示（L1/L2/L3）

- 新脚本 `code/scripts/product/virtual_cell_report.py`（~700 行，numpy only、纯 CPU、单次 ~12 s）：输入 `--pairs` + `--gen-dir` + 病人（`--patient P12 --celltype Tcell` / `--condition P12__Tcell[__001]`），输出 `report.json` + 中文 `report.md`。与 docs/75 的三层定义一一对应，产品口径即「一个病人的治疗前伪 bulk → 三层证据」。
- L1：有符号候选 top-30 up / down（方向内 rank、列表 rank、是否落在该病人 Source top-1000 及名次、基线表达、多列表符号一致率）；L2：10 程序方向 + 支持度，r/p 直接读 `program_eval_flip.json`（flipped 约定，`r_as_listed = −r_flipped` 精确换算），A/B/C/D 置信度，分值为 0 一律记 `uncertain`；L3：CellGemma 分值经「其它组拟合的逐程序斜率」映射到 Δ 单位（目标组不参与拟合），与 mean-shift（同病人留一）、meanrev 并排，报 r / 符号率 / MAE / 相对增量。
- 附带 QC：`polarity_live_check`（池化「组×程序」符号一致率 flipped 0.542 vs as-listed 0.458，仅核查不拟合）、列表覆盖率、退化检测（`--min-tokens 50`）、运行时长；缺失与口径妥协全部进 `warnings`，不静默插补。
- 三份样例（`docs/examples/virtual_cell_report_P12_*.{json,md}`）：① `P12__Tcell`（gen_micro）**列表退化**——该组只有 11 字节（`+SGK3 +DTX3`），而 P12 的 Myeloid/Bcell/Epithelial/Stromal 都是 7.2–7.5 KB，只有 Tcell 塌了；脚本如实报警（L1 2 候选、L2 0/10 方向、L3 model 列恒 0），结论是该分组需补 M3 生成。② `P12__Myeloid` 健康：L1 30/30、覆盖 Source top-1000 的 33.8%，L2 仅 `t_cell_inflamed` ↓（B 级，r=0.208 / p=0.069，观测 Δ 符号对），L3 model r **−0.245** vs mean-shift **0.400** → **模型在程序层输给免训练基线**（963 基因里仅 5–8 个命中程序，分值几乎全 0，斜率映射退化成噪声）。③ `P12__Tcell_oracle`（标签上限参考）：L2 2/10（`t_cell_inflamed`↓、`exhaustion`↑），L3 model 0.573 ≈ meanrev 0.596。
- 文档 `docs/78-product-demo.md`：用法 / 输出解读 / 三样例 / 与现存脚本关系 / 限制 / 复现。明确「不输出绝对 LFC、不预测疗效」，并按 docs/76 把 L2 钉为探索性（病人级交叉拟合后无正显著、极性在自由斜率下被代数吸收，`--polarity` 只影响方向符号）。
- 下一步（数据侧）：补 P12__Tcell 等退化分组的 M3 采样（79→×3），否则病人级伪 bulk 的 L1 覆盖率与 L2 命中都不可用；产品侧建议把「模型 vs mean-shift」差值写进对外报告前的门槛检查。

## 2026-12-08 13:20–14:30 · E-77 · 三臂反事实生成（化疗 / 化疗+PD-1 / 仅 PD-1）

- 新脚本 `code/scripts/pipeline/gen_arms.py`：15 留出条件（P12/P13/P16 × 5 细胞类型）× 3 臂，Source = 条件内 `pre_pb` 均值，`x_base = clip(pre + Δ̄_cell(训练病人同细胞类型), 0)`，`regime="cellline"`、top-1000、T=0.7、seed=0、`max_new_tokens=2048`、batch 2；只改 `build_drug_text` 的扰动描述（`chemotherapy` / `chemotherapy + tislelizumab` / `tislelizumab`，浓度均为 clinical standard dose）。产物 `projects/zuominglei/runs/gen_arms/<arm>/gen_<pid>__<ct>_s0.txt`。
- **生成脆弱**：主 run 41.5 min / 45 条，其中 **21/45 在 `Target: ` 后立即 EOS**（12–1,659 字节）；逐条 `batch=1, seed=0` 仍 1.9 s 塌缩 → 不是批问题。加 `--min-bytes`（3,000）与 `--attempt-seeds` 做多 seed 重采样（batch 1，seed 1–20，5 轮），**修到 44/45 可用**，仅 `chemo_pd1/P13__Stromal`（217 B）无输出。重采样记录 `runs/gen_arms/_resample_manifest.jsonl`。
- 极性标定（`polarity_eval.py`，micro_pairs + gen_micro + `cellline_ho` + P12/P13/P16，n=565）：as-listed r_listed **0.0282** vs flipped **0.0682**（r_top5 反向 0.0329 vs 0.0219）→ 主分析取 `flip=True`，并把指标冲突写进文档。
- 新脚本 `code/scripts/pipeline/arms_eval.py`（CPU）：有符号支持度 `Σ sign/rank` + 配对符号检验（精确二项），输出 `projects/zuominglei/qc/arms_eval.json`（另有 `_all15` / `_rawpol` 两个敏感性版本）。
- 主结果（flip=True，n=14）：**H1 不成立**。`pd1 − chemotherapy` 配对差 ifng_18 **−0.0052**（p=0.50，同号 7+/6−）、cytolytic **−0.0147**（p=0.89，4+/7−）、t_cell_inflamed **−0.0009**（p=0.89，4+/7−）；`n_programs_supported=0/3`、三项同正条件 0/14。换 `flip=False` 差值整体反号但仍不显著（最小 p=0.27）；含 217 B 退化文件的 n=15 版本同上。
- 三臂确实不同：基因集 Jaccard 仅 **0.09–0.11**、同号率 0.67–0.73、列表长度中位 1,024 token（三臂一致）；程序基因覆盖率 0.11–0.15（随机期望 2.8%）——程序基因有 3–5 倍富集，但**有符号支持度自相抵消**（|均值| ≤ 0.11，多数 ≤ 0.02）。
- 组合臂（`chemo_pd1`）在 T 细胞程序上更负（ifng −0.112 / cytolytic −0.098），但幅度由 3–4 个条件撑起、且方向与"免疫治疗增强 IFN-γ"预期相反，判为噪声而非机制。
- 文档 `docs/77-counterfactual-arms.md`：方法 / 三臂表 / 逐条件明细 / 稳健性 / 局限（无反事实 ground truth、极性标定弱且指标冲突、支持度符号自消、生成脆弱与重采样选择偏差、2048 截断、n=14 功效不足、未做条件内多 seed 重复）。
- 下一步若要回到这个假设：最小可行设计 3 seed × 3 臂 × 15 条件 = 135 条（约 2.5 h GPU），并改为"条件内多 seed 平均后再做配对"，同时给支持度加"程序内正负成员数"与置信区间，而不是单点求和。

- 2026-12-08 14:5x | 方案定稿：A 轨(大群 81/15) + B 轨(亚群 333/55) 双轨；C2 分层评估；L1 疗效暂缓（两种权重来源都要，概率+分层都要） | docs/90 §8–§10、docs/91 runbook；T1 已生成 cohort_hold15.npz(15 条件) | 子智能体 gen-runner / decoder-eval 已启动

## 2026-12-08 18:45 — floor=1000 生效后的首批 QC

- A_train 12/67，**avg 3,052 行、full 7、mid 5、short 0**（对照 floor500 的 25% short）。
- 结论：把地板从 500 → 1,000 token 是对的决定；A/B 四段全部 floor=1000、regime=global。
- 3 处口径偏离已记录：D2（regime 由 unconditioned 改 global）、D7（min_new_tokens）、D8（cap150 训练侧保留、属工程默认，论文无规定）。
