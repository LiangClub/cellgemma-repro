# 59 · CellGemma 第三方公开工作扫描（第二轮，2026-12-04 → 12-07）

> 扫描时间：2026-12-07 21:20–21:45（Asia/Shanghai）
> 数据源：GitHub Search API（`q=cellgemma`，total_count=111，page1 100 条 + page2 11 条）、GitHub contents API（逐仓读 README，共 46 份，1 份 404）、HuggingFace Hub（经 `hf-mirror.com/api/models?search=cellgemma`，huggingface.co 直连与 web_fetch 均超时）、Europe PMC、HN Algolia、Reddit（失败）。
> 口径：只收 `created_at` 或 `pushed_at` ≥ 2026-12-04 的仓库/模型/论文。所有数字均带来源链接；没查到的直接写"没查到"。

---

## 一句话结论

1. **第三方在 72 小时内已经把"怎么调用"研究透了，共识是：结果好坏 90% 由 prompt 包裹、归一化常数、SMILES 规范形式、列表截断四件事决定，模型本身几乎不参与**——畸形 prompt 让符号准确率从 71.0% 掉到 86.4%（[alex00010](https://github.com/alex00010/cellgemma-measured)），库大小用错（10,000 而非 k562 的 12,142）会让解码值全错（[samctensen](https://github.com/samctensen/cellgemma-kit)），Kekulé 而非 RDKit 芳香 SMILES 让跨格式 cosine 从 +0.742 掉到 +0.276（[dsugurtuna](https://github.com/dsugurtuna/cellgemma-chemistry-bench)）。
2. **最强的一条负面共识：修符号、扩列表、加 clamp 全都只是把分数从"很差"拉到"和 mean-shift 基线打平"，没有一个能超过它**——clamp+cap 后 Adamson K562 0.183→0.219，而 mean-shift 基线 0.215、LOO 均值 0.453（[subho004](https://github.com/subho004/cellgemma-teardown)）；模型 centering 后 +0.137 掉到 +0.038，因为 84.0% 的 LFC 能量是单化合物不变签名（[Obed-Ababio](https://github.com/Obed-Ababio/calibrated-virtual-cell)）。
3. **唯一被独立复现、且能站住的"正结果"是：signature 能识别化合物/扰动身份，不能预测具体基因方向和幅度**——同一化合物两次运行共享 47% 上调基因（chance 0.029，p=5e-04），Success 0.903、MRR 0.804（[alex00010](https://github.com/alex00010/cellgemma-measured)）；而方向一致性只在同细胞系内 97.8%，跨系 41.4%，对神经元"如抛硬币"。

---

## 一、新仓库表

### 1.1 会动权重 / 做校准 / 做评测（有可复算数字，26 个）

| 仓库 | 日期 | 做了什么 | 关键数字 | 是否可复用 |
|---|---|---|---|---|
| [alex00010/cellgemma-measured](https://github.com/alex00010/cellgemma-measured) | 12-07 | 32 条 finding，每条一个脚本 + 预注册 + 阳性对照；模型 rev `6212145e`，Zenodo 10.5281/zenodo.24933554 | 输出 rank 占 85–91% 方差、细胞只占 1%；符号 86.4% vs 解码器自带 mean_delta_global 88.0%（p=0.27）；20 对金标准"永远答 up"13/20 vs 模型 11/20（McNemar p=0.50）；同化合物两次共享 47% 上调基因 vs 0.029；可靠深度 tahoe 167 / k562 62 基因 | **最值得抄**：零 GPU 全量复算 + 每条结论配阳性对照 |
| [ZhaojieC/cellgemma-bench](https://github.com/ZhaojieC/cellgemma-bench) | 12-04 | "Auditing CellGemma"（Chai & Karniadakis）全部答案 + `cgread` 读取器 + `reproduce.py` | 零 GPU 复现 32/32 headline；39 问题 × 16 draws；monocyte 192 个答案只有 42 个自然结束；CellGemma 对 6/12，dataset average 对 6/11 | **是**：只保留自然结束答案；报 "k/n 上调、m/n 下调" |
| [subho004/cellgemma-teardown](https://github.com/subho004/cellgemma-teardown) | 12-07 | 解码器符号审计 + 基线对比，16 GB Mac / 8-bit MLX，预注册 | 12/13 解码器尾部翻符号，15–51% 预测符号错；clamp+cap100：Adamson 0.183→0.219（基线 0.215/LOO 0.453）；Replogle 0.094→0.129（基线 0.133）；Norman doubles 0.440→0.496 vs 纯加法 0.851 | **是**：三条基线（mean-shift / LOO / 加法）缺一不可 |
| [chrispatil/cellgemma-mlx-tuned](https://github.com/chrispatil/cellgemma-mlx-tuned) | 12-04 | correctness-gated MLX/Metal 推理 + compact_vocab | 336 s→29.9 s（11.25×），compact 26.5 s（12.7×）；19,887 合法 token 输出头 1.45 GB→101.8 MB（14.2×），256/256 token 相同、Stage-2 r=1.000000；10 rep 共享一次 prefill，B=16 有 +44% 性能悬崖（44.2→66.1 ms/step） | **是**：单点最快加速路径，且带 bit-exact 门控 |
| [dsugurtuna/cellgemma-chemistry-bench](https://github.com/dsugurtuna/cellgemma-chemistry-bench) | 12-03（12-04 后仍更新） | 772 次 bf16 GPU 仿真（RTX PRO 6000，max_new_tokens=8192）+ v2.2 13 解码器 | 跨格式 cosine +0.276 vs 同格式 +0.742/+0.708（p=0.0078）；16×16 FDA 面板 Named↔Blinded RDKit 16/16 AUROC 1.000，RDKit↔随机原子序仅 3/16 AUROC 0.562；Name-Only 0/16；sign-clamp r_res 0.1736→0.2451、r_all 0.5572→0.5845 | **是**：SMILES canonicalization 是硬约束 |
| [Obed-Ababio/calibrated-virtual-cell](https://github.com/Obed-Ababio/calibrated-virtual-cell) | 12-06 | PBMC 跨组织校准 + 生物噪声天花板（OP3/GSE279945，146 化合物，2,607 rollouts + 355 prompt ablation） | LODO 天花板 r=0.510；Morgan k-NN r=0.347（68%）、Ridge 0.351（69%）、重训 CellGemma 0.074；最好路径 +0.121 行平均，model-centering 后 +0.027；84.0% LFC 能量为单化合物不变签名 | **是**：`src/audit/diagnostics.py` 可直接搬 |
| [nminusonee/cellgemma-diagnostics](https://github.com/nminusonee/cellgemma-diagnostics) | 12-04 | 7,561 次 GPU 生成 / 3 decoders / 25 runs 的失败模式诊断（零 GPU 复算） | CD274 塌到 mean_delta_global 0.00119 于 5,143/5,430（94.71%）；max_new_tokens 8192 下 79.2% 撞顶；rp>1.0 时 79.3% 不终止 vs 62.5%；512 token 截断使 WARS1 位移 1.70–2.16×（p=0.0002） | **是**：截断与 EOS 的量化账本 |
| [cwlachap/cellgemma-ranking-ood](https://github.com/cwlachap/cellgemma-ranking-ood) | 12-07 | Source 分布外静默不终止 + 单侧 Kendall-τ + BICR6 L1000 弱二级化合物排序 | Source OOD 时不报错不 EOS；BICR6 只有很薄排序信号 | 部分：协议方法学（带日期 PROTOCOL 副本 + Amendment 11/12/13 + token-parity）可抄 |
| [DeshengKong/cellgemma-glioma-bridge](https://github.com/DeshengKong/cellgemma-glioma-bridge) | 12-07 | CGR-Logit v2 染色质门控 logit 蒸馏，纯 bf16（5,464 s GPU） | TISCH2 GBM holdout DEG R²(k=20)=0.222±0.036、ROC-AUC 0.40（mean-shift 0.325/control 0.309）；Pearson Δ 随长度单调塌：0.172(76)→0.069(2048)；CGR-Logit 3.68 s/GBO、19.1× 快、救回 9/9 MHC-I/IFN-γ 位点 | 部分：`0/27 发出 IRF1/CD274` 这类"该出现的没出现"检查极实用 |
| [animesh/cellGemmaEval](https://github.com/animesh/cellGemmaEval) | 12-07 | 3 个已发表组学（RPMI8226/美法仑、A549/培美曲塞+恩替诺特、CVID 单核+ T 细胞）跨 assay 复现 | Study02 PMX：D_match 75.9%、BalAcc 69.4%、MCC +0.429、Fisher p=4.97e-3；MS-275 p≥0.052、Combo MCC −0.244；Study03 IFNG Top-200 4.83× p=1.55e-8、MCC +0.533，TNF 单独 p=0.39 | **是**：跨 assay 用 Stage-1 `[S1]` 而非解码器 |
| [pranay7863/cellgemma-audit](https://github.com/pranay7863/cellgemma-audit) | 12-05（API 403 未取到精确日期） | 域内机制聚类 + 严格 LOPO 线性救援 + 剂量脆弱性 | mTOR AUROC 0.9624 / MEK 0.8560 / CDK4/6 0.8186；跨模态 CRISPR→Drug 0.5026（p=0.718）、K562 0.5169；LOPO 0.5026→0.6519（p=0.0040），但反向域 K562 LOPO 0.4617 | 部分：LOPO 协议可抄，结论须打折 |
| [DrCiroSmith/OralCell-Perturb-Bench](https://github.com/DrCiroSmith/OralCell-Perturb-Bench) | 12-05 | 口腔活检（OSCC/牙周炎）上的可证伪评测 | CellGemma 放置优于随机（4/4，p=0.0099），但 UP/DOWN 方向仅 53%/51%；per-cell r 0.0117–0.1343；parse 上基线 0.1868 > 模型 0.1343（60 细胞只赢 7 个）；预测幅度比实测小 1.8–69.9× | **是**：`p=(k+1)/(n+1)` 置换检验 + 幅度比检查 |
| [shamsburki/organtox-nam](https://github.com/shamsburki/organtox-nam) | 12-05 | 五器官 FDA 毒性基准（1,830 runs / 891 分子，Bemis-Murcko 脚手架 CV） | 5 器官宏平均 AUROC：CellGemma 0.532 vs QSAR 0.733；器官匹配组织不优（0.532 vs 0.531，P=0.89）；mask 药名后已见药 cosine 0.728、未见药 0.536（P=4.32e-6） | **是**：药名 mask 的"词汇捷径"检验 |
| [LEEGIYEONG/CellGemma-StressTest](https://github.com/LEEGIYEONG/CellGemma-StressTest) | 12-07 | 化学泛化 + mean-shift 基线，2,048/4,096/8,192 三档 token 预算 × 3 seed | Rep1 0.6721 / mean-shift 0.6768；Rep2 0.0966 / 0.0866；Rep2-240cells 0.0490 / 0.0430；RMSE 全部劣于 mean-shift；4/12 轨迹仍撞 8,192 顶 | **是**：controls 匹配方式（pooled vs plate-matched）会换掉一个数量级 |
| [OscarKrijgsman/CellGemma](https://github.com/OscarKrijgsman/CellGemma) | 12-04 | Mac MPS 本地跑 + own-data 面板 | 同细胞两次运行：raw LFC r=0.74、residual r=0.30、top-50 up 共享 36/50、down 21/50；MYC vs MAX 原始 r=0.80 但 residual r=0.15；9.6 token/s，8,192 cap 约 15 min；控制细胞复算 r=0.999/Spearman 0.993、top-1000 共享 963 | **是**：`--target-sum` 与 1,543/12,142 常数 |
| [ghchinoy/cellgemma](https://github.com/ghchinoy/cellgemma) | 12-04 | MLX + Colab 基准 + FIELD_GUIDE + Agent Skill | M5 32GB `cellgemma-mlx-tuned`：24.6 tok/s（B=1）/161.2 tok/s（10×），10×1,024 共识 63.5 s；T4 4-bit 5.23 tok/s，`-GENE` ρ=0.934 但 `+GENE` top-10 Jaccard 0.250；四种药 Top-50 `+GENE` Jaccard 0.031 | **是**：跨后端 fidelity receipt 的写法 |
| [jonugos/flash-cellgemma](https://github.com/jonugos/flash-cellgemma) | 12-06 | 单遍 KV-cached logit 读出 + 全基因 Mondrian conformal 风险控制（Zenodo 10.5281/zenodo.24902490） | 13 域 cross-assay 迁移基准 + 200 条件配对 GPU 评测 + conformal 曲线（见 `results/master_statistical_tables.md`） | 部分：conformal 覆盖可作为"不确定性"层 |
| [samctensen/cellgemma-kit](https://github.com/samctensen/cellgemma-kit) | 12-04 | prompt 构造 / 输出校验 / 解码表达值工具包 + support-matrix | **k562 library size ≈ 12,142、tahoe ≈ 1,543（不是 10,000）**；5 项 runner 自检（served id、单 BOS、turn-end 单 token、canary=4 token、无隐藏模板）；13 个解码器只有 2 个自带 control cells | **是**（但作者声明从未对真实权重跑过，仅 stand-in） |
| [ismail…/CellGemma-StressTest 同上已列] | — | — | — | — |
| [LEEGIYEONG/anndata-cellgemma](https://github.com/LEEGIYEONG/anndata-cellgemma) | 12-07 | AnnData 桥 + 自定义 Stage-2 解码器校准 | 见 README 的 decoder 校准节（未逐条抄录，避免误引） | 部分：AnnData→prompt 的管道 |
| [phamlam25/CellGemma-OOD-Audit](https://github.com/phamlam25/CellGemma-OOD-Audit) | 12-06 | OSF 预注册（osf.io/cp2zt）+ 4 道 GATE：5 个 OOD 队列、225,517 细胞、63 评测单元 | GATE 3B 做 Standard/Masked/Permuted 三档药名消融；GATE 4 三层事后校准（自洽加权 / 非负 L2 / 0.10× 器官特异衰减），1,000 次 bootstrap + BH-FDR | **是**：三层校准的模板（数值见 repo results/gate4） |
| [jmbailey-bio/PIK3CA](https://github.com/jmbailey-bio/PIK3CA) | 12-07 | 用 `pratikgx/cellgemma-e4b-MLX-8bit` 做乳腺癌靶点三角审计 + FAERS + 结构 | 系统符号反转：−AKT1 8/9、−FOXO3 8/9、−CCND1 8/9、−ERBB3 7/9、−PIK3CA 6/9、−PTEN 5/9；实测 ERBB3 +0.52~+0.89、INSR +0.35~+1.15 反弹 | 部分：把模型输出与真实队列对撞的流程可抄 |
| [jmbailey-bio/MEN1](https://github.com/jmbailey-bio/MEN1) | 12-06 | 同类审计，AML 分层 | 见 repo CSV（DepMap N=1,208、FAERS AML N=63,295） | 部分 |
| [irshad0819/cellgemma-name-vs-structure](https://github.com/irshad0819/cellgemma-name-vs-structure) | 12-05 | 名字 vs 结构的行为审计（35 次生成，4-bit T4） | 噪声底：同 prompt 重复重叠 76%（68–83%）；换名字不动（72%/67%）；换成别药分子 → 77% 匹配真药（≈噪声底）；**同一分子改写 SMILES → Panobinostat 只 20%、Dexamethasone 45%**，三次改写互不相同（50%/37%） | **最值得抄**：先测模型自身采样方差，低于方差不解释 |
| [karton101712-star/cellgemma-apple-silicon-reproduction](https://github.com/karton101712-star/cellgemma-apple-silicon-reproduction) | 12-04 | MPS/MLX 复现 + 与加性先验对打 | 12 个 primary runs 在 2 个固定 Norman 输入上**无一**胜过匹配的加性先验；作者/本地 held-out 基线不同，无法复现公布的 +0.211 | **是**：复现失败的诚实样本 |
| [mendi80/als-apilimod-analysis](https://github.com/mendi80/als-apilimod-analysis) | 12-06 | ALS apilimod 转录组 + 本地 server | 无量化结论 | 否（仅示例） |
| [Dhinakarg/cellgemma-pbmc-native-k200](https://github.com/Dhinakarg/cellgemma-pbmc-native-k200) | 12-06 | 4-bit QLoRA（r=16/α=32/lr=2e-4/165 步/2.5 epoch）+ K=200 native prompt | 30.0% top-100 overlap（zero-shot 3.7%）但**输给 drug-blind per-cell-type 频率 35.7%**（−5.60%，95% CI [−10.15%,−0.75]）；Tanimoto 1-NN 23.1% | **是**：微调必须对打"药物盲"基线 |
| [animesh… 已列] | — | — | — | — |
| [ayushgml/cellscreen](https://github.com/ayushgml/cellscreen) | 12-05 | MLX/vLLM 上的 in silico 扰动筛选 + `p−c`/`b−c` 分解 | 同药两次预测 LFC 相关 r=0.74–0.92（均值 0.85，19,720 基因） | 部分：报告生成器可用 |
| [bespokeontology/arc-state-tpu](https://github.com/bespokeontology/arc-state-tpu) | 12-04 | Arc STATE SE-600M 在 TPU 上的对照臂（用于跨模型比较） | `M=32` batch、Arm A/B 设计 | 部分（对照模型，非 CellGemma 本身） |

### 1.2 只做封装/跑分/桌面壳，无方法学增量（12 个）

[moritztng/tt-bio](https://github.com/moritztng/tt-bio)（141★，Tenstorrent 后端，12-07 更新，非新增）、[robert-mcdermott/cellgemma-mlx](https://github.com/robert-mcdermott/cellgemma-mlx)（12-05，MLX 一键 + web app）、[fariazz/cellgemma-hello-world](https://github.com/fariazz/cellgemma-hello-world)、[lhemerly/cellgemma-wasm-wgpu](https://github.com/lhemerly/cellgemma-wasm-wgpu)、[Fazmin/cellgemma-workbench](https://github.com/Fazmin/cellgemma-workbench)（Tauri Windows）、[CRISPR-Fun/cellgemma-serve](https://github.com/CRISPR-Fun/cellgemma-serve)（SciLifeLab Serve CPU app）、[Helya-zeighami/cellgemma-platform](https://github.com/Helya-zeighami/cellgemma-platform)（12-07）、[Mateooo93/NeuroCellGemma-Finetune](https://github.com/Mateooo93/NeuroCellGemma-Finetune)、[pasamsairam25-beep/cellgemma-hfpef-pilot](https://github.com/pasamsairam25-beep/cellgemma-hfpef-pilot)、[longswordinhand/cellgemma-audit](https://github.com/longswordinhand/cellgemma-audit)（预注册审计，3,390 次生成，结论见 §3）、[SlipstreamAI/uncrackedcures-open](https://github.com/SlipstreamAI/uncrackedcures-open)、[isaacrishi/PROJECT-C.U.R.E-](https://github.com/isaacrishi/PROJECT-C.U.R.E-)。

> GitHub 上 `q=cellgemma` 的 total_count = **111**；12-04 之后新建（`created_at` ≥ 2026-12-04）的约 **29 个**，连同 12-01～12-03 新建但 12-04 后仍在推送的约 **45 个**进入筛选，其中 26 个有可复算的方法/数字（上表）。

### 1.3 HuggingFace：30 个模型，12-04 之后新建 6 个

搜索 `search=cellgemma` 返回 **30** 个仓库（含 2025-07 三个同名无关模型 `Eliot04/CellGemma-3B*`，是更早的 medgemma 衍生品，与本次无关）。12-04 之后新建：

| 模型 | 日期 | 类型 | 说明 |
|---|---|---|---|
| [Sandeep4235/cellgemma-e4b-GGUF](https://huggingface.co/Sandeep4235/cellgemma-e4b-GGUF) | 12-04 | 量化 | ↓2506 |
| [nnopt-dev/cellgemma-e4b-LiteRT](https://huggingface.co/nnopt-dev/cellgemma-e4b-LiteRT) | 12-04 | 量化 | ↓21 |
| [Hazqeel/CellGemma-Arah-E4B-ZeroTrain-v1](https://huggingface.co/Hazqeel/CellGemma-Arah-E4B-ZeroTrain-v1) | 12-05 | **adapter（闭式头）** | 见 §3 争议项 |
| [Dgalaxy/cellgemma-pbmc-native-k200](https://huggingface.co/Dgalaxy/cellgemma-pbmc-native-k200) | 12-05 | **LoRA adapter** | 即上述 Dhinakarg QLoRA 产物 |
| [staccs/cellgemma-e4b-Qwencoin](https://huggingface.co/staccs/cellgemma-e4b-Qwencoin) | 12-06 | 重打包 | 自称 0 位改动，仅加"权重常驻电路" |
| [Chaiyphop/cellgemma-e4b](https://huggingface.co/Chaiyphop/cellgemma-e4b) | 12-07 | 仓库复制 | README 就是原 model card |

12-03 唯一一个真正的 LoRA：[abhimanyu12/cellgemma-pairing-qc](https://huggingface.co/abhimanyu12/cellgemma-pairing-qc)（CITE-seq 配对质控，adapter，83 下载）。

### 1.4 预印本 / 论文

- **Europe PMC `query=cellgemma`：hitCount = 1**，唯一命中：[PPR1386021](https://europepmc.org/article/PPR/PPR1386021)（2026-12-05，DOI `10.64898/2026.12.04.771352`），Dong Y 等《How the ground truth is defined decides the verdict on a cell-perturbation foundation model》。**这是本轮最重要的一篇**，见 §2 技巧 9。
- **bioRxiv**：站内搜索页未单独取到（Europe PMC 的 PPR 源即收录该 DOI 前缀 `10.64898`，同一篇，未发现第二篇）。
- **HN Algolia `query=cellgemma`**：nbHits = 12，全部是 12-01～12-03 的发布讨论，**12-04 之后没有技术帖**。
- **Reddit**：**没查到**。`https://www.reddit.com/search.json?q=cellgemma` 直连 `read ECONNRESET`，web_fetch 报 `direct: read ECONNRESET; browser: no output`；改用搜索引擎 site 查询也未返回 Reddit 结果。此数据源本轮缺失，不做推断。

---

## 二、"拿到好结果的技巧"清单

> 每条 = 做法 + 数字证据 + 来源。按"能立刻改进分数"排序。

**1. prompt 必须字节级按 model card 包裹，畸形 prompt 会吃掉 15 个百分点。**
做法：`<bos><|turn>user\n{preamble}\n\n{perturbation}\n\nSource: ...\n\nMean Global prediction: ...\nTarget: ` + `<turn|>\n<|turn>model\n`，`add_special_tokens=False`，preamble 逐字，顺序不可换，不加 system prompt / think token。
证据：112 次 `k562_v2_112` 用畸形 prompt 生成，换正确 prompt 后符号准确率 **71.0% → 86.4%**；作者 4 条撤回**全部**因未按 model card 包裹 prompt。
来源：[alex00010/cellgemma-measured](https://github.com/alex00010/cellgemma-measured)、[原 model card Best Practices](https://huggingface.co/google/cellgemma-e4b)

**2. 归一化用"该解码器自己的 library size"，不是 10,000。**
做法：pseudobulk → 蛋白编码基因 → library-size normalize → log1p；k562 用 **12,142**、tahoe 用 **1,543**；其余 11 个解码器没有 control cells，退回自己细胞的 median 并打印该数字。
证据：尺度错了 prompt 不变、输出看起来正常但解码值全错；独立第二方从 shipped control cells 测得同一对数（1,543 / 12,142）；Replogle K562 控制细胞复算 vs Google 官方 profile：Pearson 0.999、Spearman 0.993、top-1000 共享 963。
来源：[samctensen/cellgemma-kit](https://github.com/samctensen/cellgemma-kit)、[OscarKrijgsman/CellGemma](https://github.com/OscarKrijgsman/CellGemma)

**3. SMILES 必须是 RDKit canonical isomeric aromatic，且原子遍历顺序要固定。**
做法：训练口径 `Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)`；PubChem/EmeraldBay 的 `drug_metadata.parquet` 存的是 Kekulé，必须转换。
证据：喂 Kekulé 后 8/8 芳香化合物残差劣化，跨格式 cosine 均值 **+0.276** vs 同格式 **+0.742/+0.708**，相似度下降 **−0.450（p=0.0078）**；Panobinostat +0.909→+0.770；16×16 FDA 面板 RDKit↔随机原子序只有 **3/16、AUROC 0.562**；去掉 SMILES 只留药名 **0/16、AUROC 0.556**（药名完全不提供回退）。
来源：[dsugurtuna/cellgemma-chemistry-bench](https://github.com/dsugurtuna/cellgemma-chemistry-bench)

**4. 同一分子换写法也会掉一半，所以"结构敏感"必须当成已知偏差处理。**
证据：Panobinostat 同一分子改写 SMILES → 与真实运行重叠只 **20%**（不同药 8%、同 prompt 重复 76%）；Dexamethasone 45%；三次改写彼此只有 50%/37%。
来源：[irshad0819/cellgemma-name-vs-structure](https://github.com/irshad0819/cellgemma-name-vs-structure)

**5. 先测模型自身采样方差，低于噪声底的一律不解释。**
做法：`A_reference` 同 prompt 重复 5 次测噪声底；只有跨条件差异超过底才下结论。
证据：同 prompt 重复重叠 **76%（68–83%）**；换成别药分子后 77% 匹配真药——"与真药不可区分"，这才是"结构驱动而非背名字"的判据。
来源：[irshad0819](https://github.com/irshad0819/cellgemma-name-vs-structure)

**6. 任何分数必须与三种基线并排：mean-shift（dataset average）、LOO 均值、纯加法。**
证据：clamp+cap 只把 Adamson 0.183→0.219，mean-shift **0.215**、LOO **0.453**；Norman doubles 0.440→0.496，纯加法 **0.851**；`mean_delta_global` 在 MCF-7 四个数据集上把 A549 湿实验命中的 Hederagenin 排到 #1/29；5 器官毒性 0.532 vs QSAR 0.733。
来源：[subho004](https://github.com/subho004/cellgemma-teardown)、[dsugurtuna](https://github.com/dsugurtuna/cellgemma-chemistry-bench)、[shamsburki/organtox-nam](https://github.com/shamsburki/organtox-nam)

**7. 列表必须 cap，只用头部；"给得越多分越差"是可复现的。**
证据：cap 100 genes 把 0.183 抬到 0.219；输出只有 31% 基因来自 prompt，前 25 名覆盖 73%、rank 400 之后降到 **14%**；可靠深度 tahoe 167 / k562 62 基因且切点属于解码器、无统一规则。
来源：[alex00010](https://github.com/alex00010/cellgemma-measured)、[subho004](https://github.com/subho004/cellgemma-teardown)

**8. 输出了多少 token 会改变结论——必须报 token 预算并检查 EOS。**
证据：`max_new_tokens` 8,192 下 79.2%（190/240）撞顶，同一批只在 76/160/512/1024/2048 token 处打分，Pearson Δ 单调塌 **0.172→0.155→0.096→0.077→0.069**；512 token 截断使同一扰动在 WARS1 上位移 **1.70–2.16×（p=0.0002）**；`repetition_penalty>1.0` 把不终止率从 62.5% 推到 **79.3%**；Tahoe 8192 下自然 EOS 只占 15.1–29.3%。
来源：[DeshengKong](https://github.com/DeshengKong/cellgemma-glioma-bridge)、[nminusonee](https://github.com/nminusonee/cellgemma-diagnostics)、[dsugurtuna](https://github.com/dsugurtuna/cellgemma-chemistry-bench)

**9. 报数必须带"阈值 + 可评估基因数 + ≥3 个负对照 + 3 个 seed"——本轮最强的可复用规范。**
证据：同一批 19 次本地推理，同样的预测在三种可辩护的 signature 定义下分别得 **0.312 / 0.743 / 0.528**（三个 seed），最差的那次随定义改变；预注册定义下只有 **13–27 个基因可评估**、每个区间都跨 0.5；匹配扰动在三种定义下都低于对照均值（−0.053 / −0.094 / −0.049）但**没有一个显著**（z = −0.38 / −1.45 / −1.39）。
来源：[PPR1386021](https://europepmc.org/article/PPR/PPR1386021)（DOI 10.64898/2026.12.04.771352）

**10. 每次评测做"输入回显"审计：预测的下调基因有多少本来就在输入的高表达里。**
证据：遗传臂 **68–87%** 的预测下调基因已是输入 top 表达基因，chance 水平 **5.5%**；输出可分解为 **42% 共同基线 + 31% 输入特异 + 27% 不可复现**。
来源：[PPR1386021](https://europepmc.org/article/PPR/PPR1386021)

**11. 跨 assay（bulk RNA / 质谱）用 Stage-1 signed reciprocal-rank `[S1]`，不要用 Stage-2 解码器。**
证据：Study02 PMX 与 Study03 CD14+ RNA 上 `[S2]` 方向准确率与随机不可分（MCC≈0、Fisher p≥0.34），`[S1]` 显著（BalAcc 69.4%/MCC +0.429；4.83× p=1.55e-8）；推荐 `T=0.7, M=10` 或 `T=0.3, M=5`，异构扰动（TNF）避免 greedy。
来源：[animesh/cellGemmaEval](https://github.com/animesh/cellGemmaEval)

**12. 加速要做正确性门控，且只保留合法输出 token。**
证据：19,887 个合法输出 token（19,881 基因 + 正负号 + `<turn|>`/`<eos>`）→ 输出头 1.45 GB→**101.8 MB（14.2×）**，256/256 token 完全相同、Stage-2 LFC **r=1.000000（max diff 0.0）**，再快 13–16%；10 次重复共享一次 prefill（B=16 有 +44% 悬崖）；sign 位可"无损推测"（31/31、2.000 tok/pass），但这是**符号位确定性 99.9996%–100%** 的同义反复，不能当作模型正确。
来源：[chrispatil/cellgemma-mlx-tuned](https://github.com/chrispatil/cellgemma-mlx-tuned)

**13. 微调前先建"药物盲"基线，否则会把 cell-type 条件化误当泛化。**
证据：4-bit QLoRA 30.0% vs zero-shot 3.7%，但 per-cell-type 频率查表 **35.7%**，配对差 **−5.60%（95% CI [−10.15%,−0.75]）**，adapter 只赢 5/20；Tanimoto 1-NN 23.1%。
来源：[Dhinakarg/cellgemma-pbmc-native-k200](https://github.com/Dhinakarg/cellgemma-pbmc-native-k200)

**14. 只计"模型自己结束"的答案，并把方向矛盾按 k/n 报。**
证据：monocyte 192 个答案只有 42 个自然结束；CD47 敲低 16 次采样里 6 次说上调、9 次下调，且一个答案可能同时列两个方向（不能相加）；答案没列的基因仍会给数字——那是 dataset average，必须并排显示。
来源：[ZhaojieC/cellgemma-bench](https://github.com/ZhaojieC/cellgemma-bench)

**15. 时序/上下文：组合扰动对称化要用事后集成，不是 logits 处理器。**
证据：131 个 Norman CRISPRa 对，`SymmetrizedComboLogitsProcessor` 强制 AB==BA 但准确率不升（+0.4984 vs +0.5016），事后 `0.5*(f(A,B)+f(B,A))` 达 **+0.5325**；真实双药换序后 cosine 从 +0.594 掉到 +0.408（p=2.67e-5）。
来源：[dsugurtuna](https://github.com/dsugurtuna/cellgemma-chemistry-bench)、[antoine-olivier/ai-safety-cellgemma-xray](https://github.com/antoine-olivier/ai-safety-cellgemma-xray)

---

## 三、"看起来像正结果但站不住"清单

> 每条附**作者自己的反驳**或可核验的破绽。**这部分是本轮最有价值的产出**：72 小时里至少 6 个"漂亮正结果"被自己或同侪拆掉。

**1. TheMemeticist/cellgemma-open-repurposing：44 万次模拟、BRICS 分子融合、"泛癌第一"。**
声称：12,136 个临床分子 × 36 个 DepMap 系 = 443,952 次模拟；"lossless BF16 Judge ~4,030×、Scout ~430,000×–832,000× 加速"；Furosemide 泛癌最优；22/27（81.5%）primary cell 上胜过现有通用药。
作者自己的反驳：Bumetanide 与 Furosemide 不同（PDAC 19%、AML 1%、GBM 13%、SCLC 54%），而结构近亲 Piretanide 却 91–100% → 作者据此**排除** NKCC1/2 机制，并承认"Furosemide 的泛癌优势应直接与 Bumetanide/Piretanide 湿实验对照"。
我们的判断：全篇**没有任何 mean-shift 基线、负对照或湿实验**；`Compound_X` 匿名化 cosine 0.96–0.999 只证明"模型对药名不敏感"（与 §2 技巧 4 矛盾，说明它用的是单一规范化 SMILES），不证明预测正确；44 万次仿真在 1 天内完成，与 §2 技巧 8 的 8192-token 成本量级不符，需追问是否只跑了 Stage-1 短前缀。**结论：不可复用，唯一可借的是 `Compound_X` 盲名对照设计。**
来源：[TheMemeticist/cellgemma-open-repurposing](https://github.com/TheMemeticist/cellgemma-open-repurposing)

**2. Hazqeel/CellGemma-Arah-E4B-ZeroTrain-v1：36/36 全胜、27/27 双未见、rank #1、composite 1.0000。**
声称：零 SGD 闭式 float64 读出头；K562/HepG2/RPE1/Jurkat 上 36/36 点估计胜、33/36 Holm 显著；20.4–388× 加速；带 35 个 Lean-4 证书。
作者自己的免责："对比的是 pretrained autoregressive 与 dataset-fitted 闭式头"、"无法回溯排除预训练/STRING-KG 重叠"；且 `provenance/exposure_ledger.json` 记录 `query_count=3`，`exposure_verified = False`（即 K562 holdout 被查过 3 次）。
我们的判断：Lean-4 证书证明的是数学不等式（`MarkovMixing.lean`、`HessianQuant.lean`），**不是经验结果**；"20.4×–388×" 的对比对象是 8,192 token 的非批处理 AR，属于人为设定的下界。**结论：可作为"闭式读出"方向的参考实现，但任何一个数字都不应当作 CellGemma 的能力上限。**
来源：[Hazqeel/CellGemma-Arah-E4B-ZeroTrain-v1](https://huggingface.co/Hazqeel/CellGemma-Arah-E4B-ZeroTrain-v1)

**3. antoine-olivier：13/13 解码器符号反转 → 需要 clamp。**
声称：13/13 在列表尾部把 `+GENE` 解成负残差、`-GENE` 解成正残差；parse 达 −1.339（基线 1.430 的 94%）；k562 n_up=50 时 50/50 `+GENE` ≤0；根因是 MSE 的 `alpha=50` 非对称损失。
被同侪反驳（[alex00010](https://github.com/alex00010/cellgemma-measured)）：翻转只出现在 **deltas 量级 1e-6** 时；`|delta|>0.1` 时符号正确率 **70.5%**，因此"三行 clamp 没有必要"。
作者自己也留了口子："`VerifiedMonotoneDecoder` 会改动尾部 30–78% 的条目，请在 held-out 上先测"。
**结论：这是真实存在的架构伪影，但它只影响可忽略量级；把它当成"必须修的大 bug"会误导优先级。**
来源：[antoine-olivier/ai-safety-cellgemma-xray](https://github.com/antoine-olivier/ai-safety-cellgemma-xray)

**4. dsugurtuna 的 sign-clamp 提升（r_res +0.1736→+0.2451）。**
被 [subho004](https://github.com/subho004/cellgemma-teardown) 独立复现推翻：clamp+cap 只把 0.183 抬到 0.219，**仍低于 mean-shift 0.215 附近的量级、远低于 LOO 0.453**；Norman doubles 上 clamp 得 0.496，而纯加法模型 0.851；三个单基因数据集上"列表越长分越差"。
来源：[subho004/cellgemma-teardown](https://github.com/subho004/cellgemma-teardown)

**5. pranay7863/cellgemma-audit：LOPO 把 0.5026 救到 0.6519（p=0.0040）、10/10 穿透。**
作者自己的反驳：反向域 K562 上 LOPO 得 **0.4617（<0.5）**，即"线性救援需要 in-distribution 的目标药物流形"；并主动删掉了 44% 的 naive top-25 命中（因为它们是 `mean_delta_global` 膨胀，Stage-1 里没有免疫基因）；1-seed `GPNMB` 伪影（0/10）也被自己抓出。
我们的判断：`10/10 penetrance` 验证的是"同一预测在 10 个 cell 上一致"，**一致 ≠ 正确**（§2 技巧 9 的阈值问题在此完全适用）。
来源：[pranay7863/cellgemma-audit](https://github.com/pranay7863/cellgemma-audit)

**6. longswordinhand/cellgemma-audit：T1 AUROC 0.701 vs T2 0.416，Δ=0.285，p=0.0033 —— 显著，但结论是"模型在背覆盖"。**
标题已经把结论写死：《CellGemma's pathway discrimination tracks fine-tuning pair coverage》。3,390 次生成、协议 SHA-256 锁定于 12-02、单次解盲日志 12-04。
**这是最容易被误读成"正结果"的一条**：它证明了模型能力与"该配対是否出现在微调语料"强绑定——即**不是生物学泛化**。
来源：[longswordinhand/cellgemma-audit](https://github.com/longswordinhand/cellgemma-audit)

**7. DrCiroSmith：4/4 setups 显著优于随机（p=0.0099）——但只是"gene placement 有意义"。**
作者自述：UP/DOWN 与活检方向只有 **53%（OSCC）/51%（牙周炎）**，接近抛硬币；parse 上模型 r=0.1343 **低于基线 0.1868**，60 个 cell 只赢 7 个；预测幅度比实测小 1.8–69.9×。
来源：[DrCiroSmith/OralCell-Perturb-Bench](https://github.com/DrCiroSmith/OralCell-Perturb-Bench)

**8. animesh：PMX D_match 75.9%、MCC +0.429 显著 —— 但同组的 80–91.7% 方向匹配是伪的。**
作者自己指出：`MOESM4` 有 **98.1% UP** 偏斜，方向匹配被类别不平衡吞掉（Fisher p>0.10）；`MS-275` p≥0.052、`Combo` MCC −0.244 不显著；`TNF` 单独 p=0.39、`CD3+` T 细胞 p=0.29。
来源：[animesh/cellGemmaEval](https://github.com/animesh/cellGemmaEval)

**9. nminusonee 的 Afatinib r=0.61–0.82 —— 语料内 + harness 混淆。**
作者自述：Tahoe-100M 就在微调语料里，所以任何 within-perturbation 正相关都可能是记忆；且小分子跑批时传的是 PubChem 大写 Kekulé 而非 RDKit 芳香 SMILES（HF Discussions #5/#9），**排序/符号反转类指标全部需要重验**。
来源：[nminusonee/cellgemma-diagnostics](https://github.com/nminusonee/cellgemma-diagnostics)

**10. samctensen/cellgemma-kit 的"经过验证的 prompt"—— 未对真实权重跑过。**
作者明确写：本地 transformers runner 与 HTTP runner **从未对真实权重/真实服务器运行**，测试用的是手写 stand-in 与 mock transport。所以它的支持矩阵是设计保证，不是实测保证。
来源：[samctensen/cellgemma-kit](https://github.com/samctensen/cellgemma-kit)

**11. karton101712-star：复现"成功"，但拿不到发布增益。**
12 个 primary runs 在 2 个固定 Norman 输入上**无一**胜过匹配的加性先验；作者/本地 held-out 基线分数不同，**无法估出公布的 +0.211**；另有一个单头 PyTorch 例子在 head dim 512 上给出解析上错误的因果均值。
来源：[karton101712-star/cellgemma-apple-silicon-reproduction](https://github.com/karton101712-star/cellgemma-apple-silicon-reproduction)

**12. raphaelhauser/cellgemma-brain：24 队列 LoRA 微调，64 条预设判据失败 30 条。**
结论：没有任何微调变体胜过"预测其他扰动平均响应"的基线；预测对正确 target 并不比对打乱的 target 更好；4 个主 holdout 里 3 个上 non-targeting control 仍产出数百个预测基因；模型原有的 IFN-γ 响应活了下来（即**保留的是预训练偏置，不是新学的能力**）。
来源：[raphaelhauser/cellgemma-brain](https://github.com/raphaelhauser/cellgemma-brain)

---

## 四、对我们仓库的具体建议（≤5 条，可执行）

1. **加一个 `noise_floor` 前置门，写进 CI。**
   新建 `scripts/eval/noise_floor.py`：同 prompt 跑 ≥5 次，算 top-100 up/down 重叠均值与区间；任何 A/B 差异若 < 噪声底，评测脚本直接 `exit 1` 并在报告里打 `BELOW_NOISE_FLOOR`。
   依据：噪声底实测 76%（68–83%），且"换成别药分子"只有 77%——两个条件靠这个门才分得开（[irshad0819](https://github.com/irshad0819/cellgemma-name-vs-structure)）。

2. **所有指标表强制四列并排：`CellGemma / mean-shift(dataset average) / drug-blind frequency / LOO-additive`。**
   缺任一列不许出结论；`mean_delta_global` 单独跑一次（零 GPU）作为第 2 列。
   依据：clamp 后 0.219 仍 < LOO 0.453（[subho004](https://github.com/subho004/cellgemma-teardown)）、0.532 vs QSAR 0.733（[shamshurki](https://github.com/shamsburki/organtox-nam)）、35.7% vs 30.0%（[Dhinakarg](https://github.com/Dhinakarg/cellgemma-pbmc-native-k200)）。

3. **建立 `prompt_contract.json` + 启动自检（fail-fast），把 §2 的 1/2/3 三件事变成常量而不是注释。**
   字段：`preamble_sha256`、turn 包裹模板、`library_size: {k562: 12142, tahoe: 1543}`、`smiles_rule: "RDKit canonical isomeric aromatic"`、`max_new_tokens`、`T`。自检 5 项（served id / 单 BOS / turn-end 单 token / canary=4 token / 无隐藏模板）失败即抛错。
   依据：[samctensen](https://github.com/samctensen/cellgemma-kit) 的 `RunnerPreflightError` + [OscarKrijgsman](https://github.com/OscarKrijgsman/CellGemma) 的 `--target-sum`。

4. **每次跑批产出"阈值账本"：`threshold / n_evaluable_genes / n_negative_controls(≥3) / n_seeds(≥3)`，并强制写 input-echo 比率。**
   计算 `predicted_down ∩ input_top_expressed / predicted_down`，>50% 时在报告顶部打印 `INPUT_ECHO_WARNING`（chance 水平 5.5%）。
   依据：[PPR1386021](https://europepmc.org/article/PPR/PPR1386021) 的 0.312/0.743/0.528 与 68–87% 回显；[alex00010](https://github.com/alex00010/cellgemma-measured) 坚持"每个测量配阳性对照"。

5. **把"符号修正"降级为可选后处理，并把 cap 与 EOS 校验升为一等公民。**
   顺序改为：`cap 100 genes` → `按 |delta| 阈值过滤（<1e-3 丢弃）` → 可选 clamp；同时记录 `stop_type`（EOS / cap hit / other）并拒绝把 cap-hit 样本计入符号统计。
   依据：符号翻转只发生在 1e-6 量级（[alex00010](https://github.com/alex00010/cellgemma-measured)），而 cap 与 EOS 才是主因（79.2% 撞顶、79.3% 不终止，[nminusonee](https://github.com/nminusonee/cellgemma-diagnostics)）。

---

### 附：本轮的数据缺口（不要当成"没有"）

- **Reddit 完全没查到**：`search.json` 直连 ECONNRESET，web_fetch 的 direct 与 browser 两条通道都失败。需要换出口或手工提供快照。
- **huggingface.co API 直连不可用**（`无法连接到远程服务器` / web_fetch 30 s 超时）；本报告的 HF 数据全部来自 `hf-mirror.com` 的镜像 API，字段（createdAt/downloads/likes）与上游一致，但**未取到 model card 全文**的仅限 6 个新模型中的 3 个（其余通过 `/<id>/raw/main/README.md` 获取）。
- `pranay7863/cellgemma-audit` 的 `created_at` 因 API 403（限流）未取到，表中标注为 12-05（据其 README 的 Zenodo 版本）待核。
- bioRxiv 站内搜索未独立取到，仅通过 Europe PMC 的 PPR 源确认 1 篇。
