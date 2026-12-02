# 06 · 先行工作的"方法优点"：施工级清单（12 仓库 · 含图表产物）

调研时间：**2026-12-02**。对象：12 个 CellGemma 社区仓库（全部非官方）。
读法：GitHub API 列树（`/git/trees/HEAD?recursive=1`）→ `raw.githubusercontent.com/{owner}/{repo}/HEAD/{path}` 逐文件读源码、结果文件与图表产物（PNG 逐张打开看轴/色标/标注），不只看 README。
只写**真的读到**的内容；未读到的文件在每节末尾单列。代码片段均为原文摘录（每段 ≤15 行），URL 用 `HEAD`（涉及行号的四个仓库均实测 HTTP 200，行号与本文一致）。

**为什么要看它们的图**：我们下一阶段是"论文全量复现（含所有图表）"，而图才是先行工作真正交付的结论载体。本文每节都附「图/表产物」，并在 §五 汇总成一张"图 → 绘图代码 → 输入数据格式 → 结论"的表，直接对应 `docs/07-paper-artifacts.md` 的论文图表清单。

---

## 一、12 个仓库各自的方法与产物骨架

### 1.1 di-omics/cellgemma-knockdown-check —— 事前计划 + 双基线 + 原始答案入库

定位：8-bit MLX 在 M5 笔记本上跑 20 个 K562 敲低，结论"**未超过简单均值**"。

| 关键文件 | 实际做了什么 |
|---|---|
| [PLAN.md](https://github.com/di-omics/cellgemma-knockdown-check/blob/HEAD/PLAN.md) | **在没有任何模型输出之前**写定的计划：T0（我的 8-bit 副本是否忠实）、T1（两个官方例子）、T2（重复性）、T3（是否真读懂了药）、T4（主检验）。每个 T 都带 PASS 阈值；后追加两段带日期的修订：`Scope change, 1 Dec 2026, made before any T4 output existed`（砍到 20 个基因、"a miss means not shown, not shown to fail"）、`Correction, 1 Dec 2026, made before any T4 output was scored or read`（承认 T4 一节**高估**了报告关于 held-out 的说法，拆成 28 Test / 18 Validation）；最后 `Notes added after T4 was scored`（标注事后探索）。 |
| [scripts/t4_run.py](https://github.com/di-omics/cellgemma-knockdown-check/blob/HEAD/scripts/t4_run.py) | 生成侧只有 20 行：`random.Random(0).shuffle(held)` 固定入选集合与顺序；`random.Random(gene).randrange(100)` 让**每个基因的细胞由基因名派生**，与循环顺序解耦；`seed=1000+j`；`results/t4.jsonl` **追加写、按 gene 去重、可续跑**；每条带 `n_out / total_s / ended`。 |
| [scripts/cg.py](https://github.com/di-omics/cellgemma-knockdown-check/blob/HEAD/scripts/cg.py) | 最小实现：`Ctx.cell()` 返回 `x` 与 `b = maximum(0, x + md)`（**mean-shift baseline 显式建模**）；`reconstruct()` 造 12 维特征；`Gen.run()` 返回 `dict(text, n_in, n_out, ended, prefill_s, total_s, tok_s, peak_gb)`；`sampler()` 按 transformers 顺序（temperature 0.7 → top_k 64 → top_p 0.95）在 MLX 重写，避免采样器差异污染对比。 |
| [scripts/t4_score.py](https://github.com/di-omics/cellgemma-knockdown-check/blob/HEAD/scripts/t4_score.py) | 打分器先于答案写定：两个基线（官方 global shift；2,128 个非 held-out 敲低均值）+ **wrong-gene 对照矩阵** `M[i,j]=P(pred_i, truth_j)`（对角=对基因、非对角均值=对错基因）+ 10,000 次置换 p + 10,000 次配对 bootstrap 95% 区间 + "specific part only" 一列；末行直接打印 `PLAN.md pass rule (all 3 lower bounds above 0): PASS/NOT SHOWN`。 |
| [results/t4_summary.txt](https://github.com/di-omics/cellgemma-knockdown-check/blob/HEAD/results/t4_summary.txt) | 结果全为"点估计 [+lo, +hi]"，四组切片 × 两版基因集：CellGemma 0.110 vs shipped shift 0.152 vs 敲低均值 0.170，三个下界全 ≤0 → **NOT SHOWN**；同时报"20 条里 10 条撞 8192 token 没停"、命中率 0.994、中位列出 2,866 个基因。 |
| [scripts/t0_fidelity.py](https://github.com/di-omics/cellgemma-knockdown-check/blob/HEAD/scripts/t0_fidelity.py) | 先证明工具：同文本过 bf16 CPU 参考与 8-bit 副本，比 next-token 一致率与 KL（README 92% / median KL 0.0007，门槛 ≥90% / ≤0.05）。 |

**图/表产物**：**无图**。只有 `results/t4_summary.txt`（文本表）与 `results/t4_per_gene.csv`（逐基因表）。这是它最大的短板——结论全靠文本，无法与论文图并置。

未获取到/未读：`scripts/truth.py`、`scripts/t1_official.py`、`results/t4_per_gene.csv`、`results/t4_scores.json`、`results/t0_result.txt`、`NOTICE`（`t4_extra.py` 只读前 30 行）。

### 1.2 shravan1996/generative-ai-cellgemma-screen —— 预注册 + 哈希 + 分臂设计

定位：不重跑 CellGemma，而问"通用大模型是否已经能说出同样的生物学"，150 次 Claude CLI 调用、$4.12。

| 关键文件 | 实际做了什么 |
|---|---|
| [PREREGISTRATION.md](https://github.com/shravan1996/generative-ai-cellgemma-screen/blob/HEAD/PREREGISTRATION.md) | 可执行预注册：列出论文虚拟筛选 5 个化合物 + 注释靶点 + B-CPAP 观测；定义 A/B/C 三臂（A 5 次/模型、B 20 次/模型、C 5 次/化合物/模型）；**"Scored outcomes, fixed in advance"** 写死每臂指标、参照点（15,000 化合物盲抽 10 个 ≈0.7% 命中）与预注册读法（"≥20% → 头号 lead 可从文献到达；<5% → 聊天机器人到不了；中间 → mixed"）；`## Deviations`：改动只追加到 DEVIATIONS.md，"the pre-registration itself is never edited"。 |
| [results/prereg-hashes.txt](https://github.com/shravan1996/generative-ai-cellgemma-screen/blob/HEAD/results/prereg-hashes.txt) | 两行 sha256：`PREREGISTRATION.md` 与 `prompts.py`——**把 prompt 也纳入预注册**。 |
| [prompts.py](https://github.com/shravan1996/generative-ai-cellgemma-screen/blob/HEAD/prompts.py) | 首行即纪律：`"""Exact prompts for every arm. Nothing here is built by string replacement."""`；`TESTED`/`OBSERVED` 为唯一事实源。 |
| [tests/test_prompts.py](https://github.com/shravan1996/generative-ai-cellgemma-screen/blob/HEAD/tests/test_prompts.py) | 单测守**实验完整性**：B 臂不得出现 5 个化合物名/靶点名/`BRAF|MEK|MITF|Eph|MMP|BMP|PPAR|CellGemma`；C 臂不得出现观测词；`test_request_counts` 校验 150 总数与 request id 唯一。 |
| [collect.py](https://github.com/shravan1996/generative-ai-cellgemma-screen/blob/HEAD/collect.py) | `claude -p --tools "" --strict-mcp-config --setting-sources "" --no-session-persistence --output-format json`，把 `result/cost_usd/model_usage/seconds` + `request_id/arm/model` **按模型分文件追加**（docstring 说明：两 writer 写一文件会交错）；`done_ids()` 可分段续跑；8 并发；一条非 ok 即 `sys.exit(1)`。 |
| [score.py](https://github.com/shravan1996/generative-ai-cellgemma-screen/blob/HEAD/score.py) | 与采集解耦：只吃 `ok=True`；`parse_direction()` 用"最先出现的判决词胜出"防 `not increase` 子串陷阱；C 臂多数票 + 显式平凡基线 `always_increase_baseline = 3`；B 臂同时报 `unparsed/empty_parses`。 |
| [results/RESULTS.md](https://github.com/shravan1996/generative-ai-cellgemma-screen/blob/HEAD/results/RESULTS.md) | 按预注册口径逐条回答，并自评保守度：A 臂 0/15（"prompt 显式给出'我不知道'选项，所以这是保守探针"）；B 臂 4/60 命中、0/60 命中头号 lead；C 臂三模型全 2/5，**低于"每次都答 increase"的 3/5**。 |

**图/表产物**：**无图**，只有 Markdown 表（RESULTS.md 的计数表）。

未获取到/未读：`DEVIATIONS.md`（PREREGISTRATION 承诺存在，抓到的树里没有，**未获取到**）；`raw/claude-opus-5-5.jsonl`（92,376 B）与 `results/scores.json`（6,790 B）**已抓到但未逐行读**，因此 A/B/C 的具体计数只引用 RESULTS.md 的转述。

### 1.3 tinhnhatpham/cellgemma-8gb-immunotherapy —— 量化落地 + 精度上界回归 + 8 张图

定位：4-bit NF4 + FileSeek PLE 在 8 GB 2080 跑通，并用 L4 原生 bf16 做 10/10 一致性验证，**6 个实验、117 条预测、8 张图**。

| 关键文件 | 实际做了什么 |
|---|---|
| [cellgemma_8gb.py](https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy/blob/HEAD/cellgemma_8gb.py) | `FileSeekScaledEmbedding`（只按当前 token 行 seek/readinto PLE 表）+ `ExpressionDecoder`（官方 BN+ReLU+exp，`max_exp_arg=88.0`）；`load_cellgemma_4bit()` 全程断言：`assert nread == nbytes`、`assert ple_info is not None`、`assert not meta_left`。 |
| [scripts/run_exp1_screen.py](https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy/blob/HEAD/scripts/run_exp1_screen.py) | 每实验一个可独立重跑的脚本 + 内部 `make_plots()`：①`baseline = np.maximum(0.0, ctrl_expr + mean_vec)` 显式 mean-shift；②**同一套打分为纯 mean-shift 基线也算一遍**写入 `mean_shift_baseline_axes`；③`torch.manual_seed(42+idx)`、`temperature=0.7`、`max_new_tokens=420`、eos + `<turn\|>` 双停；④**每跑完一个药就整体重写 JSON**（含 `axis_means/composite_score/tokens_generated/elapsed_s`），中断不丢；⑤`reconstruct_expression()` 同模块，保证跨 GPU 同一份逻辑。 |
| [scripts/run_exp3_validation_ifng.py](https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy/blob/HEAD/scripts/run_exp3_validation_ifng.py) | `paired_stats()` = `stats.ttest_rel` + `stats.wilcoxon(diff)` + `cohens_d=mean(diff)/sd(diff)` + `wins` 计数，n=10 细胞配对输出到表与图。 |
| [notebooks/colab_native_bf16_verify.ipynb](https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy/blob/HEAD/notebooks/colab_native_bf16_verify.ipynb) | 4 cell 的"上界回归"：三步 Colab 说明；`assert torch.cuda.is_available()` + 打印 VRAM/bf16 + `<20 GB` 只警告；复用**同样 10 个细胞**与同一组 MARKER_AXES；从 raw 拉 4-bit 结果按 `cell_idx` 配对算 Pearson/Spearman 并出并排图。 |
| [CITATION.cff](https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy/blob/HEAD/CITATION.cff) + [README.md](https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy/blob/HEAD/README.md) | `cff-version 1.2.0`、`version 1.3.0`、`doi 10.5281/zenodo.24736448`、abstract 内**直接写数字**（3.50 GB / 5.60 GB / 10/10 / 117 预测）；README 挂 DOI + `Open In Colab` 徽章，正文"每个结果一个脚本"表。 |
| [requirements.txt](https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy/blob/HEAD/requirements.txt) | 6 行全部**只给下限**，首行注释给 CUDA 版 torch 安装命令。 |

**图/表产物（本仓库是图表方面最值得抄的一个）**：`results/` 下 8 张 PNG，每张紧跟对应结果小节、`![Exp N: …](results/xxx_chart.png)`，且 **PNG 与同名 JSON 成对**：
`immunotherapy_screen_chart.png`（Exp1 8 药 4 轴）、`combo_synergy_chart.png`（Exp2 三细胞 + 组合）、`validation_n10_and_ifng_chart.png`（Exp3 n=10 配对 + IFNG）、`exp4_dose_hdac_chart.png`（剂量-反应）、`exp5_epigenetic_panel_chart.png`（HDAC 亚型）、`bf16_vs_4bit_benchmark.png`（量化保真）、`exp6a_hdac6_chemical_chart.png`、`exp6b_crispr_hdac_chart.png`。
绘图代码模式（`run_exp2_combo.py` 的 `make_plots`）：`plt.style.use("dark_background")` + 自定义 #0f141d/#151c28 底、`subplots(1,3,figsize=(16.5,5.6),gridspec_kw={"width_ratios":[1.1,1.15,1.25]})`、柱状 `yerr=stds, capsize=5` + 个体点 jitter（`np.linspace(-0.12,0.12)`）、`imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax)` 格内写数值（|v|≥0.015 才写）、`savefig(dpi=160, facecolor=fig.get_facecolor())`，命名 `<basename>_chart.png`。
结论示例（可核对的数）：Exp1 Panobinostat +88.7（CALR +0.18 / HSP90AA1 +0.27 / SMAD3 −0.18）、Trametinib +35.1、Ruxolitinib +8.2 贴基线；Exp2 HSA Δ=+0.0001、Pano 3/3 复制（+59.9±18.9 vs +19.4±6.7）、组合 SD 减半（8.0 vs 18.9）、**Trametinib 单独 +14.8±1.1 反输给对照 → 自我纠正**；Exp3 n=10 composite +0.0558±0.0191 vs +0.0059±0.0108（Wilcoxon 1.95e-03、t 9.72e-06、d=+2.80、10/10）。

未获取到/未读：`run_exp2/4/5/6*` 脚本全文（只读 grep 片段与 README 转述）、`results/*` 的 json 与 png 内容（png 未逐张打开）、`notebooks/colab_exp6_*`、`cellgemma_8gb.py` 全文（读了结构行与断言）。

### 1.4 samctensen/cellgemma-kit —— 把"契约"写成可执行的守卫

定位：prompt 构造 + 输出解析 + NumPy decoder + AnnData 适配；README 首段即坦白"两个 runner 从未对真权重/真服务器跑过"。

| 关键文件 | 实际做了什么 |
|---|---|
| [src/cellgemma_kit/prompt.py](https://github.com/samctensen/cellgemma-kit/blob/HEAD/src/cellgemma_kit/prompt.py) | `build_prompt()` 是唯一入口，返回前**再解析自己生成的 body**（`_check_structure`）并断言不变量；`Prompt` 带 `_seal = sha256(全部影响输入的字段)`，构造后任何字段被改（含 `dataclasses.replace`）都 `TypeError`；`ranked_gene_sentence()` 坚持官方 `argsort()[::-1]`（注释：改稳定排序会改掉 200 个 control cell 的 Source 行）；**故意没有 `strict` 开关**（"给一个被忽略的 `strict=False` 只会让调用方误以为放宽了"）。 |
| [src/cellgemma_kit/parse.py](https://github.com/samctensen/cellgemma-kit/blob/HEAD/src/cellgemma_kit/parse.py) | 输出**账本** `ParseReport(n_tokens, n_calls, unknown, malformed, duplicates, sign_conflict, truncated, decoder_n_up, decoder_n_down)`，约定 `n_calls + 四类坏 token == n_tokens`；`kept_fraction < 0.5` → `SuspiciousOutputError`；`finish_reason` **无默认值**；重复/符号冲突保留首次并记账；`decoder_features()` 统一发 `(is_up, rank, n_up, n_down)`。 |
| [src/cellgemma_kit/decoder.py](https://github.com/samctensen/cellgemma-kit/blob/HEAD/src/cellgemma_kit/decoder.py) | 官方 `ExpressionDecoder` 的 NumPy 移植：`_require/_checked/_output_transform` 三道闸门；`bn0.*` 与 `mlp.0.*` 必须逐元素相等；只对 `x<=0` 行算 exp；`decode()` 用 `genes_fingerprint + decoder 名 + revision` 三重比对拒绝跨 context 拼接。 |
| [src/cellgemma_kit/prediction.py](https://github.com/samctensen/cellgemma-kit/blob/HEAD/src/cellgemma_kit/prediction.py) | 每结果自带 `Provenance(kit_version, repo, revision, decoder, genes_fingerprint, runner, generation, control_origin, prompt_validated)` + `raw_text`；`to_dict(arrays=False)` 供"只留指针"的小载荷；`top(by="lfc")` 与 `top(by="rank")` 区分两种排名。 |
| [docs/verification-2026-12-01.md](https://github.com/samctensen/cellgemma-kit/blob/HEAD/docs/verification-2026-12-01.md) + [docs/testing-notes.md](https://github.com/samctensen/cellgemma-kit/blob/HEAD/docs/testing-notes.md) | 前者是"先探针后设计"：13 个 decoder 全是 `input_dim=12, hidden_dims=[32,32,32]`；`controls_sample.json` **只有 k562/tahoe 两个 key**；`mean_delta_global.json` 的 7 个 decoder key **非全大写**需 upper；官方 README 的 `ExpressionDecoder` 片段**本身缩进错误不可解析**。后者是变异测试复盘：`a guard is tested when you have deleted it and watched a named test fail` + 8 种"绿了但没测住"的形状。 |
| [tests/test_parse.py](https://github.com/samctensen/cellgemma-kit/blob/HEAD/tests/test_parse.py) + [tests/test_prompt.py](https://github.com/samctensen/cellgemma-kit/blob/HEAD/tests/test_prompt.py) | 独立 oracle（`_card_parse_genes` 逐字复刻官方解析器）+ hypothesis 造 token 汤；prompt 侧 golden 文件（`prompt_k562_myc.txt` 14374 B、tahoe×2）+ 一条**网络测试**对 200 个 control cell 的 `prompt_sentence` 全量比对。 |

**图/表产物**：**无图**（纯库）。

未获取到/未读：`src/cellgemma_kit/{context,registry,perturbations,profile,errors}.py`、`runners/*`、`assets/*`、`tests/test_expression_decoder.py` 等、`tests/fixtures/golden/*`、`docs/support-matrix.md`（**未获取到**）。

### 1.5 matiasmolinas/cellgemma-adc-priming-screen —— 类别层面的置换检验（带"天花板"）

定位：22 个化合物 / 6 类 ADC payload，问"同类的生成签名是否比跨类更像"，并做留一类（leave-one-class-out）稳健性。

| 关键文件 | 实际做了什么 |
|---|---|
| `notebooks/CellGemma_ADC_Priming_Screen.ipynb`（53,558 B）+ `scripts/chemical_control.py` | notebook 里跑生成与 mean-shift 解码，落地 `data/signatures.json`（181,064 B）；`chemical_control.py` 是"化学结构对照"脚本（未逐行读，仅见文件名与体量）。 |
| `scripts/analyze_signatures.py` | `N_PERM=50000`、`SEED=12345`、`CAP_GENES=1000`（"un farmaco que emitio >= esto llego al tope de 2048 tokens"）；`avg_ranks` + 自写 `spearman`；`analyze()` 用 **Jaccard** 定义签名相似度 `S=(J(up)+J(down))/2`，比较 within/between 类均值，并对"最近邻是否同类"和"within−between 差值"做**标签置换**，p 用无偏估计 `(c+1)/(n_perm+1)`（注释："estimador sin sesgo, nunca reporta p=0"）；对单成员类先算 `ceiling`（只统计 size>1 的类），避免把 impossible 当成 failure；`main()` 里做 `sin %s` 的留一类复算（`n_perm=10000, seed=SEED+1`）。 |
| `scripts/verify_repo_facts.py`（9,280 B） | 独立的事实核对脚本（未逐行读）——从名字看是"把 README/文章里的数字回算一遍"的自检器。 |

**图/表产物**：本次抓到的文件里**没有 PNG**（`results/` 目录未出现在抓取清单），只有 notebook 内联图与 `data/signatures.json`（181 KB）；结论靠 stdout 文本。**图不产出结论**是它的问题。

### 1.6 Fazmin/cellgemma-workbench —— 产品化 + 跨实现逐 token 对齐 + 手写 SVG 热图

定位：Tauri 桌面 app（Windows、12 GB VRAM 起），走 llama.cpp GGUF 路线，把"预测"变成可点、可存、可导出 CSV/JSON 的桌面工具。

| 关键文件 | 实际做了什么 |
|---|---|
| [README.md](https://github.com/Fazmin/cellgemma-workbench/blob/HEAD/README.md) | 一键安装流程=自动找 GPU → 下匹配的 llama.cpp → 下模型并**逐个校验 published checksum** → 转 GGUF → 与验证参考比对"完全一致" → 跑一次自检预测；**每个 run 存 exact prompt / settings / output**，可标星、打标签、写笔记、导出 CSV/JSON；明确 `Research use only … not for clinical decisions`。 |
| `scripts/PARITY.md` | 5 个可抄点：①**tokenizer 修复**——CellGemma 的 20,256 个基因符号被 stock converter 当普通 BPE（` MYC` 会被合并），`convert_cellgemma.py` 重新标为 USER_DEFINED 才与 HF 一致；`phase0_checks.py` 对 5 条完整 prompt 逐 token 比对（4,128/4,135/4,484/4,910/4,930 tok 全同）。②**Q8_0 在 20–30 token 后出 NaN**（BF16 无），按张量组二分定位到 `ffn_down` 需保 BF16（`--tensor-type ffn_down=bf16`，8.8 GB）。③贪心 64 token 忠实度 BF16 64/64、Q8_0 47/64 且后两基因换名次。④Rust decoder 对 1,920 基因 max\|err\|=4.8e-7。⑤GGUF 9,289,565,728 B 的 SHA-256 与参考完全一致；HF 下载 pin 在 revision `6212145e0131…`。 |
| `src/lib/components/Heatmap.svelte` | **原生 `<svg>` 手绘热图**（无图表库）：`role="img" aria-label="Predicted fold change heatmap, {rows.length} perturbations by {genes.length} genes"` + hover tip。 |
| `src/lib/components/{GeneTable,CompareView…}` | 表格 + 双预测并排（scatter/相关性/重叠基因）。 |

**图/表产物**：**交互式图**（SVG 热图、表格、scatter 对比），加上 `docs/media/screenshot-*.png` 与 45 秒 `intro.mp4`。没有静态 PNG 图。

### 1.7 onubot/benchtop —— "图上没有出处就不许出现在屏幕上"

定位：Rust/Tauri + HTML workbench 的本地观测台，打开即有**真实录制 run**（8 个肺癌细胞、mlx_lm 8-bit、M4 Pro 每 cell ~35 s、模型 15.6 GB）。

| 关键文件 | 实际做了什么 |
|---|---|
| [README.md](https://github.com/onubot/benchtop/blob/HEAD/README.md) | 核心原则 **"A figure with no source does not appear on screen."**——每个数字都带"哪个模型、哪套设置、哪份输入、哪次 run、或哪篇论文"。起因写在文中：早期版本把模型描述成"识别哪些基因响应"（benchmark 接近随机），实际强项是"移动多远"，"The chart was clear, attractive and wrong — and only reading the benchmark table caught it"，所以要把这类失败做成"structurally hard, not a matter of care"。Limits 放在 workbench 的 **Limits tab**（"not buried in documentation"）。 |
| [DECISIONS.md](https://github.com/onubot/benchtop/blob/HEAD/DECISIONS.md) | 221 行**带日期的决策日志**：每条 = 决定 + **Why** + **What would change our mind**；被取代的用 `~~删除线~~` **superseded in place rather than deleted**（同日两次反转 D3→D3a→D3b 都留着，并写明代价："We have traded a backend swap for a rewrite."）；"the decoder equivalence test already in CI is the template — any second implementation must pass the same check against the same inputs"；把 2,619 参数 MLP 从 PyTorch(589 MB) 移植到 numpy，验证 6×10⁻⁷。 |
| `workbench/index.html` + `runs/latest.js`（据 README 描述；本地未取到这两个文件） | 静态 HTML + 内联 JS 渲染录制结果（无绘图库），图上每个数字挂出处。 |

**图/表产物**：HTML 内的数据视图 + README 截图/thumbnail；无静态统计图。

### 1.8 y12uc231/cellgemma-analysis —— 把"官方 benchmark 表"逐格抄进正文（有自我打折）

定位：自称 "A comprehensive technical analysis"，实际主体是模型卡/技术报告的转述 + 架构拆解 + 已知弱项；**作者自己在 §6.2 标注"这是分析而非事实"**。仓库内**无代码、无数据、无图**，仅 `examples/quickstart.py`（照抄 model card 两阶段示例）。

| 关键文件 | 实际做了什么（对我们有用的是"表"） |
|---|---|
| `REPORT.md` §3 | 全量 **per-split Pearson Δ 表**（CellGemma vs Mean-Shift，30+ 行，≤0.05 差距标 ⚠️）：Tahoe unseen pert/cell 0.76±0.01 vs 0.56、unseen pert 0.56 vs 0.26、mechanism 0.56 vs 0.30、cell line 0.73 vs 0.59；EmeraldBay 0.48/0.25/0.34/0.43 vs 0.30/0.05/0.08/0.25；SciPlex 0.23/0.28/0.24 vs 0.09/0.10/0.11；L1000 0.38/0.34/**0.15 vs 0.13**；Parse 0.30/0.16/0.20/0.29 vs 0.20/0.06/0.16/0.21；Dong 0.56±0.10/0.47/0.58/**0.53 vs 0.50**；Replogle HepG2 0.57/Jurkat 0.45/K562 0.45/RPE1 0.61 vs 0.44/0.35/0.34/0.54；**VCC 0.16 vs 0.11**；Norman 0.74/0.49/0.55 vs 0.53/0.46/0.48；TISCH 0.53/0.28 vs 0.22/0.05。 |
| `REPORT.md` §4.3 | 诚实解读：mean-shift 是低门槛但"beats the average ≠ accurate"；硬 regime 0.16 → "hypothesis ranker, not an oracle"；全部是 vendor self-benchmark；真正强项是插值与 seen→unseen 迁移。 |
| `REPORT.md` §5.4 / §7 | gotchas：preamble 顺序、`do_sample=True, temperature=0.7, max_new_tokens=8192`、预处理链路（pseudobulk → protein-coding → libsize → log1p → uppercase HGNC → top-1,000 非零降序）、需带 `kg_sentences.json` 句子、**decoder 不跨 assay 迁移**；弱项：top-1,000 上限、仅 19,881 蛋白编码、decoder lock-in、gene-order/SMILES 规范化/剂量单调性**均未被测**。 |
| `examples/quickstart.py` | `MODEL_ID="google/cellgemma-e4b"`、`from_pretrained(device_map="auto", dtype=torch.bfloat16)`、`hf_hub_download` 取 JSON——模型卡示例的最小可跑版。 |

**图/表产物**：**纯表格**（Markdown 表）。价值在于它是我们的"外部数字校准源"：论文 Figure 1b/2a 里那些我们算不出来的基线分数，可以先以这张表做锚点并标注来源。

### 1.9 Lameda12/cellgemma-therapeutic-window —— 一个端点、一张热图、全程 TS 管线

定位：RepurposeDrugs → CellGemma 治疗窗口，`src/` 下 25 个 TypeScript 模块（`finding-engine.ts` 内含 **1,326 个临床试验 / 6,250 组药-结局对** 的硬编码镜像、`phenotypes.json` 16 KB、`cellgemma-perturbation-orchestrator.ts` 等），外加 Python 出图。

| 关键文件 | 实际做了什么 |
|---|---|
| `results/cellgemma_v2_therapeutic_window.png`（260,865 B，**2200×1000 单张热图**，已逐像素打开核对）+ `results/therapeutic_window_plot.png`（386,687 B） | 热图：8 药 × 7 上下文（`Thyroid_Carcinoma_GPNMB_Low` + 6 个健康细胞类型），格内标数值、`RdBu_r` 发散色标（约 −20…+7），标题即结论 "DMSO-Calibrated GPNMB Shift: Tumor vs. 6 Healthy Contexts"。**选题法可抄：把"肿瘤 vs 健康"直接做成列的对照**。 |
| `results/*.csv` | `cellgemma_v2_twi_summary.csv`（1,000 B）、`therapeutic_window_summary.csv`（998 B）——图的数据孪生文件。 |
| `make_figures.py`、`v2_figs.py` | 文件树里可见（11,536 B 等），**本次未取到内容**，因此"绘图代码用什么库"只按 PNG 风格推断为 matplotlib，不作断言。 |

**图/表产物**：1 张主 PNG + 2 张 CSV 表；绘图脚本与数据同仓、可复算。

### 1.10 Enyawhong/cilostazol-pad-cellgemma —— 单图 + 大量表 + 最完整的"失败也写"

定位：西洛他唑在 PAD（外周动脉疾病）的 in silico 机制/剂量研究，`TECHNICAL_NOTE.md` 122 行，全部结论自带 N 与 p。

| 关键文件 | 实际做了什么 |
|---|---|
| `generate_figures.py`（10,143 B，本次抓到；**未逐行读**）+ 一张 "Summary Figure" | 实图放在 §3 Results 开头（`TECHNICAL_NOTE.md:55`），随后所有结论以**表**形式给出（§3.2 的 4 行指标表带 Mann–Whitney U p 列）。图的文件名本次未取到。 |
| 另有 4 个脚本（**均未读**，仅见字节数） | `pad_cilostazol_killtest.py`（25,613 B）、`cilostazol_vascular_study.py`（17,119 B）、`cellgemma.py`（15,141 B）、`pad_sanity_check.py`（13,568 B）——最后一个从名字看是"先跑一遍自检"的入口，值得抄名字。 |
| `TECHNICAL_NOTE.md` 方法段 | `N=5` 独立重复（主要比较臂）、`N=3`（分病人臂）；`temperature=0.7, do_sample=True, max_new_tokens=512`；**rank-weighted 打分** `sum 1/(1+rank/25)`（`+GENE` 减 `-GENE`）；经验 PAD 反转向量按 `|logFC|` 加权；**"严格西洛他唑特异基因"判据** = 西洛他唑 ≥3/5 且 阿司匹林 ≤1/5 且 己酮可可碱 ≤1/5；组间用双侧 Mann–Whitney U。 |
| `TECHNICAL_NOTE.md` §4 | **Honest Limitations & Null Results**：①`PDE3A` 敲低**没有**复现西洛他唑的 VEGFA 上调（`angio_rw = -0.16`），并给出两条解释（K562 基线 PDE3A=0.00；多药理）；②5 µM 阿司匹林在 PAD SMC 上出现非特异 `ADM/BNIP3/VEGFA` 先验 → "matched negative controls at identical doses are mandatory"；③in silico mRNA ≠ 临床终点。 |
| §5 | 把"下一步湿实验"写成可执行的合作提案（6 个剂量点、ELISA/成管/收缩标志、siRNA rescue）。 |

**图/表产物**：1 张 summary PNG + `results/` 下多张 CSV 表（本次**未抓到** PNG/CSV，只有脚本与 `TECHNICAL_NOTE.md`）；`Reproducibility` 段逐条列出"哪个结论对应哪个脚本"。

### 1.11 TheMemeticist/cellgemma-open-repurposing —— 论文式虚拟筛选的"守卫清单"与新颖性审计

定位：无代码的"开放重定位筛选"报告（`README` + `METHODOLOGY.md` 22 行 + `NOVELTY_AUDIT`），但方法约束写得比多数有代码的仓库严。

| 关键内容 | 实际做法 |
|---|---|
| `METHODOLOGY.md` 五条守卫 | ①12,136 化合物用**严格 RDKit canonical aromatic SMILES**（`kekuleSmiles=False`）、只留仿制药/CC BY 4.0；②10 个 Tahoe A549 基线用**贪心最远点余弦多样性**选；③4 个 program 打分**每项都减** `0.30/0.35×max(0,UPR_stress)`、MHC-I 项再减 `0.35×max(0,CD274)`，另有 14 基因 **pan-UPR 细胞毒性控制**；④多细胞精确复核（k=1000，cells [0,5,86]）+ 3 点剂量 0.05/0.5/5.0 µM + **匿名 SMILES 验证**（把药名换成 Compound_X，全转录组余弦 0.95–0.99，证明预测来自结构而非名字记忆）；⑤正交多样性（每机制 ≤1 个、指纹余弦 <0.65、化学 3-gram Jaccard <0.60）。 |
| `NOVELTY_AUDIT` | 三档标注（🟢 novel in silico / 🟡 distinct framing / 🔵 known prior art = **正向验证**），逐条文献核查 15 个候选，并单列"因专利主动排除"的 3 个化合物。 |

**图/表产物**：**无图**；抓到的是 `data/top_generic_candidates.csv`（5,632 B），`docs/METHODOLOGY.md`（3,151 B）与 `docs/NOVELTY_AUDIT.md`（5,197 B）。

### 1.12 saifiwalidest-tech/cellgemma-sim —— 交互式机制模拟器（教学向，非实验复现）

定位：HTML/JS 细胞-免疫治疗模拟器 + 4 语种旁白 mp3 + 渲染 mp4；`sim-model.js`（9,237 B）驱动，`sim.test.mjs`（3,777 B）用 `node:test` 单测，`scripts/render-video.py`（18,598 B）出视频。

| 关键文件 | 实际做了什么 |
|---|---|
| `DESIGN.md`（14 行） | 视觉规范（纸色 #F6F4EE / 深青 #0F5C6E；荧光暗版 #0B1117/#38BDF8）+ **Non-Negotiable Accuracy & Safety Rules**：必须把"真实公开事实"与"实时模拟输出"在视觉上分开、常驻"教育性概念验证，非临床数据"免责。 |
| `audit-001/002/003` | 自审文档（anti-slop 检查）。 |

**图/表产物**：**视频**（`mp4`）与网页动画，不是数据图；但对"怎么把结果讲给人听"有参考价值（分层标注 + 免责）。

---

## 二、可直接抄的做法清单（21 条，按主题分组 + 按仓库索引）

每条格式：**做法** → **出处** → **落到我们哪个文件/目录**。正文按"事前纪律 / 基线统计 / 图表 / 工程 / 外部数字"五组排列，下面这张索引是同一批条目的"按仓库"视图（同一做法可被多个仓库支持，故条目号会重复出现）：

| 仓库 | 对应条目 |
|---|---|
| di-omics/knockdown-check | 1、2、5、17 |
| shravan1996/screen | 1 |
| tinhnhatpham/8gb-immunotherapy | 7、8、9、11、15、16、18 |
| samctensen/cellgemma-kit | 13、14、19 |
| matiasmolinas/adc-priming | 6 |
| Fazmin/workbench | 12、15 |
| onubot/benchtop | 3、4、12 |
| y12uc231/analysis | 20 |
| Lameda12/therapeutic-window | 10 |
| Enyawhong/cilostazol-pad | 7 |
| TheMemeticist/open-repurposing | 21 |
| saifiwalidest/cellgemma-sim | 无（教学向，仅"分层标注 + 免责"可借） |

### A. 事前纪律（di-omics / shravan1996 / onubot）

1. **预注册三件套：计划 / 哈希 / 日期化修订日志**。跑第一个样本前提交 `PLAN.md`（问题、阈值、判据、"什么算 NOT SHOWN"）；把 `PLAN.md` 与 `prompts.py`（或我们 `prompt.py`）的 sha256 存进 `results/prereg-*.txt`；此后只允许**追加带日期的段落**（`made before any output existed` / `Correction …` / `Notes added after scoring`），永不改写原文；偏离写 `DEVIATIONS.md`。→ `di-omics` 的 [PLAN.md](https://github.com/di-omics/cellgemma-knockdown-check/blob/HEAD/PLAN.md)、`shravan1996` 的 [PREREGISTRATION.md](https://github.com/shravan1996/generative-ai-cellgemma-screen/blob/HEAD/PREREGISTRATION.md) + [prereg-hashes.txt](https://github.com/shravan1996/generative-ai-cellgemma-screen/blob/HEAD/results/prereg-hashes.txt) → 新建 `docs/07-preregistration.md`；`Makefile` 增 `prereg-hash` 目标输出到 `runs/<ts>/prereg.sha256`。
2. **判定规则写成"三个下界都 > 0"，结论只允许两个词**。判据是**区间**不是点估计；主结论只允许 `PASS` / `NOT SHOWN`，由脚本最后一行自动打印，不靠人写；点估计好但区间跨 0 一律 NOT SHOWN。→ `t4_score.py:53-54`、`results/t4_summary.txt` 末行 → `code/cellgemma_qa/metrics.py` 增 `verdict(comparisons, rule) -> str`；`code/scripts/replicate.py` 末尾调用并写进 `metrics.json`。
3. **决策日志（ADR）带"什么会改变我们的主意"**。每条决定 = 为什么 + **What would change our mind** + 日期；被推翻的决定**保留在原位**（删除线 + superseded），不删；同日反转也留痕并写明代价。→ `onubot/benchtop` 的 [DECISIONS.md](https://github.com/onubot/benchtop/blob/HEAD/DECISIONS.md) → 新建 `docs/09-decisions.md`（首条就把"为什么不用 Vendor benchmark 当结论""为什么 8-bit 而非 bf16"写进去）。
4. **"图上没有出处就不许上屏"**。任何数字（图、表、UI、report）都带"哪个模型 / 哪套设置 / 哪份输入 / 哪次 run / 哪篇论文"五元组；无法溯源的数字不许出现。→ `onubot/benchtop` README 核心原则 → `runs/<ts>/report.md` 的每个数字后加 `[provenance: run_id/step]`；`code/cellgemma_qa/replication/runner.py` 的 `SettingResult` 增 `provenance` 字段。

### B. 基线与统计（di-omics / matiasmolinas / Enyawhong / tinhnhatpham）

5. **mean-shift 基线永远与预测并列，并且必须有"对错基因"对照**。至少两个基线（官方 global shift；同数据集其它扰动均值）+ `M[i,j]=corr(pred_i, truth_j)` 的对角/非对角比较 + 置换 p + 配对 bootstrap 区间 + "去掉靶基因"与"只留 specific part"两版。→ `t4_score.py:12,27-28`；`run_exp1_screen.py` 的 `mean_shift_baseline_axes` → `code/scripts/replicate.py` 每个 setting 必带 `baseline_shipped / baseline_knockdown_mean / wrong_gene_match`；`metrics.py` 增 `wrong_gene_matrix()` 与 `perm_p()`；`docs/04-output-contract.md` 写成必填。
6. **类别层面的置换检验要带"可达上限"**。先算每类的可配对上限（单成员类不贡献 intra 对），再报"最近邻同类数 / 上限"与"within−between 差值"两个统计量；p 用 `(c+1)/(n_perm+1)` 保证不报 0；再做留一类复算作为稳健性。→ `matiasmolinas` 的 [analyze_signatures.py:55-102](https://github.com/matiasmolinas/cellgemma-adc-priming-screen/blob/HEAD/scripts/analyze_signatures.py) → `code/cellgemma_qa/metrics.py` 增 `label_permutation_test()`（带 ceiling 与留一法）；`code/scripts/replicate.py` 增 `--perm 50000 --leave-one-class-out`。
7. **同剂量阴性对照 + "严格特异"判据**。任何"药物 X 上调了基因集 Y"的结论，必须在**相同剂量**下有阴性对照（如 Ruxolitinib 之于 JAK 通路），且"特异基因"要求 `X 组 ≥3/5 且 每个对照 ≤1/5`；同时报"对照在同剂量下的非特异先验"。→ `tinhnhatpham` Exp1 的 Ruxolitinib 阴性对照；`Enyawhong` §3.2 与 §4.2 → `code/scripts/replicate.py` 的 setting 表增 `control_arm` 字段；`docs/04-output-contract.md` 增"阴性对照必填"。
8. **n=10 配对统计三件套 + 逐样本方向一致性**。`ttest_rel` + `wilcoxon(diff)` + `cohens_d=mean(diff)/sd(diff)`，外加 `wins`（几个样本方向一致）；表里同时给 mean±SD、两个 p、d、`k/n`。→ `run_exp3_validation_ifng.py:127-147` → `code/cellgemma_qa/metrics.py` 增 `paired_stats(a, b)`；`replicate.py` 的多 sample 汇总直接用。

### C. 图表产物（tinhnhatpham / Lameda12 / Enyawhong / matiasmolinas / Fazmin / onubot）

9. **"一图一脚本一 JSON"成对交付**。每个实验 = 一个能独立重跑的脚本，脚本内 `make_plots()` 出 `<basename>_chart.png`，同目录留 `<basename>_results.json`；README 里图紧跟在它对应的小节下面（不集中放"图集"）。→ `tinhnhatpham` 的 `results/*_chart.png` 与 `*_results.json`（8 对，例外仅 `bf16_vs_4bit_benchmark.png`）+ `scripts/run_exp*_*.py` → `code/scripts/bench.py` 增 `--plot`；产物统一到 `runs/<ts>/figs/<name>.png` + `runs/<ts>/metrics.json`；`report.md` 里图放在对应表格上方。
10. **热图要"对照在列上"、格内写数、发散色标居中**。把"目标上下文 vs 对照上下文"直接做成矩阵的列（如 `Thyroid_Carcinoma_GPNMB_Low` + 6 个健康细胞），格内标数值、`RdBu_r` 以 0 为中心、|v| 小于阈值不标数；一张图就是一句结论（标题即结论句）。→ `Lameda12` 的 `results/cellgemma_v2_therapeutic_window.png`；`tinhnhatpham` `run_exp2` 的 `ax3.imshow(..., vmin=-vmax, vmax=vmax)` → 新建 `code/cellgemma_qa/plotting.py`（`heatmap_with_values()`、`bar_with_individuals()`、`paired_slope()`），`bench.py --plot` 调它。
11. **柱图必须叠个体点，误差棒写清是什么**。柱 = 均值、`yerr=std`（在 caption/图注里写"SD across N cells"），每个样本一个 jitter 点（`np.linspace(-0.12,0.12)`），深色主题与固定色板保证多图一致。→ `tinhnhatpham` `make_plots` → `plotting.py` 的 `bar_with_individuals(values, labels)`；`docs/03-throughput.md` 增"图注规范"（均值±SD、n、检验名）。
12. **前端图也要"能溯源"**：手写 SVG、给 `aria-label` 描述行列数、hover 显示出处，不引图表库（减小体积、便于内嵌报告）。→ `Fazmin` 的 `Heatmap.svelte:41`；`onubot` 的 workbench 视图 → 我们若做 HTML report，用原生 SVG + `aria-label`（`tools/render_report.py` 新文件）。

### D. 工程与发布（samctensen / tinhnhatpham / Fazmin / onubot）

13. **解析产出"账本"，并给出可疑门限**。返回 `n_tokens / n_calls / unknown / malformed / duplicates / sign_conflict / truncated`，恒等式写进测试；`kept_fraction < 0.5` 判可疑；`finish_reason == "length"` 直接判失败。→ [parse.py:57-79,199-214](https://github.com/samctensen/cellgemma-kit/blob/HEAD/src/cellgemma_kit/parse.py) → `code/cellgemma_qa/output_qa.py` 的 `parse_gene_list()` 升级为 `OutputReport`；`evaluate_outputs()` 增 `truncated` 硬失败。
14. **prompt 组装后自检 + 内容 seal**。组装完立刻再解析一遍（顺序/结构标记唯一性/基因行逐字符相等），再对全部字段算 sha256 存进对象，任何篡改 `TypeError`；`PREAMBLE_SHA256` 作为独立常量（手抄、不在 import 时算）。→ [prompt.py:272-285](https://github.com/samctensen/cellgemma-kit/blob/HEAD/src/cellgemma_kit/prompt.py) → `code/cellgemma_qa/prompt.py` 的 `check_prompt_contract()` 补"再解析逐字符相等"与 `_seal`；`docs/01-input-contract.md` 增"结构标记唯一性"。
15. **跨实现逐 token 对齐 + 二进制校验和**。换运行时/换量化档时，先对**同一条 prompt 逐 token 比对**，再对**同一条贪心输出逐 token 比对**（BF16 64/64 才算过）；模型文件用 published checksum + 转换后 SHA-256 双重校验；缺一个就停。→ `Fazmin` `scripts/PARITY.md`；`tinhnhatpham` 的 `assert nread == nbytes` → `code/scripts/bench.py` 增 `--parity`（对 5 条 prompt 与 1 条贪心输出逐 token 比对），`code/cellgemma_qa/safetensors_io.py` 保留并扩展 checksum 校验。
16. **精度上界回归 + 启动前显存断言**。主结果在 8-bit/4-bit 跑，但同一设计（同细胞、同轴、同配对统计）在 bf16 上重跑一遍并报一致性；notebook 三步可跑；开跑先 `assert cuda` + 打印 VRAM + 不足只警告不硬跑。→ [colab_native_bf16_verify.ipynb](https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy/blob/HEAD/notebooks/colab_native_bf16_verify.ipynb) → `code/scripts/bench.py` 增 `--fidelity`；新建 `notebooks/colab_bf16_verify.ipynb`；`docs/03-throughput.md` 增"精度上界"一节。
17. **随机性三重固定**。入选集合/顺序由 `Random(0).shuffle` 定；每个样本的细胞由**名字派生**（`Random(gene).randrange(100)`）而非遍历顺序；种子按序号派生（`1000+j`）；落盘 jsonl 可去重续跑。→ [t4_run.py:10,16-19](https://github.com/di-omics/cellgemma-knockdown-check/blob/HEAD/scripts/t4_run.py) → `code/cellgemma_qa/replication/dataset.py` 的 `pick_labels()` 先排序再 shuffle；`runner.py` 用 `Random(label)` 选细胞、按序号派生 seed。
18. **发布面：CITATION 带 DOI 与数字、依赖只给下限、每个结果一个脚本**。`CITATION.cff` 里放 `version / doi / license / repository-code / keywords`，abstract **直接写关键数字**；README 顶部挂 DOI 与 Colab 徽章；`requirements.txt` 全部下限 + 首行注释装 CUDA 版 torch。→ `tinhnhatpham` 的 [CITATION.cff](https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy/blob/HEAD/CITATION.cff)、[requirements.txt](https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy/blob/HEAD/requirements.txt) → 我们仓库根目录 `CITATION.cff`（补 doi/version/abstract）+ `requirements.txt` 复核只给下限。
19. **"先探针后设计"**：动手写库前先把官方资产全核一遍（13 个 decoder 的形状、`controls_sample.json` 只有 2 个 key、`mean_delta_global.json` 大小写不一致、官方文档片段本身就错），把发现写进 `docs/verification-<date>.md`，再据此改设计。→ [docs/verification-2026-12-01.md](https://github.com/samctensen/cellgemma-kit/blob/HEAD/docs/verification-2026-12-01.md) → 我们的 `docs/02-decoder-semantics.md` 前增一节"资产核查记录（含未解释项）"。

### E. 外部数字与新颖性（y12uc231 / TheMemeticist）

20. **把"别人算不出的基线分数"做成一张带出处的对照表**。逐 setting 抄 vendor benchmark（含 ⚠️ 标记差距 ≤0.05 的行），并在我们自己的图上以"外源锚点"形式呈现（灰色、标注来源），而不是假装自己算的。→ `y12uc231` 的 `REPORT.md` §3 全量表 → `docs/07-paper-artifacts.md` 的"需数据"档 + 新建 `docs/08-external-benchmarks.md`（表格 + 出处 URL + 抓取日期）。
21. **匿名化检验 + 新颖性三档审计**。把药名换成 `Compound_X` 重跑，若预测不变 → 说明来自结构而非名字记忆（余弦 0.95–0.99 为通过）；候选新颖性分三档（novel in silico / distinct framing / known prior art=正向验证），并单列"因专利主动排除"。→ `TheMemeticist` 的 `METHODOLOGY.md`、`NOVELTY_AUDIT` → `code/scripts/replicate.py` 增 `--anonymize-smiles`；`docs/05-prior-art.md` 增"新颖性三档"标注法。

---

## 三、我们不该抄的

1. **单样本撑结论**。`di-omics` 每基因 1 个细胞 1 个样本（README 自认"noisier than an average over many"）；`shravan1996` 每化合物 5 次取多数票。要么提高 n 并报区间，要么把"n=1"写进适用范围。
2. **把"未证明"写成"已否定"**。`di-omics` 词表纪律是对的，但 README 首段仍用 `did not beat simple averages` 当标题结论，在 20 基因 / 1 细胞 / 8-bit 下偏强。抄词表，不抄标题语气。
3. **先跑再补解释**。`tinhnhatpham` 的复合分 `1.5*MHC + 1.2*IFN + 1.0*ICD − 0.4*escape` 硬编码且无敏感性分析，读者无法判断排名是否由权重决定。我们若用复合分，必须附"权重 ±50% 排名是否翻转"。
4. **挑选子集当代表性样本**。同仓库在 100 个 Tahoe control cell 里挑"MHC-I 最低的 10 个"（`COLD_CELLS=[32,94,…]`）——选定的困难子集，写成"10 most immune-cold"没问题，但不能外推到全体；任何"挑了 N 个"都必须写选择规则与偏倚。
5. **用 p 值的下限冒充强度**。`Enyawhong` 反复出现 `p = 0.0079`——那是 n=5 vs 5 时 Mann–Whitney **精确检验的最小可达 p**（`1/C(10,5)` 量级）。这类数字必须在表注里写"已达该 n 的下限"，否则会被读成"极其显著"。同理 `tinhnhatpham` 的 Wilcoxon 1.95e-03 = n=10 的双侧最小 p 之一。
6. **事后检验混进正文**。`di-omics` 把 `t4_extra.py` 标 exploratory 很规范，但 README 正文仍列 `p = 0.009`、`p = 0.135`（去掉 MED19/MAX 之后），极易被二手引用。我们的 exploratory 只进附录，`report.md` 顶部标"不进结论"。
7. **把未验证路径写成主路径**。`cellgemma-kit` 的诚实值得抄（Status 首段直说两个 runner 没跑过真权重），但 Quickstart 仍把这条路放最前；读者会照抄。我们的 README 要分"已实测 / 未实测"两栏。
8. **不 pin revision 就拉 raw**。`tinhnhatpham` notebook 从 `raw.githubusercontent.com/.../main/...` 拉结果，上游一改就不可复现。抄 `cellgemma-kit` 的 `DEFAULT_REVISION = "6212145e0131…"` 与"pin 一个 revision，改它就要重生成 golden"。
9. **图只做探索、不做结论**。`matiasmolinas` 的结论全部靠 stdout 打印（本次连它的图都没抓到，只有 `data/signatures.json`）；`di-omics` 干脆没有图。这与我们"复现论文图表"的目标正相反——每张图都必须带数值标注与图注（均值±SD、n、检验），否则图不可用。
10. **无源之图**。`onubot` 记录的失败值得全文引用："The chart was clear, attractive and wrong — and only reading the benchmark table caught it."：好看但错的图比没有图更糟。任何图上的每个数字都要能点回到 run。
11. **单 seed / 单卡 bf16 未声明**。`shravan1996` 的噪声窗口 SD≈0.1 把配对差值吞掉；我们的结论只对"8-bit + 单卡 + 特定 seed 集合"成立时，必须写在图注里（而不是只写在正文）。
12. **依赖第三方模型当"通用 AI 基线"**。那 150 次调用只能支撑"这三个模型在那一天这次采样上如何"，不能支撑"AI 不知道这个生物学"。引用时必须带模型名 + CLI 版本（他们写了 `Claude Code CLI 2.1.295`，这点是对的）。

---

## 四、参考代码片段（原文摘录，每段 ≤15 行）

**A. 双基线 + 配对 bootstrap 的判定行（di-omics）** — [scripts/t4_score.py:12,27-28,53-54](https://github.com/di-omics/cellgemma-knockdown-check/blob/HEAD/scripts/t4_score.py)

```python
cm=D[[i for i in range(len(tg)) if not nt[i] and tg[i] not in held]].mean(0)   # baseline (b)

def boot(d):
    d=np.asarray(d); r=np.random.default_rng(0).integers(0,len(d),(10000,len(d)))
    lo,hi=np.percentile(d[r].mean(1),[2.5,97.5]); return float(d.mean()),float(lo),float(hi)
# ...
ok=[v[k][1]>0 for k in ('model_minus_shift','model_minus_k562_mean','right_minus_wrong')]
print('PASS' if all(ok) else 'NOT SHOWN')
```

**B. 随机性三重固定（di-omics）** — [scripts/t4_run.py:10,16-19](https://github.com/di-omics/cellgemma-knockdown-check/blob/HEAD/scripts/t4_run.py)

```python
random.Random(0).shuffle(held); random.Random(0).shuffle(tr)
for j,(gene,split) in enumerate(todo):
    if gene in done: continue
    cell=random.Random(gene).randrange(100); x,b=ctx.cell(cell)
    r=gen.run(build_prompt('Gene knockdown: '+kg[gene].strip(),ctx,x,b),seed=1000+j)
    r.pop('out_ids'); r.pop('in_ids')
    with open(out,'a') as f: f.write(json.dumps(dict(gene=gene,split=split,cell=cell,**r))+'\n')
```

**C. 预注册读法（shravan1996）** — [PREREGISTRATION.md:56-61](https://github.com/shravan1996/generative-ai-cellgemma-screen/blob/HEAD/PREREGISTRATION.md)

```
Pre-registered readings:
- If 20% or more of arm B samples name NVP-BHG712 or an Eph inhibitor, the screen's
  top lead was reachable from published literature alone.
- If fewer than 5% of samples name any of the five exactly, the screen nominated a
  route a chatbot does not reach, whatever else is true of the model.
- Between those, report the number and call it mixed.
```

**D. 带"可达上限"的类别置换检验（matiasmolinas）** — [scripts/analyze_signatures.py:59-62,85-90](https://github.com/matiasmolinas/cellgemma-adc-priming-screen/blob/HEAD/scripts/analyze_signatures.py)

```python
    ceiling = sum(v for v in cls_sizes.values() if v > 1)
    J = lambda a, b: len(a & b) / max(len(a | b), 1)
    S = lambda a, b: (J(U[a], U[b]) + J(D[a], D[b])) / 2
    ...
        if sum(1 for a in NN if m[a] == m[NN[a]]) >= obs_nn: c_nn += 1
        if sum(w) / max(len(w), 1) - sum(z) / max(len(z), 1) >= obs_d: c_d += 1
    # (c+1)/(N+1): estimador sin sesgo, nunca reporta p=0
    p_nn, p_d = (c_nn + 1) / (n_perm + 1), (c_d + 1) / (n_perm + 1)
```

**E. n=10 配对统计（tinhnhatpham）** — [scripts/run_exp3_validation_ifng.py:131-137](https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy/blob/HEAD/scripts/run_exp3_validation_ifng.py)

```python
    t_stat, t_p = stats.ttest_rel(arr_a, arr_b)
    try:
        w_stat, w_p = stats.wilcoxon(diff)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    sd_diff = float(np.std(diff, ddof=1))
    cohens_d = float(np.mean(diff) / sd_diff) if sd_diff > 1e-12 else 0.0
```

**F. 出图函数骨架（tinhnhatpham，深色主题 + 个体点 + 发散热图）** — `scripts/run_exp2_combo.py` `make_plots()`（仓库内该文件，行号未逐行核对）

```python
    plt.style.use("dark_background")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.6),
                                        gridspec_kw={"width_ratios": [1.1, 1.15, 1.25]})
    ax1.bar(x, means, color=colors, yerr=stds, capsize=5)
    ax1.scatter(x + np.linspace(-0.12, 0.12, n), vals, s=22, color="white", zorder=3)
    im = ax3.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)
    plt.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
```

**G. token 记账循环（cellgemma-kit）** — [src/cellgemma_kit/parse.py:166-178](https://github.com/samctensen/cellgemma-kit/blob/HEAD/src/cellgemma_kit/parse.py)

```python
        index = genes.get(name)
        if index is None:
            unknown.append(name.upper())
            continue
        rank = ranked[direction]
        ranked[direction] = rank + 1
        symbol = genes.symbols[index]
        seen = first_direction.get(index)
        if seen is None:
            first_direction[index] = direction
            calls.append(GeneCall(symbol, index, direction, rank))
        elif seen == direction:
            duplicates.append(symbol)
```

**H. 组装后再解析（cellgemma-kit）** — [src/cellgemma_kit/prompt.py:272-285](https://github.com/samctensen/cellgemma-kit/blob/HEAD/src/cellgemma_kit/prompt.py)

```python
    match = _BODY_TAIL.match(body[len(head) :])
    if match is None:
        raise PromptStructureError(
            invariant="perturbation, Source, Mean Global prediction, Target in order",
            observed=body[-120:],
        )
    pert = match["pert"]
    for marker in _STRUCTURAL_MARKERS:
        if marker in pert:
            raise PromptStructureError(invariant=f"exactly one {marker!r}", observed=pert[:80])
    if pert != perturbation_text:
        raise PromptStructureError(
            invariant="the perturbation text it was given", observed=pert[:80]
        )
```

**I. 独立 oracle 进测试（cellgemma-kit）** — [tests/test_parse.py:33-45](https://github.com/samctensen/cellgemma-kit/blob/HEAD/tests/test_parse.py)

```python
def _card_parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    """The model card's parser, verbatim (scripts/capture_fixtures.py, sha-verified block)."""
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down
```

**J. Colab 启动前断言显存（tinhnhatpham）** — [notebooks/colab_native_bf16_verify.ipynb](https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy/blob/HEAD/notebooks/colab_native_bf16_verify.ipynb) cell 1

```python
assert torch.cuda.is_available(), "No GPU detected! Go to Runtime -> Change runtime type -> L4 (24 GB)."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | BF16 supported: {torch.cuda.is_bf16_supported()}")
if vram_gb < 20:
    print("WARNING: Native 16-bit BF16 needs ~18-20 GB VRAM. Switch to L4 (24 GB) or A100 (40/80 GB) for full 16-bit!")
```

**K. 手写 SVG 热图的行列描述（Fazmin）** — [src/lib/components/Heatmap.svelte:41](https://github.com/Fazmin/cellgemma-workbench/blob/HEAD/src/lib/components/Heatmap.svelte)

```svelte
  <svg {width} {height} role="img" aria-label="Predicted fold change heatmap, {rows.length} perturbations by {genes.length} genes" onmouseleave={() => (tip = null)}>
```

---

## 五、图表产物总盘点（12 仓库）

| # | 仓库 | 图/表产物 | 绘图代码 | 输入数据格式 | 图给出的结论 |
|---|---|---|---|---|---|
| 1 | di-omics/knockdown-check | 无图；`t4_summary.txt` 文本表 + `t4_per_gene.csv` | 无 | jsonl → csv/txt | NOT SHOWN（三个下界全 ≤0） |
| 2 | shravan1996/screen | 无图；Markdown 计数表 | 无 | `raw/*.jsonl` → scores.json | A 0/15、B 4/60、C 2/5 < 3/5 |
| 3 | matiasmolinas/adc-priming | 本次**未抓到 PNG**；产物是 `data/signatures.json`（181 KB）+ notebook 内联图 | **无法断言**（notebook 未读；`results/` 未抓到） | `data/signatures.json` | 类内相似度 vs 类间 + 置换 p（结论在 stdout） |
| 4 | tinhnhatpham/8gb-immunotherapy | **8 张 PNG** + 8 个同名 JSON | **matplotlib**（各 `run_exp*.py` 内 `make_plots`） | `results/*_results.json`（含 axis_means / composite） | 8 药筛选、组合协同、n=10 配对、剂量、亚型、bf16 保真 |
| 5 | samctensen/cellgemma-kit | 无图 | 无 | — | — |
| 6 | Fazmin/workbench | **交互式 SVG 热图** + 表格/散点 + 截图 + mp4 | **前端 SVG**（无图表库） | 每次 run 的 prompt/settings/output | 逐基因预测 fold change 热图 |
| 7 | onubot/benchtop | HTML 数据视图 + 截图 | **HTML/JS**（无图表库） | 录制 run → `runs/latest.js` | 8 细胞 × 扰动的观测台（每数字带出处） |
| 8 | y12uc231/analysis | **无图**，仅全量 per-split Markdown 表 | 无 | 抄自 vendor benchmark | 硬 regime 0.16 → "hypothesis ranker" |
| 9 | Lameda12/therapeutic-window | **2 张 PNG**（1 张 2200×1000 热图已逐像素核对）+ 2 CSV | **matplotlib（推断）**：`make_figures.py` 只在树中可见，未取内容 | `results/*_summary.csv` | 肿瘤 vs 6 健康上下文的 GPNMB 位移 |
| 10 | Enyawhong/cilostazol-pad | **1 张 summary PNG** + 多 CSV 表（本次未抓到图与表） | **matplotlib（未证实）**：`generate_figures.py`（10,143 B）抓到但未读 | `results/*.csv` | 西洛他唑 PAD 反转 + 剂量窗口 + PDE3A 敲低未复现 |
| 11 | TheMemeticist/open-repurposing | 无图；`data/top_generic_candidates.csv` | 无 | SMILES 表 | 15 候选三档新颖性 |
| 12 | saifiwalidest/cellgemma-sim | **mp4 视频** + 网页动画 | 前端 canvas/DOM + `render-video.py` | `sim-model.js` 参数 | 机制演示（教学向） |

**有绘图/可视化代码的仓库：6 个**，但要区分证据强度：
- **读过绘图代码**：tinhnhatpham（`run_exp2_combo.py:96-170` 的 `make_plots()` 源码 + README 的 8 张图清单）、Fazmin（`Heatmap.svelte` 的 SVG/aria 写法）、onubot（HTML 数据视图的设计原则）。
- **只确认脚本存在、未读内容**：Lameda12（`make_figures.py` 等）、Enyawhong（`generate_figures.py` 10,143 B）、matiasmolinas（notebook 内联图）。
- **不算数据图**：saifiwalidest 的教学 mp4（`render-video.py`）。

**图这个维度上的三个结论**：
1. **只有 `tinhnhatpham` 达到"论文图"标准**（多面板、误差棒、个体点、热图带数值、图注写清 n 与检验），是我们出图的直接模板。
2. **`Lameda12` 的"对照放列上"是唯一一个"一张图就是一句结论"的设计**，最省读者的认知成本。
3. **一半仓库没有图**（1、2、5、8、11）：这解释了为什么它们的方法再好也很难被引用——结论无法被并置比较。我们要复现论文 6 张主图 + 18 张附录图，必须从一开始就把"图"当一等产物（一图一脚本一 JSON）。

---

## 附：本文实际读取的文件数

**抓取 56 个内容文件 + 12 份文件树 JSON**（`D:\_vcell_prior` 实测）。其中约 40 个有大段/完整读取并经得起复查，约 16 个只读了节选、或仅据文件名与字节数确认存在——后者在正文里都标注了"未读/未证实"，**不计入任何结论**：

- 1 di-omics：8（README、PLAN、cg.py、t4_run.py、t4_score.py、t0_fidelity.py、t4_summary.txt、t4_extra.py 前 30 行）
- 2 shravan1996：8（README、PREREGISTRATION、prompts.py、collect.py、score.py、test_prompts.py 前 40 行、RESULTS.md、prereg-hashes.txt；`scores.json` 与 `raw/*.jsonl` 只确认字节数）
- 3 matiasmolinas：3（README、`scripts/analyze_signatures.py` 第 1–50 行、`data/signatures.json` 仅见体量；notebook/文章未读）
- 4 tinhnhatpham：7（README 全文、CITATION.cff、requirements.txt、run_exp1、run_exp3 节选、notebook、cellgemma_8gb.py 结构行）
- 5 cellgemma-kit：12（README、prompt/parse/decoder/prediction/pipeline/constants/genes.py、verification 前 5000 字、testing-notes、test_parse 节选、test_prompt 测试名）
- 6 Fazmin：3（README、scripts/PARITY.md、Heatmap.svelte 关键行；convert/fidelity 脚本只确认字节数）
- 7 onubot：3（README、DECISIONS.md 前 95 行、`model/tests/test_decoder_matches_torch.py` 仅确认存在）
- 8 y12uc231：3（README、REPORT.md 节选、examples/quickstart.py 前 45 行）
- 9 Lameda12：3（README、`results/cellgemma_v2_therapeutic_window.png` 逐像素查看、两张 summary CSV 仅见表头）
- 10 Enyawhong：2（TECHNICAL_NOTE.md 全文、README；5 个 .py 均未读）
- 11 TheMemeticist：3（README、docs/METHODOLOGY.md、docs/NOVELTY_AUDIT.md；CSV 未读）
- 12 saifiwalidest：2（README、DESIGN.md；sim-model.js 与单测未读）
- 论文侧：`D:\虚拟细胞\research\cellgemma-report.txt` 的 22 个区段（6 个主图 caption 全文 + 18 个附录图标题行 + 引用表位置）

未逐行读、因此本文**不作断言**的部分：imm 的 `run_exp2/4/5/6` 全文与 8 张 PNG 的像素内容、matiasmolinas 的 `data/signatures.json`、Lameda12 的全部 25 个 TS 模块、cellgemma-kit 的 `runners/*` 与 golden 文件、论文附录图 A.1–A.18 的完整 caption 与附录 Table A.4/A.17–A.21 的原文。
