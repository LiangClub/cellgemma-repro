# 50 · 「治疗前肿瘤微环境签名 → MPR」外部验证队列目录

> 目的：为「15 个微环境签名 → 主要病理缓解（MPR）」模型寻找**可下载/可申请**的外部验证数据。
> 纳入标准：(1) 有治疗前（基线）肿瘤组织表达数据；(2) 有 MPR / pCR / TRG 级别的病理反应标签；(3) 样本量 ≥20（单细胞 ≥15）。
> 检索时间：2026-12；检索源：GEO（E-utilities + FTP 实测）、EGA、GSA-Human、Zenodo、论文补充材料。
> 标注约定：**实测**=已下载 series matrix / metadata 逐行核对；**待核**=仅依据原文或需作者补充。所有数字均来自实测或原文，不确定处已显式标注。

---

## 0. 结论摘要（先看这里）

| 排名 | 队列 | 为什么 |
|---|---|---|
| ★1 | **GSE343205**（NSCLC，新辅助化疗+免疫，n=129） | 唯一「治疗前活检 + 化疗免疫 + MPR 标签 + 原始 TPM 矩阵全公开 + 训练/验证已拆分」的 NSCLC 队列；下载即用，无需申请 |
| ★2 | **GSE207422**（NSCLC，toripalimab+化疗，bulk n=24 / scRNA n=20） | 治疗前活检，bulk TPM 与 scRNA UMI 矩阵全公开，MPR 9 / NMPR 15，已被多篇「签名→反应」论文当外部验证集（Nature Genetics 2025 那篇 19 例配对队列也用它作外部验证），标签口径可直接复用 |
| 次选 | **GSE165252**（EAC，atezolizumab+nCRT，基线 n=35） | 有基线/第3周/切除三时点 VST 矩阵，responder 12 / non-responder 20，是 MPR/TRG 建模常用的食管外部集 |
| 次选 | **GSE199630**（ESCC，CCRT，n=28） | 治疗前内镜活检 bulk，good 16 / poor 12，体量小但纯净 |
| 大样本补充 | **GSE194040**（I-SPY2，TNBC/HR+，n=988 治疗前芯片，pCR） | 标签质量最高、样本量最大，但非 2019+ 且为乳腺癌 NAC |

**不可用**（治疗后样本或无表达矩阵）：GSE241934、GSE243013、GSE302957、GSE248378、GSE329813、GSE280232、GSE229353、GSE176021、GSE225620、GSE260770、NEOSTAR(EGA)、GSE254660、GSE254942、GSE114300（小鼠）。详见第 3 节。

---

## 1. 总表

| # | 数据集 | 癌种 | 治疗方案 | 病人/样本 | 数据类型 | 时点 | 配对 | 反应标签与分布 | 可获取性 | 临床协变量 | 已用于签名建模 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **GSE343205** | NSCLC（鳞99/腺28/其他2） | 化疗+免疫（Chemo+IO 123、Chemo→IO 2、IO 1、Chemo 1、未知 2） | 129 例 / 129 | bulk RNA-seq（TPM） | 治疗前 FFPE 活检 | 否 | MPR 20 / non-MPR 109（训练 15/53，验证 5/56） | **完全公开** | 组织学、年龄、性别、吸烟、DFS、OS、PGP95 IHC；无分期/TMB | 是（该文自身即签名建模，DOI 10.34133/cancomm.0073） |
| 2 | **GSE207422** | NSCLC | Toripalimab + 铂类化疗（培美曲塞/吉西他滨/紫杉醇/多西他赛） | 24 例 / 29 bulk；20 例 scRNA | bulk RNA-seq（log2TPM）+ scRNA-seq（UMI） | 治疗前活检；scRNA 含 pre 与 post-surgery | 部分（scRNA 有术前/术后） | MPR(pCR) 5 + MPR 4 = 9 / NMPR 15 / 缺失 5 | **完全公开** | 有限（bulk metadata 含病人 ID、反应、取样部位） | 是（137 篇引用，含 10.34133/cancomm.0073、10.1007/s12094-026-04615-y） |
| 3 | **HRA002509 + Zenodo 8227624** | NSCLC | ICB + 化疗 | 19 例（前后配对） | scRNA-seq + 空间转录组 + bulk | 治疗前 + 治疗后 | 是 | 原文按 MPR/pCR 分组（需读原文表） | 原始数据**需申请**（GSA-Human）；处理后矩阵 Zenodo **公开** | 有（原文 Table） | 是（DOI 10.1038/s41588-024-01998-y，并自用 GSE207422 作外部验证） |
| 4 | **GSE165252**（PERFECT） | 食管腺癌 EAC | Atezolizumab + 卡铂/紫杉醇 + 41.4 Gy nCRT | 77 样本（基线 35、第3周 30、切除 12） | bulk RNA-seq（norm.cnt + VST） | 基线 / 第3周 / 切除 | 是（同病人多时点） | 实测：responder 23 / non-responder 48 / NA 6；**基线 12 R / 20 NR / 3 NA** | **完全公开** | 原文有（cT/cN、TRG） | 是（DOI 10.1158/1078-0432.ccr-20-4443） |
| 5 | **GSE199630** | 食管鳞癌 ESCC | CCRT（根治性放化疗） | 28 例 / 28 | bulk RNA-seq（CPM + raw reads） | 治疗前内镜活检 | 否 | good 16 / poor 12 | **完全公开** | 有限（原文表） | 是（DOI 10.1186/s12929-022-00873-4） |
| 6 | **GSE314906** | 食管鳞癌 ESCC | PD-1 抗体 + 化疗（III 期新辅助） | 52 例 / 81 库（基线 49、治疗中 32） | scRNA-seq + TCR + WES（h5ad 25 GB） | 基线 + 治疗中 | 是（P##-Baseline / P##-Treat） | GEO 无 MPR 字段；**ypT0N0 10 + ypTisN0 5 = 15/52 pCR**（可由 ypT/ypN 推导），余 ypT1–3 各期 | **完全公开**（h5ad 25 GB；obs.csv 50 MB） | ypT/ypN 分期、TNM | 是（DOI 10.1038/s41467-026-76959-6） |
| 7 | **GSE207526** | 食管腺癌 EAC | 新辅助化疗/放化疗（原文） | 120 样本（110 EAC + 10 正常） | bulk 表达谱 | **未治疗（untreated）** | 否 | TRG 分级仅在原文/补充表（**待核**） | **完全公开**（3.2 MB 表） | 原文有 | 部分（作为 GSEA 背景集） |
| 8 | **GSE209746** | 直肠癌 | 新辅助放化疗（NAT） | 114 例（97 例可分析） | bulk RNA-seq（ensembl 表达表） | 治疗前内镜活检 | 否 | 实测：CR 27 / iCR 70 / NA 17；MSI 5 / MSS 104 | **完全公开** | MSI 状态、原文临床表 | 是（Nat Med 2022，DOI 10.1038/s41591-022-01930-z；14 篇引用） |
| 9 | **GSE216616** | 直肠癌 | 新辅助 CRT | 298 例 | bulk RNA-seq（仅 RAW.tar 652 MB） | 治疗前活检（2004–2020 单中心） | 否 | TRG 需从 filelist/原文/作者补（**待核**：good = TRG3-4 或 wait&watch>3 年） | **完全公开**（但需自行比对样本名） | 仅 tissue/age/sex 在 GEO | 是（JAMA Netw Open 2022，DOI 10.1001/jamanetworkopen.2022.52140） |
| 10 | **GSE339362** | 直肠癌（MSS） | TNT（短程放疗 + 卡培他滨/奥沙利铂） | 35 例 / 56 库 | bulk RNA-seq | 放疗前 + 放疗后配对 | 是 | TNT 反应（原文） | **完全公开** | 原文有 | 待核 |
| 11 | **GSE319641**（NeoTRIP） | 三阴性乳腺癌 TNBC | Atezolizumab + 卡铂 + 白蛋白紫杉醇 vs 化疗 | 251 例 / 401 库（基线 241 + D1C2 160） | bulk RNA-seq（TPM，ComBat 合并） | 基线 + 第2周期第1天 | 是 | pCR 需从原文/作者补充表（GEO 未附临床表，**待核**） | **表达矩阵完全公开**（44 MB） | 需原文（分期、PD-L1、sTIL） | 是（Ann Oncol 2026，DOI 10.1016/j.annonc.2026.05.694） |
| 12 | **GSE194040**（I-SPY2-990） | 乳腺癌（TNBC/HR+/HER2+） | 多种 NAC ± 靶向（含 pembrolizumab arm） | 988 例 | 芯片（Agilent 44K，治疗前） | 治疗前 | 否 | pCR（GEO 附带临床表，含 HR/HER2/MP/pCR/arm） | **完全公开** | 丰富（分期、HR/HER2、MP、arm） | 是（Cancer Cell 2022，DOI 10.1016/j.ccell.2022.05.005） |

---

## 2. 逐队列说明

### 2.1 GSE343205 —— NSCLC 化疗+免疫，129 例治疗前活检（★首选）

- **链接**：[GEO 页面](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE343205) ｜ [FTP 补充文件](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE343nnn/GSE343205/suppl/)
- **直接下载**（无需申请，实测 2026-12 可匿名访问）：
  - `GSE343205_TNI_NSCLC_Training68_TPM.tsv.gz`（7.4 MB）
  - `GSE343205_TNI_NSCLC_Validation61_TPM.tsv.gz`（4.1 MB）
  - `GSE343205_sample_metadata.tsv.gz`
  - `GSE343205_TNI30_signature.tsv.gz`（原文 30 基因签名权重，可作对照基线）
- **癌种/方案**：NSCLC；治疗方案字段实测：`Chemo+IO` 123、`Chemo then IO` 2、`IO alone` 1、`chemo alone` 1、`unknown` 2。来源为北京大学肿瘤医院新辅助队列。
- **样本量**：129 例（Training 68 + Validation 61），一病人一活检。
- **数据类型/时点**：bulk RNA-seq（TPM），**治疗前 FFPE 活检**，无治疗后配对。
- **反应标签（实测逐行统计）**：MPR 20 / non-MPR 109；训练集 15/53，验证集 5/56。标签列 `Pathologic Response`。
- **临床协变量**：组织学（鳞 99 / 腺 28 / 其他 2）、年龄、性别、吸烟、DFS、OS、`TNI_group`、`PGP95_IHC_score`。**缺** AJCC 分期与 TMB。
- **建模使用**：该数据集本身即「30 基因肿瘤神经浸润（TNI）签名 → 新辅助化疗免疫病理反应」的建模与验证集，Cancer Communications 2026，DOI [10.34133/cancomm.0073](https://doi.org/10.34133/cancomm.0073)。
- **注意**：MPR 仅 15.5%，类别严重不平衡；若做 15 签名外部验证，建议报告 AUC + 校准，而非仅准确率。

### 2.2 GSE207422 —— NSCLC toripalimab+化疗（★次选，双模态）

- **链接**：[GEO 页面](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE207422) ｜ [FTP 补充文件](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE207nnn/GSE207422/suppl/)
- **直接下载**：
  - bulk：`GSE207422_NSCLC_bulk_RNAseq_log2TPM.txt.gz`（5.4 MB）+ `GSE207422_NSCLC_bulk_RNAseq_metadata.xlsx`（12 KB）
  - 单细胞：`GSE207422_NSCLC_scRNAseq_UMI_matrix.txt.gz`（175 MB）+ `GSE207422_NSCLC_scRNAseq_metadata.xlsx`（11 KB）
- **癌种/方案**：NSCLC；Toripalimab（抗 PD-1）+ 铂类双药（培美曲塞/吉西他滨/紫杉醇/多西他赛），即 LungMate-002 队列。
- **样本量**：bulk 29 样本 / 24 病人；scRNA 20 病人（P01–P20）。
- **数据类型/时点**：bulk log2TPM（治疗前活检，`Resource` = `Pre-treatment biopsy` 21 + `Pre_biopsy` 3）；scRNA UMI（含治疗前活检与术后切除）。
- **反应标签（实测）**：`Pathologic Response` = `MPR(pCR)` 5、`MPR` 4、`NMPR` 15，缺失 5 → **MPR 9 / NMPR 15**。
- **临床协变量**：GEO 层较少（病人 ID、反应、取样部位、方案）；分期/PD-L1 需回原文。
- **建模使用**：Genome Medicine 2023，DOI [10.1186/s13073-023-01164-9](https://doi.org/10.1186/s13073-023-01164-9)；Europe PMC 显示 137 篇引用，其中多篇把它当「签名→反应」外部验证集（如 10.34133/cancomm.0073、10.1007/s12094-026-04615-y、10.1155/ijog/2321522）。
- **注意**：n=24 偏小，适合做「方向一致性 / 效应量复现」，不适合单独做 AUC 主结论。

### 2.3 HRA002509（原始，受控）+ Zenodo 8227624（处理后，公开）—— NSCLC 19 例前后配对

- **原始数据**：[GSA-Human HRA002509](https://ngdc.cncb.ac.cn/gsa-human/browse/HRA002509)，受控访问，需提交申请（数据使用协议 + 单位伦理），周期约 2–6 周。
- **处理后数据**：[Zenodo record 8227624](https://zenodo.org/records/8227624)，DOI [10.5281/zenodo.13901289](https://doi.org/10.5281/zenodo.13901289)，含 bulk / scRNA / 空间表达矩阵，**公开可直接下载**。
- **癌种/方案**：NSCLC；免疫检查点阻断（ICB）+ 化疗，治疗前后配对活检/手术标本。
- **样本量**：19 例病人，232,080 个细胞（scRNA）+ 空间转录组。
- **时点/配对**：治疗前 + 治疗后，**配对设计**（这是它相对 2.1/2.2 的独特价值：可做「治疗前后签名漂移」分析）。
- **反应标签**：原文按 MPR/pCR 分组，需从原文表格或 Zenodo metadata 读取；GEO 无对应记录。
- **建模使用**：Nature Genetics 2025;57:126-139（2024-12-10 在线），DOI [10.1038/s41588-024-01998-y](https://doi.org/10.1038/s41588-024-01998-y)。该文同时把 GSE207422（LungMate-002）、SU2C（Zenodo 7849582）、OAK/POPLAR（EGA EGAS00001005013）作为外部队列 —— 说明「GSE207422 作为 NSCLC 新辅助外部验证集」已是该领域惯例，可作为我们选择它的方法学依据。
- **判定**：**可用（补充）**；n=19 小，但处理后矩阵公开、含配对，适合做敏感性分析。

### 2.4 GSE165252（PERFECT）—— 食管腺癌 atezolizumab+nCRT

- **链接**：[GEO 页面](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE165252) ｜ [FTP 补充文件](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE165252/suppl/)
- **直接下载**：`GSE165252_norm.cnt_PERFECT.txt.gz`（18 MB）、`GSE165252_vst_PERFECT.txt.gz`（20 MB），均为公开。
- **方案**：Atezolizumab + 卡铂/紫杉醇 + 41.4 Gy 新辅助放化疗（单臂 II 期）。
- **样本量**：77 样本（基线 35、治疗第 3 周 30、切除 12），同一病人多时点。
- **类型/时点**：bulk RNA-seq；**基线样本可用**（治疗前内镜活检）。
- **反应标签（实测）**：`response` = responder 23 / non-responder 48 / NA 6；**基线子集 12 R / 20 NR / 3 NA**。
- **协变量**：原文有 cT/cN、TRG；GEO metadata 含 timepoint、response。
- **建模使用**：Clin Cancer Res 2021，DOI [10.1158/1078-0432.ccr-20-4443](https://doi.org/10.1158/1078-0432.ccr-20-4443)；Europe PMC 显示 **67 篇**引用（如 10.64898/2026.06.08.730822「Predicting Immunotherapy Response Through Chemotherapy-Induced TME Remodeling」、10.1093/bib/bbag338、10.1002/cam4.71827），是本领域最常用的食管外部验证集之一。
- **判定**：**可用**；需注意只取 `timepoint == baseline` 的行，否则会混入治疗后样本。

### 2.5 GSE199630 —— 食管鳞癌 CCRT，28 例治疗前活检

- **链接**：[GEO 页面](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE199630) ｜ [FTP 补充文件](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE199nnn/GSE199630/suppl/)
- **直接下载**：`GSE199630_ESCC28-CPM.txt.gz`（2.6 MB）+ raw reads。
- **方案**：根治性放化疗（CCRT）。
- **样本量**：28 例，治疗前内镜活检。
- **反应标签（实测）**：`ccrt response` = good 16 / poor 12。
- **建模使用**：J Biomed Sci 2022，DOI [10.1186/s12929-022-00873-4](https://doi.org/10.1186/s12929-022-00873-4)。
- **判定**：**可用**（样本小，作一致性验证）。

### 2.6 GSE314906 —— 食管鳞癌 III 期新辅助 PD-1+化疗，52 例（单细胞，可推 pCR）

- **链接**：[GEO 页面](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE314906) ｜ [FTP 补充文件](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE314nnn/GSE314906/suppl/)
- **直接下载**：`GSE314906_whole.h5ad`（**25 GB**）、`GSE314906_whole_obs.csv.gz`（50 MB，含每个细胞的病人/时点/分期注释）。
- **方案**：III 期新辅助试验，PD-1 抗体 + 化疗（GEO 字段 61 库 PD1+chemo、13 库 PD1+chemo→chemo）。
- **样本量**：52 例，81 个库 = 基线 49 + 治疗中 32（配对 `P##-Baseline` / `P##-Treat`）。
- **标签**：GEO 无 MPR 字段，但 characteristics 有 `tumor stage`；实测 **ypT0N0 10 + ypTisN0 5 = 15/52 = 28.8% pCR**，其余 ypT1aN0 2、ypT1bN1 3、ypT2N0 4、ypT2N1 1、ypT2N2 3、ypT3N0 8、ypT3N1 3、ypT3N2 1、ypT3N3 2、NA 10。**MPR（≤10% 活肿瘤）无法从 ypT 直接得到**，需原作者补充。
- **建模使用**：Nat Commun 2026，DOI [10.1038/s41467-026-76959-6](https://doi.org/10.1038/s41467-026-76959-6)。
- **判定**：**可用（pCR 口径）**；25 GB 下载与伪 bulk 聚合成本较高，建议作为「单细胞层面签名复现」而非首选。

### 2.7 GSE207526 —— 食管腺癌 110 例未治疗（次选，标签待核）

- **链接**：[FTP 补充文件](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE207nnn/GSE207526/suppl/)（`GSE207526_110.EAC.and.10.Normal.for.GSEA.txt.gz`，3.2 MB）
- **样本量**：120 = 110 EAC + 10 正常鳞状上皮；GEO 明确 `treatment: untreated`（治疗前）。
- **标签**：TRG 分级在原文补充表，**GEO 未附**，需联系作者或从论文表格转录（**待核**）。
- **已见他用**：10.3390/ijms262411890（COL3A1/PLAU/SPP1 签名，2025）将该矩阵用作外部集。
- **判定**：**有条件可用**——表达矩阵公开且是治疗前，但标签获取是主要风险。

### 2.8 GSE209746 —— 直肠癌 114 例治疗前活检

- **链接**：[GEO 页面](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE209746) ｜ [FTP 补充文件](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE209nnn/GSE209746/suppl/)
- **直接下载**：`GSE209746_geneExp_n_114_ensembl.csv.gz`（3.3 MB，公开）。
- **方案/时点**：新辅助放化疗（NAT），治疗前内镜活检（GEO summary 原文："RNA-seq on pre-treatment endoscopic biopsies from 114 patients, including 97 patients treated with NAT that qualified for outcome analyses"）。
- **标签（实测）**：`response` = CR 27 / iCR 70 / NA 17（97 例有结局）；MSI 5 / MSS 104 / NA 5。
- **建模使用**：Nat Med 2022，DOI [10.1038/s41591-022-01930-z](https://doi.org/10.1038/s41591-022-01930-z)；Europe PMC 14 篇引用（如公共转录组 meta 分析 10.1002/1878-0261.70324、10.1016/j.compbiolchem.2026.109614）。
- **判定**：**可用**；CR+iCR 合并为「good response」才与 MPR 语义接近，需在报告中说明口径差异。

### 2.9 GSE216616 —— 直肠癌 298 例治疗前活检（标签需重建）

- **链接**：[GEO 页面](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE216616) ｜ [FTP 补充文件](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE216nnn/GSE216616/suppl/)
- **注意**：suppl **仅 `GSE216616_RAW.tar`（652 MB）**，无整理好的表达矩阵；需自行从 RAW 计数矩阵合并（可做，但需写脚本——本任务要求不写代码，故仅记录）。
- **样本量/时点**：298 例，2004–2020 单中心，治疗前活检，新辅助 CRT。
- **标签**：GEO characteristics 仅有 tissue/age/sex，**无反应字段**；原文以 TRG3-4 或 wait&watch >3 年为 good responder（**待核**，需从原文补充表或作者获取逐例 TRG）。
- **建模使用**：JAMA Netw Open 2022，DOI [10.1001/jamanetworkopen.2022.52140](https://doi.org/10.1001/jamanetworkopen.2022.52140)。
- **判定**：**有条件可用**（样本量最大，但标签+矩阵整理成本最高）。

### 2.10 GSE339362 —— 直肠癌 TNT 配对（补充）

- **链接**：[GEO 页面](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE339362)
- 35 例 MSS 直肠癌，TNT（短程放疗 + 卡培他滨/奥沙利铂），56 个 RNA 库含**放疗前/后配对**；标签为 TNT 反应（原文）。
- **判定**：**可用（补充）**；治疗前子集可并入直肠验证集。

### 2.11 GSE319641（NeoTRIP）—— TNBC atezolizumab+化疗，pCR

- **链接**：[GEO 页面](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE319641) ｜ [FTP 补充文件](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE319nnn/GSE319641/suppl/)
- **直接下载**：`GSE319641_NeoTRIP_baseline_D1C2_TPM_ComBat_all_samples.txt.gz`（44 MB）。
- **方案/样本量**：III 期 NeoTRIPaPDL1，280 例高危 TNBC 随机为卡铂+白蛋白紫杉醇（n=142）或加 atezolizumab（n=138）；401 个库 = 基线 241 + D1C2 160，251 个 patient id。
- **标签**：GEO metadata **不含 pCR**（仅 tissue/patient id/timepoint/batch），pCR 需从原文表格或作者补充（**待核**）。
- **建模使用**：Ann Oncol 2026，DOI [10.1016/j.annonc.2026.05.694](https://doi.org/10.1016/j.annonc.2026.05.694)（纵向转录组 + hallmark/铁死亡/免疫签名预测 pCR）；Europe PMC 另有 2 篇复用该矩阵（10.1371/journal.pone.0355652 跨队列泛化评估、10.1186/s13058-026-02375-9 CD39 免疫邻域）。
- **判定**：**可用（需补 pCR 表）**。

### 2.12 GSE194040（I-SPY2-990）—— 乳腺癌 988 例治疗前芯片

- **链接**：[GEO 页面](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194040) ｜ [FTP 补充文件](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194040/suppl/)
- **直接下载**：`GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz`（47 MB，基因层面合并矩阵）+ 两个平台 probe 级矩阵（44 MB / 29 MB）。
- **样本量/类型**：988 例治疗前新鲜冰冻样本，Agilent 44K 芯片（GPL20078 n=654 + GPL30493 n=334）。
- **标签/协变量**：GEO 附临床表含 HR/HER2/MP（molecular subtype）/pCR/治疗 arm；另有人 RPPA（GSE196093）。
- **建模使用**：Cancer Cell 2022，DOI [10.1016/j.ccell.2022.05.005](https://doi.org/10.1016/j.ccell.2022.05.005)。
- **判定**：**可用（辅助大队列）**；非 2019+，且芯片与 RNA-seq 平台差异需批次处理后再验证。

---

## 3. 明确「不可用」的队列及原因

| 数据集 | 原因 |
|---|---|
| **GSE241934**（NEOTIDE/CTONG2104，EGFR 突变 NSCLC，sintilimab+卡铂+白蛋白紫杉醇，88 GSM = 45 tumor scRNA + 43 scTCR，DOI 10.1016/j.xcrm.2024.101615） | 全部为**手术切除标本（治疗后）**，无治疗前活检 → 无法做「治疗前签名」验证 |
| **GSE243013**（234 例 NSCLC 化疗+免疫后 scRNA，6.6 GB mtx，DOI 10.1038/s41467-025-56500-x 系列） | GEO summary 明示 **post-neoadjuvant**（治疗后） |
| **GSE302957**（durvalumab±SBRT 随机 II 期，42 snRNA） | 仅 1 例标注 `pre-treatment biopsy`，其余为切除标本；标签需从论文映射 |
| **GSE248378**（durva±RT，29 例，FPKM 1.0 MB） | **Archival FFPE 切除标本**（治疗后） |
| **GSE329813**（pembrolizumab+铂双药 II 期，127 库） | 空间转录组，取样为**治疗后病灶 + 引流淋巴结**，非治疗前表达矩阵 |
| **GSE280232**（KRAS 突变 ICB，42 库）、**GSE229353**（pembrolizumab+化疗，scRNA 仅 7 例 CD45+） | 切除标本（治疗后），后者样本量亦不足 |
| **GSE176021 / GSE176022 / GSE173351**（MANAFEST） | 新辅助 PD-1 后**切除标本** |
| **GSE225620 / GSE260770**（50 例外周血 PBMC，26 应答/24 非应答） | **外周血**，非肿瘤组织表达 |
| **NEOSTAR**（EGA EGAS00001006728 / EGAD00001009778，DOI 10.1038/s41591-022-02189-0） | ①**治疗后切除标本**（7 对肿瘤/正常 + 1 淋巴结）；②受控访问需 DAC 批准（EGAC00001002967，机构委员会 + BMS 联盟），周期 1–3 个月。仅作「申请型数据」示例 |
| **GSE254660**（EAC，68 样本：40 原发切除 + 28 转移灶活检）、**GSE254942**（NANOG，106 样本） | 切除/转移灶或细胞系，非治疗前原发灶 |
| **GSE114300** | **小鼠**（C57BL/6）实验，非人（教训：编号看似新辅助 PD-1，须核 species 字段） |

---

## 4. 覆盖缺口与检索说明

- **胃癌**：GEO 中以 `gastric + neoadjuvant`、`gastric + pCR + RNA-seq` 检索，**未发现**「治疗前组织 + MPR/pCR 标签 + 公开表达矩阵」的队列；相关数据主要在 GSA/EGA（需申请），本目录暂缺。
- **ArrayExpress / BioStudies**：已用 BioStudies API 检索 `neoadjuvant esophageal RNA-seq` 与 `neoadjuvant NSCLC immunotherapy`，返回的均为文献条目（PMC 记录），**未出现新的可下载表达数据集**；ArrayExpress 上的新辅助队列多为 2015 年前芯片数据（如 E-MTAB-1791 食管癌放化疗），无 MPR 级标签。
- **GEO 网页（acc.cgi）与 GSA 页面**在本环境被 reCAPTCHA/Cloudflare 拦截，所有事实均通过 **E-utilities（esearch/esummary）** 与 **FTP suppl 目录 + series matrix 头部**核对，链接对用户浏览器仍然有效。
- **dbGaP**：未检索到同时满足 nCRT/新辅助 + pCR 标签 + 治疗前 NSCLC 表达的数据集（dbGaP 多为 WES/SNP 或治疗后样本）。

---

## 5. 建议的验证方案（与 15 签名 × MPR 任务对齐）

1. **主验证（第一优先）**：GSE343205 → 直接在其 Validation61（5 MPR / 56 non-MPR）上算 15 签名分数与 MPR 的关联（AUC、OR、校准）；训练/验证拆分是作者给定的，避免二次挑样本。
2. **主验证（第二优先）**：GSE207422 bulk（MPR 9 / NMPR 15）→ 独立复现方向；同一队列的 scRNA 可用于「签名细胞来源」解释（哪些细胞类型驱动签名分数），这是 bulk-only 队列做不到的。
3. **跨癌种泛化**：GSE165252 基线（EAC，12 R / 20 NR）+ GSE199630（ESCC，16/12）+ GSE209746（直肠 CR+iCR vs poor）→ 检验签名是否癌种无关。
4. **敏感性**：HRA002509/Zenodo（19 例配对，可做「治疗前后签名变化是否预测 MPR」）；GSE319641（TNBC pCR，需先补 pCR 表）。
5. **报告要点**：MPR 与 pCR/TRG 语义不同，需在方法中显式声明各队列的标签口径（MPR ≤10% 活肿瘤 vs pCR ypT0/isN0 vs TRG1-2 vs CR+iCR），并对不平衡（GSE343205 15.5%）给出置信区间与重采样。

---

## 6. 参考 DOI 汇总

- GSE343205 / TNI 签名：10.34133/cancomm.0073（Cancer Commun 2026）
- GSE207422：10.1186/s13073-023-01164-9（Genome Med 2023, PMID 36869384）
- HRA002509 / Zenodo 8227624：10.1038/s41588-024-01998-y（Nat Genet 2025;57:126-139）
- NEOSTAR（EGA）：10.1038/s41591-022-02189-0（Nat Med 2023）
- GSE241934（不可用）：10.1016/j.xcrm.2024.101615（Cell Rep Med 2024）
- GSE165252（PERFECT）：10.1158/1078-0432.ccr-20-4443（Clin Cancer Res 2021）
- GSE199630：10.1186/s12929-022-00873-4（J Biomed Sci 2022）
- GSE314906：10.1038/s41467-026-76959-6（Nat Commun 2026）
- GSE209746：10.1038/s41591-022-01930-z（Nat Med 2022）
- GSE216616：10.1001/jamanetworkopen.2022.52140（JAMA Netw Open 2022）
- GSE319641（NeoTRIP）：10.1016/j.annonc.2026.05.694（Ann Oncol 2026）
- GSE194040（I-SPY2）：10.1016/j.ccell.2022.05.005（Cancer Cell 2022）
