# 05 · 先行工作盘点：CellGemma 有多少个复现仓库

统计时间：**2026-12-02**（模型发布次日）。
方法：GitHub Search API（`q=cellgemma`、`q=cellgemma in:readme`，`sort=updated`，`per_page=100`）+ 逐个读 README 首页 + 人工分类。

## 数量

| 口径 | 数量 |
|---|---|
| GitHub 搜 `cellgemma`（名称/描述命中） | **16** 个仓库 |
| 搜 `cellgemma in:readme`（正文提及） | 52 个仓库（大量是 AI 日报/资讯聚合，与模型无关） |
| 读完 README、确认「实质使用或讨论 CellGemma」 | **12** 个 |
| 其中真正做**独立复现/检验论文主张** | **4** 个 |
| 其中**论文 32-setting 基准的完整复现** | **0** 个 |

> 结论：生态在 24 小时内长出了「运行时 + 工具 + 单次筛选」，但**没有**任何一个仓库把论文的 Normalized Recovery 表独立跑一遍。本仓库补的是「契约与吞吐」，G3 才补 NR。

## 12 个实质相关仓库

| 仓库 | 类型 | 做了什么 | 与本仓库的关系 |
|---|---|---|---|
| [di-omics/cellgemma-knockdown-check](https://github.com/di-omics/cellgemma-knockdown-check) | **复现（负结果）** | 20 个 K562 敲低，8-bit MLX，结论「未超过简单均值」 | 与我们的 F5 互相印证（尾部方向反解） |
| [shravan1996/generative-ai-cellgemma-screen](https://github.com/shravan1996/generative-ai-cellgemma-screen) | **复现（负结果）** | 预注册试验复现论文 GPNMB 结论，「均值打败七个模型」 | 补的是论文前瞻验证，我们未做 |
| [matiasmolinas/cellgemma-adc-priming-screen](https://github.com/matiasmolinas/cellgemma-adc-priming-screen) | 复现（负结果）+ 方法 | HER2-ADC 增敏筛选失败，给出「基因可测性」判据 | 与 F5「靶基因不可测」同源 |
| [tinhnhatpham/cellgemma-8gb-immunotherapy](https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy) | 运行时 + 筛选 | 4-bit NF4 + FileSeek PLE，2080 8GB 跑通；n=10 免疫治疗筛查 | 量化路线；我们用 bf16 单卡，未量化 |
| [samctensen/cellgemma-kit](https://github.com/samctensen/cellgemma-kit) | 工具 | prompt 构造 + 输出解析 + 解码 | 与我们 `prompt.py`/`output_qa.py` 同类 |
| [Fazmin/cellgemma-workbench](https://github.com/Fazmin/cellgemma-workbench) | 工具（Rust 桌面） | 一键 Windows 跑推理 | 端侧封装 |
| [onubot/benchtop](https://github.com/onubot/benchtop) | 工具（前端） | 浏览器里跑开放生物模型，数字可溯源 | 展示层 |
| [y12uc231/cellgemma-analysis](https://github.com/y12uc231/cellgemma-analysis) | 文档 | 架构/能力/基准/安全/弱点的文字分析 | 二手综述，非实测 |
| [Lameda12/cellgemma-therapeutic-window](https://github.com/Lameda12/cellgemma-therapeutic-window) | 应用 | CAR-T 治疗窗反筛（GPNMB，DMSO 校准） | 应用侧 |
| [Enyawhong/cilostazol-pad-cellgemma](https://github.com/Enyawhong/cilostazol-pad-cellgemma) | 应用 | PAD 骨骼肌单细胞图谱上筛西洛他唑 | 应用侧 |
| [TheMemeticist/cellgemma-open-repurposing](https://github.com/TheMemeticist/cellgemma-open-repurposing) | 应用（清单） | 通用名药重定位候选清单，CC BY 4.0 | 无代码 |
| [saifiwalidest-tech/cellgemma-sim](https://github.com/saifiwalidest-tech/cellgemma-sim) | 演示 | GPNMB / CAR-T 交互网页（阿拉伯语） | 科普 |

## 与本仓库的分工

- 那 4 个「复现」都只测**单个场景**（20 个敲低 / 1 个 GPNMB 前瞻 / 1 个 ADC 靶点），没有触到**工程契约**：tokenizer、长度、decoder 语义、吞吐上限。
- 本仓库的定位是「**契约体检**」：回答「这个模型能不能被工程化地用起来」，并把每个数字落到可复跑的脚本上。
- 我们不重复他们的湿实验/筛查结论，只在 F5 里引用其负结果作为交叉证据。

## 引用这些仓库时的注意

- 全部是**社区非官方**项目，多数发布于模型发布后 24–48 小时，未经同行评议；`di-omics` 与 `shravan1996` 的负结果值得重视，但样本量都在 20 个扰动以内。
- 官方没有发布推理脚本（只有模型卡 + 论文附录），所以「官方实现」本身存在解读空间 —— 我们的双 BN 发现就是例子。
