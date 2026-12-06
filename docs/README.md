# 文档索引

编号即阅读顺序；**同一编号不得有两份**（早期中文编号文档已移入 [`history/`](history/README.md)）。
编号规则见 [30-目录规范](30-目录规范.md) 与根目录 [`README.md`](../README.md)。

| 编号 | 文档 | 内容 | 状态 |
| --- | --- | --- | --- |
| 00 | [当前进展与待拍板事项](00-当前进展与待拍板事项.md) | 四条线汇总、待拍板事项、风险台账 | 活跃 |
| 01 | [输入契约](01-input-contract.md) | 基因 token 化、prompt 长度公式、16K 上限、Source 截断 | 完成 |
| 02 | [decoder 语义](02-decoder-semantics.md) | 13 维特征、双 BN 缺陷、rank 口径、task one-hot | 完成 |
| 03 | [吞吐](03-throughput.md) | 3090 单卡加载/解码/并发/显存实测 | 完成 |
| 04 | [输出契约](04-output-contract.md) | 列表解析、重复率、合法率、靶基因召回、截断 | 完成 |
| 05 | [先行工作](05-prior-art.md) | 12 个社区仓库逐项速览 | 完成 |
| 06 | [先行工作深读](06-prior-art-strengths.md) | 21 条可借鉴做法、12 条不该抄、11 段代码摘录 | 完成 |
| 07 | [论文图表清单](07-paper-artifacts.md) | Figure 1–6 caption、附录 18 图 / 21 表 | 完成 |
| 08 | [复现矩阵](08-reproduction-matrix.md) | Figure/Table × 复现状态 × 所需数据 | 完成 |
| 09 | [首次复现](09-first-replication.md) | 首轮 Norman 12 靶、DEG 口径、NR 定义澄清 | 完成 |
| 10 | [实验日志](10-experiments-log.md) | E1–E20 总表、被推翻的假设、复跑命令 | **活跃（每次实验追加）** |
| 11 | [门禁状态](11-gate-status.md) | G0–G6 判定、证据、与答辩版差异 | 完成 |
| 12 | [生态与预实验](12-ecosystem-and-preexperiment.md) | 生态快照、预实验设计 | 完成 |
| 13 | [论文协议复现](13-paper-protocol.md) | 伪 bulk/先验/掩码、Norman+K562 结果、未排除假设 | **活跃** |
| 14 | [药物反应](14-drug-response.md) | decoder 选型、输入清单、微调五步、评估口径 | 完成 |
| 17 | [微调进展](17-finetune-progress.md) | 第三方复现/微调最新进展、可复用代码与超参 | 完成 |
| 18 | [微调执行手册](18-finetune-playbook.md) | 24 GB 单卡数据构造、LoRA 骨架、显存预算、超参、评测与两条配方 | 完成 |
| 19 | [微调方案（本项目）](19-finetune-plan.md) | 闸门、步数账、三条路线、命令序列、风险清单 | **活跃** |
| 20 | [与公司产品适配方案](20-CellGemma与肿瘤虚拟细胞产品适配方案.md) | 3 场景 × 5 能力 15 格、G0.5 四判据、decoder 矩阵、12 周路线 | 完成 |
| 21 | [输入契约与 decoder 语义核查](21-输入契约与decoder语义核查.md) | 内测版核查（部分结论已被 01/02 取代） | 存档 |
| 22 | [竞品与生态速览](22-竞品与生态速览.md) | 华源智因 / 百图 / 晶泰 / 深势 / Arc / Tahoe-x1 | 完成 |
| 24 | [第三方微调进展（2026-12）](24-thirdparty-finetune-2026-12.md) | 179 仓库扫描、7 组公开微调均未打赢 mean-shift、可照抄实现 | 完成 |
| 25 | [疗效预测方案（方法学）](25-efficacy-prediction-plan.md) | 9 decoder x 4 task x 4 先验 x 37 个 run、病人级切分、特征矩阵 | 完成 |
| 26 | [队列数据管线](26-cohort-pipeline.md) | zuominglei 图谱：pseudobulk、生成、签名特征、疗效 CV、微调计划 | **活跃** |
| 30 | [目录规范](30-目录规范.md) | 目录职责、编号、命名与归档规则 | 完成 |

## 子目录

- [`figures/`](figures/) —— 论文图产物（png/pdf/svg），由 `code/figures/make_figures.py` 生成。
- [`history/`](history/README.md) —— 早期中文编号文档（01/02/10），只读存档。

## 约定

- 结论标注证据等级：L1（同行评审）/ L2（预印本、官方文档、公开报道）/ L3（内部实测）。
- 每个数字写清口径与来源；自己跑过的标 `repro`，引用的标 `cited`。
- 新增文档先在 `docs/README.md` 登记，再写文件。

