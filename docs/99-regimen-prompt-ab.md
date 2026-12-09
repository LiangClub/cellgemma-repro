# 99 · 给药信息结构化（SMILES + 剂量）A/B

日期：2026-12-09 · 212 容器 `cellgemma` · 3 个留出条件 × 1 条 × 2 变体

## 做法

`code/scripts/pipeline/regimen_ab.py`：同一批条件（P12__Bcell、P13__Myeloid、P16__Epithelial），两种 prompt。

| 字段 | old（此前所有实验） | new（本次） |
|---|---|---|
| Drug name | `chemotherapy + tislelizumab` | `tislelizumab + pemetrexed + carboplatin` |
| SMILES | 无 | 培美曲塞 / 卡铂（PubChem CID 135410875 / 426756）+ 抗体注明无小分子 SMILES |
| Concentration | `clinical standard dose` | `tislelizumab 200 mg Q3W; pemetrexed 500 mg/m2 Q3W; carboplatin AUC 5 Q3W; 2-4 cycles` |
| Drug description | 无 | 一线铂类化疗 + anti-PD-1，术前 2–4 周期 |
| Cell line description | 混入剂量信息 | 只描述组织来源与治疗前时点 |

生成：`T=0.7, seed=0, max_new_tokens=8192, min_new_tokens=1000, batch=2`；每条均写满 4096 行（≈30 KB），耗时 358–365 s/条件。
解码：`final_a_v2u1000`，`task=7, rank_scope=sign, sign_clamp=True, x_base=clip(pre+prior)`，prior 为训练 67 条件均值（排除 P12/P13/P16）。

## 结果

| 变体 | 条件 | n | r_listed | r_resid |
|---|---|---:|---:|---:|
| new | P12__Bcell | 4096 | −0.1047 | −0.0245 |
| new | P13__Myeloid | 4096 | −0.1344 | −0.1269 |
| new | P16__Epithelial | 4095 | +0.0309 | +0.0597 |
| old | P12__Bcell | 4096 | +0.0490 | +0.0627 |
| old | P13__Myeloid | 4096 | −0.1076 | −0.0946 |
| old | P16__Epithelial | 4096 | +0.0216 | +0.0864 |
| **均值 new** | | 3 | **−0.0694** | **−0.0306** |
| **均值 old** | | 3 | **−0.0124** | **+0.0182** |

## 判读

- **结构化给药信息没有带来增益**：3 个条件上 r_listed 从 −0.012 降到 −0.069、r_resid 从 +0.018 降到 −0.031。n=3、每条 1 个样本，差异在噪声范围内，但**没有任何一个条件朝好的方向动**（P16 略升 0.031→0.059 是唯一正项）。
- 与第三方结论一致：`cellgemma-measured` chemistry-bench 报「只给药名 Top-1 命中 0/16」；`auditcell` 报 SMILES vs Name 有差异但极不稳定。模型对 SMILES 的利用是浅层的，补结构不等于补信息。
- 更根本的原因仍是我们此前的诊断：δ̂ 主要来自 `x_base`（r_shuffled > r_model），条件信息（药、剂量）即使写全，也进不到「哪些基因变」这一层。

## 复跑

```bash
python code/scripts/pipeline/regimen_ab.py        # 生成（GPU，约 20 min/变体）
python code/scripts/pipeline/regimen_ab_eval.py   # 打分（CPU，秒级）
```

产物：`runs/ab_regimen/{old,new}/gen_<cond>_s0.txt`、`logs/ab_regimen.log`。
