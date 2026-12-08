# 76 · 程序层：M=3 平均与病人级交叉拟合

> 结论一句话：**M=3 平均无法在现有语料上验证（每条件只有 1 个 seed）；病人级交叉拟合后程序层信号不成立**——最强正值 `chemotherapy_damage` r=0.152（p=0.154）不显著，原先「极性标定后 t_cell_inflamed r=+0.208」在交叉拟合下变成 −0.084（p=0.42），且该 +0.208 只是原始相关 |r| 的**事后取号**（见 §5.1）。

## 1. 背景

前序结果（docs/73、docs/75）：把 CellGemma 列表压成程序层支持度后，`t_cell_inflamed` 与真实 Δ 的原始相关是 **−0.208**，按「极性」取反后报 +0.208（p=0.069，79 条件、M=1 单样本）。两件事没做，本实验补上：

1. 同条件 3 个采样平均（M=3）能否把 r 再抬 ≥0.05；
2. **泄漏检验**：极性方向与程序映射只在训练折（按病人切）内拟合，留出折只评估，看 r/p 是否还成立。

## 2. 数据现状：M=3 语料实际上从未生成

| 检查项 | 事实 |
|---|---|
| `datasets/atlas-zuominglei/pairs/gen_micro` | 2,891 个文件，**全部是软链**，指向 `pairs/gen_cellline_m3/gen_<pid>__<ct>_s{k}.txt`（`_mk_micro2.py` 于 12-08 00:22 重建） |
| `pairs/gen_cellline_m3` | 79 个文件，即 79 条件 **× 只有 s0**；51/79 个 >1KB，其余是 2–40 字节的退化列表（如 `+GPA33 +SPRED3`） |
| `logs/gen_cellline_m3.log` | 23:08 中断，日志只排了 79 条（每条件 1 条），没有 s1/s2 |
| 主 run 统计 | `seeds>=2 = 0`，`seeds>=3 = 0` |

因此 **「M1 vs M3」对照在本队列上不可做**。唯一的多采样语料是 `runs/zuominglei/deploy_eval_celltype37_full/gen_test`（24 条件 × **2** seeds，P01–P15，另一套 deploy prompt），只能做 M2 探针（§4.2），且因 prompt 不同，其绝对 r 与主队列不可比。

## 3. 方法

脚本 `code/scripts/pipeline/program_eval_m3.py`（新增，纯 CPU）。

- **条件**：`pid__celltype`，同条件的多个配对行先聚合 Δ = mean(pert−pre)，与 `program_eval.py` 一致；79 条件 / 17 病人 / 36,129 基因。
- **支持度**：`Σ_{g∈sig, sign} s / (rank+1)`（s=+1/−1），列表按 realpath 缓存去重。
- **极性**：5 折按病人切分（`rng=42` 打乱病人后 `idx % 5`）；训练折内比较「符号翻转前后哪个与真实 Δ 更相关」定 `flip ∈ {+1,−1}`，作用到留出折。
- **映射**：训练折内拟合 `true_program ~ a + b·list_support`（逐程序一维线性），留出折预测。
- **汇总口径**：`r_oof` = 留出折预测与真值在**折内中心化**后的 Pearson（否则「留一折均值」的折间截距差会造出 −0.4 量级的伪负信号，见 §5.3），并保留 `r_oof_pooled_raw`、`r_fold_mean`。
- **置换 p**：2,000 次，**折内**打乱真值（保持折结构），统计量 |r|，p 下限 1/2001≈0.0005。
- **对照**：`--polarity positive` 固定 + 号约定（不做极性选择），用于证明 §5.1 的恒等性。
- **分解**：`r_between_raw`（按病人取均值后相关）、`r_within_raw`（病人内中心化后相关），用于解释信号来源。

## 4. 结果

### 4.1 交叉拟合主结果（gen_micro，79 条件 / 17 病人 / M=1）

| 程序 | n_g | r_in（全样本取号） | **r_oof** | p | r_within_raw | r_between_raw |
|---|---:|---:|---:|---:|---:|---:|
| chemotherapy_damage | 7 | 0.163 | **0.152** | 0.154 | 0.167 | 0.184 |
| emt | 7 | 0.127 | 0.121 | 0.262 | −0.201 | 0.034 |
| apoptosis | 7 | 0.075 | 0.075 | 0.476 | 0.068 | 0.119 |
| exhaustion | 7 | 0.137 | 0.027 | 0.443 | −0.103 | −0.256 |
| proliferation | 6 | 0.028 | 0.025 | 0.782 | −0.049 | 0.048 |
| cytolytic | 5 | 0.090 | 0.004 | 0.952 | −0.079 | −0.151 |
| antigen_presentation | 8 | 0.008 | −0.048 | 0.465 | −0.066 | 0.143 |
| tgfb_exclusion | 8 | 0.078 | −0.061 | 0.513 | −0.123 | 0.041 |
| **t_cell_inflamed** | 9 | **0.208** | **−0.084** | 0.423 | −0.085 | −0.579 |
| ifng_18 | 18 | 0.030 | −0.215 | 0.067 | 0.091 | −0.304 |

（`r_in` 与 docs/73 的 +0.208 完全对上，说明 M=1 基线复现无误。）

**没有任何程序在交叉拟合下取得正显著**；最大正值 `chemotherapy_damage` 0.152（p=0.154），唯一 p<0.1 的 `ifng_18` 是**负号**（−0.215，p=0.067），属于「训练折学到的符号在留出折反向」，不是可用信号。

### 4.2 M=2 探针（24 条件 / 5 病人，替代性的「平均是否有用」证据）

| 程序 | r_m1 | r_multi(2) | Δr |
|---|---:|---:|---:|
| chemotherapy_damage | 0.437 | 0.517 | +0.079 |
| antigen_presentation | −0.175 | 0.211 | +0.386 |
| emt | 0.138 | 0.152 | +0.014 |
| ifng_18 | −0.095 | −0.079 | +0.017 |
| t_cell_inflamed | −0.138 | −0.132 | +0.007 |
| tgfb_exclusion | 0.060 | −0.066 | −0.126 |
| proliferation | −0.096 | −0.231 | −0.135 |
| cytolytic | −0.120 | −0.230 | −0.110 |
| exhaustion / apoptosis | n/a | n/a | 列表不含签名基因，support 恒 0 |

Δr **正负混合，中位 ≈ +0.01**；n=24 且是另一套 prompt，统计力不足，**不能支持「M≥2 平均把 r 抬高 ≥0.05」**，也不能否证；只能说现有唯一的多采样证据里看不到系统性抬升。

## 5. 三个发现

### 5.1 极性 flip 在自由斜率下是恒等变换（关键）

`pred = a + b·(flip·x)`，其中 `b = cov(flip·x, y)/var(x)`，代入后 `b·flip = |cov|/var > 0`，于是 `pred = a + β·x` **与 flip 无关**。实测：`--polarity positive` 与默认两跑，10/10 程序 `r_oof` 逐位相同。

推论：

- 「极性只在训练折内定」在**数学上不可能泄漏**，因为它根本不进入预测——原设计防住的泄漏并不存在；
- 反过来，原先「极性标定后 +0.208」也不是一个校准过的模型，而只是原始相关 −0.208 取绝对值（双侧 p 本来就是对 |r| 算的，所以 p=0.069 没变，但**方向是事后选的，不能解释为「支持度越高、炎症程序越强」**）；
- 若真要让极性承载信息，必须**固定符号约定**（生物学先验）且**不拟合斜率**，此时 OOF r 退化为病人内相关（即表中 `r_within_raw`），结论与 §4.1 一致。

### 5.2 t_cell_inflamed 是 Simpson 式反转，信号不可跨病人迁移

病人间 r=−0.579（17 个病人均值层面：支持度高的病人反而炎症程序低），病人内 r=−0.085（同一病人不同 celltype 之间几乎无关）。原先的 +0.208 主要由**病人间差异**撑起来，按病人留出后自然崩掉；逐折 r = {−0.14, −0.41, −0.01, −0.69, +0.07}，4/5 折为负。

### 5.3 折内中心化是必要的口径

不做折内中心化时，留出折预测用的是「其余折的均值」截距，折间基线差直接进 Pearson：`ifng_18` 会从 −0.215 变成 −0.408 的伪负值。主表用折内中心化口径，`r_oof_pooled_raw` 保留在 JSON 里备查。

## 6. 复跑命令

```bash
# 容器内（CPU），主 run
docker exec cellgemma bash -lc 'cd /work && PYTHONPATH=/work/code USE_HUB_KERNELS=NO \
  python -u code/scripts/pipeline/program_eval_m3.py \
  --out projects/zuominglei/qc/program_eval_m3.json'

# 固定 + 号约定的敏感性对照（用于验证 §5.1 恒等性）
docker exec cellgemma bash -lc 'cd /work && PYTHONPATH=/work/code USE_HUB_KERNELS=NO \
  python -u code/scripts/pipeline/program_eval_m3.py --polarity positive \
  --out projects/zuominglei/qc/program_eval_m3_pos.json'

# M=2 探针（另一套 deploy 语料，24 条件 ×2 seeds）
docker exec cellgemma bash -lc 'cd /work && PYTHONPATH=/work/code USE_HUB_KERNELS=NO \
  python -u code/scripts/pipeline/program_eval_m3.py \
  --gen-dir runs/zuominglei/deploy_eval_celltype37_full/gen_test \
  --out projects/zuominglei/qc/program_eval_m3_probe.json'
```

产物：`projects/zuominglei/qc/program_eval_m3.json`、`program_eval_m3_pos.json`、`program_eval_m3_probe.json`。

## 7. 局限

- M=3 未验证：要回答第 1 问必须补采样（每条件 s1/s2，79×3≈237 条列表；当前 gen_micro 的软链也需要一并重建）。
- 交叉拟合的评估单元是「病人内跨 celltype」，比原口径（跨病人汇总）更严；若目标只是「跨病人排序」，应改用病人均值层面的留一病人 CV，但那已是另一个问题（且 n=17）。
- 置换 p 在 n=79、|r|≈0.2 量级下分辨力有限，p<0.05 门槛本身偏松。
