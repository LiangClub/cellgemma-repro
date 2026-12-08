# 73 · 关键点记录（汇报底稿，持续追加）

> 用途：每次汇报从这里取数，避免口径漂移。所有数字均可用文末命令复跑。

## A. 数据集（固定）

| 项 | 值 |
|---|---|
| 图谱 | 42 病人 / 88 样本 / 502,208 细胞 / 36,137 基因（Seurat `.qs`，含 `Anno` 47 亚群、`celltype` 5 大群、`Group`=Pre/Post/Normal、`PEffect2`=MPR/non-MPR、`P_num`=3 配对） |
| 有 Pre+Post | 18 个病人（13 Pre-only、11 Post/Normal-only） |
| 微伪 bulk（论文 M.2.2） | PCA50 balanced k-means k=3 → 3,011 对（18 病人 × 细胞类型） |
| 疗效标签 | 27 人有 `PEffect2`（MPR 18 / non-MPR 9）；其中 17 人有 Pre 伪 bulk |

## B. 核心结论（按证据强度排序）

1. **回均值（mean-reversion）统治一切**：免训练 `meanrev = −(pre − 同病人均值)` 在条件级 **r=0.545**；经 β 标定的版本 **0.584**；先验 0.329；CellGemma 列表 + 自训 decoder **0.29**。
2. **模型的残差贡献 ≈ 0**：在目标端扣除 meanrev 后，decoder 预测与「干净目标」的相关只有 **0.044**（幅度也极小）。
3. **v2 消融是决定性证据**：全套 0.472 → 去掉 `x_base` 后 **0.019**，只留 `x_base` 0.473、免训练 meanrev 0.573。说明 decoder 学到的是基线回均值，不是扰动。
4. **步数/cap/过滤不是瓶颈**：论文 1 epoch（≈10 步）→ 1,000 步，val r 0.098→0.438，但留出仍输先验；`cap150 + min-delta` 只让数值好看一点（+0.008）。
5. **LoRA 无效**：81 条 SFT → r 0.105；2,446 条 SFT（v3）→ r 0.031；文本修辞 0.537 < 基线 0.600。与公开 7 组微调、brain、Dgalaxy 一致。
6. **Wiener（cellgemma-plus）无效**：15 留出条件上 τ∈{0.25,1,4}×ρ∈{0.5,1} 全部 ≤ +0.0004。
7. **极性是 decoder×列表的约定**：不经 decoder 的全局 sign_acc 0.493；过 decoder 后官方 k562 原样 0.034 / 取反 −0.001，自训 micro_ho 原样 0.017 / **取反 0.110** → 逐 decoder 定标，不能全局翻转。
8. **真正有信号的层是治疗前微环境**：T 细胞区室 4 免疫签名等权分 → 本队列 AUC **0.827**（n=17）；GSE343205 外部验证 0.746；GSE207422 0.850。
9. **第三方共识**：7 组公开微调 **0 次**打赢 mean-shift；teardown 修好 cap+clamp 也只到基线；唯一「赢」来自换任务（药物身份识别 0.903 / 分类 AP 0.431）。
10. **两份外部指南**：`docs/71`（通用指南，Stage-2 是自创 3G 网络，非官方）；`docs/72`（49 例指南，基于我们的结论，但「输入端去混淆」实测无效）。

## C. 已排除的解释（不要重复试）

| 假设 | 结果 |
|---|---|
| 样本量不够 | 82 对 → 2,891 对，留出 r 0.08→0.29（但仍输 meanrev 0.55） |
| 配对方式错（NN vs OT） | 0.085 vs 0.081，无差 |
| 掩码口径（全基因 vs DEG） | NR −0.023 / −0.034 / −0.044，一致 |
| 训练步数太少 | 10 → 1,000 步，只改善拟合不改善留出 |
| task one-hot 错配 | task 0/1/2/7 差 <0.02，task 7 最优 |
| 解码器太弱 | oracle（真值列表）r=0.907 → decoder 有能力，差在列表 |
| 先验类型错（global/cellline/perturbation） | perturbation −0.69；cellline 与 global 同量级 |
| 长度/头截断 | 前 20/50/100/167 条都不优于全列表 |

## D. 仍未解释 / 待办

1. Stage-1 列表的**符号与排序**在我们队列上为何无信息（raw 0.27→带符号 0.17 的编码损耗）；
2. 目标端去混淆后的残差 r = 0.044，bootstrap 95% CI **[0.011, 0.079]**、正占比 59.5%（n=79）→ 统计上略大于 0，但远低于 0.05 门槛、且被回均值 0.58 淹没；
3. 是否应放弃「幅度预测」，把产品定位到「排序 + 检索 + 不确定性」；
4. LoRA 在 2,446 条上 loss 8.73→5.24 但留出 0.03 —— 是否过拟合（需留出 loss 曲线）。

## E. 复跑命令（212 容器内）

```bash
cd /work
export PYTHONPATH=/work/code USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python code/scripts/pipeline/guide_deconf_target.py --folds 5 --epochs 20 \
  --out projects/zuominglei/qc/guide_deconf_target_cv.json
python code/scripts/pipeline/meanrev_cond.py
python code/scripts/pipeline/v2_decoder_cv.py --folds 5
```
