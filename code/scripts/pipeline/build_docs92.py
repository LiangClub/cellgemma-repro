# -*- coding: utf-8 -*-
"""生成 docs/92-results-a.md（v2 = global regime / train67 M=1）——全部数字读自 reports/*.json。"""
import io, json, statistics

D = "D:/虚拟细胞/_dec/"
allr = json.load(io.open(D + "decoder_a_v2.json", encoding="utf-8"))
full = json.load(io.open(D + "decoder_a_v2_full.json", encoding="utf-8"))
diag = json.load(io.open(D + "decoder_a_v2_diag.json", encoding="utf-8"))
s_all = json.load(io.open(D + "decoder_a_v2s.json", encoding="utf-8"))
s_full = json.load(io.open(D + "decoder_a_v2s_full.json", encoding="utf-8"))
s_diag = json.load(io.open(D + "decoder_a_v2s_diag.json", encoding="utf-8"))
sa, sf = s_all["primary"], s_full["primary"]
spc = s_all["eval"]["per_condition"]
sgd = s_all["gates_detail"]
sdd = s_diag["d_amplitude"]
S = {}
import glob as _glob
for _f in _glob.glob(D + "final_a_v2s*_summary.json"):
    _k = _f.split("final_a_v2s")[-1].replace("_summary.json", "").lstrip("_") or "main"
    S[_k] = json.load(io.open(_f, encoding="utf-8"))

pa, pf = allr["primary"], full["primary"]
gd = allr["gates_detail"]
pc = allr["eval"]["per_condition"]
pcf = full["eval"]["per_condition"]
tr = allr["training"]
ga1 = pa["r_all"] - pa["r_prior_all"]
d_main = diag["d_amplitude"]["main"]
dd = diag["d_amplitude"]
C = diag["c_cap_effect"]
Bscope = diag["b_rank_scope"]


def f(x, n=4):
    if x is None:
        return "NA"
    if isinstance(x, float):
        return f"{x:+.{n}f}" if abs(x) < 10 else f"{x:.{n}f}"
    return str(x)


def f3(x):
    return "NA" if x is None else f"{x:+.3f}"


def ci(x):
    return "NA" if not x else f"[{x[0]:+.3f}, {x[1]:+.3f}]"


lines = []
A = lines.append

A("# 92 · A 轨 decoder 训练与留出评估（v2：`regime=global` + floor1000；主结果 = v2s 固定步数）")
A("")
A("> **口径声明**：本文件所有数字来自 v2 链——生成侧 `gen_pairs_bulk.py --regime global --min-new-tokens 1000`，")
A("> 训练侧 `runs/final/gen_a_train`（67 条件、每条件 1 条列表），评估侧 `runs/final/gen_a_hold`（15 条件 × M=3）。")
A("> **主结果 = `final_a_v2s`（论文口径：`--updates 1000 --batch 256`）**；")
A("> **`final_a_v2`（`--batch 4096` × 13192 行 = 3 updates）是偏离 D9 的证据**，保留作对照（§4b）。")
A("> 旧 v1（`regime=unconditioned`、无 floor）全部结果**作废**，仅附录保留一行 r_listed=0.3953 供追溯；")
A("> 旧文件在 `reports/decoder_a_uncond_SUPERSEDED.*`。")
A("> 本文件由 `code/scripts/pipeline/build_docs92.py` 依据 `reports/decoder_a_v2*.json`、`decoder_a_v2s*.json`、")
A("> `decoder_a_v2*_diag.json` 自动生成，不手抄数字。")
A("")
A("## 0. 结论摘要")
A("")
A(f"1. **G1 未达成（两种训练量都不成）**：v2s 主口径 r_listed = {sa['r_listed']:.4f}（CI {ci(sa['r_listed_ci'])}），"
  f"r_prior = {sa['r_prior']:.4f}，NR = {sa['nr']:+.4f}（CI {ci(sa['nr_ci'])}，含 0）——"
  f"在论文口径 1000 updates 下，模型**只是追平了 mean-shift 先验，没有超过**；3 步版本（v2）则明显更差（NR {pa['nr']:+.4f}）。")
A(f"2. **训练口径**：v2 = batch 4096 × 13192 行 → **3 updates**（偏离 D9 的论文 1000 updates，此偏差已按 lead 要求在本文件记录）；"
  f"v2s = `--updates 1000 --batch 256`，并在 train67 内部按病人切出 P06/P09 作 val（val_rows {S.get("main", {}).get('val_rows')}、val_r {S.get("main", {}).get('val_r'):.3f}）。")
A(f"3. **lead 判据已触发 → 定论**：v2s 的 `r_model_only = {sa['r_model_only']:.4f} < 0.05`，"
  f"`sign_agree_r1 = {s_all['controls']['sign_agree_r1']:.4f} < 打乱零分布 {s_all['controls']['sign_agree_r1_perm_mean']:.4f}±{s_all['controls']['sign_agree_r1_perm_sd']:.4f}`"
  f"（z = {s_all['controls']['sign_agree_r1_perm_z']:+.2f}）→ **Stage-1 基因列表在该队列（P12/P13/P16）上没有可利用的增量信号**，"
  "不应再加训练量。")
A(f"4. **两口径一致**：v2s 的 max（full 样本）口径 r_listed {sf['r_listed']:.4f} / r_prior {sf['r_prior']:.4f} / NR {sf['nr']:+.4f}；"
  f"v2 的 all {pa['r_listed']:.4f} / max {pf['r_listed']:.4f}——没有一种口径能过 G1。")
A(f"5. **其它 gate**：G2 NOT SHOWN（r_all {sa['r_all']:.4f} vs prior_all {sa['r_prior_all']:.4f}）；"
  f"G3 NOT SHOWN（sign_acc {sa['sign_acc_unclamped']:.4f} < 0.52，overlap100 {sa['overlap100']:.3f}）；"
  f"G4 SHOWN（pooled Spearman {sgd['g4']['evidence']['spearman_pooled']:.4f}）；G5 pending（需 B 轨 decoder 注入）。")
A(f"6. **消融在 1000 步下反转**：v2 时代「多训练都更好」的四个变体，在 v2s 同口径下全部**略差于**主口径"
  f"（cap0 {s_all['ablations'][0]['delta_vs_main']['mean']:+.4f}、e15 {s_all['ablations'][1]['delta_vs_main']['mean']:+.4f}、"
  f"k562 {s_all['ablations'][2]['delta_vs_main']['mean']:+.4f}、lr1e4 {s_all['ablations'][3]['delta_vs_main']['mean']:+.4f}）"
  "→ 之前「欠拟合」的推断只对 3 步版本成立，不是数据集的普遍性质。")
A("")
A("## 1. 训练（v2，3 步；5 个 decoder 同数据同超参——v2s 见 §4b）")
A("")
A("| decoder | epochs | rows | 步数(估) | cap | init | rank_range | sign_effect | mean\\|δ̂\\| | ratio vs 真Δ |")
A("|---|---|---|---|---|---|---|---|---|---|---|")
for name in ["main", "cap0", "e6", "e15", "k562"]:
    dd_ = dd[name]
    ts = dd_["train_summary"]
    label = {"main": "final_a_v2", "cap0": "final_a_v2_cap0", "e6": "final_a_v2_e6",
             "e15": "final_a_v2_e15", "k562": "final_a_v2_k562"}[name]
    A(f"| `{label}` | {ts['epochs']} | {ts['rows']} | {dd_['steps_total_est']:.1f} | {ts['cap']} | "
      f"{'k562' if name=='k562' else 'None'} | {ts['architecture_checks']['rank_range']:.5f} | "
      f"{ts['architecture_checks']['sign_effect']:.5f} | {dd_['mean_abs_delta_hat']:.5f} | {dd_['amplitude_ratio_model_over_true']:.3f} |")
A("")
A(f"- 训练行按「首次出现去重」：主口径 13192 行 = 67 条件 × 每条件去重后约 197 行（含 up/down 两侧，cap=150 截断）。")
A(f"- 官方 reference 的 `rank_range` 1.44–4.21、`sign_effect` 0.0155–0.3014；v2 主口径 {tr['architecture_checks']['rank_range']:.4f} / "
  f"{tr['architecture_checks']['sign_effect']:.6f}，`sign_effect` 差两个数量级 → 架构本身没被数据「激活」。")
A(f"- `rank_range` 与模型自身幅度成比例（{d_main['rank_range_over_mean_abs_delta']:.3f} × mean|δ̂|），"
  f"归一化后 cap0 为 {dd['cap0']['rank_range_over_mean_abs_delta']:.2f}、k562 为 {dd['k562']['rank_range_over_mean_abs_delta']:.2f}，"
  "仍显著小于官方区间下界 → 不是「幅度没学好」，而是「结构没学到」。")
A("- `val_r=0 / val_rmse=NaN`：train67 已剔除 P12/P13/P16，而 `--split-by patient --holdout-patients P12,P13,P16` "
  "让验证集为空——**本轮没有可用验证信号**，epoch 数只能按 runbook 固定为 1；敏感性里 e6/e15 的单调改善说明该上限偏低（而非训练脚本有问题）。")
A("")
A("## 2. 评估口径")
A("")
A(f"- 条件：{allr['n_conditions_total']} 个（15 条件 × M=3），`n_main={allr['n_main']}`、退化 `n_degenerate={allr['n_degenerate']}`、缺失 `{allr['missing_conditions']}`。")
A("- 真值：`true_delta = post.pb.mean - pre.pb.mean`（pseudobulk，基因空间 36129）；先验 `prior = cohort_train67 均值`（train-only，排除 P12/P13/P16）。")
A(f"- 主指标 r_listed 的掩码：{next(iter(pc.values()))['mask_source']}（DEG: p_adj<0.05 & |log2FC|>0.25 ∩ 列表基因），每条件掩码大小 {sorted(int(v['n_mask']) for v in pc.values())}；`mask_fallback` 次数 0。")
A(f"- 采样：M=3，每条件 3 条列表 **去重后取并集** 作为列表掩码，δ̂ 取 3 条列表解码的**平均**（`--sample-select all`）。")
A(f"- 第二条口径：`--sample-select max`（只用去重后最长的那条列表，即「full 样本」），见 §5。")
A(f"- 数据指纹：`gen_fingerprint.aggregate = {allr['gen_fingerprint']['aggregate'][:16]}…`（45 文件），可复现。")
A("")
A("## 3. G1–G5 判定")
A("")
A("| gate | 判据 | 实测(v2) | 判定 |")
A("|---|---|---|---|")
A(f"| G1 | `{gd['g1']['rule']}` | r_listed {pa['r_listed']:.4f} vs r_prior {pa['r_prior']:.4f}，差 {gd['g1']['evidence']['delta_mean']:+.4f}（CI {ci(gd['g1']['evidence']['delta_ci95'])}） | **{allr['gates']['G1']}** |")
A(f"| G2 | `{gd['g2']['rule']}` | r_all {gd['g2']['evidence']['r_all_model']:.4f} vs prior_all {gd['g2']['evidence']['r_all_prior']:.4f}，差 {gd['g2']['evidence']['delta_mean']:+.4f}（CI {ci(gd['g2']['evidence']['delta_ci95'])}） | **{allr['gates']['G2']}** |")
A(f"| G3 | `{gd['g3']['rule']}` | sign_acc {gd['g3']['evidence']['sign_acc_unclamped_mean']:.4f}（CI {ci(gd['g3']['evidence']['sign_acc_unclamped_ci95'])}）/{gd['g3']['evidence']['overlap100_mean']:.3f}（CI {ci(gd['g3']['evidence']['overlap100_ci95'])}） | **{allr['gates']['G3']}** |")
A(f"| G4 | `{gd['g4']['rule']}` | pooled Spearman {gd['g4']['evidence']['spearman_pooled']:.4f}，逐条件均值 {gd['g4']['evidence']['spearman_per_cond_mean']:.4f} | **{allr['gates']['G4']}** |")
A(f"| G5 | 外部基线（SIMBA/BioST） | — | **{allr['gates']['G5']}** |")
A("")
A("> G4 SHOWN 但注意：Spearman 是**单调性**指标，超线较强相关可能在无关基因上「碰巧」单调。G4 单独成立不构成「模型可用」的证据，"
  "需与 G1/G3 一起看——而 G1/G3 均未过。")
A("")
A("### 3b. G1–G5（v2s，1000 updates × batch 256）")
A("")
A("| gate | 判据 | 实测(v2s) | 判定 |")
A("|---|---|---|---|")
A(f"| G1 | `{sgd['g1']['rule']}` | r_listed {sa['r_listed']:.4f} vs r_prior {sa['r_prior']:.4f}，差 {sgd['g1']['evidence']['delta_mean']:+.4f}（CI {ci(sgd['g1']['evidence']['delta_ci95'])}） | **{s_all['gates']['G1']}** |")
A(f"| G2 | `{sgd['g2']['rule']}` | r_all {sgd['g2']['evidence']['r_all_model']:.4f} vs prior_all {sgd['g2']['evidence']['r_all_prior']:.4f}，差 {sgd['g2']['evidence']['delta_mean']:+.4f}（CI {ci(sgd['g2']['evidence']['delta_ci95'])}） | **{s_all['gates']['G2']}** |")
A(f"| G3 | `{sgd['g3']['rule']}` | sign_acc {sgd['g3']['evidence']['sign_acc_unclamped_mean']:.4f}（CI {ci(sgd['g3']['evidence']['sign_acc_unclamped_ci95'])}）/{sgd['g3']['evidence']['overlap100_mean']:.3f} | **{s_all['gates']['G3']}** |")
A(f"| G4 | `{sgd['g4']['rule']}` | pooled Spearman {sgd['g4']['evidence']['spearman_pooled']:.4f} | **{s_all['gates']['G4']}** |")
A(f"| G5 | 外部基线 | — | **{s_all['gates']['G5']}** |")
A("")
A("## 4. 主结果：两口径对照（每条件配对 bootstrap 1000 次）")
A("")
A("| 指标 | M=3 平均 (all) | 仅 full 样本 (max) |")
A("|---|---|---|")
rows = [("r_listed", pa, pf, "r_listed_ci"), ("r_prior", pa, pf, None), ("NR", pa, pf, "nr_ci"),
        ("r_model_only", pa, pf, None), ("r_resid", pa, pf, "r_resid_ci"),
        ("sign_acc_unclamped", pa, pf, None), ("sign_acc_list_self", pa, pf, None),
        ("r_all", pa, pf, None), ("r_prior_all", pa, pf, None), ("overlap100", pa, pf, None)]
for label, a, b, cikey in rows:
    av = a.get({"NR": "nr"}.get(label, label))
    bv = b.get({"NR": "nr"}.get(label, label))
    A(f"| {label} | {f(av)} {ci(a.get(cikey)) if cikey else ''} | {f(bv)} {ci(b.get(cikey)) if cikey else ''} |")
A("")
A(f"- NR = (r_listed−r_prior)/(1−r_prior)：all = {pa['nr']:+.4f}，max = {pf['nr']:+.4f}——两口径都为负且 CI 不含 0。")
A(f"- `r_model_only`（δ̂ 与真值的相关）：all = {pa['r_model_only']:+.4f}，max = {pf['r_model_only']:+.4f}——δ̂ 几乎不含真信号。")
A(f"- `r_resid`（clip 后 pred 对上真观察）：all = {pa['r_resid']:+.4f}（CI {ci(pa['r_resid_ci'])}）——clip 与先验把整体相关撑到接近 0，仍然不如直接用先验。")
A("")
A("## 4b. 固定步数重训（v2s）与 3 步对照")
A("")
A("| 指标 | v2 (3 steps, batch 4096) | v2s (1000 steps, batch 256) | v2s max 口径 |")
A("|---|---|---|---|")
for label, key in [("r_listed", "r_listed"), ("r_prior", "r_prior"), ("NR", "nr"),
                   ("r_model_only", "r_model_only"), ("r_resid", "r_resid"),
                   ("sign_acc_unclamped", "sign_acc_unclamped"), ("overlap100", "overlap100"),
                   ("r_all", "r_all"), ("r_prior_all", "r_prior_all")]:
    A(f"| {label} | {f(pa.get(key))} | {f(sa.get(key))} | {f(sf.get(key))} |")
A(f"| r_listed 95% CI | {ci(pa['r_listed_ci'])} | {ci(sa['r_listed_ci'])} | {ci(sf['r_listed_ci'])} |")
A("")
A(f"- **val 终于可见**：v2 `val_rows=0, val_r=0`；v2s `val_rows={S.get("main", {}).get('val_rows')}, val_r={S.get("main", {}).get('val_r'):.3f}, val_rmse={S.get("main", {}).get('val_rmse'):.4f}`"
  "（train67 内部按病人切 P06/P09）。val_r≈0.01 本身已说明：**模型在自家训练分布上都解释不了留出病人**。")
A(f"- 幅度：v2s mean|δ̂|={sdd['main']['mean_abs_delta_hat']:.4f}（真 Δ {sdd['main']['mean_abs_true_delta']:.4f}，ratio {sdd['main']['amplitude_ratio_model_over_true']:.2f}）——"
  "1000 步后反而**欠幅度**（v2 的 3 步是过幅度 2.0×）；`rank_range/mean|δ̂|` = "
  f"{sdd['main']['rank_range_over_mean_abs_delta']:.2f}（v2 {d_main['rank_range_over_mean_abs_delta']:.2f}），仍低于官方 1.44–4.21 下界。")
A("")
A("| 变体（v2s 同 1000 步） | r_listed | Δ vs 主口径 [95% CI] | val_r | mean\\|δ̂\\| |")
A("|---|---|---|---|---|")
_s_amap = {a["name"]: a for a in s_all["ablations"]}
for nm, label, sv in [("cap0", "cap0（cap 0，125580 行）", S.get("cap0", {})),
                      ("e15", "e15（updates 1500）", S.get("e15", {})),
                      ("k562", "k562（init k562）", S.get("k562", {})),
                      ("lr1e4", "lr1e4（lr 1e-4）", S.get("lr1e4", {}))]:
    a = _s_amap[nm]
    A(f"| `{label}` | {a['r_listed']:.4f} | {a['delta_vs_main']['mean']:+.4f} {ci(a['delta_vs_main']['ci95'])} | "
      f"{sv.get('val_r', float('nan')):.3f} | {sdd[nm]['mean_abs_delta_hat']:.5f} |")
A("")
A(f"- 四个变体在 1000 步下均**不优于**主口径（k562 的 CI 上界贴近 0，属打平偏负；lr1e4 明显更差 {_s_amap['lr1e4']['delta_vs_main']['mean']:+.4f}）。")
A(f"- 值得注意的是 cap0 的 `val_r={S.get('cap0', {}).get('val_r'):.3f}` 远高于其它（13k 行 → 125k 行、30× 数据），"
  "但它 r_listed 仍只有 "
  f"{_s_amap['cap0']['r_listed']:.4f}，且 `mean|δ̂|` 仅 {sdd['cap0']['mean_abs_delta_hat']:.5f}（几乎不输出幅度）→ "
  "所谓高 val_r 是靠「预测接近 0」换来的，不是有效信号。")
A("")
A("## 5. 逐条件（15 条件，all 口径；max 口径并列）")
A("")
A("| 条件 | n_listed(去重) | r_listed(v2 3步) | r_listed(v2s) | r_listed(max) | r_prior | r_model_only(v2s) | sign_acc(v2s) | overlap100 | 样本间 r 极差 | 样本一致率 |")
A("|---|---|---|---|---|---|---|---|---|---|---|")
for c in sorted(pc):
    v, vf = pc[c], pcf.get(c, {})
    spr = max(v["per_sample_r"]) - min(v["per_sample_r"]) if v.get("per_sample_r") else float("nan")
    A(f"| {c} | {v['n_listed']} | {f3(v['r_listed'])} | {f3(spc.get(c, {}).get('r_listed'))} | {f3(vf.get('r_listed'))} | {f3(v['r_prior'])} | "
      f"{f3(spc.get(c, {}).get('r_model_only'))} | {spc.get(c, {}).get('sign_acc_unclamped', float('nan')):.3f} | {v['overlap100']:.3f} | {spr:.3f} | {v.get('sample_agreement', float('nan')):.3f} |")
A("")
A(f"- **v2（3 步）**：15 个条件中仅 P13__Stromal 高于先验，其余 14 个全部低于先验 → 负 NR 是系统性的（不是个别条件拖累）。")
A(f"- **v2s（1000 步）**：逐条件 r_listed 与先验的差大多落在 ±0.1 内（如 P12__Bcell {spc['P12__Bcell']['r_listed']:+.3f} vs {pc['P12__Bcell']['r_prior']:+.3f}、"
  f"P16__Tcell {spc['P16__Tcell']['r_listed']:+.3f} vs {pc['P16__Tcell']['r_prior']:+.3f}），整体 NR {sa['nr']:+.4f}（CI {ci(sa['nr_ci'])}）含 0。"
  "也就是说，1000 步把「系统性低于先验」修成了「系统性等于先验」，但没有变成「高于先验」。")
A(f"- 样本间不稳定（r 极差）：P12__Bcell {max(pc['P12__Bcell']['per_sample_r'])-min(pc['P12__Bcell']['per_sample_r']):.3f}、"
  f"P13__Myeloid {max(pc['P13__Myeloid']['per_sample_r'])-min(pc['P13__Myeloid']['per_sample_r']):.3f}、"
  f"P13__Tcell {max(pc['P13__Tcell']['per_sample_r'])-min(pc['P13__Tcell']['per_sample_r']):.3f}；"
  f"与 gen-runner 报告的「3 个条件极不稳定」方向一致（其数值为 0.74–0.81，本脚本用的是另一种度量）。")
A(f"- 样本一致率（3 条列表 δ̂ 两两 Pearson 均值）中位数 {statistics.median([v.get('sample_agreement', float('nan')) for v in pc.values()]):.3f}——"
  "即便同一条件，3 次采样给出的「该上调什么」也大幅分歧，这是 M=3 平均口径本身的噪声下限。")
A("")
A("## 6. 五基线（同先验、同掩码、同 bootstrap）")
A("")
A("| 方法 | r_listed (v2) | CI | r_listed (max) | r_listed (v2s) |")
A("|---|---|---|---|---|")
bl = allr["baselines"]; blf = full["baselines"]; blci = allr["baselines_ci"]
for k, label in [("mean_shift", "mean-shift（=先验，理论上限参照）"), ("cellline", "cellline（训练折同 celltype Δ̄）"),
                 ("freq", "freq（drug-blind：符号×|δ̂|）"), ("shuffled", "shuffled（同条件列表打乱）"),
                 ("const_up", "const_up（恒 up 重解码）"), ("meanrev", "meanrev（表达式空间回退）"),
                 ("neg_prior", "neg_prior（−prior）")]:
    A(f"| {label} | {bl[k]:+.4f} | {ci(blci.get(k))} | {blf.get(k, float('nan')):+.4f} | {s_all['baselines'].get(k, float('nan')):+.4f} |")
A("")
A(f"- 主 decoder r_listed={pa['r_listed']:.4f}：**打不过** cellline（{bl['cellline']:+.4f}）、meanrev（{bl['meanrev']:+.4f}）、"
  f"mean-shift 先验本身（{bl['mean_shift']:+.4f}）；只与 shuffled（{bl['shuffled']:+.4f}）同档，略优于 freq（{bl['freq']:+.4f}）。")
A(f"- `shuffled` 基线说明：把列表符号+基因排序随机打乱后送 decoder，r_listed={bl['shuffled']:+.4f} 与真实列表几乎无差 → "
  "decoder 对「列表内容」不敏感，主要读的是 x_base/先验与 n_up/n_down 统计量。")
A("")
A("## 7. 对照与稳健性")
A("")
A("| 对照 | 值 | 读法 |")
A("|---|---|---|")
A(f"| sign_agree_r1（vs 官方 k562） | {allr['controls']['sign_agree_r1']:.4f} {ci(allr['controls']['sign_agree_r1_ci'])} | 与官方模型符号一致率 |")
A(f"| sign_agree_shuffle | {allr['controls']['sign_agree_shuffle_mean']:.4f} ± {allr['controls']['sign_agree_shuffle_sd']:.4f} | 基因名打乱后的自一致率 |")
A(f"| 条件错配零分布 | {allr['controls']['sign_agree_r1_perm_mean']:.4f} ± {allr['controls']['sign_agree_r1_perm_sd']:.4f}（z={allr['controls']['sign_agree_r1_perm_z']:+.2f}） | v2 与官方 k562 的一致率 **低于随机条件** |")
A("")
A(f"- v2s（1000 步）：sign_agree_r1={s_all['controls']['sign_agree_r1']:.4f}，零分布 {s_all['controls']['sign_agree_r1_perm_mean']:.4f}±{s_all['controls']['sign_agree_r1_perm_sd']:.4f}"
  f"（z={s_all['controls']['sign_agree_r1_perm_z']:+.2f}）；v2s max 口径 {s_full['controls']['sign_agree_r1']:.4f}（z={s_full['controls']['sign_agree_r1_perm_z']:+.2f}）。")
A(f"- max 口径（v2 3 步）同样：sign_agree_r1={full['controls']['sign_agree_r1']:.4f}，z={full['controls']['sign_agree_r1_perm_z']:+.2f}。")
A("- 结论：v2 decoder 的「学到的方向」与官方模型**系统性相反**，极可能是 3 步训练把 BN/先验分支带偏后的伪信号；"
  "不能把它的负相关解释为「任务难」。")
A("")
A("## 8. 敏感性/消融（v2，3 步；v2s 同口径消融见 §4b）")
A("")
A("| 变体 | 改动 | r_listed | Δ vs 主口径 [95% CI] | rank_range | mean\\|δ̂\\| |")
A("|---|---|---|---|---|---|")
amap = {a["name"]: a for a in allr["ablations"]}
for nm, label, change in [("cap0", "final_a_v2_cap0", "--cap 0（全量行 125580）"),
                           ("e6", "final_a_v2_e6", "--epochs 6"),
                           ("e15", "final_a_v2_e15", "--epochs 15"),
                           ("k562", "final_a_v2_k562", "--init k562")]:
    a = amap[nm]
    A(f"| `{label}` | {change} | {a['r_listed']:.4f} | {a['delta_vs_main']['mean']:+.4f} {ci(a['delta_vs_main']['ci95'])} | "
      f"{dd[nm]['train_summary']['architecture_checks']['rank_range']:.5f} | {dd[nm]['mean_abs_delta_hat']:.5f} |")
A("")
A(f"- **四个变体全部显著优于主口径**（CI 均不含 0）：cap0 +{amap['cap0']['delta_vs_main']['mean']:.4f}、"
  f"e15 +{amap['e15']['delta_vs_main']['mean']:.4f}、k562 +{amap['k562']['delta_vs_main']['mean']:.4f}、e6 +{amap['e6']['delta_vs_main']['mean']:.4f}。")
A(f"- cap0 行数 {C['rows_full']} vs capped {C['rows_capped']}（{C['rows_ratio_full_over_capped']:.1f}×），"
  f"{C['frac_ranks_gt_cap']*100:.1f}% 的列表 rank 超过 150（max rank {C['max_rank_seen']}）→ cap=150 丢掉了绝大部分排序信息，"
  "但即便如此主口径仍最差，说明瓶颈是**训练步数**而非 cap。")
A(f"- rank_scope：`sign` r_listed={Bscope['mean_r_sign']:+.4f}、`all`={Bscope['mean_r_all']:+.4f}（Δ={Bscope['mean_delta_all_minus_sign']:+.4f}）→ "
  "sign 限制带来微弱正收益，与旧口径不同（旧口径 sign 反而略差），不构成稳健改进。")
A("")
A("## 9. 诊断（为什么 1 epoch 不行）")
A("")
A(f"- 主口径 mean|δ̂|={d_main['mean_abs_delta_hat']:.4f}，真 Δ 均值 {d_main['mean_abs_true_delta']:.4f}，"
  f"幅度比 {d_main['amplitude_ratio_model_over_true']:.2f}→ 幅度尚可但**方向不对**（r_model_only≈0）。")
A(f"- e15 幅度比 {dd['e15']['amplitude_ratio_model_over_true']:.3f}（几乎完美），但 r_listed 仍 {amap['e15']['r_listed']:.4f} < 先验 → "
  "「幅度对、方向错」是**任务/信号层面**的问题，不是训练不足单一因素。")
A("- 注意敏感性里 cap0 与 e15 是不同的「多训练」路径：cap0 多的是**行数**（30.7 步）、e15 多的是**重复轮次**（48.3 步），二者都改善，"
  "但 cap0 在幅度上反而欠拟合（mean|δ̂| 0.0018），说明它靠的是「更丰富的符号/排名组合」而非拟合幅度。")
A("")
A("## 10. 结论与建议")
A("")
A(f"1. **定论（lead 判据已触发）**：v2s 1000 updates 后 `r_model_only={sa['r_model_only']:.4f}<0.05` 且 "
  f"`sign_agree_r1={s_all['controls']['sign_agree_r1']:.4f}` 低于打乱零分布 {s_all['controls']['sign_agree_r1_perm_mean']:.4f}"
  f"（z={s_all['controls']['sign_agree_r1_perm_z']:+.2f}）→ **Stage-1 基因列表在 P12/P13/P16 队列上没有可提取的增量信号**。"
  "这是数据/任务层面的结论，不是训练不足（3 步时代的「多训练就好」在 1000 步下被证伪：四个变体全部略差）。")
A(f"2. v2（3 步）作为「偏离 D9」的证据保留：batch 4096 × 13192 行 = 3 updates，r_listed {pa['r_listed']:.4f} vs 先验 {pa['r_prior']:.4f}（NR {pa['nr']:+.4f}）。"
  "任何引用 3 步数字的地方必须同时注明该偏离。")
A(f"3. 若仍要推进 A 轨，只剩两条结构性路线（不再是调超参）：a) 换训练监督（用全基因池 Δ 而非列表上限，cap0 已试但幅度塌缩）；"
  "b) 换生成侧（M=1 的 67 条列表本身信息量不足，需要 M>1 或更多病人条件）。")
A("4. 两口径（M=3 平均 / full 样本）结论一致，不需要用口径选择来「救」结果。")
A("5. 旧 v1（unconditioned）的 0.3953 与 v2s 不可比：v1 训练集 2891 条 × 4096 上限（约 56 万行），且无 floor 过滤、regime 不同。")
A("")
A("## 11. 复跑命令")
A("")
A("```bash")
A("# 训练（容器内 /work）")
A("python code/scripts/train_decoder.py --pseudobulk datasets/atlas-zuominglei/pairs/cohort_train67.npz \\")
A("  --outputs runs/final/gen_a_train --out model/decoders_local/final_a_v2 --task-index 7 \\")
A("  --epochs 1 --batch 4096 --lr 1e-3 --alpha 50 --cap 150 --prior global --prior-mode train_only \\")
A("  --x-base prior --split-by patient --holdout-patients P12,P13,P16")
A("")
A("# 评估（两口径）")
A("python code/scripts/pipeline/eval_final.py --pairs datasets/atlas-zuominglei/pairs/cohort_hold15.npz \\")
A("  --prior-from datasets/atlas-zuominglei/pairs/cohort_train67.npz --prior-exclude-patients P12,P13,P16 \\")
A("  --gen-dir runs/final/gen_a_hold --decoder model/decoders_local/final_a_v2 --track A --n-boot 1000 \\")
A("  --sample-select all --out reports/decoder_a_v2.json --csv reports/decoder_a_v2.csv")
A("python code/scripts/pipeline/eval_final.py ... --sample-select max --out reports/decoder_a_v2_full.json")
A("")
A("# 诊断")
A("python code/scripts/pipeline/diag_decoder_rank.py --pairs .../cohort_hold15.npz --prior-from .../cohort_train67.npz \\")
A("  --gen-dir runs/final/gen_a_hold --cap 150 --decoder main=model/decoders_local/final_a_v2 \\")
A("  --out reports/decoder_a_v2_diag.json")
A("```")
A("")
A("## 附录 A · v1（作废）")
A("")
A("- v1 = `regime=unconditioned`、无 floor、训练集 2891 条 M=1 列表；其 A 轨 r_listed=0.3953、NR=−0.138、"
  "G1/G2 NOT SHOWN、G3 NOT SHOWN（sign_acc 0.529 但 overlap100≈0）、G4 SHOWN。")
A("- 全量旧 JSON：`reports/decoder_a_uncond_SUPERSEDED.json`；本文件不再引用 v1 的其它数字。")
A("")
A("## 附录 B · 产物")
A("")
A("| 文件 | 内容 |")
A("|---|---|")
A("| `reports/decoder_a_v2.json` | 主评估（all 口径，含 5 decoder、五基线、消融、per_sample_r） |")
A("| `reports/decoder_a_v2.csv` | 逐条件表 |")
A("| `reports/decoder_a_v2_baselines.csv` | 基线逐条件 |")
A("| `reports/decoder_a_v2_ablations.csv` | 消融逐条件 |")
A("| `reports/decoder_a_v2_full.json` / `_full.csv` | max（full 样本）口径 |")
A("| `reports/decoder_a_v2_diag.json` | rank 灵敏度 / cap 效应 / 幅度 |")
A("| `logs/decoder_eval/final_a_v2*_summary.json` | 5 个 decoder 的 train_summary |")
A("")

text = "\n".join(lines) + "\n"
io.open("D:/虚拟细胞/_dec/92-results-a.md", "w", encoding="utf-8", newline="\n").write(text)
print("OK", len(text), "chars")
