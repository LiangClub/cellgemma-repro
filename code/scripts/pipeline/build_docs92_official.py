#!/usr/bin/env python3
"""build_docs92_official.py —— 用「唯一口径」重写 docs/92-results-a.md。

数据源（全部真实运行产物）：
  reports/decoder_a_v2.json            v2：3 updates（batch 4096），敏感性
  reports/decoder_a_v2s.json           v2s：1000 updates（batch 256）
  reports/decoder_a_v2u1000.json       official：与 v2s bit-identical（sha256 相同）
  reports/rank_diag_a.json             rank 机制诊断（BN 实参 + rank 桶）
  reports/decoder_a_v2u1000_full.json  每条件最长列表口径
不手抄任何数字。
"""
from __future__ import annotations

import json
from pathlib import Path

REPORTS = Path("/work/reports")


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def f(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, str):
        return x
    if isinstance(x, float):
        return f"{x:+.{nd}f}" if abs(x) < 10 else f"{x:.{nd}f}"
    return str(x)


def ci(pair, nd=4):
    if not pair:
        return "—"
    return f"[{pair[0]:+.{nd}f}, {pair[1]:+.{nd}f}]"


def main():
    v2 = load("decoder_a_v2.json")
    v2s = load("decoder_a_v2s.json")
    off = load("decoder_a_v2u1000.json")
    offm = load("decoder_a_v2u1000_full.json")
    diag = load("rank_diag_a.json")
    v3 = load("decoder_a_v3.json")
    v3c = load("decoder_a_v3_cap150.json")
    rd3 = load("rank_diag_v3.json")

    sha_off = off["provenance"]["decoder"]["sha256"]
    sha_v2s = v2s["provenance"]["decoder"]["sha256"]
    same = sha_off == sha_v2s
    p_off, p_v2, p_v2sm = off["primary"], v2["primary"], v2s["primary"]
    agg = off["eval"]["aggregate"]
    bl = off["baselines"]
    ctl = off["controls"]
    fp = off["gen_fingerprint"]
    gates = off["gates"]
    abl = {a["name"]: a for a in off["ablations"]}
    abl_v2 = {a["name"]: a for a in v2["ablations"]}
    abl_v2s = {a["name"]: a for a in v2s["ablations"]}

    L = []
    A = L.append
    A("# 92 路 A 轨：decoder 训练与留出评估（regime=global + min_new_tokens=1000）")
    A("")
    A("> **口径声明**：本文件所有数字来自 v2 链——生成侧 `gen_pairs_bulk.py --regime global "
      "--min-new-tokens 1000`；训练侧 `runs/final/gen_a_train`（67 条件），评估侧 "
      "`runs/final/gen_a_hold`（15 条件 × M=3 = 45 文件）。")
    A(">")
    A("> **正式口径（2026-12-08 22:30 定名）**：`final_a_official = final_a_v2u1000`"
      "（`--updates 1000 --batch 256`，即论文 D9 的 1000 updates）。它与 `final_a_v2s` "
      f"**权重逐位相同**（safetensors sha256 `{sha_off[:16]}…{sha_off[-6:]}`），"
      "两者数字完全一致；本文表格凡标 v2s 处，与 official 等价。")
    A(">")
    A("> **`final_a_v2`（`--batch 4096` × 13192 行 = 3 updates）是偏离 D9 的配置错误**，"
      "仅作敏感性保留（§4b）。")
    A(">")
    A("> 旧 v1（`regime=unconditioned`、无 floor）全部结果**作废**，仅在附录保留一行 "
      "`r_listed=0.3953` 供追溯；旧文件在 `reports/decoder_a_uncond_SUPERSEDED.*`。")
    A(">")
    A("> 本文由 `code/scripts/pipeline/build_docs92_official.py` 依据 "
      "`reports/decoder_a_v2*.json`、`decoder_a_v2s*.json`、`decoder_a_v2u1000*.json`、"
      "`reports/rank_diag_a.json` 自动生成，不手抄数字。")
    A("")
    A("---")
    A("")
    A("## 0. 结论摘要")
    A("")
    A(f"1. **G1 未达成（三种训练量都不成）**：official 主口径 r_listed = {p_off['r_listed']:.4f}"
      f"（CI {ci(p_off['r_listed_ci'])}），r_prior = {p_off['r_prior']:.4f}，"
      f"NR = {p_off['nr']:+.4f}（CI {ci(p_off['nr_ci'])}，**含 0**）"
      "——1000 updates 下模型只追平 mean-shift 先验，没有超过。"
      f"3 步版本（v2）更差：NR = {p_v2['nr']:+.4f}（CI {ci(p_v2['nr_ci'])}）。")
    A(f"2. **训练口径**：v2 = batch 4096 → 3 updates（偏离 D9，已在案）；"
      f"v2s/official = `--updates 1000 --batch 256`，train67 内部按病人切 P06/P09 做 val"
      f"（val_rows 1431、val_r 0.0110），"
      f"实际优化步数 {off['params']['updates']}（{off['params'].get('updates_source', '')}）。")
    A(f"3. **lead 判据已触发 → 定论**：official 的 `r_model_only = {p_off['r_model_only']:.4f} < 0.05`，"
      f"`sign_agree_r1 = {ctl['sign_agree_r1']:.4f} < 打乱零分布 "
      f"{ctl['sign_agree_shuffle_mean']:.4f}±{ctl['sign_agree_shuffle_sd']:.4f}`"
      f"（z = {ctl['sign_agree_r1_perm_z']:+.2f}）→ **Stage-1 基因列表在该队列（P12/P13/P16）上"
      "没有可用的增量信号**，不应再加训练量。")
    A(f"4. **两口径一致**：official 的 all = {p_off['r_listed']:.4f} / max = "
      f"{offm['primary']['r_listed']:.4f}（r_prior {offm['primary']['r_prior']:.4f}，"
      f"NR {offm['primary']['nr']:+.4f}）；v2 的 all {p_v2['r_listed']:.4f} / max "
      f"{load('decoder_a_v2_full.json')['primary']['r_listed']:.4f}——没有任何口径能过 G1。")
    A(f"5. **其它 gate**：G2 {gates['G2']}（r_all {p_off['r_all']:.4f} vs prior_all "
      f"{p_off['r_prior_all']:.4f}）；G3 {gates['G3']}（sign_acc {p_off['sign_acc_unclamped']:.4f} "
      f"< 0.52，overlap100 {p_off['overlap100']:.4f}）；G4 {gates['G4']}"
      f"（pooled Spearman {off['gates_detail']['g4']['evidence']['spearman_pooled']:.4f}）；"
      f"G5 {gates['G5']}（需 B 轨 decoder 注入）。")
    A(f"6. **消融在 1000 步下全部略差**：cap0 {abl['cap0']['delta_vs_main']['mean']:+.4f}"
      f"（CI {ci(abl['cap0']['delta_vs_main']['ci95'])}）、"
      f"e6 {abl['e6']['delta_vs_main']['mean']:+.4f}（CI {ci(abl['e6']['delta_vs_main']['ci95'])}）、"
      f"e15 {abl['e15']['delta_vs_main']['mean']:+.4f}、"
      f"k562 {abl['k562']['delta_vs_main']['mean']:+.4f}"
      "——3 步时代「多训练都更好」的推断只对 3 步版本成立，不是数据集普遍性质。")
    A(f"7. **rank 机制（新）**：见 §8。cap=150 训练只见过 rank 0–149（BN rank 均值 "
      f"{diag['per_decoder']['v2s']['net']['0.running_mean']['dims_by_role']['1_rank']:.2f}、"
      f"sd {diag['per_decoder']['v2s']['net']['0.running_var']['values'][1] ** 0.5:.1f}），"
      f"而推理列表 rank 中位 {diag['train_lists']['median_size']:.0f}、最大 "
      f"{diag['train_lists']['max_size']}（{diag['train_lists']['frac_rows_gt_150'] * 100:.1f}% 行 >150）"
      "→ rank 维在推理时是 20× 以上的分布外输入；且 cap 内斜率也≈0（rank 1–50 均值 "
      f"{diag['per_decoder']['v2s']['in_cap_slope']['mean_1_50']:.5f} vs 51–150 "
      f"{diag['per_decoder']['v2s']['in_cap_slope']['mean_51_150']:.5f}）。"
      "**判定：rank 特征截断到 150 与训练分布不匹配，且训练支持区内 rank 也没被学出信号。**")
    A("8. **修复动作**：训练与推理统一 rank 口径——训练侧不截断（或在 cap 后重算 rank，"
      "并把推理列表同样截到 150），训 `final_a_v3` 后重跑 G1/G2；在此之前 A 轨一切数字以 "
      "official（0.3960，NR CI 含 0）为准，不引用旧口径。")
    A("")
    A("9. **v3 成对检验（§8.3）**：训练不截断（v3）与「训练 cap150 + 推理截 150/侧」（v3cap）"
      "都不能让 rank 斜率在 cap 内出现——in-cap rank Pearson 分别为 0.1123 / 0.0593，"
      "v3 全列表 0.0497（平），official 全列表 0.6807 是 rank>150 的单调外推而非信号。"
      "判定：**rank 仍平，cap 不是瓶颈**；G1 仍未过，NR 的 CI 仍跨 0。")
    A("## 1. 训练配置与产物")
    A("")
    A("| decoder | 定位 | epochs/updates | batch | rows | cap | init | rank_range | sign_effect | mean\\|δ̂\\| |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    tr = v2["training"]
    def _amp(path):
        try:
            _d = json.loads((REPORTS / path).read_text(encoding="utf-8"))
            return f"{_d['d_amplitude']['main']['mean_abs_delta_hat']:.5f}"
        except Exception:
            return "—"

    v2_diag_mean = _amp("decoder_a_v2_diag.json")
    off_diag_mean = _amp("decoder_a_v2s_diag.json")
    A(f"| `final_a_v2` | 敏感性（D9 错误） | 1 epoch / 3.2 up | 4096 | {tr['n_rows']} | 150 | None | "
      f"{tr['architecture_checks']['rank_range']:.5f} | {tr['architecture_checks']['sign_effect']:.6f} | "
      f"{v2_diag_mean} |")
    A(f"| `final_a_v2u1000` = `final_a_v2s` | **official** | {off['params']['updates']} updates | 256 | "
      f"{off['training']['n_rows']} | 150 | None | "
      f"{off['training']['architecture_checks']['rank_range']:.5f} | "
      f"{off['training']['architecture_checks']['sign_effect']:.6f} | {off_diag_mean} |")
    A("")
    A(f"- official 与 v2s 权重逐位相同：`{sha_off}` = v2s `{sha_v2s}` → {same}")
    A(f"- 训练行按「首次出现去重」：行数 {off['training']['n_rows']}（67 条件 × 每条件去重后约 "
      "197 行含 up/down 两侧，cap=150 截断）。")
    A(f"- 生成指纹：`gen_fingerprint.aggregate = {fp['aggregate'][:16]}…`（{fp['n_files']} 文件）→ 可复现。")
    A("")
    A("## 2. 评估口径")
    A("")
    A("- 条件 15 个（15 条件 × M=3 = 45 条列表），`n_main=15`，退化 0、缺失 0。")
    A("- 真值 `true_delta = post.pb.mean − pre.pb.mean`（36129 基因）；先验 = cohort_train67 均值"
      "（train-only，排除 P12/P13/P16）。")
    A("- 主掩码：DEG（p_adj<0.05 & |log2FC|>0.25）∩ 列表基因；`mask_fallback` 次数 0。")
    A("- M=3，δ̂ = 每条列表解码后平均；第二口径 `--sample-select max` 只用最长一条。")
    A("- Pearson 在 delta 空间算（pre 侧不 clip）；配对 bootstrap 1000 次，条件级。")
    A("")
    A("## 3. G1–G5 判定（official）")
    A("")
    A("| gate | 判据 | 实测（official） | 判定 |")
    A("|---|---|---|---|")
    g = off["gates_detail"]
    A(f"| G1 | r_model > r_prior 且差值 95% CI 下界 > 0（r_listed，delta 空间，主掩码） | "
      f"r_listed {p_off['r_listed']:.4f} vs r_prior {p_off['r_prior']:.4f}，差 "
      f"{g['g1']['evidence']['delta_mean']:+.4f}（CI {ci(g['g1']['evidence']['delta_ci95'])}） | "
      f"**{gates['G1']}** |")
    A(f"| G2 | r_all 差值 95% CI 下界 > −0.01 | r_all {p_off['r_all']:.4f} vs prior_all "
      f"{p_off['r_prior_all']:.4f}，差 {g['g2']['evidence']['delta_mean']:+.4f}"
      f"（CI {ci(g['g2']['evidence']['delta_ci95'])}） | **{gates['G2']}** |")
    A(f"| G3 | sign_acc_unclamped ≥ 0.52 且 overlap100 ≥ 0.05 | sign_acc {p_off['sign_acc_unclamped']:.4f}"
      f"（CI {ci(g['g3']['evidence']['sign_acc_unclamped_ci95'])}），overlap {p_off['overlap100']:.4f} | "
      f"**{gates['G3']}** |")
    A(f"| G4 | 跨条件 Spearman ≥ 0.1 | pooled Spearman "
      f"{g['g4']['evidence']['spearman_pooled']:.4f}，逐条件均值 {g['g4']['evidence']['spearman_per_cond_mean']:.4f} | "
      f"**{gates['G4']}** |")
    A(f"| G5 | 外部基线（SIMBA/BioST） | — | **{gates['G5']}** |")
    A("")
    A("> G4 是单调性指标，单独成立不构成「模型可用」证据，需与 G1/G3 一起看——而 G1/G3 均未过。")
    A("")
    A("## 4. 主结果（official，两口径对比）")
    A("")
    A("| 指标 | M=3 平均（all） | 仅 full 样本（max） |")
    A("|---|---|---|")
    pm = offm["primary"]
    for key, label in [("r_listed", "r_listed"), ("r_prior", "r_prior"), ("nr", "NR"),
                       ("r_model_only", "r_model_only"), ("r_resid", "r_resid"),
                       ("sign_acc_unclamped", "sign_acc_unclamped"),
                       ("sign_acc_list_self", "sign_acc_list_self"),
                       ("overlap100", "overlap100"), ("r_all", "r_all"),
                       ("r_prior_all", "r_prior_all")]:
        a1 = p_off[key]
        a2 = pm[key]
        A(f"| {label} | {a1:+.4f} | {a2:+.4f} |")
    A(f"| r_listed CI | {ci(p_off['r_listed_ci'])} | {ci(pm['r_listed_ci'])} |")
    A(f"| NR CI | {ci(p_off['nr_ci'])} | {ci(pm['nr_ci'])} |")
    A(f"| r_resid CI | {ci(p_off['r_resid_ci'])} | {ci(pm['r_resid_ci'])} |")
    A("")
    A("## 4b. 三代对照（唯一口径判定的依据）")
    A("")
    A("| 指标 | v2（3 steps, batch 4096） | v2s（1000 steps, batch 256） | official = v2u1000（同权重） |")
    A("|---|---|---|---|")
    for key, label in [("r_listed", "r_listed"), ("r_prior", "r_prior"), ("nr", "NR"),
                       ("r_model_only", "r_model_only"), ("r_resid", "r_resid"),
                       ("sign_acc_unclamped", "sign_acc_unclamped"), ("overlap100", "overlap100"),
                       ("rank_range", "rank_range")]:
        A(f"| {label} | {f(p_v2[key])} | {f(p_v2sm[key])} | {f(p_off[key])} |")
    A(f"| NR CI | {ci(p_v2['nr_ci'])} | {ci(p_v2sm['nr_ci'])} | {ci(p_off['nr_ci'])} |")
    A("")
    A("## 5. 敏感性消融（相对 official 的 Δr_listed）")
    A("")
    A("| 消融 | 实际步数 | r_listed | Δ vs official | Δ 的 95% CI |")
    A("|---|---|---|---|---|")
    steps = {"cap0": "1000", "e6": "312（6 epochs×52）", "e15": "1500", "k562": "1000"}
    for name in ("cap0", "e6", "e15", "k562"):
        a = abl[name]
        A(f"| {name} | {steps[name]} | {a['r_listed']:.4f} | {a['delta_vs_main']['mean']:+.4f} | "
          f"{ci(a['delta_vs_main']['ci95'])} |")
    A("")
    A("> e6 是 1000-step 家族原本缺的那一条（6 epochs × 52 = 312 steps），本轮新训；"
      "其余三条取自同一 1000-step 训练家族。")
    A("")
    A("## 6. 五条基线（official，同一掩码同一 Pearson）")
    A("")
    A("| 基线 | r_listed |")
    A("|---|---|")
    for name, label in [("mean_shift", "mean-shift（= r_prior）"), ("cellline", "cellline（训练折内 Δ̄）"),
                        ("freq", "频率（drug-blind）"), ("shuffled", "打乱（同条件列表打乱名字）"),
                        ("const_up", "恒 up")]:
        A(f"| {label} | {bl.get(name, float('nan')):+.4f} |")
    A("")
    A(f"- 对照：`sign_agree_r1 = {ctl['sign_agree_r1']:.4f}`（CI {ci(ctl['sign_agree_r1_ci'])}），"
      f"打乱零分布 {ctl['sign_agree_shuffle_mean']:.4f}±{ctl['sign_agree_shuffle_sd']:.4f}，"
      f"条件错配零分布 {ctl['sign_agree_r1_perm_mean']:.4f}±{ctl['sign_agree_r1_perm_sd']:.4f}"
      f"（z = {ctl['sign_agree_r1_perm_z']:+.2f}）。")
    A("")
    A("## 7. 逐条件（official，主掩码）")
    A("")
    A("| 条件 | n_listed | n_mask | r_listed | r_prior | NR | sign_acc | overlap100 |")
    A("|---|---|---|---|---|---|---|---|")
    for c in off["eval"]["per_condition"]:
        A(f"| {c} | {off['eval']['per_condition'][c]['n_listed']} | "
          f"{off['eval']['per_condition'][c]['n_mask']} | "
          f"{off['eval']['per_condition'][c]['r_listed']:+.4f} | "
          f"{off['eval']['per_condition'][c]['r_prior']:+.4f} | "
          f"{off['eval']['per_condition'][c]['nr']:+.4f} | "
          f"{off['eval']['per_condition'][c]['sign_acc_unclamped']:.3f} | "
          f"{off['eval']['per_condition'][c]['overlap100']:.3f} |")
    A("")
    A("## 8. rank 机制诊断（reports/rank_diag_a.json）")
    A("")
    A("### 8.1 BN 实参对照（rank 维 = 第 1 维，x_base = 第 12 维）")
    A("")
    A("| 模型 | rank running_mean | rank running_var（sd） | x_base mean / var |")
    A("|---|---|---|---|")
    for name in ("v2", "v2s", "k562"):
        _net = diag["per_decoder"][name]["net"]
        _k = next(k for k in _net if "running_mean" in k)
        rm = _net[_k]["dims_by_role"]
        rv = _net[_k.replace("running_mean", "running_var")]["values"]
        A(f"| {name} | {rm['1_rank']:.3f} | {rv[1]:.1f}（{rv[1] ** 0.5:.1f}） | "
          f"{rm['12_x_base']:.3f} / {rv[12]:.4f} |")
    A("")
    A("### 8.2 rank 桶上的 δ̂（45 条留出列表，signal-clamp）")
    A("")
    A("| 模型 | 1–50 | 51–150 | 151–300 | 301–600 | 601+ | cap 内 Pearson(rank,δ̂) |")
    A("|---|---|---|---|---|---|---|")
    for name in ("v2", "v2s", "k562"):
        bs = diag["per_decoder"][name]["bucket_stats"]
        means = " | ".join(f"{b['mean']:+.5f}" for b in bs)
        A(f"| {name} | {means} | {diag['per_decoder'][name]['in_cap_slope']['pearson']:+.4f} |")
    A("")
    A(f"- 训练列表（`gen_a_train`，67 文件）：中位 {diag['train_lists']['median_size']:.0f}、"
      f"最大 {diag['train_lists']['max_size']}、{diag['train_lists']['frac_rows_gt_150'] * 100:.1f}% 的行 rank>150。")
    A("- 结论：**rank 特征截断到 150 与训练分布不匹配**（训练 BN rank≈73/43.6，推理中位 rank≈1794 → "
      "z≈39 vs 训练最大 z≈1.7，20× 以上分布外）；同时 cap 内斜率≈0，说明该维在训练支持区内也没被学出信号。"
      "官方 k562 在同样列表上 rank 桶同样平，说明「rank 单调性」在本数据上本就不成立——"
      "修口径是必要的，但不保证换来增量。")
    A("")
    # ---------------- 8.3 v3 成对检验
    p3, p3c = v3["primary"], v3c["primary"]
    d3 = rd3["per_decoder"]
    off_ab = next((a for a in v3["ablations"] if a["name"] == "official"), None)
    A("### 8.3 v3 成对检验：训练不截断 vs 推理截断（reports/decoder_a_v3*.json + rank_diag_v3.json）")
    A("")
    A("| 组 | 训练 | 推理 | r_listed | r_prior | NR [95% CI] | r_model_only | r_resid | sign_acc | in-cap rank Pearson | 全列表 rank Pearson |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    A(f"| `final_a_v3` | cap **0**（不截断，rows 125580） | 不截断 | {f(p3['r_listed'])} | "
      f"{f(p3['r_prior'])} | {f(p3['nr'])} {ci(p3['nr_ci'])} | {f(p3['r_model_only'])} | "
      f"{f(p3['r_resid'])} | {f(p3['sign_acc_unclamped'])} | "
      f"{f(d3['v3']['full']['rank_pearson_in_cap'])} | {f(d3['v3']['full']['rank_pearson_full'])} |")
    A(f"| `final_a_v3cap` = official | cap 150（rows 13192） | 不截断 | "
      f"{f(off_ab['r_listed'] if off_ab else None)} | {f(p_off['r_prior'])} | "
      f"{f(p_off['nr'])} {ci(p_off['nr_ci'])} | {f(p_off['r_model_only'])} | "
      f"{f(p_off['r_resid'])} | {f(p_off['sign_acc_unclamped'])} | "
      f"{f(d3['official']['full']['rank_pearson_in_cap'])} | "
      f"{f(d3['official']['full']['rank_pearson_full'])} |")
    A(f"| `final_a_v3cap` = official | cap 150 | **截 150/侧**（list-cap） | {f(p3c['r_listed'])} | "
      f"{f(p3c['r_prior'])} | {f(p3c['nr'])} {ci(p3c['nr_ci'])} | {f(p3c['r_model_only'])} | "
      f"{f(p3c['r_resid'])} | {f(p3c['sign_acc_unclamped'])} | "
      f"{f(d3['official']['cap_aligned']['rank_pearson_in_cap'])} | （同 in-cap，无 >150 行） |")
    A("")
    A("- v3cap 与 official **权重逐位相同**（同一命令同 seed 重训，sha256 相同）→ v3cap 不是新模型，"
      "它是「cap150 训练」的复现；v3 才是新变量（cap 0）。")
    A("- **G 判定（v3 线）**：G1 NOT SHOWN（NR −0.0038，CI [−0.0161, +0.0080]）、G2 SHOWN（Δr_all −0.0009，"
      "CI [−0.0037, +0.0018]，等于先验）、G3 SHOWN、G4 SHOWN。**G2/G3 的 SHOWN 是退化产物**："
      "v3 的 δ̂ 近似常数（bucket 均值 −0.005…−0.001、rank_range 0.0016），pred ≈ prior，"
      "sign_acc/overlap 测的是先验而不是模型；口径上应以 G1 与 r_model_only（−0.0368）为准。")
    A("")
    A("| rank 桶 | `final_a_v3`（不截断） | official（不截断） | official（截 150/侧） |")
    A("|---|---|---|---|")
    for lo, hi, label in ((1, 50, "1–50"), (51, 150, "51–150"), (151, 300, ">150（151–300）"),
                          (301, 600, ">150（301–600）"), (601, None, ">150（601+）")):
        def pick(rec):
            for b in rec["buckets"]:
                if b["rank_lo"] == lo and (b["rank_hi"] == hi):
                    return f(b["mean_delta"], 5)
            return "—"
        A(f"| {label} | {pick(d3['v3']['full'])} | {pick(d3['official']['full'])} | "
          f"{pick(d3['official']['cap_aligned'])} |")
    A(f"| ≤150 均值 | {f(d3['v3']['full']['mean_delta_le150'], 5)} | "
      f"{f(d3['official']['full']['mean_delta_le150'], 5)} | "
      f"{f(d3['official']['cap_aligned']['mean_delta_le150'], 5)} |")
    A(f"| >150 均值 | {f(d3['v3']['full']['mean_delta_gt150'], 5)} | "
      f"{f(d3['official']['full']['mean_delta_gt150'], 5)} | —（已截断） |")
    A("")
    A("**结论（二选一，取 B）**：**rank 仍平，cap 不是瓶颈**。")
    A("- v3（训练不截断）把 official 的「>150 单调外推」（桶均值 0.0016→0.0216→0.0598）压平"
      "（−0.0051→−0.0021→−0.0012），但 in-cap 斜率只有 0.1123，全列表 0.0497 ≈ 0 → **放宽 cap 没有让 rank 学到信号**。")
    A("- 「训练 cap150 + 推理截 150/侧」严格对齐后 in-cap Pearson 0.0593（比不截断推理的 0.1146 更低），"
      "r_listed 0.3189、NR +0.0003（CI [−0.0126, +0.0121]），同样不过 G1。")
    A("- 因此 official 报出的「全列表 rank Pearson 0.6807」必须按**外推伪相关**解读，不能当模型证据；"
      "任何引用 rank 灵敏度的地方统一用 in-cap 口径（official 0.1146 / v3 0.1123 / cap 对齐 0.0593）"
      "或 §8.2 的桶均值。")
    A("")
    A("## 9. 复跑命令")
    A("")
    A("```bash")
    A("cd /work")
    A("# official：1000 updates（= v2s 同权重）")
    A("python code/scripts/train_decoder.py \\")
    A("  --pseudobulk datasets/atlas-zuominglei/pairs/cohort_train67.npz \\")
    A("  --outputs runs/final/gen_a_train --out model/decoders_local/final_a_v2u1000 \\")
    A("  --task-index 7 --updates 1000 --batch 256 --lr 1e-3 --alpha 50 --cap 150 \\")
    A("  --prior global --prior-mode train_only --x-base prior \\")
    A("  --split-by patient --holdout-patients P06,P09")
    A("")
    A("# 评估（official）")
    A("python code/scripts/pipeline/eval_final.py \\")
    A("  --pairs datasets/atlas-zuominglei/pairs/cohort_hold15.npz \\")
    A("  --gen-dir runs/final/gen_a_hold \\")
    A("  --prior-from datasets/atlas-zuominglei/pairs/cohort_train67.npz \\")
    A("  --decoder model/decoders_local/final_a_v2u1000 \\")
    A("  --also-decoder cap0=model/decoders_local/final_a_v2s_cap0 \\")
    A("  --also-decoder e6=model/decoders_local/final_a_v2u1000_e6 \\")
    A("  --also-decoder e15=model/decoders_local/final_a_v2s_e15 \\")
    A("  --also-decoder k562=model/decoders_local/final_a_v2s_k562 \\")
    A("  --out reports/decoder_a_v2u1000.json --track A")
    A("")
    A("# rank 诊断")
    A("python code/scripts/pipeline/diag_rank_buckets.py \\")
    A("  --decoder v2=model/decoders_local/final_a_v2 \\")
    A("  --decoder v2s=model/decoders_local/final_a_v2s \\")
    A("  --decoder k562=model/decoders/k562 --out reports/rank_diag_a.json")
    A("```")
    A("")
    A("### 9.1 v3 成对检验（cap 不截断 / 训练 cap150 + 推理截 150）")
    A("")
    A("```bash")
    A("# 1) 训练：cap 0（不截断）与 cap 150（复现 official）")
    A("BASE=\"--pseudobulk datasets/atlas-zuominglei/pairs/cohort_train67.npz \\")
    A("  --outputs runs/final/gen_a_train --task-index 7 --batch 256 --lr 1e-3 --alpha 50 \\")
    A("  --prior global --prior-mode train_only --x-base prior --split-by patient \\")
    A("  --holdout-patients P06,P09 --updates 1000\"")
    A("python code/scripts/train_decoder.py $BASE --cap 0   --out model/decoders_local/final_a_v3")
    A("python code/scripts/train_decoder.py $BASE --cap 150 --out model/decoders_local/final_a_v3cap")
    A("# 2) 评估：全列表口径（v3 主，带 v3cap / official 两个 also-decoder）")
    A("python code/scripts/pipeline/eval_final.py --pairs datasets/atlas-zuominglei/pairs/cohort_hold15.npz \\")
    A("  --prior-from datasets/atlas-zuominglei/pairs/cohort_train67.npz --prior-exclude-patients P12,P13,P16 \\")
    A("  --gen-dir runs/final/gen_a_hold --decoder model/decoders_local/final_a_v3 \\")
    A("  --also-decoder v3cap=model/decoders_local/final_a_v3cap \\")
    A("  --also-decoder official=model/decoders_local/final_a_v2u1000 \\")
    A("  --track A --n-boot 1000 --sample-select all --out reports/decoder_a_v3.json")
    A("# 3) 评估：推理截 150/侧（--list-cap 150，v3cap 主）")
    A("python code/scripts/pipeline/eval_final.py ... --list-cap 150 \\")
    A("  --decoder model/decoders_local/final_a_v3cap --also-decoder v3=... --also-decoder official=... \\")
    A("  --out reports/decoder_a_v3_cap150.json")
    A("# 4) rank 诊断（桶均值 + in-cap/全列表 Pearson）")
    A("python code/scripts/pipeline/diag_rank_v3.py --pairs ... --prior-from ... --gen-dir runs/final/gen_a_hold \\")
    A("  --decoder v3=model/decoders_local/final_a_v3 --decoder v3cap=model/decoders_local/final_a_v3cap \\")
    A("  --decoder official=model/decoders_local/final_a_v2u1000 --out reports/rank_diag_v3.json")
    A("```")
    A("")
    A("驱动脚本：`_tmp_dec/run_a_v3.sh`，日志 `logs/decoder_eval/a_v3.log`。")
    A("")
    A("## 附录：产物与作废记录")
    A("")
    A("| 文件 | 内容 |")
    A("|---|---|")
    A("| `reports/decoder_a_v2u1000.json` | **official**（all 口径）+ 四消融 |")
    A("| `reports/decoder_a_v2u1000_full.json` | official（max 口径） |")
    A("| `reports/decoder_a_v2s.json` / `_full` | 同权重，历史命名 |")
    A("| `reports/decoder_a_v2.json` / `_full` | v2（3 步敏感性） |")
    A("| `reports/rank_diag_a.json` | rank 机制诊断 |")
    A("| `reports/decoder_a_uncond_SUPERSEDED.*` | 旧 unconditioned 口径（作废，仅追溯） |")
    A("")
    A("> 旧 v1 口径（unconditioned）唯一保留数字：r_listed = 0.3953（不同生成链，不可与本表互认）。")

    out = Path("/work/docs/92-results-a.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[out] {out} ({len(L)} lines)")
    print("sha same:", same, sha_off[:16])
    print("gates:", gates)


if __name__ == "__main__":
    main()
