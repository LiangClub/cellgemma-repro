"""CellGemma 评测内核：指标实现（不依赖 torch，纯 numpy/scipy）。

设计原则
--------
1. 所有指标都以「扰动效应向量」delta = mean(pert) - mean(ctrl) 为一等公民，
   与论文 cell-eval 的定义保持一致（Pearson Δ 就是 delta 空间的相关）。
2. 每个指标都返回标量，便于按 setting 聚合；聚合用 normalized_recovery。
3. 不做静默兜底：输入维度不一致、常量向量等直接抛异常，避免"看起来跑通了"。

术语
----
pred_delta : 预测的扰动效应 (G,)
true_delta : 真实的扰动效应 (G,)
ctrl_mean  : 对照组均值表达 (G,)，用于 R2 / direction 等需要绝对尺度的场景
"""

from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = [
    "delta_vector",
    "pearson_delta",
    "deg_r2",
    "overlap_at_n",
    "recall_sig",
    "de_spearman",
    "direction_match",
    "pr_auc",
    "roc_auc",
    "call_deg_wilcoxon",
    "normalized_recovery",
    "benchmark_score",
    "bootstrap_ci",
    "paired_bootstrap_diff",
    "summarize_setting",
]


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
def delta_vector(pert_mean: np.ndarray, ctrl_mean: np.ndarray) -> np.ndarray:
    """扰动效应向量 delta = pert_mean - ctrl_mean。"""
    pert_mean = np.asarray(pert_mean, dtype=np.float64)
    ctrl_mean = np.asarray(ctrl_mean, dtype=np.float64)
    if pert_mean.shape != ctrl_mean.shape:
        raise ValueError(f"shape mismatch: {pert_mean.shape} vs {ctrl_mean.shape}")
    return pert_mean - ctrl_mean


def _check_pair(a, b, name="metric"):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"{name}: shape mismatch {a.shape} vs {b.shape}")
    if a.ndim != 1:
        raise ValueError(f"{name}: expected 1-D vectors, got {a.ndim}-D")
    if np.allclose(a, a[0]) or np.allclose(b, b[0]):
        raise ValueError(f"{name}: constant vector, correlation undefined")
    return a, b


# --------------------------------------------------------------------------
# 主指标族（对应论文 Table A.9 / A.10）
# --------------------------------------------------------------------------
def pearson_delta(pred_delta: np.ndarray, true_delta: np.ndarray) -> float:
    """Pearson Δ：预测效应与真实效应在全基因组上的相关。

    论文的主指标。越接近"复孔一致性上界"越好。
    """
    p, t = _check_pair(pred_delta, true_delta, "pearson_delta")
    return float(np.corrcoef(p, t)[0, 1])


def deg_r2(pred_delta: np.ndarray, true_delta: np.ndarray, k: int = 20) -> float:
    """DEG R²@k：在真实 |delta| 最大的 k 个基因上算决定系数。

    注意：可以为负（预测比"取该子集均值"还差），这本身是有效信号。
    """
    p, t = _check_pair(pred_delta, true_delta, "deg_r2")
    if k <= 1 or k > len(t):
        raise ValueError(f"k={k} out of range for G={len(t)}")
    idx = np.argsort(-np.abs(t))[:k]
    tt, pp = t[idx], p[idx]
    ss_res = float(np.sum((tt - pp) ** 2))
    ss_tot = float(np.sum((tt - tt.mean()) ** 2))
    if ss_tot == 0:
        raise ValueError("deg_r2: zero variance in selected genes")
    return 1.0 - ss_res / ss_tot


def _significant_mask(true_delta: np.ndarray, mask: np.ndarray | None, frac: float) -> np.ndarray:
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != true_delta.shape:
            raise ValueError("significance mask shape mismatch")
        return m
    k = max(1, int(round(frac * len(true_delta))))
    m = np.zeros_like(true_delta, dtype=bool)
    m[np.argsort(-np.abs(true_delta))[:k]] = True
    return m


def overlap_at_n(
    pred_delta: np.ndarray,
    true_sig_mask: np.ndarray,
    n: int,
) -> float:
    """Overlap@N：预测 top-N 与真实显著基因集的 Jaccard。

    true_sig_mask 必须是真实的显著性掩码（应来自 Wilcoxon FDR<0.05），
    不能用 |delta| 排序代替，否则会高估。
    """
    p = np.asarray(pred_delta, dtype=np.float64)
    m = np.asarray(true_sig_mask, dtype=bool)
    if p.shape != m.shape:
        raise ValueError("overlap_at_n: shape mismatch")
    if n <= 0 or n > len(p):
        raise ValueError(f"n={n} out of range")
    pred_idx = set(np.argsort(-np.abs(p))[:n].tolist())
    true_idx = set(np.flatnonzero(m).tolist())
    if not true_idx:
        raise ValueError("overlap_at_n: empty ground-truth significant set")
    inter = len(pred_idx & true_idx)
    union = len(pred_idx | true_idx)
    return inter / union if union else 0.0


def recall_sig(pred_sig_mask: np.ndarray, true_sig_mask: np.ndarray) -> float:
    """Recall_sig = |pred_sig ∩ true_sig| / |true_sig|。"""
    p = np.asarray(pred_sig_mask, dtype=bool)
    t = np.asarray(true_sig_mask, dtype=bool)
    if p.shape != t.shape:
        raise ValueError("recall_sig: shape mismatch")
    denom = int(t.sum())
    if denom == 0:
        raise ValueError("recall_sig: empty ground-truth significant set")
    return float((p & t).sum() / denom)


def de_spearman(
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
    sig_mask: np.ndarray | None = None,
    frac: float = 0.05,
) -> float:
    """DE Spearman LFC：在显著 DEG 上的秩相关（方向+次序的一致性）。"""
    p, t = _check_pair(pred_delta, true_delta, "de_spearman")
    m = _significant_mask(t, sig_mask, frac)
    if m.sum() < 3:
        raise ValueError("de_spearman: fewer than 3 significant genes")
    rho, _ = stats.spearmanr(p[m], t[m])
    return float(rho)


def direction_match(
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
    sig_mask: np.ndarray | None = None,
    frac: float = 0.05,
) -> float:
    """Directional match：显著 DEG 中预测符号与真实符号一致的比例。"""
    p, t = _check_pair(pred_delta, true_delta, "direction_match")
    m = _significant_mask(t, sig_mask, frac)
    if m.sum() == 0:
        raise ValueError("direction_match: no significant genes")
    return float((np.sign(p[m]) == np.sign(t[m])).mean())


def pr_auc(pred_delta: np.ndarray, true_sig_mask: np.ndarray) -> float:
    """DEG 排序 PR-AUC：以真实显著性为标签、|pred_delta| 为打分。"""
    from sklearn.metrics import average_precision_score  # 延迟导入，可选依赖

    m = np.asarray(true_sig_mask, dtype=bool)
    if m.sum() == 0:
        raise ValueError("pr_auc: empty ground-truth significant set")
    return float(average_precision_score(m, np.abs(pred_delta)))


def roc_auc(pred_delta: np.ndarray, true_sig_mask: np.ndarray) -> float:
    """DEG 排序 ROC-AUC：0.5 为随机。"""
    from sklearn.metrics import roc_auc_score

    m = np.asarray(true_sig_mask, dtype=bool)
    if m.sum() == 0 or m.sum() == len(m):
        raise ValueError("roc_auc: degenerate label set")
    return float(roc_auc_score(m, np.abs(pred_delta)))


def call_deg_wilcoxon(
    ctrl_cells: np.ndarray,
    pert_cells: np.ndarray,
    fdr: float = 0.05,
    min_cells: int = 5,
) -> np.ndarray:
    """Wilcoxon 秩和检验 + BH 校正，返回显著基因布尔掩码。

    ctrl_cells / pert_cells : (N, G) 单细胞表达矩阵（已 log1p 归一）。
    单细胞数据才有意义；bulk 数据请改用其它检验或直接传掩码。
    """
    ctrl_cells = np.asarray(ctrl_cells, dtype=np.float64)
    pert_cells = np.asarray(pert_cells, dtype=np.float64)
    if ctrl_cells.ndim != 2 or pert_cells.ndim != 2:
        raise ValueError("expected 2-D (cells x genes) matrices")
    if ctrl_cells.shape[1] != pert_cells.shape[1]:
        raise ValueError("gene dimension mismatch")
    if ctrl_cells.shape[0] < min_cells or pert_cells.shape[0] < min_cells:
        raise ValueError(f"need >= {min_cells} cells per condition")

    n_genes = ctrl_cells.shape[1]
    pvals = np.ones(n_genes, dtype=np.float64)
    for g in range(n_genes):
        a, b = ctrl_cells[:, g], pert_cells[:, g]
        if np.allclose(a, b):
            continue
        try:
            _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        except ValueError:
            continue
        pvals[g] = p

    order = np.argsort(pvals)
    ranked = pvals[order]
    m = len(pvals)
    q = ranked * m / (np.arange(1, m + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    sig = np.zeros(n_genes, dtype=bool)
    sig[order[q <= fdr]] = True
    return sig


# --------------------------------------------------------------------------
# 聚合：Normalized Recovery / Benchmark Score
# --------------------------------------------------------------------------
def normalized_recovery(
    v: float | np.ndarray,
    v_ctrl: float | np.ndarray,
    v_upper: float | np.ndarray,
    lower_is_better: bool = False,
) -> np.ndarray:
    """把原始指标线性缩放到 [0,1]：0=对照组水平，1=复孔一致性上界。

    v        : 方法得分
    v_ctrl   : 未扰动对照基线的得分（"不预测任何变化"）
    v_upper  : 经验复孔上界（split-half replicate agreement）
    lower_is_better : MMD / Wasserstein 这类越小越好的指标置 True
    """
    v = np.asarray(v, dtype=np.float64)
    v_ctrl = np.asarray(v_ctrl, dtype=np.float64)
    v_upper = np.asarray(v_upper, dtype=np.float64)
    v, v_ctrl, v_upper = np.broadcast_arrays(v, v_ctrl, v_upper)
    if np.any(np.isclose(v_upper, v_ctrl)):
        raise ValueError("normalized_recovery: v_upper == v_ctrl（该 setting 无可恢复信号）")
    sign = -1.0 if lower_is_better else 1.0
    return (sign * (v - v_ctrl)) / (sign * (v_upper - v_ctrl))


def benchmark_score(values: np.ndarray, n_settings_total: int) -> float:
    """Benchmark Score：跨全部 setting 的平均，缺失 setting 记 0（惩罚覆盖不足）。"""
    v = np.asarray(values, dtype=np.float64)
    if n_settings_total <= 0:
        raise ValueError("n_settings_total must be positive")
    if len(v) > n_settings_total:
        raise ValueError("more values than settings")
    return float(np.sum(v) / n_settings_total)


# --------------------------------------------------------------------------
# 统计：bootstrap
# --------------------------------------------------------------------------
def bootstrap_ci(
    values: np.ndarray,
    stat=np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """对「扰动单位」重采样，返回 (point, lo, hi)。

    重采样单位必须是扰动（而非细胞），否则置信区间会被人为压窄。
    """
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or len(v) < 2:
        raise ValueError("bootstrap_ci: need >= 2 values")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boot = np.array([stat(v[i]) for i in idx])
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(stat(v)), float(lo), float(hi)


def paired_bootstrap_diff(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """配对 bootstrap：mean(a - b) 及其置信区间。

    区间不跨 0 才算"稳定胜出"。这是判断"是否真的打赢 mean-shift"的正确姿势。
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired_bootstrap_diff: shape mismatch")
    return bootstrap_ci(a - b, stat=np.mean, n_boot=n_boot, alpha=alpha, seed=seed)


# --------------------------------------------------------------------------
# 便捷封装
# --------------------------------------------------------------------------
def summarize_setting(
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
    ctrl_mean: np.ndarray | None = None,
    true_sig_mask: np.ndarray | None = None,
) -> dict:
    """一次算出一个 setting 的全套标量指标。"""
    out = {
        "pearson_delta": pearson_delta(pred_delta, true_delta),
        "deg_r2_at20": deg_r2(pred_delta, true_delta, 20),
        "deg_r2_at100": deg_r2(pred_delta, true_delta, min(100, len(true_delta) - 1)),
        "de_spearman": de_spearman(pred_delta, true_delta, true_sig_mask),
        "direction_match": direction_match(pred_delta, true_delta, true_sig_mask),
    }
    if true_sig_mask is not None:
        out["overlap_at100"] = overlap_at_n(pred_delta, true_sig_mask, min(100, len(pred_delta)))
    if ctrl_mean is not None:
        # 便于排查"预测直接复制了对照"这类退化
        out["pred_norm"] = float(np.linalg.norm(pred_delta))
        out["true_norm"] = float(np.linalg.norm(true_delta))
        out["magnitude_ratio"] = out["pred_norm"] / (out["true_norm"] + 1e-12)
    return out

# --------------------------------------------------------------------------
# 结论判定与配对统计（PASS / NOT SHOWN 只由脚本打印，不靠人写）
# --------------------------------------------------------------------------
def verdict(ci_low: float, ci_high: float, threshold: float = 0.0, rule: str = "ci_lower_gt") -> str:
    """把区间判据变成两个词。默认规则：95% CI 下界 > threshold 才算 PASS。"""
    if rule == "ci_lower_gt":
        return "PASS" if ci_low > threshold else "NOT SHOWN"
    if rule == "ci_excludes_zero":
        return "PASS" if (ci_low > 0.0 or ci_high < 0.0) else "NOT SHOWN"
    raise ValueError(f"未知规则 {rule!r}")


def paired_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """配对比较三件套：均值差 + 配对 t + Wilcoxon + Cohen's d（a - b）。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired_stats: 形状不一致")
    d = a - b
    out = {"n": int(d.size), "mean_diff": float(d.mean()) if d.size else float("nan")}
    if d.size < 3:
        out.update({"p_ttest": float("nan"), "p_wilcoxon": float("nan"), "cohens_d": float("nan")})
        return out
    from scipy import stats as st

    out["p_ttest"] = float(st.ttest_rel(a, b).pvalue)
    try:
        out["p_wilcoxon"] = float(st.wilcoxon(d).pvalue)
    except ValueError:
        out["p_wilcoxon"] = float("nan")
    sd = float(d.std(ddof=1))
    out["cohens_d"] = float(d.mean() / sd) if sd > 1e-12 else float("nan")
    out["wins"] = int((d > 0).sum())
    return out
