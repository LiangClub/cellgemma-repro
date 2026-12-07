"""Split-conformal 校准：给每个基因的 delta 预测配一个经验覆盖率达标的区间。

背景
----
``vectors_*.npz`` 里每个扰动条件都有 ``pred_delta``（decoder 预测）与
``true_delta``（pseudobulk 实测）。对「预测值 ± q」这种对称区间，可以用
split-conformal 在**留出条件**上校准宽度：

1. 把条件分成 calibration / test 两部分（本脚本支持留一条件 LOO 与 K 折）；
2. 在 calibration 上算逐基因绝对残差 ``R = |true - pred|``；
3. 取有限样本修正后的分位数

       k = ceil((n_cal + 1) * (1 - alpha))
       q_g = R_(k),g          （k > n_cal 时 q_g = +inf）

4. 测试条件 i 的区间为 ``[pred_i,g - q_g, pred_i,g + q_g]``，
   覆盖率 = ``mean_{i,g} 1{|true_i,g - pred_i,g| <= q_g}``。

在条件可交换的假设下，该区间满足边际覆盖 ``>= 1 - alpha``（有限样本下
略保守）。Mondrian 变体按细胞类型（``strata``）分别校准，使每个亚组各自
接近名义覆盖率；没有 strata 时退化为全局校准。

输入
----
* ``--run DIR``：目录下所有 ``vectors_*.npz``，堆成 ``(n_conditions, n_genes)``
  的 pred / true 矩阵（这是 Norman run 的现成格式）；
* ``--npz FILE``：单个 npz，含二维 ``pred``/``true``（或 ``pred_delta``/
  ``true_delta``），可选一维 ``strata``（每个条件一个组标签）。

输出
----
JSON：指定 alpha 下的 pooled / per-gene 覆盖率、平均与中位区间宽度、逐 alpha
的「覆盖率-宽度曲线」；``--csv`` 另写逐基因明细。Mondrian 时额外给出每组
覆盖率与宽度。

用法
----
    python code/scripts/pipeline/conformal_calibrate.py \
        --run projects/reproduction/runs/20261203-1630-paper-norman \
        --alpha 0.1 --split loo --out /work/_mc/out/conformal.json
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

# 允许 `python code/scripts/pipeline/conformal_calibrate.py` 直接运行
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

__all__ = [
    "conformal_quantile",
    "loo_folds",
    "kfold_folds",
    "conformal_intervals",
    "summarise",
    "coverage_width_curve",
    "load_run",
    "load_npz",
    "main",
]


# --------------------------------------------------------------------- 分位数
def conformal_rank(n_cal: int, alpha: float) -> int:
    """有限样本修正后的分位序号（1-based）；返回 > n_cal 表示不可行。"""
    if not 0 < alpha < 1:
        raise ValueError("alpha 必须在 (0,1)")
    return int(np.ceil((n_cal + 1) * (1.0 - alpha)))


def conformal_quantile(residuals: np.ndarray, alpha: float) -> np.ndarray:
    """逐列（基因）的 conformal 分位数。

    ``residuals`` 形状 ``(n_cal, G)``；返回 ``(G,)``。当
    ``ceil((n+1)(1-alpha)) > n`` 时返回 ``+inf``（该 alpha 在有限样本下不可行，
    区间退化为「无限宽、覆盖率 1」）。
    """
    r = np.asarray(residuals, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError("residuals 必须是二维 (n_cal, n_genes)")
    n = r.shape[0]
    k = conformal_rank(n, alpha)
    if k > n:
        return np.full(r.shape[1], np.inf, dtype=np.float64)
    return np.sort(r, axis=0)[k - 1]


# --------------------------------------------------------------------- 切分
def loo_folds(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """留一条件：每个条件单独作 test，其余作 calibration。"""
    all_idx = np.arange(n)
    return [(np.delete(all_idx, i), np.array([i])) for i in range(n)]


def kfold_folds(n: int, n_splits: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    if not 2 <= n_splits <= n:
        raise ValueError(f"n_splits 必须在 [2, {n}]，收到 {n_splits}")
    order = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(order, n_splits)
    folds = []
    for part in parts:
        cal = np.setdiff1d(order, part)
        folds.append((cal, np.sort(part)))
    return folds


# --------------------------------------------------------------------- 校准
def _q_per_stratum(resid: np.ndarray, alpha: float, strata: np.ndarray, n_strata: int) -> np.ndarray:
    """返回 (n_strata, G) 的逐组 q；组内样本不足 2 时退回全局 q。"""
    global_q = conformal_quantile(resid, alpha)
    out = np.empty((n_strata, resid.shape[1]), dtype=np.float64)
    for s in range(n_strata):
        rows = resid[strata == s]
        out[s] = conformal_quantile(rows, alpha) if rows.shape[0] >= 2 else global_q
    return out


def conformal_intervals(
    pred: np.ndarray,
    true: np.ndarray,
    alpha: float,
    folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
    strata: np.ndarray | None = None,
) -> dict:
    """在给定切分上做 split-conformal，返回覆盖率/宽度矩阵与逐折 q。

    返回 dict：
        covered  (N,G) bool
        widths   (N,G) float   区间宽度（2q）
        q_folds  list[ndarray] 每折的 q（无 strata 时 (G,)，有 strata 时 (S,G)）
        folds    实际使用的切分
    """
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    if pred.shape != true.shape or pred.ndim != 2:
        raise ValueError("pred / true 必须是同形状二维矩阵")
    n, g = pred.shape
    if folds is None:
        folds = loo_folds(n)

    if strata is not None:
        strata = np.asarray(strata).reshape(-1)
        if strata.size != n:
            raise ValueError("strata 长度必须等于条件数")
        _, strata = np.unique(strata, return_inverse=True)
        n_strata = int(strata.max()) + 1
    else:
        n_strata = 0

    covered = np.zeros((n, g), dtype=bool)
    widths = np.full((n, g), np.inf, dtype=np.float64)
    q_folds: list[np.ndarray] = []

    for cal, test in folds:
        resid = np.abs(true[cal] - pred[cal])
        if strata is None:
            q = conformal_quantile(resid, alpha)
            q_folds.append(q)
            covered[test] = np.abs(true[test] - pred[test]) <= q[None, :] + 1e-12
            widths[test] = 2.0 * q[None, :]
        else:
            q = _q_per_stratum(resid, alpha, strata[cal], n_strata)
            q_folds.append(q)
            q_test = q[strata[test]]
            covered[test] = np.abs(true[test] - pred[test]) <= q_test + 1e-12
            widths[test] = 2.0 * q_test

    return {"covered": covered, "widths": widths, "q_folds": q_folds, "folds": folds}


def summarise(result: dict, alpha: float, gene_names: list[str] | None = None) -> dict:
    """把覆盖率/宽度矩阵汇总成可写入 JSON 的指标。"""
    covered = result["covered"]
    widths = result["widths"]
    cov_g = covered.mean(axis=0)
    finite = np.isfinite(widths)
    n_inf = int((~finite).sum())
    mean_width = float(widths[finite].mean()) if finite.any() else float("inf")
    out = {
        "alpha": float(alpha),
        "nominal": float(1.0 - alpha),
        "n_conditions": int(covered.shape[0]),
        "n_genes": int(covered.shape[1]),
        "coverage_pooled": float(covered.mean()),
        "coverage_mean_per_gene": float(cov_g.mean()),
        "coverage_median_per_gene": float(np.median(cov_g)),
        "coverage_min_per_gene": float(cov_g.min()),
        "coverage_p10_per_gene": float(np.quantile(cov_g, 0.10)),
        "coverage_p90_per_gene": float(np.quantile(cov_g, 0.90)),
        "mean_width": mean_width,
        "median_width": float(np.median(widths[finite])) if finite.any() else float("inf"),
        "frac_infinite_width": float(n_inf / widths.size) if widths.size else 0.0,
        "gap_to_nominal": float(covered.mean() - (1.0 - alpha)),
    }
    if gene_names is not None:
        idx = np.argsort(cov_g)
        out["worst_genes"] = [
            {"gene": str(gene_names[i]), "coverage": float(cov_g[i])} for i in idx[:10]
        ]
        out["best_genes"] = [
            {"gene": str(gene_names[i]), "coverage": float(cov_g[i])} for i in idx[-10:][::-1]
        ]
    return out


def coverage_width_curve(
    pred: np.ndarray,
    true: np.ndarray,
    alphas: list[float],
    folds: list[tuple[np.ndarray, np.ndarray]],
    strata: np.ndarray | None = None,
) -> list[dict]:
    """逐 alpha 的覆盖率-宽度曲线。"""
    curve = []
    for alpha in alphas:
        res = conformal_intervals(pred, true, alpha, folds=folds, strata=strata)
        row = summarise(res, alpha)
        curve.append(
            {
                "alpha": row["alpha"],
                "nominal": row["nominal"],
                "coverage_pooled": row["coverage_pooled"],
                "coverage_mean_per_gene": row["coverage_mean_per_gene"],
                "mean_width": row["mean_width"],
                "frac_infinite_width": row["frac_infinite_width"],
            }
        )
    return curve


# --------------------------------------------------------------------- 读取
def _get_matrix(z, keys: tuple[str, ...], label: str) -> np.ndarray:
    for k in keys:
        if k in z:
            a = np.asarray(z[k], dtype=np.float64)
            if a.ndim == 1:
                a = a[None, :]
            if a.ndim == 2:
                return a
    raise KeyError(f"{label} 缺失，期望键之一 {keys}，实际 {list(z.files)}")


def load_npz(path: str | Path, pred_key: str = "pred", true_key: str = "true") -> dict:
    """单个 npz：二维 pred/true（也接受 pred_delta/true_delta），可选 strata。"""
    z = np.load(path, allow_pickle=True)
    pred = _get_matrix(z, (pred_key, "pred_delta", "pred"), "pred")
    true = _get_matrix(z, (true_key, "true_delta", "true"), "true")
    strata = np.asarray(z["strata"]).reshape(-1) if "strata" in z else None
    genes = [str(g) for g in z["genes"]] if "genes" in z else [f"G{i}" for i in range(pred.shape[1])]
    return {"pred": pred, "true": true, "strata": strata, "genes": genes}


def load_run(run_dir: str | Path, strata_key: str | None = None) -> dict:
    """堆叠目录下所有 ``vectors_*.npz``；strata_key 为每个文件里的标量标签。"""
    run = Path(run_dir)
    paths = sorted(glob.glob(str(run / "vectors_*.npz")))
    if not paths:
        raise FileNotFoundError(f"{run} 下没有 vectors_*.npz")
    preds, trues, genes = [], [], None
    labels = []
    counts: list[int] = []
    for p in paths:
        z = np.load(p, allow_pickle=True)
        preds.append(_get_matrix(z, ("pred_delta", "pred"), "pred"))
        trues.append(_get_matrix(z, ("true_delta", "true"), "true"))
        counts.append(preds[-1].shape[0])
        g = [str(x) for x in z["genes"]] if "genes" in z else None
        if genes is None:
            genes = g
        elif g is not None and g != genes:
            raise ValueError(f"基因表不一致: {p}")
        if strata_key:
            if strata_key not in z:
                raise KeyError(f"{p} 缺少 strata 键 {strata_key!r}")
            val = np.asarray(z[strata_key]).reshape(-1)
            if val.size != 1:
                raise ValueError(f"{p} 的 {strata_key} 不是标量标签（size={val.size}）")
            labels.append(str(val[0]))
    pred = np.concatenate(preds, axis=0)
    true = np.concatenate(trues, axis=0)
    if genes is None:
        genes = [f"G{i}" for i in range(pred.shape[1])]
    return {
        "pred": pred,
        "true": true,
        # 每个条件的组标签：同一 npz 内的所有条件共享该文件的标量标签
        "strata": np.repeat(np.array(labels), counts) if strata_key else None,
        "genes": genes,
        "files": [Path(p).name for p in paths],
    }


# --------------------------------------------------------------------- CLI
def _parse_alphas(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="split-conformal 逐基因区间校准（覆盖率/宽度）")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="含 vectors_*.npz 的 run 目录")
    src.add_argument("--npz", help="单个 npz（二维 pred/true）")
    ap.add_argument("--alpha", type=float, default=0.1, help="目标误覆盖率（默认 0.1 → 90%% 覆盖）")
    ap.add_argument("--alphas", default="0.5,0.3,0.2,0.1,0.05", help="曲线用的 alpha 列表")
    ap.add_argument("--split", default="loo", choices=["loo", "kfold"])
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strata-key", default=None,
                    help="Mondrian：每个 vectors npz 里的标量组标签（如 cell_type）")
    ap.add_argument("--pred-key", default="pred")
    ap.add_argument("--true-key", default="true")
    ap.add_argument("--out", default=None, help="输出 JSON 路径")
    ap.add_argument("--csv", default=None, help="可选：逐基因 coverage/width 明细 CSV")
    args = ap.parse_args(argv)

    data = (
        load_run(args.run, strata_key=args.strata_key)
        if args.run
        else load_npz(args.npz, pred_key=args.pred_key, true_key=args.true_key)
    )
    pred, true, genes = data["pred"], data["true"], data["genes"]
    strata = data["strata"]
    n = pred.shape[0]
    folds = loo_folds(n) if args.split == "loo" else kfold_folds(n, args.n_splits, args.seed)

    res = conformal_intervals(pred, true, args.alpha, folds=folds, strata=strata)
    summary = summarise(res, args.alpha, genes)

    curve = coverage_width_curve(pred, true, _parse_alphas(args.alphas), folds, strata=strata)

    # 附带另一套切分（LOO <-> KFold）的对照，避免只报一种口径
    if args.split == "loo":
        alt_folds = kfold_folds(n, min(args.n_splits, n), args.seed)
        alt_name = f"kfold{min(args.n_splits, n)}"
    else:
        alt_folds = loo_folds(n)
        alt_name = "loo"
    alt = summarise(conformal_intervals(pred, true, args.alpha, folds=alt_folds, strata=strata),
                    args.alpha)

    out = {
        "source": str(args.run or args.npz),
        "split": args.split,
        "alpha": args.alpha,
        "n_conditions": int(n),
        "n_genes": int(pred.shape[1]),
        "strata": None if strata is None else {
            "key": args.strata_key,
            "groups": sorted({str(s) for s in strata}),
            "n_groups": int(len(set(strata.tolist()))),
        },
        "summary": summary,
        "curve": curve,
        "alt_split": {"name": alt_name, "summary": alt},
    }

    if strata is not None and args.split == "loo":
        per_group = {}
        for s in sorted({str(x) for x in strata}):
            rows = np.array([str(x) == s for x in strata])
            per_group[s] = {
                "n_conditions": int(rows.sum()),
                "coverage_pooled": float(res["covered"][rows].mean()),
                "mean_width": float(np.nanmean(res["widths"][rows])),
            }
        out["strata"]["per_group"] = per_group

    print(f"\n== split-conformal ({args.split}, alpha={args.alpha}, nominal={1 - args.alpha:.2f}) ==")
    print(f"conditions={n}  genes={pred.shape[1]}")
    print(f"coverage: pooled={summary['coverage_pooled']:.4f}  "
          f"mean/gene={summary['coverage_mean_per_gene']:.4f}  "
          f"min/gene={summary['coverage_min_per_gene']:.4f}  "
          f"gap={summary['gap_to_nominal']:+.4f}")
    print(f"width: mean={summary['mean_width']:.4f}  median={summary['median_width']:.4f}  "
          f"inf_frac={summary['frac_infinite_width']:.3f}")
    print(f"\n{'alpha':>6s} {'nominal':>8s} {'cov_pooled':>11s} {'cov_mean':>9s} {'width':>9s}")
    for row in curve:
        print(f"{row['alpha']:6.3f} {row['nominal']:8.2f} {row['coverage_pooled']:11.4f} "
              f"{row['coverage_mean_per_gene']:9.4f} {row['mean_width']:9.4f}")

    if args.out:
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n写出 {outp}")

    if args.csv:
        csvp = Path(args.csv)
        csvp.parent.mkdir(parents=True, exist_ok=True)
        cov_g = res["covered"].mean(axis=0)
        width_g = np.nanmean(res["widths"], axis=0)
        with open(csvp, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["gene", "coverage", "mean_width"])
            for g, c, wd in zip(genes, cov_g, width_g):
                w.writerow([g, f"{c:.6f}", f"{wd:.6f}"])
        print(f"写出 {csvp}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
