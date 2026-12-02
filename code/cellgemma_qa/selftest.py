"""合成数据自测：验证指标内核与输出契约检查是否真的能分辨好坏。

跑法（不需要模型权重、不需要 GPU、不需要真实数据）：
    python -m cellgemma_qa.selftest
    python harness/run_selftest.py

它会做两件事：
  A. 造一个"已知真值"的扰动数据集，分别喂给 good / mean_shift / bad 三种预测器，
     检查 Pearson Δ 排序正确、Normalized Recovery 落在预期区间、配对 bootstrap 能区分。
  B. 故意构造 4 类已知翻车输出（撞上限重复、尾部方向反转、靶基因缺失、采样不一致），
     检查 output_qa 能把它们全部抓出来。
"""

from __future__ import annotations

import sys

import numpy as np

from . import metrics as M
from . import output_qa as Q

G = 2000
N_PERT = 12
N_CELL = 6
SEED = 7


# --------------------------------------------------------------------------
# A. 合成数据 + 三种预测器
# --------------------------------------------------------------------------
def build_ground_truth(seed: int = SEED):
    """构造 ctrl_mean / true_delta，并返回 split-half 复孔上界。

    刻意做成「只有一部分基因真的响应」+「细胞系特异成分占 45%」，
    因为这两点正是 mean-shift 基线难打的根源（与论文的结论一致）。
    """
    rng = np.random.default_rng(seed)

    ctrl_mean = rng.lognormal(mean=1.0, sigma=0.8, size=G)

    shared = rng.normal(0, 1, size=(N_PERT, G))
    specific = rng.normal(0, 1, size=(N_PERT, N_CELL, G))
    active = rng.random(G) < 0.30

    true_delta = (0.55 * shared[:, None, :] + 0.45 * specific) * active[None, None, :]

    # split-half 复孔：同一真值加两次独立测量噪声（噪声只落在响应基因上）
    rep_noise = 0.30
    half_a = true_delta + rng.normal(0, rep_noise, size=true_delta.shape) * active
    half_b = true_delta + rng.normal(0, rep_noise, size=true_delta.shape) * active

    upper = np.array(
        [
            [M.pearson_delta(half_a[p, c], half_b[p, c]) for c in range(N_CELL)]
            for p in range(N_PERT)
        ]
    )
    return ctrl_mean, true_delta, shared, active, upper


def predict_good(true_delta, rng, active, noise=0.50):
    """"好模型"：抓对了响应基因集合，数值上有噪声。"""
    return true_delta + rng.normal(0, noise, size=true_delta.shape) * active


def predict_mean_shift(shared, active, rng, est_noise=0.50):
    """mean-shift 基线：只给共享效应，且该先验是从其它细胞系估出来的、并不完美。

    这一点很关键——如果让 mean-shift 直接拿到「真值里的共享分量」，
    它会强得不真实（NR≈0.9），完全复刻不了论文里 0.327 那种水平。
    """
    est = shared + rng.normal(0, est_noise, size=shared.shape)
    base = 0.55 * est[:, None, :] * active[None, None, :]
    return np.repeat(base, N_CELL, axis=1)


def predict_bad(true_delta, rng):
    return rng.normal(0, 1, size=true_delta.shape)


def run_metric_suite():
    rng = np.random.default_rng(SEED + 1)
    ctrl_mean, true_delta, shared, active, upper = build_ground_truth()

    preds = {
        "good": predict_good(true_delta, rng, active),
        "mean_shift": predict_mean_shift(shared, active, np.random.default_rng(SEED + 5)),
        "random": predict_bad(true_delta, rng),
    }

    rows = []
    for name, pred in preds.items():
        per_setting = []
        for p in range(N_PERT):
            for c in range(N_CELL):
                per_setting.append(M.pearson_delta(pred[p, c], true_delta[p, c]))
        per_setting = np.array(per_setting)

        # 约定：Pearson Δ 下「零位移预测」的得分定义为 0（cell-eval 的口径）
        v_ctrl = np.zeros_like(per_setting)
        v_upper = upper.reshape(-1)
        nr = M.normalized_recovery(per_setting, v_ctrl, v_upper)

        rows.append(
            {
                "method": name,
                "pearson_delta_mean": float(per_setting.mean()),
                "nr_mean": float(np.mean(nr)),
                "benchmark_score": M.benchmark_score(per_setting, n_settings_total=N_PERT * N_CELL),
            }
        )

    good = next(r for r in rows if r["method"] == "good")
    ms = next(r for r in rows if r["method"] == "mean_shift")
    rnd = next(r for r in rows if r["method"] == "random")

    # 断言 1：排序必须正确（good > mean_shift > random）
    assert good["pearson_delta_mean"] > ms["pearson_delta_mean"], "good 未打赢 mean_shift"
    assert ms["pearson_delta_mean"] > rnd["pearson_delta_mean"], "mean_shift 未打赢随机"

    # 断言 2：Normalized Recovery 应落在合理区间
    # 注：NR 可以 > 1（模型比 split-half 复孔上界还好），真实场景少见但合法，
    # 报告时应同时给出原始值与截断值，不能悄悄 clip。
    assert 0.2 < good["nr_mean"] < 1.05, f"good NR 异常: {good['nr_mean']:.3f}"
    assert 0.3 < ms["nr_mean"] < 0.95, f"mean_shift NR 异常: {ms['nr_mean']:.3f}"
    assert rnd["nr_mean"] < 0.2, f"random NR 偏高，指标可能失效: {rnd['nr_mean']:.3f}"

    # 断言 3：配对 bootstrap 能稳定区分 good 与 mean_shift
    good_ps = np.array(
        [M.pearson_delta(preds["good"][p, c], true_delta[p, c]) for p in range(N_PERT) for c in range(N_CELL)]
    )
    ms_ps = np.array(
        [M.pearson_delta(preds["mean_shift"][p, c], true_delta[p, c]) for p in range(N_PERT) for c in range(N_CELL)]
    )
    diff, lo, hi = M.paired_bootstrap_diff(good_ps, ms_ps)
    assert lo > 0, f"配对 bootstrap 区间跨 0: [{lo:.3f}, {hi:.3f}]"

    return rows, (diff, lo, hi)


def run_deg_suite():
    """验证 DEG 类指标在"只学会共享效应"的预测器上明显变差。"""
    rng = np.random.default_rng(SEED + 2)
    _, true_delta, shared, active, _ = build_ground_truth()
    p, c = 0, 0
    good = predict_good(true_delta, rng, active)[p, c]
    ms = predict_mean_shift(shared, active, np.random.default_rng(SEED + 6))[p, c]

    sig = np.zeros(G, dtype=bool)
    sig[np.argsort(-np.abs(true_delta[p, c]))[:100]] = True

    out = {}
    for name, pred in (("good", good), ("mean_shift", ms)):
        out[name] = {
            "deg_r2_at20": M.deg_r2(pred, true_delta[p, c], 20),
            "overlap_at100": M.overlap_at_n(pred, sig, 100),
            "de_spearman": M.de_spearman(pred, true_delta[p, c], sig),
            "direction_match": M.direction_match(pred, true_delta[p, c], sig),
        }
    assert out["good"]["deg_r2_at20"] > out["mean_shift"]["deg_r2_at20"]
    assert out["good"]["overlap_at100"] >= out["mean_shift"]["overlap_at100"]
    return out


# --------------------------------------------------------------------------
# B. 输出契约：故意制造 4 类翻车
# --------------------------------------------------------------------------
def make_vocab(n: int = 3000, seed: int = 11) -> set[str]:
    rng = np.random.default_rng(seed)
    letters = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    vocab = set()
    while len(vocab) < n:
        s = "".join(rng.choice(letters, size=int(rng.integers(3, 7))))
        vocab.add(s)
    return vocab


def synth_text(genes: list[str], signs: list[int]) -> str:
    return " ".join(f"{'+' if s > 0 else '-'}{g}" for g, s in zip(genes, signs))


def run_contract_suite():
    vocab = make_vocab()
    gene_pool = sorted(vocab)
    rng = np.random.default_rng(SEED + 3)

    results: dict[str, Q.OutputQAResult] = {}

    # 1) 健康输出：300 条，无重复，靶基因在 down 列表前部
    genes = rng.choice(gene_pool, size=300, replace=False).tolist()
    signs = rng.choice([-1, 1], size=300).tolist()
    target = genes[3]
    signs[3] = -1
    healthy_text = synth_text(genes, signs)
    results["healthy"] = Q.evaluate_outputs(
        healthy_text,
        vocab,
        target=target,
        decoded_residual={g: 0.5 * s for g, s in zip(genes, signs)},
    )

    # 2) 撞上限 + 长尾重复：4200 条，3000 之后大量重复
    long_genes = gene_pool[:2500] + list(rng.choice(gene_pool[:2500], size=1700))
    long_signs = rng.choice([-1, 1], size=len(long_genes)).tolist()
    long_text = synth_text(long_genes, long_signs)
    results["runaway"] = Q.evaluate_outputs(
        long_text,
        vocab,
        target=target,
        decoded_residual={g: 0.5 * s for g, s in zip(long_genes, long_signs)},
    )

    # 3) 尾部方向反转：后 25% 的基因，解码后符号全部与列表相反
    genes3 = gene_pool[100:400]
    signs3 = [1] * len(genes3)
    n_tail = len(genes3) // 4
    resid3 = {}
    for i, g in enumerate(genes3):
        resid3[g] = -0.5 if i >= len(genes3) - n_tail else 0.5
    results["reversed_tail"] = Q.evaluate_outputs(
        synth_text(genes3, signs3), vocab, target="NOTLISTED", decoded_residual=resid3
    )

    # 4) M 次采样互不一致：每次随机 100 个基因
    repeats = []
    for _ in range(10):
        g = rng.choice(gene_pool, size=100, replace=False)
        repeats.append(synth_text(g.tolist(), [1] * 100))
    results["low_consistency"] = Q.evaluate_outputs(
        repeats[0], vocab, repeats=repeats, decoded_residual={g: 0.5 for g in gene_pool[:100]}
    )

    verdicts = {k: v.verdict() for k, v in results.items()}

    # 健康输出必须通过
    assert verdicts["healthy"] == [], f"healthy 被判失败: {verdicts['healthy']}"
    # 四类翻车必须被抓到
    assert any("重复率" in p for p in verdicts["runaway"]), "未抓到长尾重复"
    assert any("方向一致性" in p for p in verdicts["reversed_tail"]), "未抓到尾部方向反转"
    assert any("靶基因未" in p for p in verdicts["reversed_tail"]), "未抓到靶基因缺失"
    assert any("Jaccard" in p for p in verdicts["low_consistency"]), "未抓到采样不一致"

    return results, verdicts


# --------------------------------------------------------------------------
def main() -> int:
    print("=" * 78)
    print("CellGemma 评测内核自测（合成数据，无模型权重）")
    print("=" * 78)

    rows, (diff, lo, hi) = run_metric_suite()
    print("\n[A] 指标层：三种预测器的 Pearson Δ / Normalized Recovery")
    print(f"{'method':<12}{'PearsonD':>12}{'NR':>10}{'BenchScore':>13}")
    for r in rows:
        print(
            f"{r['method']:<12}{r['pearson_delta_mean']:>12.3f}"
            f"{r['nr_mean']:>10.3f}{r['benchmark_score']:>13.3f}"
        )
    print(f"\n    配对 bootstrap (good - mean_shift) = {diff:+.3f}  95%CI [{lo:+.3f}, {hi:+.3f}]")

    deg = run_deg_suite()
    print("\n[B] DEG 指标层（setting: pert0 / cell0）")
    print(f"{'method':<12}{'R2@20':>10}{'Overlap@100':>14}{'DE-Spearman':>13}{'DirMatch':>10}")
    for name, v in deg.items():
        print(
            f"{name:<12}{v['deg_r2_at20']:>10.3f}{v['overlap_at100']:>14.3f}"
            f"{v['de_spearman']:>13.3f}{v['direction_match']:>10.3f}"
        )

    results, verdicts = run_contract_suite()
    print("\n[C] 输出契约层：4 类已知翻车是否被拦截")
    for name, res in results.items():
        probs = verdicts[name]
        flag = "PASS" if not probs else "FAIL"
        print(
            f"  {name:<18} entries={res.n_entries:<5} uniq={res.unique_entries:<5} "
            f"valid={res.validity:.2f} rep={res.repetition_after_3000:.2f} -> {flag}"
        )
        for p in probs:
            print(f"      · {p}")

    print("\n" + "=" * 78)
    print("全部断言通过。指标内核与契约检查可用于真实数据。")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
