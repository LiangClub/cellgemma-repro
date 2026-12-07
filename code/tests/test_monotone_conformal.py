"""无 GPU 单测：VerifiedMonotoneDecoder + split-conformal 校准。

容器内运行（不需要 GPU、不需要真实 decoder 权重）::

    cd /work && python code/tests/test_monotone_conformal.py

覆盖点：
1) PAVA 正确性与单调性；
2) monotone 包装器：形状一致、符号不反转、sign_floor=zero/flip/none 语义、
   重复基因 last-wins、方向可切换、min_magnitude；
3) conformal：有限样本分位数 k=ceil((n+1)(1-alpha))、LOO 覆盖率接近名义值、
   Mondrian 分层、覆盖率-宽度曲线方向、npz 加载。
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import traceback

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.dirname(_HERE)
sys.path.insert(0, _CODE)

from cellgemma_qa.decoder_monotone import (  # noqa: E402
    VerifiedMonotoneDecoder,
    isotonic_decreasing,
    isotonic_increasing,
)

# conformal_calibrate.py 位于 scripts/pipeline，不是包，按路径加载；
# 它内部用 sys.path 找 cellgemma_qa 只是为 CLI 服务，这里不依赖。
_CONF_PATH = os.path.join(_CODE, "scripts", "pipeline", "conformal_calibrate.py")
_spec = importlib.util.spec_from_file_location("conformal_calibrate", _CONF_PATH)
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)


# --------------------------------------------------------------------------- #
# 合成 decoder
# --------------------------------------------------------------------------- #
class _FakeDecoder:
    """最小 Decoder 替身：可指定每个基因的 |delta|，并可故意给某些基因反号。"""

    def __init__(self, mags=None, flips=()):
        self.mags = dict(mags or {})
        self.flips = set(flips)
        self.calls: list[dict] = []

    def reconstruct(
        self,
        items,
        gene_index,
        x_base,
        task_index=0,
        rank_scope="sign",
        clamp_negative_baseline=True,
        sign_clamp=False,
    ):
        self.calls.append(
            dict(task_index=task_index, rank_scope=rank_scope, sign_clamp=sign_clamp)
        )
        x_base = np.asarray(x_base, dtype=np.float32)
        delta = np.zeros_like(x_base, dtype=np.float32).reshape(-1)
        sign_of = {g: s for s, g in items if g in gene_index}
        for gene, sign in sign_of.items():
            val = float(sign) * self.mags.get(gene, 1.0)
            if gene in self.flips:
                val = -val
            delta[gene_index[gene]] = val
        delta = delta.reshape(x_base.shape)
        return {
            "delta": delta,
            "y_pred": (x_base + delta).astype(np.float32),
            "n_genes": len(sign_of),
            "dropped": len(items) - len(sign_of),
        }


def _setup(mags, items, flips=(), n_genes=8):
    genes = ["A", "B", "C", "D", "E", "F", "G", "H"][:n_genes]
    gene_index = {g: i for i, g in enumerate(genes)}
    fake = _FakeDecoder(mags, flips)
    x_base = np.zeros(n_genes, dtype=np.float32)
    return fake, gene_index, x_base


# --------------------------------------------------------------------------- #
# 1. PAVA
# --------------------------------------------------------------------------- #
def test_isotonic_decreasing_basic():
    got = isotonic_decreasing(np.array([0.9, 0.2, 0.5]))
    assert np.allclose(got, [0.9, 0.35, 0.35]), got
    got = isotonic_decreasing(np.array([3.0, 1.0, 2.0]))
    assert np.allclose(got, [3.0, 1.5, 1.5]), got
    rng = np.random.default_rng(0)
    for _ in range(20):
        seg = rng.normal(size=50)
        out = isotonic_decreasing(seg)
        assert np.all(np.diff(out) <= 1e-12), "decreasing 输出不单调"
        assert abs(out.sum() - seg.sum()) < 1e-9, "PAVA 应保持总和"


def test_isotonic_increasing_basic():
    got = isotonic_increasing(np.array([0.9, 0.2, 0.5]))
    assert np.allclose(got, [0.5333333333333333] * 3), got
    rng = np.random.default_rng(1)
    for _ in range(20):
        seg = rng.normal(size=50)
        out = isotonic_increasing(seg)
        assert np.all(np.diff(out) >= -1e-12), "increasing 输出不单调"
        assert abs(out.sum() - seg.sum()) < 1e-9


def test_isotonic_empty():
    assert isotonic_decreasing(np.array([])).size == 0
    assert isotonic_increasing(np.array([])).size == 0


# --------------------------------------------------------------------------- #
# 2. VerifiedMonotoneDecoder
# --------------------------------------------------------------------------- #
def test_zero_floor_removes_flip_and_keeps_sign():
    items = [(1, "A"), (-1, "B"), (1, "C"), (1, "D")]
    mags = {"A": 0.9, "B": 0.7, "C": 0.1, "D": 0.5}
    fake, gene_index, x_base = _setup(mags, items, flips={"A"})

    raw = fake.reconstruct(items, gene_index, x_base, task_index=0, rank_scope="all")
    assert raw["delta"][0] < 0, "构造数据应包含一次符号反转"

    dec = VerifiedMonotoneDecoder(fake, sign_floor="zero")
    out = dec.reconstruct(items, gene_index, x_base, task_index=0, rank_scope="all")

    # 形状一致；未被列表命中的基因保持 0
    assert out["delta"].shape == x_base.shape
    assert np.allclose(out["delta"][4:], 0.0)
    # A 与列表符号相反 -> 置 0
    assert out["delta"][0] == 0.0
    # 所有命中基因符号不反转
    for sign, gene in items:
        assert out["delta"][gene_index[gene]] * sign >= 0.0, gene
    # 保留基因（C,D）PAVA: [0.1,0.5] -> [0.3,0.3]
    assert np.allclose(out["delta"][[2, 3]], [0.3, 0.3]), out["delta"]
    assert np.allclose(out["delta"][1], -0.7)
    # y_pred 契约
    assert np.allclose(out["y_pred"], (x_base + out["delta"]).astype(np.float32))
    # 内部调用原始 decoder 时不应再叠加 sign_clamp
    assert fake.calls[-1]["sign_clamp"] is False
    assert fake.calls[-1]["rank_scope"] == "all"


def test_flip_floor_reverses_instead_of_zero():
    items = [(1, "A"), (-1, "B"), (1, "C"), (1, "D")]
    mags = {"A": 0.9, "B": 0.7, "C": 0.1, "D": 0.5}
    fake, gene_index, x_base = _setup(mags, items, flips={"A"})
    dec = VerifiedMonotoneDecoder(fake, sign_floor="flip")
    out = dec.reconstruct(items, gene_index, x_base, task_index=0)
    assert out["delta"][0] > 0, "flip 后 A 应为正"
    assert np.isclose(out["delta"][0], 0.9, atol=1e-6)
    for sign, gene in items:
        assert out["delta"][gene_index[gene]] * sign >= 0.0
    # 单调（decreasing）: |A|>=|C|>=|D|
    vals = [abs(out["delta"][gene_index[g]]) for _, g in items if g != "B"]
    assert np.all(np.diff(vals) <= 1e-6), vals


def test_none_floor_is_ablation_and_keeps_original_sign():
    items = [(1, "A"), (1, "C"), (1, "D")]
    mags = {"A": 0.9, "C": 0.1, "D": 0.5}
    fake, gene_index, x_base = _setup(mags, items, flips={"A"})
    dec = VerifiedMonotoneDecoder(fake, sign_floor="none")
    out = dec.reconstruct(items, gene_index, x_base, task_index=0)
    assert out["delta"][0] < 0, "none 模式不应修正符号（消融口径）"
    # 但幅值仍然被 PAVA 投影为单调
    assert np.isclose(abs(out["delta"][0]), 0.9, atol=1e-6)


def test_increasing_direction():
    items = [(1, "A"), (1, "C"), (1, "D")]
    mags = {"A": 0.9, "C": 0.1, "D": 0.5}
    fake, gene_index, x_base = _setup(mags, items)
    dec = VerifiedMonotoneDecoder(fake, direction="increasing", sign_floor="none")
    out = dec.reconstruct(items, gene_index, x_base, task_index=0)
    vals = [out["delta"][gene_index[g]] for _, g in items]
    assert np.all(np.diff(vals) >= -1e-6), vals
    assert np.allclose(vals, [0.5, 0.5, 0.5]), vals


def test_duplicate_gene_last_sign_wins():
    items = [(1, "A"), (-1, "A"), (1, "C")]
    fake, gene_index, x_base = _setup({"A": 0.9, "C": 0.2}, items)
    # 原始 decoder: last wins -> A = -0.9
    raw = fake.reconstruct(items, gene_index, x_base)
    assert np.isclose(raw["delta"][0], -0.9)
    dec = VerifiedMonotoneDecoder(fake, sign_floor="zero")
    out = dec.reconstruct(items, gene_index, x_base, task_index=0)
    # last-wins 后 sign=-1 且 delta=-0.9，符号一致 -> 保留为 -0.9
    assert np.isclose(out["delta"][0], -0.9), out["delta"]


def test_min_magnitude_lifts_zeros_only_for_kept_hits():
    items = [(1, "A"), (-1, "B")]
    fake, gene_index, x_base = _setup({"A": 0.0, "B": 0.0}, items)
    dec = VerifiedMonotoneDecoder(fake, sign_floor="zero", min_magnitude=0.05)
    out = dec.reconstruct(items, gene_index, x_base, task_index=0)
    assert np.isclose(out["delta"][0], 0.05, atol=1e-6)
    assert np.isclose(out["delta"][1], -0.05, atol=1e-6)

    # 符号相反的基因即使设了 min_magnitude 也保持 0
    fake2, gene_index2, x_base2 = _setup({"A": 0.9}, [(1, "A")], flips={"A"})
    dec2 = VerifiedMonotoneDecoder(fake2, sign_floor="zero", min_magnitude=0.05)
    out2 = dec2.reconstruct([(1, "A")], gene_index2, x_base2, task_index=0)
    assert out2["delta"][0] == 0.0


def test_unknown_genes_and_empty_items():
    items = [(1, "A"), (1, "ZZZ")]
    fake, gene_index, x_base = _setup({"A": 0.9}, items)
    dec = VerifiedMonotoneDecoder(fake)
    out = dec.reconstruct(items, gene_index, x_base, task_index=0)
    assert out["delta"].shape == x_base.shape
    assert np.isclose(out["delta"][0], 0.9, atol=1e-6)

    out_empty = dec.reconstruct([], gene_index, x_base, task_index=0)
    assert np.allclose(out_empty["delta"], 0.0)
    assert out_empty["y_pred"].shape == x_base.shape


def test_invalid_params_raise():
    fake, gene_index, x_base = _setup({}, [])
    for bad in ("up", "down"):
        try:
            VerifiedMonotoneDecoder(fake, direction=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"direction={bad} 应报错")
    try:
        VerifiedMonotoneDecoder(fake, sign_floor="clamp")
    except ValueError:
        pass
    else:
        raise AssertionError("非法 sign_floor 应报错")


# --------------------------------------------------------------------------- #
# 3. conformal
# --------------------------------------------------------------------------- #
def test_conformal_quantile_finite_sample():
    # n=9, alpha=0.1 -> k=ceil(10*0.9)=9 -> 第 9 小（1-based）即 0.9
    r = (np.arange(1, 10, dtype=float) / 10.0).reshape(9, 1)
    q = cc.conformal_quantile(r, 0.1)
    assert np.allclose(q, [0.9]), q
    assert cc.conformal_rank(9, 0.1) == 9
    # n=8, alpha=0.1 -> k=9>8 不可行 -> inf
    assert np.all(np.isinf(cc.conformal_quantile(np.ones((8, 1)), 0.1)))
    # n=9, alpha=0.05 -> k=10>9 不可行
    assert np.all(np.isinf(cc.conformal_quantile(np.ones((9, 1)), 0.05)))
    # 逐基因分位互不相同
    r2 = np.stack([np.arange(1, 10), np.arange(0, 9)], axis=1).astype(float)
    q2 = cc.conformal_quantile(r2, 0.5)  # k=ceil(10*0.5)=5 -> 第 5 小
    assert q2.tolist() == [5.0, 4.0], q2


def test_loo_folds_partition():
    folds = cc.loo_folds(7)
    assert len(folds) == 7
    for i, (cal, test) in enumerate(folds):
        assert test.tolist() == [i]
        assert len(cal) == 6 and i not in cal.tolist()


def test_kfold_contiguous_partition():
    folds = cc.kfold_folds(10, 5)
    assert len(folds) == 5
    seen = []
    for cal, test in folds:
        assert len(test) == 2
        assert len(cal) == 8
        assert set(cal.tolist()).isdisjoint(test.tolist())
        seen.extend(test.tolist())
    assert sorted(seen) == list(range(10))


def _synthetic(n_cells=40, n_genes=6, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    true = rng.normal(size=(n_cells, n_genes)).astype(np.float64)
    pred = true + rng.normal(scale=noise, size=true.shape)
    return pred, true


def test_loo_intervals_cover_close_to_nominal():
    pred, true = _synthetic()
    folds = cc.loo_folds(pred.shape[0])
    res = cc.conformal_intervals(pred, true, 0.1, folds=folds)
    covered, widths = res["covered"], res["widths"]
    assert covered.shape == widths.shape == pred.shape
    assert np.all(widths >= 0)
    m = cc.summarise(res, 0.1)
    # n_cal=39 足够，覆盖率应接近 0.9（不低于 0.75）
    assert 0.75 <= m["coverage_pooled"] <= 1.0, m["coverage_pooled"]
    assert m["mean_width"] > 0
    assert m["frac_infinite_width"] == 0.0


def test_mondrian_strata_adapts_width():
    rng = np.random.default_rng(2)
    n = 60
    true = rng.normal(size=(n, 4))
    pred = true + rng.normal(size=(n, 4)) * np.where(
        np.arange(n)[:, None] < 30, 0.05, 0.6
    )
    strata = np.array(["low"] * 30 + ["high"] * 30)
    folds = cc.loo_folds(n)
    res = cc.conformal_intervals(pred, true, 0.1, folds=folds, strata=strata)
    width = res["widths"].mean(axis=1)
    # 高噪声层的区间应明显更宽：Mondrian 的核心收益
    assert width[strata == "high"].mean() > 2 * width[strata == "low"].mean()
    cov_low = res["covered"][strata == "low"].mean()
    cov_high = res["covered"][strata == "high"].mean()
    assert 0.7 <= cov_low <= 1.0 and 0.7 <= cov_high <= 1.0
    assert 0.7 <= cc.summarise(res, 0.1)["coverage_mean_per_gene"] <= 1.0


def test_small_stratum_falls_back_to_global():
    rng = np.random.default_rng(3)
    true = rng.normal(size=(30, 3))
    pred = true + rng.normal(scale=0.2, size=true.shape)
    strata = np.array(["big"] * 28 + ["tiny"] * 2)
    folds = cc.loo_folds(30)
    res = cc.conformal_intervals(pred, true, 0.2, folds=folds, strata=strata)
    # 小组内 cal 只有 1 个样本时回退全局 q，因此不应出现 inf
    assert np.all(np.isfinite(res["widths"])), "小组回退全局分位数后不应出现 inf"
    assert 0.6 <= cc.summarise(res, 0.2)["coverage_pooled"] <= 1.0


def test_band_construction_uses_finite_widths():
    """真实数据里高残差层可能无有限分位（k>n），此时区间为 inf，需如实计数。"""
    rng = np.random.default_rng(4)
    true = rng.normal(size=(8, 3))
    pred = true + rng.normal(scale=0.1, size=true.shape)
    folds = cc.loo_folds(8)  # n_cal=7, alpha=0.1 -> k=8>7 -> 无有限分位
    res = cc.conformal_intervals(pred, true, 0.1, folds=folds)
    assert np.all(np.isinf(res["widths"]))
    m = cc.summarise(res, 0.1)
    assert m["frac_infinite_width"] == 1.0
    assert m["coverage_pooled"] == 1.0


def test_coverage_width_curve_direction():
    pred, true = _synthetic(n_cells=30, n_genes=5, noise=0.2, seed=5)
    folds = cc.loo_folds(30)
    alphas = [0.5, 0.3, 0.2, 0.1]
    curve = cc.coverage_width_curve(pred, true, alphas, folds)
    assert len(curve) == len(alphas)
    cov = [c["coverage_pooled"] for c in curve]
    wid = [c["mean_width"] for c in curve]
    assert all(np.isfinite(wid))
    # 名义覆盖率越高（alpha 越小），经验覆盖率不低、区间不窄
    assert cov[-1] >= cov[0] - 1e-9
    assert wid[-1] >= wid[0] - 1e-9


def test_load_npz_and_run_dir():
    pred, true = _synthetic(n_cells=6, n_genes=3)
    with tempfile.TemporaryDirectory() as d:
        np.savez(os.path.join(d, "vectors_A.npz"), pred=pred, true=true)
        data = cc.load_npz(os.path.join(d, "vectors_A.npz"))
        assert np.allclose(data["pred"], pred) and np.allclose(data["true"], true)

    with tempfile.TemporaryDirectory() as d:
        for name in ("A", "B"):
            np.savez(os.path.join(d, f"vectors_{name}.npz"), pred=pred, true=true)
        data = cc.load_run(d)
        assert data["pred"].shape == (12, 3)
        assert data["files"] == ["vectors_A.npz", "vectors_B.npz"]
        assert data["strata"] is None

        # Mondrian 标签：每个 npz 内一个标量键
        np.savez(os.path.join(d, "vectors_A.npz"), pred=pred, true=true,
                 strat=np.array([0.0]))
        np.savez(os.path.join(d, "vectors_B.npz"), pred=pred, true=true,
                 strat=np.array([1.0]))
        data4 = cc.load_run(d, strata_key="strat")
        assert data4["strata"].tolist() == ["0.0"] * 6 + ["1.0"] * 6


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
        except Exception:
            failed += 1
            print(f"[FAIL] {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
