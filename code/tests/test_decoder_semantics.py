"""decoder 语义回归测试（真实权重 + 真实样本，纯 numpy，可用 pytest 或直接 python 运行）。

覆盖的既定结论（对应 docs/21 第 2 节）：
  1. bn0 与 mlp.0 是同一个 BatchNorm，前向只能过一次（否则等效 scale 把 rank/N 压成 0）。
  2. 输入布局 [sign, rank, N_up, N_down, task×8, x_base]，sign = 0/1，rank 0-based，N 为原始计数。
  3. task one-hot 索引 7 = mean_global 残差任务（官方 reconstruct 唯一使用的槽位）。
  4. bounded_shift 与官方 forward 逐字一致。
  5. δ 必须随基因（rank）变化：修复前 δ 在同 sign 内近常数（std≈2e-4），修复后 std>0.1。
  6. 官方协议下 PearsonΔ > 0.2（修复前为 -0.96）。

运行：python code/tests/test_decoder_semantics.py      （需要 $W/model/weights 就绪）
      pytest -q code/tests/test_decoder_semantics.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

REPO = os.environ.get("REPO", "/work")
WEIGHTS = os.path.join(REPO, "model", "weights")
DECODERS = os.path.join(REPO, "model", "decoders")
sys.path.insert(0, os.path.join(REPO, "code"))

from cellgemma_qa.decoder import Decoder, TASK_ONEHOT_GUESS  # noqa: E402

EPS = 1e-6
_CACHE = {}


def weights_ready() -> bool:
    return os.path.isfile(os.path.join(DECODERS, "k562", "model.safetensors")) \
        and os.path.isfile(os.path.join(WEIGHTS, "controls_sample.json"))


def get_decoder(ds="k562") -> Decoder:
    if ds not in _CACHE:
        _CACHE[ds] = Decoder.from_dir(os.path.join(DECODERS, ds))
    return _CACHE[ds]


def get_cells(ds="k562"):
    if "cells" not in _CACHE:
        s = json.load(open(os.path.join(WEIGHTS, "controls_sample.json")))
        d = s[ds] if isinstance(s, dict) and ds in s else s
        _CACHE["cells"] = (np.array([c["expression"] for c in d["cells"]], dtype=np.float64), list(d["genes"]))
    return _CACHE["cells"]


def get_md(ds="k562"):
    md = json.load(open(os.path.join(DECODERS, ds, "mean_delta_global.json")))
    _, genes = get_cells(ds)
    if isinstance(md, dict):
        return np.array([float(md.get(g, 0.0)) for g in genes], dtype=np.float64)
    return np.asarray(md, dtype=np.float64)


# ---------------------------------------------------------------- 官方参考前向
def official_forward(dec: Decoder, x: np.ndarray) -> np.ndarray:
    """官方 model card 的 forward（Sequential 只含一个 BN）+ bounded_shift，逐字实现。"""
    h = np.asarray(x, dtype=np.float32)
    bn = dec.params["bn0.weight"], dec.params["bn0.bias"]
    rm, rv = dec.params["bn0.running_mean"], dec.params["bn0.running_var"]
    h = (h - rm) / np.sqrt(rv + dec.bn_eps) * bn[0] + bn[1]
    for i, wkey in enumerate(["mlp.1.weight", "mlp.3.weight", "mlp.5.weight"]):
        h = h @ dec.params[wkey].T + dec.params[wkey.replace(".weight", ".bias")]
        if i < 2:
            h = np.maximum(h, 0.0)
    out = np.maximum(h, 0.0) @ dec.params["mlp.7.weight"].T + dec.params["mlp.7.bias"]
    return out[:, 0]


def buggy_forward(dec: Decoder, x: np.ndarray) -> np.ndarray:
    """修复前的错误前向：Sequential 里再放一次同一个 BN（BN 被过两次）。"""
    h = np.asarray(x, dtype=np.float32)
    for _ in range(2):
        h = (h - dec.params["bn0.running_mean"]) / np.sqrt(dec.params["bn0.running_var"] + dec.bn_eps) \
            * dec.params["bn0.weight"] + dec.params["bn0.bias"]
    h = h @ dec.params["mlp.1.weight"].T + dec.params["mlp.1.bias"]
    h = np.maximum(h, 0)
    h = h @ dec.params["mlp.3.weight"].T + dec.params["mlp.3.bias"]
    h = np.maximum(h, 0)
    h = h @ dec.params["mlp.5.weight"].T + dec.params["mlp.5.bias"]
    out = np.maximum(h, 0) @ dec.params["mlp.7.weight"].T + dec.params["mlp.7.bias"]
    return out[:, 0]


def make_feats(dec, signs, ranks, n_up, n_down, task, x_base):
    return dec.encode(np.asarray(signs, np.float32), np.asarray(ranks, np.float32),
                      n_up, n_down, task, np.asarray(x_base, np.float32))


# ================================================================ 测试
def test_forward_uses_bn_once():
    dec = get_decoder()
    rng = np.random.default_rng(0)
    x = np.empty((64, 13), np.float32)
    x[:, 0] = rng.integers(0, 2, 64)
    x[:, 1] = rng.integers(0, 1023, 64)
    x[:, 2], x[:, 3] = 1022.0, 625.0
    x[:, 4:12] = 0
    x[:, 11] = 1.0
    x[:, 12] = rng.uniform(0, 3, 64)
    got = dec._forward_raw(x)
    np.testing.assert_allclose(got, official_forward(dec, x), atol=1e-5)
    assert np.abs(got - buggy_forward(dec, x)).max() > 0.1, "双 BN 与单 BN 必须可区分"


def test_encode_contract():
    dec = get_decoder()
    x = dec.encode(np.array([1.0, 0.0]), np.array([1.0, 1.0]), 1022.0, 625.0, 7, np.array([0.5, 0.5]))
    assert x.shape == (2, 13)
    np.testing.assert_allclose(x[:, 0], [1.0, 0.0])          # sign 只能是 0/1
    np.testing.assert_allclose(x[:, 1], [0.0, 0.0])          # rank 1-based 进 → 0-based 出
    np.testing.assert_allclose(x[:, 2], 1022.0)              # N 用原始计数
    np.testing.assert_allclose(x[:, 3], 625.0)
    assert x[0, 4:12].sum() == 1.0 and x[0, 4 + 7] == 1.0     # one-hot 落在 task 槽位
    np.testing.assert_allclose(x[:, 12], [0.5, 0.5])
    x2 = dec.encode(np.array([1.0]), np.array([2.0]), 1022.0, 625.0, 7, np.array([0.5]))
    np.testing.assert_allclose(x2[0, 1], 1.0)


def test_task_onehot_mapping():
    assert TASK_ONEHOT_GUESS[("mean_global", "residual")] == 7
    vals = set(TASK_ONEHOT_GUESS.values())
    assert vals <= set(range(8)) and 7 in vals


def test_bounded_shift_matches_official():
    dec = get_decoder()
    rng = np.random.default_rng(1)
    raw = rng.normal(0, 3, 200).astype(np.float32)
    ctrl = rng.uniform(0.01, 6, 200)
    got = dec.bounded_shift(raw, ctrl)
    cs = ctrl - np.where(raw >= 0, EPS, -EPS)
    exp_term = np.minimum(raw / cs, 88.0)
    want = np.where(raw > 0, raw, cs * (np.exp(exp_term) - 1.0)) + EPS
    np.testing.assert_allclose(got, want, atol=1e-5)
    # x_base=0 时不得出现 inf / nan
    z = dec.bounded_shift(np.array([-50.0, 0.0, 50.0], np.float32), np.zeros(3))
    assert np.all(np.isfinite(z))


def test_delta_varies_with_gene():
    """核心回归：修复前同 sign 内 δ 近常数（极差 2e-4），修复后必须显著变化。"""
    dec = get_decoder()
    rng = np.random.default_rng(2)
    ranks = np.arange(1, 1023, dtype=np.float32)
    up = make_feats(dec, np.ones_like(ranks), ranks, 1022.0, 625.0, 7, np.full(len(ranks), 0.773))
    d_up = dec.bounded_shift(dec._forward_raw(up), up[:, 12])
    d_buggy = buggy_forward(dec, up)
    assert d_up.std() > 0.05, f"δ 仍与基因几乎无关: std={d_up.std():.4f}"
    assert (d_up.max() - d_up.min()) > 0.2, "δ 对 rank 不敏感"
    assert d_buggy.std() < 0.01, "对照：错误前向的 δ 应近常数"


def test_rank_is_monotone():
    """rank 越小（越靠前）δ 越大；方向内序号语义。"""
    dec = get_decoder()
    ranks = np.array([1, 2, 5, 20, 100, 400, 800, 1022], np.float32)
    feats = make_feats(dec, np.ones_like(ranks), ranks, 1022.0, 625.0, 7, np.full(len(ranks), 0.773))
    d = dec.bounded_shift(dec._forward_raw(feats), feats[:, 12])
    assert d[0] > d[-1] + 0.2, f"rank1 应显著大于 rank1022: {d[0]:.3f} vs {d[-1]:.3f}"
    assert d[0] > d[3] > d[-1], f"应大体单调: {np.round(d, 3).tolist()}"


def test_weights_are_sane():
    for ds in ("k562", "tahoe", "norman"):
        p = os.path.join(WEIGHTS, "decoders", ds, "model.safetensors")
        if not os.path.isfile(p):
            continue
        dec = get_decoder(ds)
        bn = {k[len("bn0."):]: v for k, v in dec.params.items() if k.startswith("bn0.")}
        assert np.all(np.isfinite(bn["running_mean"])) and np.all(np.isfinite(bn["running_var"]))
        assert np.all(np.isfinite(dec.params["mlp.1.weight"]))
        assert (bn["running_var"][:4] > 0).all(), "sign/rank/N 维的 var 必须 > 0"
        assert np.abs(dec.params["mlp.1.weight"]).max() < 50


def test_pearson_delta_improves():
    """官方协议：x_base = max(0, ctrl+Δ̄)，列表 = 真实残差 top-K；修复前 PearsonΔ≈-0.96。"""
    dec = get_decoder()
    E, _ = get_cells()
    md = get_md()
    rng = np.random.default_rng(5)
    K = 500
    res = {"single": [], "double": []}
    for _ in range(8):
        a, b = rng.choice(E.shape[0], 2, replace=False)
        xa, xb = E[a], E[b]
        base = np.maximum(0.0, xa + md)
        resid = xb - base
        order = np.argsort(resid)
        up, down = order[-K:], order[:K]
        sel = np.concatenate([up, down])
        signs = np.array([1.0] * K + [0.0] * K)
        rk = np.array(list(range(1, K + 1)) * 2, np.float32)
        feats = make_feats(dec, signs, rk, float(K), float(K), 7, base[sel])
        true_delta = xb[sel] - xa[sel]
        for key, f in (("single", lambda z: dec._forward_raw(z)),
                       ("double", lambda z: buggy_forward(dec, z))):
            d = dec.bounded_shift(f(feats), feats[:, 12])
            pred = base[sel] + d - xa[sel]
            res[key].append(np.corrcoef(pred, true_delta)[0, 1])
    after, before = float(np.mean(res["single"])), float(np.mean(res["double"]))
    assert after > 0.2, f"修复后 PearsonΔ 应 > 0.2，实测 {after:+.3f}"
    assert before < 0.0, f"对照：修复前应 < 0，实测 {before:+.3f}"


def main():
    if not weights_ready():
        print(f"[SKIP] 权重未就绪: {WEIGHTS}")
        return 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    bad = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as e:
            bad += 1
            print(f"  FAIL  {name}: {e}")
    print(f"\n{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
