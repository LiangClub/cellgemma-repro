"""复现管线回归测试（纯 numpy，不需要 GPU / 模型 / anndata）。

覆盖：
  1. PerturbationDataset 的 npz 存取、control 识别、pseudobulk delta。
  2. build_setting：Source 取 top-k 表达基因、true_delta 与标签对齐。
  3. evaluate_setting：注入假的生成函数 + 假 decoder，走通「生成→解析→解码→NR」全链路。
  4. summarize：NR 均值、配对差、符号命中率。

运行：python code/tests/test_replication.py
      pytest -q code/tests/test_replication.py
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

REPO = os.environ.get("REPO", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(REPO, "code"))

from cellgemma_qa import metrics as M                                    # noqa: E402
from cellgemma_qa.replication import (                                  # noqa: E402
    PerturbationDataset, build_setting, evaluate_setting, subset, summarize,
)
from cellgemma_qa.replication.runner import make_prompt                 # noqa: E402

GENES = [f"G{i:03d}" for i in range(60)] + ["TP53", "EGFR", "MYC"]
PERT_LABELS = ["TP53", "EGFR", "MYC"]
SEED = 7


def make_dataset() -> PerturbationDataset:
    rng = np.random.default_rng(SEED)
    n_ctrl, n_pert = 120, 24
    genes = GENES
    X = []
    labels = []
    base = rng.gamma(shape=2.0, scale=0.4, size=len(genes)).astype(np.float32)
    for _ in range(n_ctrl):
        X.append(np.log1p(np.maximum(base + rng.gamma(2.0, 0.3, size=len(genes)), 0)))
        labels.append("control")
    for lab in PERT_LABELS:
        tgt = genes.index(lab)
        for _ in range(n_pert):
            cell = base + rng.gamma(2.0, 0.3, size=len(genes))
            cell[tgt] += 2.0                      # 靶基因自身被扰动 → true delta 明显为正
            X.append(np.log1p(np.maximum(cell, 0)))
            labels.append(lab)
    return PerturbationDataset(
        name="synthetic", X=np.asarray(X, dtype=np.float32), genes=genes,
        labels=np.asarray(labels, dtype=str), control_label="control",
        meta={"cell_lines": ["SYNTH"]},
    )


class FakeDecoder:
    """不做真实前向；按生成顺序给衰减幅值，保证「排第一的基因」幅值最大（便于断言 rank）。"""

    def reconstruct(self, items, gene_index, x_base, task_index, rank_scope="sign",
                    clamp_negative_baseline=True):
        delta = np.zeros_like(np.asarray(x_base, dtype=np.float32))
        n = max(1, len(items))
        for i, (sign, gene) in enumerate(items):
            gi = gene_index.get(gene)
            if gi is not None:
                mag = 0.5 * (1.0 - i / (2.0 * n))       # 越靠前幅值越大
                delta[gi] = sign * mag
        return {"delta": delta, "y_pred": np.asarray(x_base, dtype=np.float32) + delta,
                "n_genes": len(items), "dropped": 0}


def test_dataset_roundtrip_and_delta():
    ds = make_dataset()
    assert ds.n_cells == 120 + 24 * 3
    assert ds.perturbations() == sorted(PERT_LABELS)
    assert ds.is_control().sum() == 120

    d = ds.true_delta("TP53")
    tgt = ds.genes.index("TP53")
    assert d[tgt] > 0.5, f"靶基因 delta 应显著为正，实际 {d[tgt]:.3f}"
    assert abs(np.median(np.delete(d, tgt))) < 0.15, "非靶基因不应有系统性偏移"

    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "ds.npz")
        ds.save(p)
        back = PerturbationDataset.load_npz(p)
    assert back.n_genes == ds.n_genes and back.n_cells == ds.n_cells
    assert back.perturbations() == ds.perturbations()
    assert np.allclose(back.true_delta("TP53"), d, atol=1e-6)


def test_build_setting():
    ds = make_dataset()
    spec = build_setting(ds, "TP53", kind="Gene knockdown", k_source=20, max_cells=24)
    assert len(spec.source_genes) == 20
    assert np.all(spec.source_expr > 0)
    # Source 按表达降序
    assert np.all(np.diff(spec.source_expr) <= 1e-6)
    assert spec.true_delta.shape == (ds.n_genes,)
    assert spec.n_pert_cells == 24
    prompt = make_prompt(spec)
    assert "TP53" in prompt and len(prompt) > 300, f"prompt 异常：len={len(prompt)}"


def test_evaluate_setting_end_to_end():
    ds = make_dataset()
    spec = build_setting(ds, "TP53", k_source=30, max_cells=24)
    decoder = FakeDecoder()
    # 模型「正确」地把靶基因排第一且符号为正
    outputs = ["+ TP53 - G005 + G010 - G012"]
    base = np.zeros(ds.n_genes, dtype=np.float32)

    res = evaluate_setting(spec, lambda p, n: outputs, decoder, ds=ds,
                           n_samples=1, baseline_delta=base, seed=0)
    assert res.target_rank == 1
    assert res.target_sign_ok is True
    assert np.isfinite(res.pearson)
    assert np.isfinite(res.upper)
    assert res.nr > 0.0, f"若模型正确、上界>基线，NR 应为正，实际 {res.nr}"
    row = res.as_row()
    assert set(row) >= {"label", "pearson", "baseline", "upper", "nr"}


def test_summarize():
    ds = make_dataset()
    decoder = FakeDecoder()
    base = np.zeros(ds.n_genes, dtype=np.float32)
    results = []
    for lab in PERT_LABELS:
        spec = build_setting(ds, lab, k_source=30, max_cells=24)
        res = evaluate_setting(spec, lambda p, n, l=lab: [f"+ {l}"], decoder, ds=ds,
                               n_samples=1, baseline_delta=base, seed=0)
        results.append(res)
    s = summarize(results, n_settings_total=3)
    assert s["n_settings"] == 3
    assert np.isfinite(s["mean_nr"])
    assert 0.0 <= s["sign_ok_rate"] <= 1.0
    assert "benchmark_score" in s


def _run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  PASS {t.__name__}")
    print(f"复现管线自检通过（{len(tests)} 项）")


if __name__ == "__main__":
    _run()
