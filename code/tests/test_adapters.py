#!/usr/bin/env python3
"""Checks the generic adapters on synthetic sources (csv / h5ad / mtx / paired).

Run in the container:
    python code/tests/test_adapters.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))

from cellgemma_qa.replication.adapters import build  # noqa: E402


def _synthetic(counts_per: dict[str, int], n_genes: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    labels = []
    for name, k in counts_per.items():
        labels.extend([name] * k)
    n = len(labels)
    base = rng.gamma(2.0, 5.0, size=(n, n_genes)).astype(np.float32)
    for i, lab in enumerate(labels):
        if lab != "control":
            base[i, :5] += 20.0
    genes = [f"GENE{i}" for i in range(n_genes)]
    return base, genes, np.asarray(labels)


def _write_csv(path: Path, X: np.ndarray, genes: list[str]) -> None:
    import pandas as pd
    pd.DataFrame(X.T, index=genes, columns=[f"c{i}" for i in range(X.shape[0])]).to_csv(path)


def _write_h5ad(path: Path, X: np.ndarray, genes: list[str], labels: np.ndarray) -> None:
    import anndata as ad
    import pandas as pd
    adata = ad.AnnData(X=X, var=pd.DataFrame(index=genes),
                       obs=pd.DataFrame({"perturbation": labels}))
    adata.write_h5ad(path)


def _write_mtx(dirpath: Path, X: np.ndarray, genes: list[str]) -> None:
    import scipy.sparse as sp
    from scipy.io import mmwrite
    dirpath.mkdir(parents=True, exist_ok=True)
    mmwrite(dirpath / "matrix.mtx", sp.csr_matrix(X.T))
    (dirpath / "features.tsv").write_text("\n".join(genes) + "\n", encoding="utf-8")
    (dirpath / "barcodes.tsv").write_text("\n".join(f"c{i}" for i in range(X.shape[0])) + "\n",
                                          encoding="utf-8")


def _run(spec: dict, tmp: Path) -> tuple[dict, dict]:
    p = tmp / "spec.json"
    p.write_text(json.dumps(spec), encoding="utf-8")
    ds, qc, pairs = build(str(p))
    return {"n_cells": int(ds.X.shape[0]), "n_genes": len(ds.genes),
            "n_labels": int(len(np.unique(ds.labels)))}, {"qc": qc, "n_pairs": len(pairs)}


def test_csv(tmp: Path) -> None:
    X, genes, labels = _synthetic({"control": 60, "drugA": 80, "drugB": 70})
    _write_csv(tmp / "x.csv", X, genes)
    (tmp / "labels.csv").write_text("condition\n" + "\n".join(labels) + "\n", encoding="utf-8")
    info, extra = _run({"name": "csv", "source": {"type": "csv", "path": str(tmp / "x.csv"),
                                                  "labels": str(tmp / "labels.csv")},
                        "obs": {"condition": "condition"}, "normalize": "log1p",
                        "max_cells_per_group": 40, "max_control_cells": 30}, tmp)
    assert info["n_labels"] == 3, info
    assert extra["qc"]["n_control"] == 30, extra


def test_h5ad(tmp: Path) -> None:
    X, genes, labels = _synthetic({"control": 50, "drugA": 60})
    _write_h5ad(tmp / "x.h5ad", X, genes, labels)
    info, extra = _run({"name": "h5ad",
                        "source": {"type": "h5ad", "path": str(tmp / "x.h5ad")},
                        "obs": {"condition": "perturbation", "control": "control"},
                        "normalize": "auto"}, tmp)
    assert info["n_labels"] == 2, info
    assert info["n_genes"] <= 60


def test_mtx(tmp: Path) -> None:
    X, genes, labels = _synthetic({"control": 40, "drugA": 40})
    _write_mtx(tmp / "mtx", X, genes)
    (tmp / "labels.csv").write_text("condition\n" + "\n".join(labels) + "\n", encoding="utf-8")
    info, _ = _run({"name": "mtx", "source": {"type": "mtx", "path": str(tmp / "mtx"),
                                              "labels": str(tmp / "labels.csv")},
                    "obs": {"condition": "condition"}, "normalize": "raw"}, tmp)
    assert info["n_genes"] <= 60


def test_paired(tmp: Path) -> None:
    import anndata as ad
    import pandas as pd
    rng = np.random.default_rng(3)
    n_per = 30
    donors, times, rows = [], [], []
    for donor in ("p1", "p2", "p3"):
        for tp in ("pre", "post"):
            donors.extend([donor] * n_per)
            times.extend([tp] * n_per)
            base = rng.gamma(2.0, 5.0, size=(n_per, 40)).astype(np.float32)
            if tp == "post":
                base[:, :4] += 15.0
            rows.append(base)
    X = np.vstack(rows)
    adata = ad.AnnData(X=X, var=pd.DataFrame(index=[f"G{i}" for i in range(40)]),
                       obs=pd.DataFrame({"patient_id": donors, "timepoint": times}))
    adata.write_h5ad(tmp / "paired.h5ad")
    info, extra = _run({"name": "paired",
                        "source": {"type": "h5ad", "path": str(tmp / "paired.h5ad")},
                        "obs": {"donor": "patient_id", "timepoint": "timepoint", "pre": "pre"},
                        "mode": "paired", "normalize": "log1p", "min_cells": 5}, tmp)
    assert extra["n_pairs"] == 3, extra
    assert info["n_labels"] == 6, info


def main() -> int:
    failures = 0
    for name, fn in (("csv", test_csv), ("h5ad", test_h5ad), ("mtx", test_mtx), ("paired", test_paired)):
        try:
            with tempfile.TemporaryDirectory() as td:
                fn(Path(td))
            print(f"[PASS] {name}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    print(f"\n{4 - failures}/4 passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())



