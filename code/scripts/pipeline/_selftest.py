#!/usr/bin/env python
"""Offline self-test for pipeline/cohort.py (no model, tiny synthetic data)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import mmwrite
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # /work
PY = sys.executable


def make_pseudobulk(d: Path, n_patients=10, n_celltypes=2, n_genes=60):
    rng = np.random.default_rng(0)
    rows, labels = [], []
    genes = [f"G{i:03d}" for i in range(n_genes)]
    mats = []
    for p in range(n_patients):
        for ct in range(n_celltypes):
            for grp in ("pre", "post"):
                rows.append(dict(patient=f"P{p:02d}", group=grp, celltype=f"CT{ct}", n_cells=30))
                base = rng.gamma(1.0, 1.0, size=n_genes)
                if grp == "post":
                    base = base + 0.4 * rng.normal(size=n_genes)
                mats.append(csr_matrix(np.maximum(base, 0)[None, :]))
    X = csr_matrix(np.vstack([m.toarray() for m in mats]))
    d.mkdir(parents=True, exist_ok=True)
    mmwrite(d / "pseudobulk_mean.mtx", X.T.tocoo())
    (d / "genes.txt").write_text("\n".join(genes) + "\n")
    import csv
    with open(d / "groups.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["patient", "group", "celltype", "n_cells"])
        w.writeheader(); w.writerows(rows)
    return genes, rows


def main():
    tmp = Path(tempfile.mkdtemp(prefix="cohort_selftest_"))
    pb = tmp / "pb"
    genes, rows = make_pseudobulk(pb)
    print("pseudobulk:", pb)

    # 1) build
    npz = tmp / "cohort.npz"
    subprocess.run([PY, str(HERE / "cohort.py"), "build", "--pseudobulk", str(pb),
                    "--out", str(npz), "--name", "test"], check=True)
    from cellgemma_qa.replication.dataset import PerturbationDataset
    ds = PerturbationDataset.load_npz(npz)
    print("npz ok:", ds.X.shape, len(ds.labels), sorted(set(ds.labels))[:3])

    # 2) fake generations for six pre conditions
    gen = tmp / "gen"; (gen / "prompts").mkdir(parents=True)
    keys = [f"P{p:02d}|pre|CT0" for p in range(6)]
    (gen / "keys.json").write_text(json.dumps(keys))
    rng = np.random.default_rng(1)
    for k_i, key in enumerate(keys):
        for s in range(3):
            toks = []
            for g in rng.choice(genes, size=20, replace=(k_i + s) % 3 == 0):
                toks.append(("+" if rng.random() < 0.5 else "-") + g)
            (gen / f"gen_{key.replace('|', '__')}_s{s}.txt").write_text(" ".join(toks))

    # 3) features with a real decoder
    out_csv = tmp / "features.csv"
    subprocess.run([PY, str(HERE / "cohort.py"), "features", "--pseudobulk", str(pb),
                    "--gen-dir", str(gen), "--decoder-root", str(ROOT / "model" / "decoders"),
                    "--decoders", "tahoe", "--task-index", "7", "--out", str(out_csv)], check=True)
    print("features rows:", len(out_csv.read_text().splitlines()) - 1)

    # 4) efficacy (labels random but separable by pred_l2 for smoke)
    labels = tmp / "labels.csv"
    lines = ["patient,PEffect2"]
    for p in range(10):
        lines.append(f"P{p:02d}," + ("1" if p % 2 == 0 else "0"))
    labels.write_text("\n".join(lines) + "\n")
    auc = tmp / "auc.json"
    subprocess.run([PY, str(HERE / "cohort.py"), "efficacy", "--features", str(out_csv),
                    "--labels", str(labels), "--folds", "3", "--repeats", "3",
                    "--out", str(auc)], check=True)
    print("auc:", auc.read_text())
    print("SELFTEST OK ->", tmp)


if __name__ == "__main__":
    main()
