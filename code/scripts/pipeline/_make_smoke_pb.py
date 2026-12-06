#!/usr/bin/env python
"""Build a fake pseudobulk directory from the K562 control table (smoke test for `cohort.py gen`)."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import mmwrite
from scipy.sparse import csr_matrix

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/pb_smoke")
tsv = Path(sys.argv[2] if len(sys.argv) > 2 else "/work/data/samples/k562_source_top1000.tsv")

genes, vals = [], []
with open(tsv) as fh:
    for row in csv.reader(fh, delimiter="\t"):
        if len(row) < 2:
            continue
        try:
            v = float(row[1])
        except ValueError:
            continue
        genes.append(row[0].strip().upper())
        vals.append(v)
print("genes:", len(genes))

out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
rows, mats = [], []
for p in range(3):
    for ct in ("Tumor", "Myeloid"):
        rows.append(dict(patient=f"PT{p:02d}", group="pre", celltype=ct, n_cells=120))
        base = np.array(vals) * rng.uniform(0.8, 1.2, size=len(vals))
        mats.append(csr_matrix(base[None, :]))
mmwrite(out / "pseudobulk_mean.mtx", csr_matrix(np.vstack([m.toarray() for m in mats])).T.tocoo())
(out / "genes.txt").write_text("\n".join(genes) + "\n")
with open(out / "groups.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["patient", "group", "celltype", "n_cells"])
    w.writeheader()
    w.writerows(rows)
print("wrote", out)
