import io
import sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
z = np.load(src, allow_pickle=True)
genes = [str(x) for x in z["genes"]]
values = np.asarray(z["x_ctrl"], float)
with io.open(dst, "w", encoding="utf-8") as fh:
    for g, v in zip(genes, values):
        fh.write(f"{g}\t{v:.6f}\n")
print("wrote", dst, len(genes))
