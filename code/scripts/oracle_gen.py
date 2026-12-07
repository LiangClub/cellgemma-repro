"""R-05 oracle：用「真值列表」当 Stage-1 的完美输出。

用途：把 Stage-1 理想化，单独检验 Stage-2（decoder）能否把已知的真值排序还原成连续 delta。
这不是模型能力，是**上界诊断**——若 oracle 都还原不出来，任何 Stage-1 改进都没用。

用法：
    python code/scripts/oracle_gen.py \
        --npz data/curated/zuominglei/pairs/cohort_pairs_v2.npz \
        --out data/curated/zuominglei/pairs/gen_oracle --cap 150 --min-delta 0.05
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def signed_list(delta: np.ndarray, genes: list[str], cap: int, min_delta: float) -> list[str]:
    idx = np.argsort(-np.abs(delta))
    up, down = [], []
    for i in idx:
        if abs(delta[i]) < min_delta:
            break
        (up if delta[i] > 0 else down).append(genes[i])
        if len(up) >= cap and len(down) >= cap:
            break
    up, down = up[:cap], down[:cap]
    out = []
    for a, b in zip(up, down):
        out.extend([f"+{a}", f"-{b}"])
    out.extend([f"+{x}" for x in up[len(down):]])
    out.extend([f"-{x}" for x in down[len(up):]])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=150)
    ap.add_argument("--min-delta", type=float, default=0.05)
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    conds = [str(c) for c in z["conds"]]
    if "delta" in z.files:
        delta = np.asarray(z["delta"], float)
    elif "pert_pb" in z.files and "pre_pb" in z.files:
        pert = np.asarray(z["pert_pb"], float).reshape(len(conds), -1)
        pre = np.asarray(z["pre_pb"], float).reshape(len(conds), -1)
        delta = pert - pre
    elif "post_b" in z.files and "pre_b" in z.files:
        delta = np.asarray(z["post_b"], float) - np.asarray(z["pre_b"], float)
    else:
        raise KeyError(f"无法从 npz 取 delta：{z.files}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sizes = []
    for cond, d in zip(conds, delta):
        toks = signed_list(d, genes, args.cap, args.min_delta)
        (out / f"gen_{cond}_s0.txt").write_text(" ".join(toks), encoding="utf-8")
        sizes.append(len(toks) // 2)
    print(f"{len(conds)} oracle lists -> {out}; median pairs {np.median(sizes):.0f}, "
          f"min {min(sizes)}, max {max(sizes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
