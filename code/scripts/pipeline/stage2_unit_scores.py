# -*- coding: utf-8 -*-
"""Stage-2 虚拟给药 → 单细胞（微伪 bulk）级通路得分。

漏斗第 1、2 步：把 CellGemma 的生成列表交回官方口径 decoder（final_a_v2u1000），
在每个 Pre 单元上解出 δ̂，再按机制 panel 求均值，得到
    凋亡 / 抗原呈递 / 耐药-EMT / 细胞毒-IFNγ
四个得分；顽固细胞占比在建模脚本里按阈值算。

输入（$W/_eff/）
    units_expr.bin    float32 行主序 (n_units, n_genes)
    units_genes.txt   n_genes 行
    units_meta.csv    pb_id,P_ID,Group,celltype,n_cells,key2
输出
    unit_scores.csv   pb_id,P_ID,celltype,n_cells,key2,cond,n_listed,n_used,n_panel,<panel...>
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, "/work/code")
from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402

PANELS = {
    "apoptosis": ["BAX", "BAK1", "CASP3", "CASP8", "CASP9", "FAS", "TNFRSF10A", "TNFRSF10B", "BID", "BBC3"],
    "mhc1": ["HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "PSMB8", "PSMB9", "NLRC5", "CIITA"],
    "resistance": ["MKI67", "TOP2A", "VIM", "FN1", "TGFB1", "CDH2", "ZEB1", "SNAI2", "TWIST1", "ITGB1"],
    "cytotoxic": ["GZMB", "GZMA", "PRF1", "IFNG", "STAT1", "CXCL9", "CXCL10", "NKG7", "GNLY", "CD8A"],
}


def load_units(root):
    shape = [int(x) for x in open(os.path.join(root, "units_shape.txt")).read().split()]
    genes = open(os.path.join(root, "units_genes.txt"), encoding="utf-8").read().split()
    n_units, n_genes = shape
    X = np.fromfile(os.path.join(root, "units_expr.bin"), dtype=np.float32).reshape(n_units, n_genes)
    meta = list(csv.DictReader(open(os.path.join(root, "units_meta.csv"), encoding="utf-8-sig")))
    if len(meta) != n_units:
        raise ValueError(f"meta {len(meta)} != units {n_units}")
    return X, genes, meta


def read_items(path, cap_per_side=150):
    """按首次出现去重，每侧最多 cap 个（与训练口径一致）。"""
    txt = open(path, encoding="utf-8", errors="replace").read().replace("\n", " ")
    items, _invalid = parse_gene_list(txt)
    seen, up, dn = set(), [], []
    for sign, g in items:
        gu = g.upper()
        if gu in seen:
            continue
        seen.add(gu)
        (up if sign > 0 else dn).append((sign, gu))
    return up[:cap_per_side] + dn[:cap_per_side]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/work/_eff")
    ap.add_argument("--gen-dirs", nargs="+",
                    default=["/work/runs/final/gen_a_train", "/work/runs/final/gen_a_hold"])
    ap.add_argument("--decoder", default="/work/model/decoders_local/final_a_v2u1000")
    ap.add_argument("--task-index", type=int, default=7)
    ap.add_argument("--cap", type=int, default=150)
    ap.add_argument("--out", default="/work/_eff/unit_scores.csv")
    args = ap.parse_args()

    X, genes_u, meta = load_units(args.root)
    gidx = {g.upper(): i for i, g in enumerate(genes_u)}
    dec = Decoder.from_dir(args.decoder)
    print(f"units={X.shape} decoder={args.decoder}", flush=True)

    cond_files = {}
    for d in args.gen_dirs:
        for f in sorted(glob.glob(os.path.join(d, "gen_*_s*.txt"))):
            cond = os.path.basename(f)[4:].split("_s")[0]
            cond_files.setdefault(cond, []).append(f)
    print(f"conditions with gen lists: {len(cond_files)}", flush=True)

    by_key = {}
    for i, m in enumerate(meta):
        by_key.setdefault(m["key2"], []).append(i)

    rows, skipped = [], []
    for cond, files in sorted(cond_files.items()):
        key2 = cond.replace("__", "||")
        sel = by_key.get(key2, [])
        if not sel:
            skipped.append((cond, "no units"))
            continue
        items = read_items(files[0], cap_per_side=args.cap)
        have = [(s, g) for s, g in items if g in gidx]
        if len(have) < 20:
            skipped.append((cond, f"only {len(have)} decodable"))
            continue
        local = {g: i for i, (_, g) in enumerate(have)}
        col = np.array([gidx[g] for _, g in have], dtype=np.int64)
        sub = X[np.array(sel), :][:, col].astype(np.float64)
        panel_idx = {p: [local[g] for g in gs if g in local] for p, gs in PANELS.items()}
        for k, u in enumerate(sel):
            res = dec.reconstruct(have, local, sub[k], task_index=args.task_index, rank_scope="sign")
            delta = np.asarray(res["delta"], dtype=np.float64)
            sc = {p: (float(delta[idx].mean()) if idx else float("nan")) for p, idx in panel_idx.items()}
            rows.append({
                "pb_id": meta[u]["pb_id"], "P_ID": meta[u]["P_ID"], "celltype": meta[u]["celltype"],
                "n_cells": meta[u]["n_cells"], "key2": key2, "cond": cond,
                "n_listed": len(items), "n_used": len(have),
                "n_panel": int(sum(len(v) for v in panel_idx.values())),
                **sc,
            })
        print(f"  {cond}: units={len(sel)} used={len(have)} total_rows={len(rows)}", flush=True)

    if not rows:
        print("FATAL: no units scored", file=sys.stderr)
        return 2
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out} rows={len(rows)} skipped={len(skipped)}")
    for c, why in skipped:
        print(f"  SKIP {c}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
