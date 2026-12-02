#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""符号约定检验：把模型输出的 `+/-` 整体取反后重解码，看相关性是否变好。

信号诊断显示：在真实 5% DE 基因上，模型预测符号只有 21.5% 正确（比抛硬币还差），
但 |pred| 与 |true| 的 Spearman 是 0.326（排序有信息）。这有两种解释：
  A. 模型符号确实不可信（能力问题）
  B. 我们对 `+GENE` 的符号映射反了（契约问题）

本脚本直接把 gen 文件里的符号取反再解码，比较 r_all / r_top5%：
若取反后显著变好 → 是 B（我们的映射反了，需要改 decoder 或解析层）。

CPU 秒级。用法：
    python code/scripts/analyze_signflip.py --data data/curated/norman_deep.npz \
        --run runs/20261202-1740-g3-norman-deep
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.metrics import pearson_delta  # noqa: E402
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402
from cellgemma_qa.replication.dataset import PerturbationDataset  # noqa: E402


def decode_mean(texts, dec, gene_index, ctrl, flip: bool):
    deltas = []
    for text in texts:
        items_raw, _ = parse_gene_list(text)
        items = []
        for s, g in items_raw:
            g = str(g).strip().upper()
            if g in gene_index:
                items.append((-int(s) if flip else int(s), g))
        if not items:
            continue
        res = dec.reconstruct(items, gene_index, ctrl, task_index=7,
                              rank_scope="sign", clamp_negative_baseline=True)
        deltas.append(np.asarray(res["delta"], dtype=np.float32))
    return np.mean(deltas, axis=0) if deltas else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--decoder", default="weights/decoders/norman")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    ds = PerturbationDataset.load_npz(args.data)
    dec = Decoder.from_dir(args.decoder)
    ctrl = ds.control_mean().astype(np.float32)
    gene_index = {g: i for i, g in enumerate(ds.genes)}
    run = Path(args.run)
    labels = sorted({p.name.rsplit("_s", 1)[0] for p in (run / "gen").glob("*.txt")})

    rows = []
    for lab in labels:
        texts = [p.read_text(encoding="utf-8", errors="replace")
                 for p in sorted((run / "gen").glob(f"{lab}_s*.txt"))]
        true = ds.true_delta(lab).astype(np.float32)
        thresh = float(np.quantile(np.abs(true), 0.95))
        mask = np.abs(true) >= max(thresh, 1e-6)
        rec = {"label": lab}
        for name, flip in (("as_is", False), ("flipped", True)):
            pred = decode_mean(texts, dec, gene_index, ctrl, flip)
            if pred is None:
                rec[name] = None
                continue
            rec[name] = {"r_all": float(pearson_delta(pred, true)),
                         "r_top5": float(pearson_delta(pred[mask], true[mask])),
                         "sign_acc_de": float((np.sign(pred[mask]) == np.sign(true[mask])).mean())}
        rows.append(rec)

    def mean_of(key, field):
        vals = [r[key][field] for r in rows if r.get(key)]
        return float(np.mean(vals)) if vals else float("nan")

    out = {"run": str(run), "n": len(rows)}
    for name in ("as_is", "flipped"):
        out[name] = {f: mean_of(name, f) for f in ("r_all", "r_top5", "sign_acc_de")}
    print(f"[as_is]   r_all={out['as_is']['r_all']:+.3f}  r_top5%={out['as_is']['r_top5']:+.3f}  "
          f"sign_acc={out['as_is']['sign_acc_de']:.3f}")
    print(f"[flipped] r_all={out['flipped']['r_all']:+.3f}  r_top5%={out['flipped']['r_top5']:+.3f}  "
          f"sign_acc={out['flipped']['sign_acc_de']:.3f}")
    target = Path(args.out) if args.out else run / "signflip.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
