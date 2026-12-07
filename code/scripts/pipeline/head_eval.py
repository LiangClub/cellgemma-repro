"""头部截断评估：只用生成列表的前 k 条喂 decoder，看 r 与符号是否变好。

背景：cellgemma-measured 报告 tahoe 可靠长度只有 167 条、k562 只有 62 条，
尾部基本是噪声。若真，则 head-only 应优于全列表。

用法（212 容器内）：
  python code/scripts/pipeline/head_eval.py \
    --pairs data/curated/zuominglei/pairs/cohort_pairs_v2.npz \
    --gen-dir data/curated/zuominglei/pairs/gen_cellline_queue \
    --decoder model/decoders_local/zuominglei/cellline_ho \
    --out projects/zuominglei/runs/head_eval_cellline
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code"))

from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def load_gen(gen_dir: Path, cond: str) -> list[tuple[int, str]]:
    """把条件的所有 gen 文件读成 [(sign, gene)]，按样本顺序拼接。"""
    out: list[tuple[int, str]] = []
    for f in sorted(gen_dir.glob(f"gen_{cond}_s*.txt")):
        text = f.read_text(encoding="utf-8", errors="ignore")
        items, _ = parse_gene_list(text)
        out.extend(items)
    return out


def decode(dec: Decoder, items, gene_index, x_base, task_index, head: int, scope: str) -> np.ndarray:
    use = items[:head] if head > 0 else items
    res = dec.reconstruct(use, gene_index, x_base=x_base, task_index=task_index,
                          rank_scope=scope, sign_clamp=True)
    return np.asarray(res["delta"], dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ks", default="0,20,50,100,167")
    ap.add_argument("--scope", default="sign", choices=["sign", "all"])
    ap.add_argument("--task", type=int, default=7)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(args.pairs, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    gene_index = {g: i for i, g in enumerate(genes)}
    pre = np.asarray(z["pre_pb"], dtype=np.float32).reshape(len(z["conds"]), -1)
    pert = np.asarray(z["pert_pb"], dtype=np.float32).reshape(len(z["conds"]), -1)
    conds = [str(c) for c in z["conds"]]
    x_ctrl = np.asarray(z["x_ctrl"], dtype=np.float32)

    dec = Decoder.from_dir(args.decoder)
    ks = [int(x) for x in args.ks.split(",")]
    rows = []
    for ci, cond in enumerate(conds):
        items = load_gen(Path(args.gen_dir), cond)
        true = pert[ci] - pre[ci]
        valid = np.abs(true) >= 0.05  # 只在明显变化的基因上评
        if items is None or not len(items):
            continue
        rec = {"cond": cond, "n_listed": len(items)}
        for k in ks:
            if k and len(items) < k:
                rec[f"k{k}"] = {"r": None, "n_use": len(items), "skipped": True}
                continue
            delta = decode(dec, items, gene_index, pre[ci], args.task, k, args.scope)
            n_use = len(items) if k == 0 else min(k, len(items))
            rec[f"k{k}"] = {
                "r": pearson(delta[valid], true[valid]),
                "sign_acc": float(np.mean(np.sign(delta[valid]) == np.sign(true[valid]))),
                "n_use": n_use,
            }
        rows.append(rec)

    summary = {}
    for k in ks:
        rs = [r[f"k{k}"]["r"] for r in rows if r[f"k{k}"].get("r") is not None]
        accs = [r[f"k{k}"]["sign_acc"] for r in rows if r[f"k{k}"].get("r") is not None]
        summary[f"k{k}"] = {
            "n": len(rs),
            "mean_r": float(np.nanmean(rs)) if rs else None,
            "mean_sign_acc": float(np.nanmean(accs)) if accs else None,
            "wins_vs_full": int(np.sum(np.array(rs) > summary.get("k0", {}).get("mean_r", -9)))
            if k != 0 and "k0" in summary else None,
        }
    (out / "summary.json").write_text(json.dumps({"summary": summary, "rows": rows},
                                                  ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
