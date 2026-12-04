"""符号钳制（sign clamp）重打分 + 打乱靶基因审计。

背景
----
社区在 HF discussion #9 报告：601 个正常收尾的 run 里，**50.8% 的 `+GENE` 被
ExpressionDecoder 解成负值、31.9% 的 `-GENE` 解成正值**；加一行符号钳制
（`+GENE` → δ≥0，`-GENE` → δ≤0）后 Norman PearsonΔ 从 +0.5016 抬到 +0.5560。

本脚本用已有的生成文件做**离线**对照（不重新跑模型）：

  1. 同一批 `gen_<target>_s*.txt`，分别用 `sign_clamp=False/True` 解码；
  2. 在 Wilcoxon DEG 掩码上算 Pearson Δ（pred vs true）；
  3. 同时算 mean-shift（`delta_cell`）基线与断点；
  4. **打乱靶基因审计**：把 pred_t 与另一个 target 的 true_delta 求相关，
     如果与打乱后的相关性不下降，说明预测没有基因特异性（
     `cellgemma-brain` 的失败模式正是「随机配错靶基因，得分不变」）。

用法
----
    python code/scripts/sign_clamp_eval.py \
        --run projects/reproduction/runs/20261203-1630-paper-norman \
        --decoder model/decoders/norman --task-index 0
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from cellgemma_qa.decoder import Decoder
from cellgemma_qa.metrics import pearson_delta

EPS = 1e-12
_GENE_RE = re.compile(r"^[+-][A-Za-z0-9][A-Za-z0-9.\-]*$")


def parse_gen(path: Path) -> list[tuple[int, str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    tokens = text.replace("\n", " ").split()
    out: list[tuple[int, str]] = []
    for tok in tokens:
        if len(tok) < 2 or tok[0] not in "+-" or not _GENE_RE.match(tok):
            continue
        s = 1 if tok[0] == "+" else -1
        out.append((s, tok[1:].upper()))
    return out


def corr_on_mask(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() < 20:
        return float("nan")
    a = pred[mask].astype(np.float64)
    b = truth[mask].astype(np.float64)
    if a.std() < EPS or b.std() < EPS:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser(description="sign clamp 重打分 + 打乱靶基因审计")
    ap.add_argument("--run", required=True, help="含 gen_<target>_s*.txt 与 vectors_<target>.npz 的 run 目录")
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--scope", default="sign", choices=["sign", "all"])
    ap.add_argument("--mask", default="wilcoxon", choices=["wilcoxon", "fdr", "either", "all"],
                    help="评估掩码；vectors npz 里只有 wilcoxon_mask，其余退化为 wilcoxon")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run = Path(args.run)
    dec = Decoder.from_dir(args.decoder)
    npzs = sorted(run.glob("vectors_*.npz"))
    if not npzs:
        print(f"没有 vectors_*.npz: {run}")
        return 1

    rows: list[dict[str, Any]] = []
    preds: dict[str, np.ndarray] = {}
    truths: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}

    for zp in npzs:
        target = zp.stem.replace("vectors_", "")
        z = np.load(zp, allow_pickle=True)
        genes = [str(g) for g in z["genes"]]
        idx = {g: i for i, g in enumerate(genes)}
        mask = z["wilcoxon_mask"].astype(bool)
        true_delta = z["true_delta"].astype(np.float32)
        delta_cell = z["delta_cell"].astype(np.float32)
        x_ctrl = z["x_ctrl"].astype(np.float32)

        gens = sorted(run.glob(f"gen_{target}_s*.txt"))
        if not gens:
            print(f"[skip] {target}: 无 gen 文件")
            continue

        acc = {"noclamp": np.zeros(len(genes), np.float64), "clamp": np.zeros(len(genes), np.float64)}
        listed = {"noclamp": 0, "clamp": 0}
        for gf in gens:
            items = parse_gen(gf)
            for mode, flag in (("noclamp", False), ("clamp", True)):
                out = dec.reconstruct(items, idx, x_ctrl, task_index=args.task_index,
                                      rank_scope=args.scope, sign_clamp=flag)
                acc[mode] += out["delta"]
                listed[mode] += out["n_genes"]
        n = len(gens)

        pred_nc = acc["noclamp"] / n
        pred_c = acc["clamp"] / n
        row = {
            "target": target,
            "n_generations": n,
            "n_listed": round(listed["noclamp"] / n, 1),
            "deg": int(mask.sum()),
            "r_noclamp": corr_on_mask(pred_nc, true_delta, mask),
            "r_clamp": corr_on_mask(pred_c, true_delta, mask),
            "r_baseline": corr_on_mask(delta_cell, true_delta, mask),
        }
        rows.append(row)
        preds[target] = pred_c
        truths[target] = true_delta
        masks[target] = mask

    if not rows:
        print("没有可用样本")
        return 1

    # 打乱靶基因审计：pred_t vs true_s (s != t)
    shuffled: list[dict[str, Any]] = []
    keys = list(preds)
    for t in keys:
        vals = []
        for s in keys:
            if s == t:
                continue
            # 用共同基因才对得上；不同 target 的基因表相同，这里直接按索引比
            if truths[s].shape != truths[t].shape:
                continue
            vals.append(corr_on_mask(preds[t], truths[s], masks[t]))
        vals = [v for v in vals if np.isfinite(v)]
        if vals:
            shuffled.append({"target": t, "r_shuffled_mean": float(np.mean(vals))})
    shuffled_map = {d["target"]: d["r_shuffled_mean"] for d in shuffled}

    def mean_of(key: str) -> float:
        vals = [r[key] for r in rows if np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    print(f"\n== sign clamp 对照（task {args.task_index}, scope {args.scope}）==")
    print(f"{'target':10s} {'n_gen':>5s} {'listed':>7s} {'DEG':>6s} {'r_noclamp':>10s} {'r_clamp':>8s} "
          f"{'baseline':>9s} {'shuffled':>9s}")
    for r in rows:
        print(f"{r['target']:10s} {r['n_generations']:5d} {r['n_listed']:7.1f} {r['deg']:6d} "
              f"{r['r_noclamp']:10.3f} {r['r_clamp']:8.3f} {r['r_baseline']:9.3f} "
              f"{shuffled_map.get(r['target'], float('nan')):9.3f}")
    print(f"{'mean':10s} {'':5s} {'':7s} {'':6s} {mean_of('r_noclamp'):10.3f} "
          f"{mean_of('r_clamp'):8.3f} {mean_of('r_baseline'):9.3f}")

    summary = {
        "run": str(run),
        "task_index": args.task_index,
        "scope": args.scope,
        "rows": rows,
        "mean": {
            "r_noclamp": mean_of("r_noclamp"),
            "r_clamp": mean_of("r_clamp"),
            "r_baseline": mean_of("r_baseline"),
            "r_shuffled_mean": float(np.mean([d["r_shuffled_mean"] for d in shuffled])) if shuffled else None,
        },
        "shuffled": shuffled,
    }
    out_path = Path(args.out) if args.out else run / "sign_clamp.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
