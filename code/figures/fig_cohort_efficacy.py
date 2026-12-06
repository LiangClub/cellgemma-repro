"""Figures for the zuominglei cohort: efficacy AUROC comparison + top features."""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="projects/zuominglei/efficacy.json", help="decoder-feature efficacy")
    ap.add_argument("--v2", default="projects/zuominglei/efficacy_v2.json", help="expression/gen features")
    ap.add_argument("--out", default="docs/figures/fig_cohort_efficacy")
    args = ap.parse_args()

    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # left: pooled AUROC of the models we tried
    bars = []
    if os.path.exists(args.v1):
        v1 = json.load(open(args.v1))
        bars.append(("decoder feats\nlogreg", v1.get("mean", np.nan)))
    if os.path.exists(args.v2):
        v2 = json.load(open(args.v2))
        for fam in ("expr", "gen", "both"):
            famd = v2["families"].get(fam)
            if not famd:
                continue
            for model in ("logreg", "rf", "gbdt"):
                m = famd.get(model, {}).get("mean")
                if m is not None:
                    bars.append((f"{fam}\n{model}", m))
    ax = axes[0]
    names = [b[0] for b in bars]
    vals = [b[1] for b in bars]
    colors = ["#4C72B0" if v >= 0.5 else "#C44E52" for v in vals]
    ax.bar(range(len(vals)), vals, color=colors)
    ax.axhline(0.5, color="k", lw=1, ls="--")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(names, fontsize=7)
    ax.set_ylabel("pooled AUROC (leave-one-patient-out)")
    ax.set_ylim(0, 1)
    ax.set_title("Efficacy prediction, 17 labelled patients", fontsize=10)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)

    # right: top univariate expression signatures
    ax = axes[1]
    if os.path.exists(args.v2):
        v2 = json.load(open(args.v2))
        uni = v2["families"].get("expr", {}).get("univariate_auc", {})
        top = sorted(uni.items(), key=lambda kv: -abs(kv[1] - 0.5))[:10]
        labels = [k.replace("expr_", "").replace("share_", "share ") for k, _ in top]
        vals = [v for _, v in top]
        ax.barh(range(len(vals))[::-1], vals, color="#55A868")
        ax.axvline(0.5, color="k", lw=1, ls="--")
        ax.set_yticks(range(len(vals))[::-1])
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_xlabel("univariate AUROC (in-sample)")
        ax.set_title("Baseline expression signatures", fontsize=10)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=200)
    print("wrote", args.out + ".png/.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
