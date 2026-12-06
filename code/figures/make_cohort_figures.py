"""Figures for the zuominglei cohort project (efficacy + fine-tune).

Inputs (produced by ``cohort.py``):
  features.csv   per (patient, group, celltype) features from several decoders
  auc.json       output of ``cohort.py efficacy``
  eval_ft.json   optional: zero-shot vs fine-tuned decoder comparison

Outputs under ``--out``:
  fig_efficacy_auroc.{png,pdf}     AUROC per decoder (with CI when available)
  fig_signature_heatmap.{png,pdf}  signature scores, patients x signatures
  fig_pred_vs_prior.{png,pdf}      model score vs prior score scatter
  fig_finetune.{png,pdf}           zero-shot vs fine-tuned NR (if eval given)

Run inside the cellgemma container (matplotlib is baked into the image):
  python code/figures/make_cohort_figures.py --features projects/drug-response/features.csv \
      --auc projects/drug-response/auc.json --out projects/drug-response/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = "#1e3a5f"
ACCENT = "#c05621"
GREY = "#8a8f98"


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.png/.pdf")


def fig_auroc(auc: dict, out: Path):
    labels, values, lows, highs = [], [], [], []
    for dec, d in (auc.get("by_decoder") or {}).items():
        if not isinstance(d, dict) or "auc" not in d:
            continue
        labels.append(dec)
        values.append(float(d["auc"]))
        lows.append(float(d.get("ci_low", d["auc"])))
        highs.append(float(d.get("ci_high", d["auc"])))
    if not labels:
        print("  skip auroc: no by_decoder results")
        return
    order = np.argsort(values)
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]
    lows = [lows[i] for i in order]
    highs = [highs[i] for i in order]
    lows = [min(l, v) for l, v in zip(lows, values)]
    highs = [max(h, v) for h, v in zip(highs, values)]
    err = [np.subtract(values, lows), np.subtract(highs, values)]

    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(labels) + 1.4))
    y = np.arange(len(labels))
    ax.barh(y, values, color=INK, height=0.6, xerr=err, ecolor="#f2b45a",
            error_kw={"capsize": 3, "lw": 1})
    ax.axvline(0.5, color=ACCENT, ls="--", lw=1)
    ax.text(0.515, -0.75, "chance", color=ACCENT, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("AUROC (patient-level grouped CV)")
    ax.set_title("Efficacy prediction by decoder", loc="left", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    _save(fig, out, "fig_efficacy_auroc")


def fig_signature_heatmap(features: pd.DataFrame, out: Path):
    sig_cols = [c for c in features.columns if c.startswith("sig_") or c.startswith("sigfrac_")]
    if not sig_cols:
        print("  skip heatmap: no signature columns")
        return
    key = features["patient"].astype(str) + "|" + features.get("celltype", "").astype(str)
    mat = features.groupby(key)[sig_cols].mean()
    z = (mat - mat.mean(0)) / (mat.std(0).replace(0, np.nan))
    z = z.fillna(0.0)
    vmax = float(np.nanmax(np.abs(z.values))) or 1.0

    fig, ax = plt.subplots(figsize=(min(12, 0.55 * len(sig_cols) + 3), 0.45 * len(z) + 1.6))
    im = ax.imshow(z.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(sig_cols)))
    short = {"sig_ifng_18": "IFN-g", "sig_cytolytic": "cytolytic", "sig_exhaustion": "exhaustion",
             "sig_antigen_presentation": "antigen pres.", "sig_t_cell_inflamed": "T-cell infl.",
             "sig_tgfb_exclusion": "TGFb excl.", "sig_proliferation": "prolif.",
             "sig_chemotherapy_damage": "chemo damage", "sig_apoptosis": "apoptosis", "sig_emt": "EMT"}
    ax.set_xticklabels([short.get(c, c.replace("sig_", "")) for c in sig_cols], rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(z)))
    ax.set_yticklabels(z.index, fontsize=8)
    for i in range(len(z)):
        for j in range(len(sig_cols)):
            _v = 0.0 if abs(z.values[i, j]) < 0.05 else z.values[i, j]
            ax.text(j, i, f"{_v:.1f}", ha="center", va="center", fontsize=6,
                    color="black" if abs(z.values[i, j]) < 0.6 * vmax else "white")
    fig.colorbar(im, ax=ax, shrink=0.6, label="z-score within signature")
    ax.set_title("Response signatures per patient x cell type", loc="left", fontsize=11)
    _save(fig, out, "fig_signature_heatmap")


def fig_pred_vs_prior(features: pd.DataFrame, out: Path):
    if "score" not in features.columns or "prior_corr" not in features.columns:
        print("  skip pred-vs-prior: need score and prior_corr")
        return
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for dec, g in features.groupby(features.get("decoder", pd.Series(["all"] * len(features)))):
        ax.scatter(g["prior_corr"], g["score"], s=18, alpha=0.75, label=str(dec))
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("corr(pred delta, prior delta)")
    ax.set_ylabel("efficacy score")
    ax.set_title("Model vs prior agreement", loc="left", fontsize=11)
    if features.get("decoder") is not None:
        ax.legend(frameon=False, fontsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    _save(fig, out, "fig_pred_vs_prior")


def fig_finetune(eval_ft: dict, out: Path):
    rows = eval_ft.get("folds") or []
    if not rows:
        print("  skip finetune: no folds")
        return
    labels = [r.get("patient", f"fold{i}") for i, r in enumerate(rows)]
    zero = [float(r.get("nr_zero", np.nan)) for r in rows]
    ft = [float(r.get("nr_ft", np.nan)) for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(max(4.2, 1.2 * len(rows) + 2), 3.6))
    ax.bar(x - 0.18, zero, 0.36, color=GREY, label="zero-shot decoder")
    ax.bar(x + 0.18, ft, 0.36, color=INK, label="fine-tuned decoder")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("NR vs mean-shift")
    ax.set_title("Fine-tuning by held-out patient", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    _save(fig, out, "fig_finetune")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--auc", required=True)
    ap.add_argument("--eval-ft", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    features = pd.read_csv(args.features)
    auc = json.loads(Path(args.auc).read_text(encoding="utf-8"))
    print(f"features: {len(features)} rows, {len(features.columns)} cols")
    fig_auroc(auc, out)
    fig_signature_heatmap(features, out)
    fig_pred_vs_prior(features, out)
    if args.eval_ft and Path(args.eval_ft).exists():
        fig_finetune(json.loads(Path(args.eval_ft).read_text(encoding="utf-8")), out)
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
