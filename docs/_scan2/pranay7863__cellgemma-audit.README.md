# CellGemma Audit: Modality Siloing, Linear Subspace Rescue & Immuno-Sensitizing Drug Repurposing

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24750051.svg)](https://doi.org/10.5281/zenodo.24750051)
[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache%202.0-blue.svg)](LICENSE)
[![Paper: CC BY 4.0](https://img.shields.io/badge/Preprint-CC%20BY%204.0-green.svg)](https://doi.org/10.5281/zenodo.24750051)

Independent empirical stress-test, cross-lineage verification, and translational discovery study of Google DeepMind's **CellGemma** (`google/cellgemma-e4b`, Apache 2.0) across **665 single-cell simulations** in `KRAS` p.G12S / `STK11`-null / `SMARCA4`-null lung adenocarcinoma (**A549**) and chronic myeloid leukemia (**K562**).

**Preprint DOI:** [https://doi.org/10.5281/zenodo.24750051](https://doi.org/10.5281/zenodo.24750051)

---

## Key Findings

1. **The Modality Siloing Paradox:** Within A549's drug-trained domain, CellGemma clusters major oncology mechanisms sharply (`mTOR` AUROC `0.9624`, `MEK` `0.8560`, `CDK4/6` `0.8186`, `DNMT` `0.7782`; global shared-target AUROC `0.5951`, *p* = `1.18e-6`). Yet zero-shot cross-modality CRISPR → Drug target recovery collapses to chance in **both** lineages (A549 `0.5026`, *p* = `0.718`; K562 `0.5169`, *p* = `0.702`), alongside reproducible `NR3C1` agonist–antagonist polarity blindness.
2. **Linear Subspace Rescue & Its Necessary Condition:** A 12×12 supervised Ridge rotation under **strict zero-overlap Leave-One-Pathway-Out (LOPO)** cross-validation lifts unseen pathway recovery in A549 from `0.5026 → 0.6519` (500-permutation *p* = `0.0040`), rescuing held-out `MTOR` (`0.096 → 0.842`), `HDAC1` (`0.216 → 0.883`), `HDAC2` (`0.356 → 0.951`), `DNMT1` (`0.674 → 0.877`), and `CDK4` (`0.755 → 0.851`) and flipping `Dexamethasone` against `KD_NR3C1` from Rank `#15` to `#234/245`. Reverse-domain K562 validation proves linear rescue requires an in-distribution target drug manifold (`K562` OOD drug AUROC `0.5314` n.s. → LOPO `0.4617`).
3. **Zero-Label Epistemic Uncertainty & Dose Fragility:** 3-seed sampling controls (`temp = 0.7` mean cosine `0.873`) rule out sampling noise as the cause of low-dose collapse (`0.05 vs 5.0 uM`: `0.194`, Wilcoxon *p* = `0.0137`) and show 3-seed stability flags OOD failure (`KD_MTOR` `0.647` vs. core essential `KD_XPO1` `0.833`).
4. **100%-Penetrant Immuno-Sensitizers in `STK11`-Null A549:** After eliminating the `mean_delta_global` inflation trap (`44%` of naive top-25 Stage-2 hits had zero Stage-1 immune genes), 10-cell verification confirmed `10/10` single-cell penetrance with zero PD-L1/`VEGFA`/`TAP1`-loss trade-offs for **`Pitavastatin`** (`B2M↑` `10/10`, `CA12↓` `10/10`; 0 IO clinical trials), **`Ropivacaine` & `Levobupivacaine`** (`CALR↑` `20/20`, `SMAD3↓` `20/20`; 0 IO trials), and **`Trametinib`** (`B2M↑` `10/10`, `TGFB1↓` `10/10`), alongside **`Tucatinib`** (`B2M↑` `9/10`, `SERPINE1↓` `6/10`), while catching a 1-seed `GPNMB` artifact (`0/10`) for **`Temsirolimus`**.

---

## Repository Layout

```text
CellGemma/
├── README.md
├── cellgemma_colab_starter.ipynb         # Minimal Colab quickstart
├── experiment/
│   ├── RESEARCH_PROTOCOL.md              # Study design & statistical safeguards
│   ├── study_manifest.json               # Deterministic targets, signatures & stratified cells
│   ├── fda_drug_panel_245.csv            # 245 deduplicated FDA-approved Tahoe-100M drugs (SMILES)
│   ├── 01_cellgemma_phenocopy_colab.ipynb# Stages 0–3 main Colab notebook (480 runs)
│   └── 02_reviewer_proof_colab.ipynb     # Blocks A–C verification Colab notebook (185 runs)
├── COLAB RUN/results/phenocopy_v1/       # Raw JSONL predictions & CSV outputs (665 simulations)
└── paper/
    ├── MANUSCRIPT.md                     # Complete preprint manuscript (Markdown)
    ├── preprint.tex                      # bioRxiv / Overleaf LaTeX source
    ├── preprint.pdf                      # Compiled multi-page preprint PDF
    ├── run_stage4_stats.py               # Exact bootstrap, permutation & alignment statistics
    ├── make_figures.py                   # Figures 1–3 generator (PNG + SVG)
    ├── make_fig4.py                      # Figure 4 generator (PNG + SVG)
    ├── figures/                          # High-res 300 DPI PNG & vector SVG figures (1–4)
    ├── stats/                            # Summary JSONs & aligned phenocopy tables
    └── validation/                       # Reactome, ClinicalTrials.gov & Europe PMC archives
```

## Reproducing All Statistics & Figures Locally

> **Note:** Upstream Hugging Face data (`controls_sample.json`, `kg_sentences.json`, and `decoders/`) is excluded from git via `.gitignore` and auto-downloaded from [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) by the Colab notebooks. To re-run `paper/run_stage4_stats.py` from scratch locally, place `controls_sample.json` in `data/controls_sample.json`.

```bash
python paper/run_stage4_stats.py
uv run --with matplotlib --with numpy paper/make_figures.py
uv run --with matplotlib --with numpy paper/make_fig4.py
uv run --python 3.12 --with reportlab --with pillow paper/build_pdf.py
```

## Citation

```bibtex
@misc{mane2026cellgemma,
  title     = {Modality Siloing, Linear Subspace Rescue, and Multi-Cell Immuno-Sensitizing Drug Repurposing in CellGemma},
  author    = {Mane, Pranay Nitin},
  year      = {2026},
  month     = dec,
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24750051},
  url       = {https://doi.org/10.5281/zenodo.24750051},
  note      = {Stylomo AI Technologies Private Limited. Code: https://github.com/pranay7863/cellgemma-audit}
}
```

## Author & Affiliation
**Pranay Nitin Mane** — Stylomo AI Technologies Private Limited, Dhule, Maharashtra, India ([stylomo.com](https://stylomo.com) · `hello@stylomo.com`).

## License
CellGemma model weights are licensed under **Apache 2.0** by Google DeepMind (`google/cellgemma-e4b`). The manuscript and figures are licensed under **CC BY 4.0** (`Copyright (c) 2026 Stylomo AI Technologies Private Limited`), and all analysis code and notebooks are licensed under **Apache 2.0**. External database terms apply to Reactome, ClinicalTrials.gov, and Europe PMC retrieved metadata.

