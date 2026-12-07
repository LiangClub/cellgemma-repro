# Verified AI Target-Triage: *MEN1* (`ENSG00000133895`, Menin–KMT2A)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24910051.svg)](https://doi.org/10.5281/zenodo.24910051) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Reproducible analysis scripts, datasets, 300-DPI figures, and preprint manuscript accompanying:

> **Empirical Auditing of Foundation Perturbation Models, AML-Stratified Post-Marketing Pharmacovigilance, and 1.25–2.00 Å Structure-Guided Pan-Mutant PROTAC Design for *MEN1* (Menin–KMT2A) in Acute Myeloid Leukemia**  
> Jacob M. Bailey ([ORCID 0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772) | `jacob.michael.bailey@gmail.com`) | **Preprint DOI:** [10.5281/zenodo.24910051](https://doi.org/10.5281/zenodo.24910051)

## Key Documents
* **Preprint Manuscript (Markdown & Typeset PDF):** [MEN1_Verified_AI_Target_Triage_Preprint.md](MEN1_Verified_AI_Target_Triage_Preprint.md) | [MEN1_Verified_AI_Target_Triage_Preprint.pdf](MEN1_Verified_AI_Target_Triage_Preprint.pdf)

## Figures (300 DPI)
* `figures/Figure1_MEN1_DepMap_and_AML_Audit.png` — Broad DepMap myeloid *MEN1* co-dependencies (`N = 12` AML lines) + 3-cohort human AML perturbation heatmap (`GSE281506`, `GSE315341` 11 paired primary AML patients, `GSE309882` in vivo PDXs; 129 samples).
* `figures/Figure2_MEN1_Stratified_FAERS_Forest_Plot.png` — Strictly AML-stratified (`N = 63,295`) active-comparator FAERS forest plot + exact Fisher's exact real-world DDI contrasts (`Revumenib + Azoles`, `Revumenib + Venetoclax`, `Revumenib vs. Ziftomenib`).
* `figures/Figure3_MEN1_3D_Resistance_and_Degrader_Map.png` — `PDB 9WNA`/`9WKV`/`9PY8` 160-point Shrake–Rupley Menin surface-lysine reach map + RDKit `TPSA` vs. `cLogP` hERG/QTc mitigation map.
* `figures/Figure4_MEN1_PROTAC_2D_Structures.png` — RDKit 2D chemical structures of clinical Menin inhibitors (`Revumenib`, `Ziftomenib`, `Bleximenib`, `Enzomenib`) and six pan-mutant Menin PROTACs.

## Reproducing All Analyses

Requires Python 3.9+ and [`uv`](https://github.com/astral-sh/uv) (for `rdkit`, `scipy`, `matplotlib`, `numpy`, `markdown`, `pillow`).

```bash
# 1. Broad DepMap MEN1 co-dependency audit (N = 1,208 cell lines)
python3 depmap_men1_analysis.py

# 2. Multi-cohort human AML & PDX RNA-seq audit (GSE281506, GSE315341, GSE309882)
uv run --with scipy python3 geo_men1_audit.py

# 3. Global & AML-stratified OpenFDA FAERS disproportionality + co-admin DDIs
python3 faers_men1_analysis.py

# 4. 1.25-2.00 A 3D crystal SASA audit (7UJ4, 9PY8-9PYA, 9WKU-9WNA) & RDKit PROTACs
python3 pdb_men1_structure_sasa.py
uv run --with rdkit --with pillow python3 validate_men1_protacs_rdkit.py

# 5. Regenerate 300-DPI figures and compile the typeset PDF manuscript
uv run --with matplotlib --with numpy python3 make_men1_figures.py
uv run --with markdown python3 build_pdf.py
```

## Generated Datasets (CSV)
* `depmap_men1_codependencies.csv` — Broad DepMap CRISPR co-dependencies across `354` *MEN1*-dependent and `12` myeloid/AML lines.
* `geo_men1_audit_results.csv` — CPM, `log2FC`, exact Mann–Whitney U / paired Wilcoxon `p`, and BH-FDR `q` across 35 markers × 6 contrasts (`129` samples).
* `faers_men1_results.csv` — Global (`N = 21.05M`), AML-only (`N = 63,295`), and real-world co-administration FAERS 2×2 statistics.
* `men1_pdb_sasa_summary.csv` — Resistance-residue distances and 160-point Shrake–Rupley exit-vector & surface-lysine SASA across 8 human Menin crystals.
* `men1_protac_candidates.csv` — RCSB CCD-verified clinical Menin inhibitors and 6 RDKit-validated pan-mutant Menin PROTAC SMILES.

