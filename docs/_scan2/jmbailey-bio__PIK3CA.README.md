# PIK3CA Verified AI Target-Triage

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24911693.svg)](https://doi.org/10.5281/zenodo.24911693) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Reproducible computational oncology, breast-cancer-stratified pharmacovigilance, and 3D cryo-EM/crystal structure-guided allosteric PROTAC audit for ***PIK3CA*** (`ENSG00000121879`, UniProt `P42336`, p110α) in HR+/HER2− breast cancer.

**Author:** Jacob M. Bailey (`Independent Researcher`) — [ORCID 0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772) | **Preprint DOI:** [10.5281/zenodo.24911693](https://doi.org/10.5281/zenodo.24911693)  
**Preprint:** [`PIK3CA_Verified_AI_Target_Triage_Preprint.pdf`](PIK3CA_Verified_AI_Target_Triage_Preprint.pdf) ([Markdown source](PIK3CA_Verified_AI_Target_Triage_Preprint.md))

---

## Key Empirical Findings

1. **Foundation-Model Audit vs. Three Human Breast Cancer RNA-Seq Cohorts (`90` Loaded / `82` Contrast / `54` Table 2 Profiles: `GSE255765`, `GSE345875` [TNBC], `GSE207514`) & Broad DepMap (`N = 1,208`):**
   * Exposed a systematic `CellGemma` (`pratikgx/cellgemma-e4b-MLX-8bit`) sign-inversion error predicting `−AKT1` (`8/9`), `−FOXO3` (`8/9`), `−CCND1` (`8/9`), `−ERBB3` (`7/9`), `−PIK3CA` (`6/9`), and `−PTEN` (`5/9`) mRNA collapse; empirical breast cancer RNA-seq confirmed compensatory `ERBB3` (`+0.52` to `+0.89*` in luminal MCF-7/T47D vs. flat `+0.05`/`+0.17` in TNBC SUM159), `FOXO1` (`+0.40` to `+1.04***` in luminal MCF-7/T47D; `+1.09` to `+1.20` in TNBC SUM159), `FOXO3` (`+0.15` to `+0.48*` in luminal MCF-7/T47D; `+0.21` to `+0.62` in TNBC SUM159), `INSR` (`+0.35` to `+1.15***`), and `PTEN` (`+0.33*` to `+0.62***` in MCF-7/SUM159 vs. `−0.09` in pooled T47D) rebound, with `PIK3CA` at `−0.01` to `+0.73`.
   * Validated FOXO negative-regulator induction (`PIK3IP1` `+1.04*` to `+2.74`, `TXNIP` `+0.50` to `+2.46`) and deep *de novo* lipogenesis collapse (`SCD` `−0.85*` to `−2.15***`, `ACLY` `−0.05` to `−0.71***`).
   * Demonstrated in `GSE255765` that while giredestrant alone lowers `CCND1` (`−1.16***`) and `MKI67` (`−0.67**`), the full **`palbociclib + giredestrant + inavolisib` triplet** drives the deepest suppression (`MKI67 −2.42***`, `CCND1 −1.44***`, `PGR −3.22***`, `PIM1 −1.02***`) yet leaves `INSR` (`+1.15***`), `ERBB3` (`+0.89*`), and `MCL1` (`+0.35**`) elevated—matching Broad DepMap breast *PIK3CA*-dependent dominance (`N = 29` of `53` breast lines) of `CCND1` (`96.6%`, median `−1.79`), `CDK4` (`86.2%` vs. `CDK6` `20.7%`), and `MCL1` (`75.9%`, breast `r = +0.352` vs. `BCL2` `0.0%`), alongside top `N = 53` lineage correlations `ERBB2` (`r = +0.735`), `FOXA1` (`r = +0.664`), and `ERBB3` (`r = +0.623`).
2. **Strictly Breast-Cancer-Stratified OpenFDA FAERS (`N = 325,567`) & Pure DKA vs. DKA/HHNKS SGLT2i DDIs:**
   * **SGLT2i + PI3Kα/AKT Ketoacidosis Disproportionality:** Separating strict **Pure DKA** (3 ketoacidosis PTs) from the 5-PT **DKA/HHNKS** composite confirmed markedly elevated Pure DKA reporting odds with SGLT2i vs. metformin-only both **strictly within breast cancer (`19.27%` [21/109] vs. `4.65%` [18/387], `OR = 4.89`, `p = 5.30 × 10⁻⁶`)** and **globally (`17.52%` [24/137] vs. `4.44%` [24/541], `OR = 4.58`, `p = 1.49 × 10⁻⁶`; composite DKA/HHNKS global `OR = 6.04`, `p = 5.79 × 10⁻¹⁰`, breast-only `OR = 7.02`, `p = 1.09 × 10⁻⁹`)**—driven by alpelisib (`Pure DKA` global `OR = 8.52`, `p = 2.79 × 10⁻⁷`) and inavolisib (global `Pure DKA` `p = 0.054` NS, `DKA/HHNKS` `p = 0.104` NS; breast-only `Pure DKA` `OR = 4.93`, `p = 0.029`), whereas `7/8` capivasertib + SGLT2i composite events were non-ketotic HHNKS (imprecise strict Pure DKA `1/41` vs. `2/63`, `OR = 0.76 [0.07–8.69]`, `p = 1.00` NS). Despite `50.4%` concurrent metformin co-reporting (consistent with possible treatment channeling) and `9.30%` background non-PI3K SGLT2i DKA reporting, Piqray Section 2.3 Table 3 Footnote 2 lists SGLT2is while Sections 5 and 7 of all three 2026 labels contain zero SGLT2i ketoacidosis warnings and zero mentions of ketone testing anywhere in full prescribing information.
   * **Capivasertib SCAR (Unlabeled SJS/TEN) & High Fatal DKA Share:** Capivasertib led breast-cancer `SCAR_Only` (`4.74%`, `89/1,877`, `ROR 24.59 [19.61–30.83]`, `IC025 +3.87`; `82` erythema multiforme, `18` SJS, `4` DRESS, `1` TEN globally; SJS/TEN completely omitted from 2026 Truqap Section 5.3) and carried `30.6%` (`37/121`) global DKA/HHNKS report-level death flag (`34.3%` [`36/105`] for Pure DKA; median start-to-stop/receipt duration `10.0–11.0 d`).
   * **Global Any-Role Regimen Contrasts:** Inavolisib + palbociclib (`N = 426`, `281` co-reporting fulvestrant) vs. alpelisib + fulvestrant (`N = 1,405`) showed higher reporting odds for neutropenia (`OR = 4.50` / `3.96×` share, `p = 1.44 × 10⁻¹⁴`) and stomatitis (`OR = 2.04` / `1.92×` share, `p = 2.56 × 10⁻⁴`), lower broad rash/SCAR reporting odds (`OR = 0.16`, `80.7%` lower share, `p = 5.48 × 10⁻¹⁷`; `0/471` breast SCAR reports for inavolisib), and wide CIs inconclusive for glycemic equivalence.
3. **10-Structure (`11`-Site) `2.20–3.31 Å` Cryo-EM/Crystal Allosteric SASA, `p85α` Ablation & RDKit PROTACs:**
   * Quantified complete ATP-site (`V851`/`Q859`) vs. cryptic allosteric (`L911`/`F937`/`D1018`) orthogonality across **10 unique PDB structures (`11` sites: `4JPS`, `7PG6`, `8EXV`, `26NH`, `9XW2`, `9XVY`, `26OH`, `9XW8`, `8TGD`, `9XW5`)**; direct `p85α` coordinate ablation showed **`0.0%` direct `p85α` SASA occlusion** (`6.11–9.97 Å` distal) in the modeled heterodimers, pointing to proposed **`p110α` activation-loop (`residues 944–952`, `E950`/`R951`) gating** burying `STX-478` (`1.3–1.8%` total SASA, `N4` `0.0–17.6%`, `2.83–2.94 Å` polar contacts with `E950`/`R951` and catalytic-loop `D915`) vs. `RLY-2608` (`26NH C38` `43.9%`, `9XW2` `70.5%`, `9XVY` `36.1%`).
   * Mapped a dual-subunit allosteric ubiquitination hemisphere (`8–14` `p110α` lysines plus `3–8` `p85α` lysines at `13.7–29.5 Å` vs. `0` `p85α` lysines within `30 Å` of ATP-site exits in heterodimers) and programmatically verified six zero-aliphatic-basic-amine (`BasN = 0`) PROTAC designs anchored strictly at their measured CCD exit atoms (`C38`, `N4`, `X3N C1`, `1LT C6`), led in allosteric compactness by **`PIK3CA-PROTAC-3` (`STX-CRBN`, `MW 813.74 Da`, `cLogP 3.77`, `TPSA 191.3 Å²`)** alongside non-IMiD VHL designs **`PIK3CA-PROTAC-4`/`2`**.

---

## Repository Contents & Reproducibility

| Script | Output Dataset / Figure | Purpose |
|---|---|---|
| [`depmap_pik3ca_analysis.py`](depmap_pik3ca_analysis.py) | [`depmap_pik3ca_codependencies.csv`](depmap_pik3ca_codependencies.csv) | Broad DepMap CRISPR essentiality (`N = 1,208`; `29/53` breast *PIK3CA*-dep lines) |
| [`geo_pik3ca_audit.py`](geo_pik3ca_audit.py) | [`geo_pik3ca_audit_results.csv`](geo_pik3ca_audit_results.csv) | 3-cohort human breast cancer bulk RNA-seq audit (`90` loaded profiles) |
| [`faers_pik3ca_analysis.py`](faers_pik3ca_analysis.py) | [`faers_pik3ca_results.csv`](faers_pik3ca_results.csv) | Global & breast-cancer FAERS disproportionality (`Pure_DKA` & `DKA_HHNKS`), Fisher DDIs, case severity & full 2026 labels |
| [`pdb_pik3ca_structure_sasa.py`](pdb_pik3ca_structure_sasa.py) | [`pik3ca_pdb_sasa_summary.csv`](pik3ca_pdb_sasa_summary.csv), [`pik3ca_pdb_lysines.csv`](pik3ca_pdb_lysines.csv) | `2.20–3.31 Å` atomic contacts, `p85α` coordinate ablation & 160-pt Shrake–Rupley SASA (`p110α` + `p85α`) |
| [`validate_pik3ca_protacs_rdkit.py`](validate_pik3ca_protacs_rdkit.py) | [`pik3ca_protac_candidates.csv`](pik3ca_protac_candidates.csv), `figures/Figure4_PIK3CA_PROTAC_2D_Structures.png` | Exact CCD SMILES, programmatic 3D exit-atom verification & 6 RDKit-validated PROTACs + 2D grid |
| [`make_pik3ca_figures.py`](make_pik3ca_figures.py) | `figures/Figure1..3.png` | 300-DPI publication figures dynamically loaded exclusively from tracked CSVs |
| [`build_pdf.py`](build_pdf.py) | [`PIK3CA_Verified_AI_Target_Triage_Preprint.pdf`](PIK3CA_Verified_AI_Target_Triage_Preprint.pdf) | Headless Chrome HTML-to-PDF typeset preprint compiler |

### Quick Re-Run (Python 3.12 via `uv`)

```bash
uv run --python 3.12 python depmap_pik3ca_analysis.py
uv run --python 3.12 --with pandas --with numpy --with scipy python geo_pik3ca_audit.py
uv run --python 3.12 --with scipy python faers_pik3ca_analysis.py
uv run --python 3.12 python pdb_pik3ca_structure_sasa.py
uv run --python 3.12 --with rdkit --with pillow python validate_pik3ca_protacs_rdkit.py
uv run --python 3.12 --with matplotlib --with numpy python make_pik3ca_figures.py
uv run --python 3.12 --with markdown python build_pdf.py
```

## License

MIT License — Copyright (c) 2026 Jacob M. Bailey. See [`LICENSE`](LICENSE).

