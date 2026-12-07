# CellGemma Open Repurposing — Off-Patent Generics & Theoretical Evolved Redesigns

> **License: [CC BY 4.0](LICENSE) — Free for any use (commercial or non-commercial) with attribution.**
> **Inference Acceleration Recipe Included:** Full end-to-end speedup specification (`~4,030×` lossless BF16 Judge, `~430,000×–832,000×` Scout, and `~9.3B×` archive rescoring) is documented in [`docs/CELLGEMMA_FAST_RECIPE.md`](docs/CELLGEMMA_FAST_RECIPE.md).
> **Preclinical Research & *In Silico* Hypothesis Generation Only:**
> All results in this repository are **computer-simulated predictions** generated using Google DeepMind's open-weights virtual cell model ([`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b), Apache 2.0) across public human cell baselines (`Tahoe-100M` A549, `Broad DepMap 24Q4`, and **Human Protein Atlas** non-cancerous primary human single-cell tissues). They are **not** medical advice or proven clinical treatments. Every candidate requires independent wet-lab validation.

---

## Two Strictly Separated Discovery Lists

To keep existing repurposable medicines cleanly separated from hypothetical new chemistry, this repository is divided into **two completely distinct lists and file sets**:

| List | What It Contains | Real / Approved Drug? | Machine-Readable Files |
| :--- | :--- | :---: | :--- |
| **LIST 1: Existing Off-Patent Generic Drugs** | Strictly off-patent / generic approved & historical small molecules screened directly against cancer (including all 192 Broad DepMap subtypes & 18 translational axes) and non-cancer primary human Long-COVID baselines | **Yes** *(already manufactured; ready for direct in vitro repurposing tests)* | [`data/generics_pan_oncology_192subtypes.csv`](data/generics_pan_oncology_192subtypes.csv) *(All 192 DepMap Subtypes)*<br>[`data/generics_pan_oncology_18dimensions.csv`](data/generics_pan_oncology_18dimensions.csv) *(18 Oncology Dimensions)*<br>[`data/screened_offpatent_library.csv`](data/screened_offpatent_library.csv) *(Full 2,440 Oncology Catalog)*<br>[`data/generics_12cancer_depmap.csv`](data/generics_12cancer_depmap.csv) *(12 Cancers)*<br>[`data/top_generic_candidates.csv`](data/top_generic_candidates.csv) *(A549)*<br>[`data/generics_longcovid_primary_9endotypes.csv`](data/generics_longcovid_primary_9endotypes.csv) *(9 Long-COVID Endotypes — 27 Primary Human Cells)* |
| **LIST 2: Theoretical Evolved Molecular Redesigns** | **SEPARATE LIST** — brand-new hypothetical molecules evolved *in silico* by breeding & modifying off-patent generic scaffolds | **NO** *(untested computational blueprints; require synthesis & full preclinical testing)* | [`data/evolved_redesigns_12cancer_36cell.csv`](data/evolved_redesigns_12cancer_36cell.csv) *(12 Cancers)*<br>[`data/evolved_redesigns_a549.csv`](data/evolved_redesigns_a549.csv) *(A549)*<br>[`data/evolved_redesigns_longcovid_primary_22survivors.csv`](data/evolved_redesigns_longcovid_primary_22survivors.csv) *(9 Long-COVID Endotypes — 27 Primary Human Cells)* |

**Strict IP-Safe Policy:** All generic lists include **only off-patent / generic and historical off-patent compounds** (explicitly excluding patented clinical drugs). All evolved redesigns in List 2 are derived from off-patent generic seed pools and released freely under **CC BY 4.0**.

---

# LIST 1: Existing Off-Patent Generic Drugs (Repurposing Candidates)

## 1A. 12-Cancer (8 Pediatric + 4 Deadliest Adult) × 36 DepMap Cell Lines Screen

Screened **12,136 clinical small molecules** across **36 real Broad DepMap 24Q4 cancer cell lines** (3 independent cell lines per cancer = `443,952` simulations), followed by 3-cell exact confirmation, 3-point dose-response (`0.05 / 0.5 / 5.0 µM`), anonymized-SMILES faithfulness checks (`Compound_X` cosine `0.96–0.999`), and Blood-Brain Barrier (`BBB`) filtering for all 4 brain/CNS cancers.

Full 60-hit table (Top 5 clean off-patent organic generics per cancer): [`data/generics_12cancer_depmap.csv`](data/generics_12cancer_depmap.csv) · [`data/generics_12cancer_depmap.json`](data/generics_12cancer_depmap.json)

| Cancer (3 Real DepMap Cell Lines) | Cohort | BBB Filter | #1 Off-Patent Generic (`Score`, Lines) | #2 Off-Patent Generic (`Score`, Lines) | #3 Off-Patent Generic (`Score`, Lines) |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **High-Grade Glioma / DIPG** (`KNS-42, KG-1-C, PFSK-1`) | Pediatric | **Yes** | **Nomegestrol** (`+7.90`, `3/3`, `mono ✓`) | **Tiopronin** (`+5.29`, `1/3`) | **Mofezolac** (`+4.71`, `3/3`) |
| **Neuroblastoma (`MYCN`-amp)** (`IMR-32, SK-N-BE(2), KELLY`) | Pediatric | No | **Adenosine** (`+9.74`, `3/3`, `mono ✓`) | **Abiraterone Acetate** (`+8.27`, `3/3`, `mono ✓`) | **Bupropion** (`+7.97`, `3/3`, `mono ✓`) |
| **Osteosarcoma** (`U-2 OS, 143B, Saos-2`) | Pediatric | No | **Furosemide** (`+10.26`, `3/3`) | **Labetalol** (`+7.21`, `3/3`) | **Doxycycline** (`+6.75`, `3/3`) |
| **Medulloblastoma Group 3** (`D283, D341, D425`) | Pediatric | **Yes** | **Nomegestrol** (`+5.66`, `3/3`) | **Tolbutamide** (`+5.58`, `3/3`, `mono ✓`) | **Chlorphenoxamine** (`+3.94`, `3/3`) |
| **Ewing Sarcoma** (`A-673, SK-N-MC, EW8`) | Pediatric | No | **Atazanavir** (`+8.13`, `3/3`) | **Doxycycline** (`+8.11`, `3/3`) | **Furosemide** (`+7.97`, `3/3`) |
| **Rhabdomyosarcoma** (`RH-30, RH-41, RD`) | Pediatric | No | **Furosemide** (`+8.32`, `3/3`, `mono ✓`) | **Voriconazole** (`+8.07`, `3/3`, `mono ✓`) | **Cloxacillin** (`+6.07`, `3/3`, `mono ✓`) |
| **ATRT** (`BT-12, BT-16, CHLA-06`) | Pediatric | **Yes** | **Voriconazole** (`+5.53`, `2/3`, `mono ✓`) | **Nomegestrol** (`+5.31`, `3/3`, `mono ✓`) | **Tetracaine** (`+5.06`, `3/3`) |
| **Pediatric AML** (`MV4-11, THP-1, BDCM`) | Pediatric | No | **Furosemide** (`+15.61`, `3/3`) | **Terfenadine** (`+14.27`, `3/3`, `mono ✓`) | **Bisoprolol** (`+13.97`, `3/3`) |
| **Glioblastoma (GBM)** (`U-87 MG, U-251 MG, T98G`) | Adult | **Yes** | **Brimonidine** (`+8.46`, `3/3`, `mono ✓`) | **Carbamazepine** (`+7.91`, `3/3`, `mono ✓`) | **Gemfibrozil** (`+7.11`, `2/3`) |
| **Pancreatic Ductal Adenocarcinoma (PDAC)** (`PANC-1, MIA PaCa-2, AsPC-1`) | Adult | No | **Furosemide** (`+12.71`, `3/3`, `mono ✓`) | **Carbamazepine** (`+8.97`, `3/3`) | **Abiraterone Acetate** (`+8.29`, `3/3`, `mono ✓`) |
| **Triple-Negative Breast Cancer (TNBC)** (`MDA-MB-231, BT-549, Hs 578T`) | Adult | No | **Furosemide** (`+6.68`, `3/3`) | **Propranolol** (`+3.66`, `3/3`) | **Meglumine** (`+2.92`, `3/3`) |
| **Small-Cell Lung Cancer (SCLC)** (`NCI-H82, NCI-H69, NCI-H524`) | Adult | No | **Furosemide** (`+12.48`, `3/3`, `mono ✓`) | **Medrogestone** (`+11.95`, `3/3`, `mono ✓`) | **Bendroflumethiazide** (`+10.30`, `3/3`, `mono ✓`) |

> **Built-in Biological Sanity Checks:** Unprompted by oncology labels, the screen recovered **Lenalidomide** (`#4` in Pediatric AML at `+13.87`, `3/3`, `mono ✓`), **Propranolol** (`#2` in Adult TNBC, currently in active TNBC clinical trials), **Carbamazepine** (`#2` in Adult GBM, already given to GBM patients for seizures), and **Isotretinoin** (`#1` in Stage-1 `IMR-32` Pediatric Neuroblastoma, the real FDA standard-of-care differentiation agent).
>
> **Full Screened Catalog & Loop-Diuretic Cross-Check (`Furosemide` vs. `Bumetanide`):** For complete cross-validation, all **2,440 clean off-patent organic compounds** screened—with canonical SMILES, RDKit properties, and complete Stage-1 mean scores across all 16 oncology programs (4 A549 + 12 cancers)—are published in [`data/screened_offpatent_library.csv`](data/screened_offpatent_library.csv). Notably, all 5 off-patent loop diuretics (`Furosemide`, `Bumetanide`, `Torsemide`, `Piretanide`, `Ethacrynic Acid`) were screened: **Bumetanide** does *not* match Furosemide in PDAC (`19%`), AML (`1%`), GBM (`13%`), or SCLC (`54%`), whereas structural cousin **Piretanide** scores `91–100%` in 10/12 cancers—ruling out a simple NKCC1/2 diuretic effect and highlighting why Furosemide's pan-cancer dominance should be wet-lab cross-checked directly against Bumetanide and Piretanide (full breakdown in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md#5-class-cross-validation--pan-cancer-caution-furosemide-vs-bumetanide-loop-diuretics)).

---

## 1B. Lung Adenocarcinoma (`A549`) Immunotherapy & Antigen-Sensitization Generics

Screened **12,136 clinical small molecules** across **10 maximally diverse Tahoe A549 single-cell baselines** (`123,376` simulations). Full table & literature audit: [`data/top_generic_candidates.csv`](data/top_generic_candidates.csv) · [`data/top_generic_candidates.json`](data/top_generic_candidates.json) · [`docs/NOVELTY_AUDIT.md`](docs/NOVELTY_AUDIT.md).

### GPNMB CAR-T Antigen Sensitization *(Turn ON `GPNMB` from `0.00` baseline, low UPR stress)*
| Compound | Status | Net Score | UPR Stress | Cells + | Novelty Audit |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Mephenesin** | Ph4 FDA Generic | **`+14.48`** | `2.22` | `10/10` | 🟢 **Novel *in silico*** *(active at `0.05 µM`, `anon 0.990`)* |
| **Zaprinast** | Ph2 Historical Off-Patent | **`+12.23`** | `4.62` | `10/10` | 🟢 **Novel *in silico*** *(no prior GPNMB/CAR-T link)* |
| **Simvastatin** | Ph4 FDA Generic (2006) | **`+9.04`** | `2.63` | `3/3` | 🟢 **Novel *in silico*** *(peaks `0.1 µM`; plausible mevalonate→TFEB→GPNMB axis)* |
| **Parecoxib Sodium** | Ph4 Off-Patent | **`+6.08`** | `3.05` | `10/10` | 🟢 **Novel *in silico*** |

### MHC-I Antigen Presentation without PD-L1 Escape *(Boost `HLA-A/B/C, B2M, TAP1/2`, penalize `CD274`)*
| Compound | Status | Net Score | UPR / PD-L1 | Cells + | Novelty Audit |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Ibacitabine** | Ph2 Historical Off-Patent | **`+11.92`** | `1.84` / `-0.50` | Exact verified | 🟢 **Novel *in silico*** *(antiviral nucleoside; no prior MHC-I oncology link)* |
| **Meloxicam** | Ph4 FDA Generic (~2006) | **`+8.28`** | `1.82` / **`-0.49`** | `3/3` | 🟡 **Distinct novel framing** *(predicts MHC-I UP + PD-L1 DOWN in A549)* |
| **Monobenzone** | Ph4 FDA Generic | **`+8.06`** | `5.31` / **`-2.51`** | `10/10` | 🔵 **Known melanoma prior art** *(positive validation; novel only in non-melanoma A549)* |
| **Sulforaphane** | Ph3 Natural Off-Patent | **`+5.20`** | `6.55` / `+3.69` | `10/10` | 🟢 **Novel A549 MHC-I profile** |

### Selective MYC Suppression & Trop-2 (`TACSTD2`) ADC Sensitization
| Program | Compound | Status | Net Score | UPR Stress | Cells + | Novelty Audit |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **MYC Suppression** | **Abiraterone Acetate** | Ph4 FDA Generic (2018) | **`+8.76`** | **`0.80`** | `10/10` | 🟢 **Novel in lung A549** |
| **MYC Suppression** | **Phenylephrine** | Ph4 FDA Generic (OTC) | **`+4.99`** | **`-2.03`** | `10/10` | 🟢 **Novel *in silico*** *(actively lowers UPR stress)* |
| **MYC Suppression** | **Methylthiouracil** | Ph2 Historical Off-Patent | **`+3.45`** | `3.17` | `10/10` | 🟢 **Novel *in silico*** |
| **MYC Suppression** | **Aprepitant** | Ph4 FDA Generic | **`+3.20`** | `2.16` | `10/10` | 🟢 **Novel A549 MYC-network profile** |
| **Trop-2 ADC** | **Pelretin** | Ph2 Historical Off-Patent | **`+4.83`** | `5.52` | `10/10` | 🟢 **Novel *in silico*** |
| **Trop-2 ADC** | **Ticagrelor** | Ph4 FDA Generic | **`+4.49`** | `5.88` | `10/10` | 🟢 **Novel *in silico*** *(no prior Trop-2/TACSTD2 link)* |
| **Trop-2 ADC** | **Misoprostol** | Ph4 FDA Generic | **`+2.69`** | `5.53` | `10/10` | 🟢 **Novel *in silico*** |

---

## 1C. Non-Cancerous Primary Human Long-COVID (PASC) — 9 Endotypes × 27 Primary Human Cell Types

To eliminate immortalized cancer-cell artifacts, we screened **12,136 clinical small molecules** across **27 authentic, non-cancerous primary human single-cell baselines** from the Human Protein Atlas (3 tissue-matched primary human cell types per endotype — including microglia, astrocytes, brain excitatory neurons, vascular endothelium, pericytes, skeletal myonuclei, cardiomyocytes, enteroendocrine cells, mast cells, basophils, plasma cells, and alveolar type 2 cells) perturbed into an active Long-COVID transcriptional state, alongside **20 active/published Long-COVID clinical-trial benchmarks** evaluated zero-shot.

Full report & biological caveats: [`docs/LONGCOVID_PRIMARY_REPORT.md`](docs/LONGCOVID_PRIMARY_REPORT.md) · Data: [`data/generics_longcovid_primary_9endotypes.csv`](data/generics_longcovid_primary_9endotypes.csv) · [`data/benchmarks_longcovid_primary_clinical_trials.csv`](data/benchmarks_longcovid_primary_clinical_trials.csv) · [`data/primary_cells_longcovid_27_reference.csv`](data/primary_cells_longcovid_27_reference.csv)

| Long-COVID Endotype (3 Primary Human Cell Types) | BBB | Top Zero-Shot Clinical-Trial Anchors (`Raw` / `+Mid`) | Top Vetted Systemic Oral Off-Patent Generics (`Raw` / `+Mid`) |
| :--- | :---: | :--- | :--- |
| **IFN / Myeloid** (`monocytes, macrophages, cdcs`) | No | **Fluvoxamine** (`+3.34` / `+7.78`, `3/3`), **Aspirin** (`-0.07` / `+4.37`, `3/3`) | **Fluvoxamine** (`+3.34`), **Nomegestrol** (`+2.04` / `+6.48`), **Doxylamine** (`+1.72` / `+6.16`) |
| **Mito / OXPHOS** (`myonuclei, cardiomyocytes, myosatellite cells`) | No | **Celecoxib** (`+1.72` / `+3.59`, `3/3`), **Doxycycline** (`+0.80` / `+2.66`, `3/3`) | **Carbamazepine** (`+7.15` / `+9.02`), **Phenylephrine** (`+6.75` / `+8.62`), **Loperamide** (`+4.83`) |
| **Vascular / Microclot** (`vascular endothelium, pericytes, lymphatic endothelium`) | No | **Metformin** (`+2.53` / `+3.96`, `3/3`), **Pentoxifylline** (`+2.25` / `+3.68`), **Maraviroc** (`+1.68`) | **Verapamil** (`+2.03` / `+3.47`, `3/3`), **Ornidazole** (`+1.35`), **Procainamide** (`+0.92`) |
| **Brain Fog** (`microglia, astrocytes, brain excitatory neurons`) | **Yes** | **Fluvoxamine** (`+4.45` / `+6.48`, `3/3`), **Doxycycline** (`+0.31` / `+2.34`, `3/3`) | **Medrogestone** (`+5.20` / `+7.22`), **Fluvoxamine** (`+4.45`), **Phenylephrine** (`+2.96`), **Carbamazepine** (`+2.19`) |
| **T-Cell Exhaustion** (`t-cells, nk-cells, innate lymphoid cells`) | No | **Fluvoxamine** (`+4.29` / `+5.79`, `3/3`), **Pioglitazone** (`+1.28` / `+2.78`, `3/3`) | **Medrogestone** (`+6.68` / `+8.17`), **Fluvoxamine** (`+4.29`), **Tolmetin** (`+1.13`) |
| **GI / Serotonin** (`enterocytes, colonocytes, enteroendocrine cells`) | No | **Fluvoxamine** (`+3.17` / `+6.41`, `3/3`), **Pentoxifylline** (`+1.18` / `+4.41`, `3/3`) | **Abiraterone Acetate** (`+4.78` / `+8.01`), **Mifepristone** (`+3.43`), **Fluvoxamine** (`+3.17`) |
| **Mast Cell / MCAS** (`mast cells, basophils, neutrophils`) | No | **Fluvoxamine** (`+4.77` / `+4.45`, `3/3`), **Maraviroc** (`+2.17` / `+1.85`, `3/3`) | **Fluvoxamine** (`+4.77`), **Phenylephrine** (`+4.13`), **Clopidogrel** (`+3.58`), **Mozavaptan** (`+2.54`) |
| **B-Cell / AutoAb** (`b-cells, plasma cells, pdcs`) | No | **Doxycycline** (`-0.21` / `+4.27`, `3/3`), **Montelukast** (`-0.52` / `+3.97`, `3/3`) | **Quinine Sulfate** (`+2.28` / `+6.76`), **Medrogestone** (`+1.82` / `+6.30`), **Pyridoxine / Vit B6** (`+1.13`) |
| **Pulmonary Fibrosis** (`alveolar type 2, fibroblasts, respiratory ciliated`) | No | **Pioglitazone** (`+1.90` / `+3.69`, `3/3`), **Fluvoxamine** (`+1.39`), **Metformin** (`+1.20`) | **Mozavaptan** (`+2.18` / `+3.97`), **Quinine Sulfate** (`+1.68`), **Sorbitol** (`+1.42`), **Ketotifen** (`+1.28`) |

---

## 1D. Pan-Oncology Complete 192-Subtype DepMap Atlas & 18 Translational Oncology Dimensions

Expanded our oncology screen to cover **all 192 distinct cancer subtypes (`89` primary cancers, `435` maximally diverse Broad DepMap 24Q4 cell lines)** alongside **3 healthy primary human organ safety baselines** from the Human Protein Atlas (`cardiomyocytes`, `hepatocytes`, `proximal tubule cells`) across **`11,964` clinical small molecules** (`5,248,920` base drug-cell evaluations), followed by exact confirmation, 3-point dose-response (`0.05 / 0.5 / 5.0 µM`), blind `Compound_X` checks, strict radiocontrast/oncology/withdrawn curation, and RDKit `LargestFragmentChooser` heavy-atom salt stripping (zero multi-fragment counterions).

Every subtype was then scored across **18 orthogonal translational oncology dimensions** (Immunotherapy & TME, Cell Death & Metabolism, Resistance & Metastasis Reversal, Clinical CAR-T/ADC Antigen Boosters, and Epigenetic/Vascular Control) with exact confirmation on the top off-patent leads per dimension.

Full machine-readable tables: [`data/generics_pan_oncology_192subtypes.csv`](data/generics_pan_oncology_192subtypes.csv) (`957` curated rows) · [`.json`](data/generics_pan_oncology_192subtypes.json) · [`data/generics_pan_oncology_18dimensions.csv`](data/generics_pan_oncology_18dimensions.csv) (`177` curated rows) · [`.json`](data/generics_pan_oncology_18dimensions.json) · [`data/cell_lines_435_depmap_192subtypes_reference.csv`](data/cell_lines_435_depmap_192subtypes_reference.csv) · [`data/dimensions_18_signatures_reference.csv`](data/dimensions_18_signatures_reference.csv)

### Standout Curated Off-Patent Generics Across the 18 Translational Dimensions *(Systemic `CLEAN` / `WATCH` Healthy-Organ Safety)*

| Category | Translational Dimension | Top Systemic Off-Patent Lead (`CLEAN`/`WATCH`) | Verified Top-3 Score | Subtypes + | Organ Safety | Blind `Compound_X` / Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Vascular / TME** | `TME_ANTI_ANGIO_HYPOXIA` | **Sildenafil** *(+ **Fingolimod** `+11.03`)* | **`+12.39`** | `180/192` | **`CLEAN`** | `anon = +11.84` *(known HIF-1α/VEGF modulation validation)* |
| **Metabolism** | `METAB_WARBURG_LIPID_STARVE` | **Medrogestone** *(+ **Loperamide** `+16.93`)* | **`+21.46`** | `190/192` | **`CLEAN`** | `anon = +20.52` *(note: long-term progestogen meningioma caveat)* |
| **Immuno / TME** | `IMMUNE_PHAGOCYTOSIS_CD47` | **Sulfamethizole** *(+ **Acetazolamide** `+13.08`)* | **`+15.49`** | `165/192` | **`CLEAN`** | Macrophage eat-me (`CALR/CIITA↑`, `CD47/CD24↓`) |
| **Immuno / TME** | `IMMUNE_MHCI_COLD_TO_HOT` | **Doxycycline** | **`+9.58`** | `177/192` | `WATCH` | Cold-to-hot MHC-I & CXCL9/10/11 induction (`PD-L1↓`) |
| **Immuno / TME** | `IMMUNE_NK_NKG2D_SENSITIZE` | **Bendroflumethiazide** | **`+16.54`** | `185/192` | `WATCH` | NK-activating NKG2D/DNAM-1 ligands (`HLA-E/ADAM10-17↓`) |
| **Cell Death** | `DEATH_FERROPTOSIS` | **Nitazoxanide** | **`+5.88`** | `160/192` | `WATCH` | Published GPX4/iron-homeostasis ferroptosis validation |
| **Cell Death** | `DEATH_BH3_APOPTOSIS_PRIME` | **Cefmetazole** *(+ **Moxalactam** `+8.36` `CLEAN`)* | **`+9.91`** | `172/192` | `WATCH` | Mitochondrial pro-apoptotic BH3 rheostat priming |
| **Cell Death** | `DEATH_CELL_CYCLE_NON_SASP` | **Quinestrol** | **`+10.48`** | `191/192` | `WATCH` | `anon = +15.11` *(p21/p16/RB1 exit, anti-SASP `IL6/CXCL8↓`)* |
| **Resistance** | `RESIST_MDR_EFFLUX_REV` | **Tolmetin** | **`+17.26`** | `189/192` | `WATCH` | Transcriptional ABC/MDR efflux & detox suppression |
| **Resistance** | `RESIST_BRCANESS_PARP_SENS` | **Quinestrol** | **`+14.47`** | `189/192` | `WATCH` | Homologous-recombination repair suppression (`BRCA1/2, RAD51↓`) |
| **Resistance** | `RESIST_EMT_METASTASIS_REV` | **Inamrinone** | **`+7.60`** | `162/192` | `WATCH` | Mesenchymal-to-epithelial transition (`CDH1/EPCAM↑`, `VIM/ZEB↓`) |
| **CAR-T / ADC** | `CART_B7H3_GPNMB_GD2` | **Protriptyline** *(BBB+)* | **`+13.38`** | `162/192` | **`CLEAN`** | Novel CNS/sarcoma CAR-T booster (`Pitavastatin` `#1` `+13.82`, `TOX`) |
| **CAR-T / ADC** | `ADC_TROP2_HER2_NECTIN4` | **Tazarotene** *(+ **Meperidine** `+15.65`)* | **`+17.26`** | `190/192` | `WATCH` | `anon = +22.15` *(solid-tumor ADC antigen induction)* |
| **CAR-T / ADC** | `ADC_CLDN18_MSLN_FOLR1_GPC3` | **Cyclobarbital** | **`+11.70`** | `170/192` | **`CLEAN`** | Clean GI/ovarian/mesothelioma/liver ADC/CAR-T booster |
| **CAR-T / ADC** | `CART_HEME_BCMA_CD19_CD38` | **Abiraterone Acetate** | **`+14.21`** | `191/192` | `WATCH` | Off-label non-prostate heme CAR-T/bispecific antigen booster |
| **Epigenetic** | `EPIGEN_PRC2_YAP_COLLAPSE` | **Quinestrol** | **`+14.40`** | `192/192` | `WATCH` | PRC2/EZH2 + Hippo YAP/TAZ-TEAD suppression across all 192 subtypes |

---

# LIST 2: Theoretical Evolved Molecular Redesigns *(SEPARATE LIST — NOT Approved Drugs)*

> **IMPORTANT DISTINCTION:** Every entry in **List 2** is a **brand-new, hypothetical molecule** designed computationally by evolving and breeding off-patent generic scaffolds (`137,476` unique PAINS/SMARTS-clean analogs across 36 cell lines, plus 3 A549 pilot campaigns). Unlike List 1, these molecules **do not exist on pharmacy shelves** — they are theoretical medicinal-chemistry blueprints showing how small, targeted structural upgrades might improve predicted potency, lower off-target stress, or enhance brain permeability. Every score below was verified **strictly blind (`Compound_X`, drug name hidden)** and cross-tested across all 3 cell lines of each cancer.

## 2A. Most Dramatic 12-Cancer / 36-Cell-Line Theoretical Redesigns

Full machine-readable list (21 off-patent-seeded cell-line redesigns with canonical SMILES, QED, SA, TPSA, and 3-cell generalization scores): [`data/evolved_redesigns_12cancer_36cell.csv`](data/evolved_redesigns_12cancer_36cell.csv) · [`data/evolved_redesigns_12cancer_36cell.json`](data/evolved_redesigns_12cancer_36cell.json)

![Top 6 Theoretical Before-vs-After Molecular Redesigns](figures/evolved_top6_before_after.png)

| Cancer & Cell Line | BBB | Off-Patent Seed (`Score` / `3-Cell Mean`) | Theoretical Redesign (`Score` / `3-Cell Mean`) | Verified Gain (`Δ` / `Δ 3-Cell`) | Drug-Likeness (`QED`, `SA`, `TPSA`) | Structural Upgrade & Med-Chem Notes |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **Adult GBM** · `U-87 MG` | **Yes** | **Brimonidine** (`+4.94` / `+8.48`) | **Bred Tolazamide-Anisole Hybrid** (`+16.21` / **`+10.13`**) | **`+11.27` (3.3×)** / **`+1.64`** | `0.66`, `3.8`, `82.7 Å²` | Largest single-cell gain; BRICS fusion of Tolazamide azepane-urea + cyclopropyl-anisole. *(Note: oxidize sulfinyl `S=O` to standard sulfonylurea `SO2` before synthesis.)* |
| **Ped. Neuroblastoma** · `KELLY` | No | **Moclobemide** (`+4.54` / `+5.40`) | **Difluoro-Pyridazine Moclobemide** (`+8.60` / **`+7.05`**) | **`+4.05` (+89%)** / **`+1.66`** | `0.64`, `3.8`, `62.3 Å²` | Positive in **3/3 Neuroblastoma lines** (`+8.60 / +6.76 / +5.81`) with near-zero stress (`0.02`). |
| **Adult SCLC** · `NCI-H69` | No | **Furosemide** (`+11.03` / `+12.09`) | **`-CF3` Furfurylamine Furosemide** (`+15.15` / `+11.44`) | **`+4.12`** / `-0.65` | `0.67`, `3.3`, `122.6 Å²` | Trifluoromethyl linker addition on Furosemide (`stress = 1.45`, `escape = -0.28`). |
| **Ped. Ewing Sarcoma** · `SK-N-MC` | No | **Brimonidine** (`3-cell +7.66`) | **Cyclopropyl-Triazine Brimonidine** (`+12.02` / **`+10.08`**) | **`+2.42` vs Brimonidine 3-cell** | **`0.88`**, `3.8`, `75.1 Å²` | Cleanest pediatric multi-line blueprint (`SK-N-MC +12.02`, `A-673 +9.69`, `EW8 +8.54`, `stress = -3.02`). |
| **Ped. Medulloblastoma G3** · `D425` | **Yes** | **Paroxetine** (`+3.26` / `+1.49`) | **Cyclopropyl-Azacridan CNS Analog** (`+4.85` / **`+3.89`**) | **`+1.59`** / **`+2.40` (2.6×)** | **`0.84`**, `3.5`, **`32.3 Å²`** | Ideal CNS/BBB permeability; flipped **all 3 Medulloblastoma G3 brain lines positive** (`stress = -0.84`). |
| **Adult GBM** · `U-251 MG` | **Yes** | **Brimonidine** (`+6.48` / `+8.48`) | **Cyclopropyl-Thio Brimonidine** (`+7.99` / **`+9.79`**) | **`+1.51`** / **`+1.31` (3/3 GBM)** | **`0.76`**, `3.6`, `71.4 Å²` | Beat Brimonidine on **every single GBM cell line** (`+7.99 / +5.21 / +16.19`) with `stress = 0.19`. |
| **Adult PDAC** · `AsPC-1` | No | **Furosemide** (`+12.70` / `+12.39`) | **Aza-Fluoro-Alcohol Furosemide** (`+13.91` / **`+13.37`**) | **`+1.21`** / **`+0.97` (3/3 PDAC)** | `0.70`, `3.6`, `118.5 Å²` | Convergent across all 3 PDAC lines: swapped `-COOH` for fluorinated alcohol + pyridine, slashing stress (`-1.09`) & escape (`-3.08`). |
| **Adult SCLC** · `NCI-H82` | No | **Furosemide** (`+10.86` / `+12.09`) | **Sulfamate-Fluoro Furosemide** (`+12.31` / **`+13.35`**) | **`+1.45`** / **`+1.26` (3/3 SCLC)** | **`0.74`**, **`2.7`**, `114.8 Å²` | Beat Furosemide across **all 3 SCLC lines** (`+12.31 / +12.42 / +15.32`) with easy synthesis (`SA 2.68`). |

![All 36 Cell Lines Evolution Gains](figures/evolved_36cell_gains.png)

## 2B. Lung Adenocarcinoma (`A549`) Theoretical Redesigns

Full table: [`data/evolved_redesigns_a549.csv`](data/evolved_redesigns_a549.csv) · [`data/evolved_redesigns_a549.json`](data/evolved_redesigns_a549.json)

| Program | Off-Patent Seed (`Score`) | Theoretical Redesign (`Score`, `Gain`) | Drug-Likeness (`QED`, `SA`) | Key Predicted Improvement |
| :--- | :--- | :--- | :---: | :--- |
| **MHC-I (No PD-L1)** | **Meloxicam** (`+8.20`) | **Fluorinated Meloxicam Homolog** (**`+10.19`**, **`Δ = +1.99`**) | **`0.898`**, `3.06` | Deepened PD-L1 suppression from `-0.49` to **`-3.27`** while lifting MHC-I (`-OH → -F` enol-amide tweak). |
| **GPNMB CAR-T** | **Mephenesin** (`+14.49`) | **Branched Mephenesin Diol** (**`+15.67`**, **`Δ = +1.18`**) | **`0.797`**, `2.95` | Higher GPNMB induction while lowering UPR stress to **`1.46`**. |
| **MYC Suppression** | **Abiraterone** (`+8.78`) | **High-QED Aza-Steroid Analog** (**`+9.24`**, **`Δ = +0.46`**) | **`0.715`**, `4.52` | Raised drug-likeness QED from `0.460` → **`0.715`** (`UPR = 1.78`). |

## 2C. Non-Cancerous Primary Human Long-COVID (PASC) — 22 Verified Theoretical Blueprints

Evolved `92,867` PAINS/Brenk/reactive-SMARTS-clean analogs exclusively from **100% off-patent generic seed pools** (`0/270` patented/≥2012 seeds; `0/27` clinical-library collisions) across all **27 HPA primary human cell types**, verified strictly blind (`Compound_X`) across all 3 tissue-matched primary cell types per endotype: **`22 / 27` (`81.5%`)** beat the best existing generic on the target primary cell and **`18 / 27` (`66.7%`)** won on **BOTH** the target primary cell and the 3-primary-cell mean (on the remaining `5/27`, existing off-patent generics held `#1`).

Full 22-survivor table: [`data/evolved_redesigns_longcovid_primary_22survivors.csv`](data/evolved_redesigns_longcovid_primary_22survivors.csv) · [`.json`](data/evolved_redesigns_longcovid_primary_22survivors.json) · Full report: [`docs/LONGCOVID_PRIMARY_REPORT.md`](docs/LONGCOVID_PRIMARY_REPORT.md)

![Top 6 Non-Cancer Primary Human Evolved Blueprints](figures/longcovid_primary_top6_before_after.png)

| Endotype · Target Primary Cell | BBB | Off-Patent Pool Parent → Theoretical Blueprint | Target (`Seed → Evo`, Δ) | 3-Cell Mean (`Δ3c`) | MedChem (`QED`, `SA`, `TPSA`) | Key Predicted Improvement |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **IFN Myeloid** · `macrophages` | No | **Ketamine** → **Methylpyridine-Benzyl Cyclohexylamine** | `-0.48 → +6.75` (**`+7.23`**) | **`+4.54`** (**`+2.26`**) | **`0.91`**, **`2.51`**, `24.9 Å²` | Beats Fluvoxamine (`+3.34`) across `3/3` primary myeloid lineages (`stress -0.14`). |
| **Pulm Fibrosis** · `fibroblasts` | No | **Valdecoxib** → **Fluoro-Pyridine Valdecoxib Analog** | `+5.89 → +8.37` (**`+2.48`**) | **`+4.38`** (**`+1.89`**) | `0.70`, **`2.83`**, `125.1 Å²` | `2.3×` Pioglitazone (`+1.90`) across `3/3` primary lung cells (`death -0.51`). |
| **GI / Serotonin** · `colonocytes` | No | **Tolmetin** → **Pyridine-Pyrrole Tolmetin Analog** | `+2.90 → +4.94` (**`+2.04`**) | **`+1.63`** (**`+1.67`**) | **`0.91`**, **`2.62`**, `55.1 Å²` | Clean carboxylic acid core with negative stress (`-0.97`). |
| **Vascular / Clot** · `vascular endothelium` | No | **Diamthazole** → **Dicyano-Carbamate Benzothiazole** | `+4.74 → +6.23` (**`+1.49`**) | **`+4.96`** (**`+2.05`**) | `0.63`, `3.41`, `105.3 Å²` | `2.0×` Metformin (`+2.53`) across `3/3` vessel lineages; strongly cytoprotective (`death -2.29`). |
| **Mast / MCAS** · `basophils` | No | **Imiquimod** → **Amino-Hydroxy Imidazoquinolinol** | `+9.14 → +11.39` (**`+2.25`**) | **`+6.05`** (**`+0.73`**) | `0.67`, `3.53`, `97.2 Å²` | Highest raw primary-cell score; beats Fluvoxamine (`+4.77`) across `3/3` MCAS lineages. |
| **Brain Fog** · `brain excitatory neurons` | **Yes** | **Phenylephrine** → **Chloro-Fluoroethyl Phenylephrine** | `+1.41 → +2.23` (**`+0.82`**) | **`+2.37`** (**`+0.82`**) | **`0.81`**, `3.09`, **`32.3 Å²`** | Ideal BBB compliance (`3/3` brain positive; `microglia +4.33`, `death -0.25`). |

![Non-Cancer Primary Human 27-Cell Molecular Evolution Gains](figures/longcovid_primary_27cell_gains.png)

---

## Repository Contents

### List 1 — Existing Off-Patent Generic Drugs, Clinical Benchmarks & Reproducibility
- [`data/generics_pan_oncology_192subtypes.csv`](data/generics_pan_oncology_192subtypes.csv) & [`.json`](data/generics_pan_oncology_192subtypes.json) — 957 curated, heavy-atom salt-stripped off-patent non-oncology generic hits across **all 192 Broad DepMap 24Q4 cancer subtypes** (with Heart/Liver/Kidney healthy-organ safety flags, 3-axis scores, 3-dose checks, and blind `Compound_X` verification).
- [`data/generics_pan_oncology_18dimensions.csv`](data/generics_pan_oncology_18dimensions.csv) & [`.json`](data/generics_pan_oncology_18dimensions.json) — 177 curated off-patent generic leads + precision subtype hits across **18 orthogonal translational oncology dimensions** (Immunotherapy, Ferroptosis, BH3 Priming, Warburg Starvation, MDR/BRCAness/EMT Reversal, CAR-T/ADC Antigen Boosters, PRC2/YAP Collapse, and Anti-Angiogenesis).
- [`data/cell_lines_435_depmap_192subtypes_reference.csv`](data/cell_lines_435_depmap_192subtypes_reference.csv) — Exact DepMap `ACH-XXXXXX` mapping for all **435 cancer cell lines** (192 subtypes) + **3 HPA healthy primary organ safety controls**.
- [`data/dimensions_18_signatures_reference.csv`](data/dimensions_18_signatures_reference.csv) — Exact `up_genes`, `dn_genes`, and stress weights for all **18 translational oncology dimensions** for independent verification via `scripts/verify_single_drug.py`.
- [`data/generics_longcovid_primary_9endotypes.csv`](data/generics_longcovid_primary_9endotypes.csv) & [`.json`](data/generics_longcovid_primary_9endotypes.json) — 108 evaluated off-patent generic rows across 9 Long-COVID endotypes on **27 HPA non-cancerous primary human cell types** (with raw & `+Mid` relative scores, per-cell breakdowns, and chronic-safety/route curation).
- [`data/benchmarks_longcovid_primary_clinical_trials.csv`](data/benchmarks_longcovid_primary_clinical_trials.csv) & [`.json`](data/benchmarks_longcovid_primary_clinical_trials.json) — 180 zero-shot clinical-trial benchmark evaluations (20 active/published Long-COVID trial drugs × 9 endotypes) across all 27 primary human cell types.
- [`data/primary_cells_longcovid_27_reference.csv`](data/primary_cells_longcovid_27_reference.csv) — Exact mapping of all **27 Human Protein Atlas primary human cell types**, per-cell median off-patent calibration baselines, and 9-endotype gene signatures.
- [`data/screened_offpatent_library.csv`](data/screened_offpatent_library.csv) — **Complete 2,440-compound clean off-patent organic screened catalog** (WHO INN names, RDKit canonical SMILES, MW/TPSA/HBD/cLogP, BBB flag, plus full Stage-1 mean scores across **all 16 oncology programs**: 4 A549 + 12 cancers for independent cross-validation).
- [`data/disease_signatures_reference.csv`](data/disease_signatures_reference.csv) — **Exact gene signatures & penalty weights** (`up_genes`, `dn_genes`, `escape_genes`, `stress_genes`, `cytotoxicity_genes`) for all **25 programs** (4 A549 + 12 cancers + 9 Long-COVID endotypes) so every score can be independently reproduced.
- [`scripts/verify_single_drug.py`](scripts/verify_single_drug.py) — Standalone **unmodified stock Hugging Face** verification script to independently score any single drug + cell baseline (Tahoe A549, Broad DepMap, or HPA primary human LC-state) from `google/cellgemma-e4b`.
- [`data/generics_12cancer_depmap.csv`](data/generics_12cancer_depmap.csv) & [`.json`](data/generics_12cancer_depmap.json) — 60 clean off-patent generic hits across 12 pediatric & adult cancers, with exact DepMap cell line names & IDs (`ACH-...`).
- [`data/cell_lines_36_reference.csv`](data/cell_lines_36_reference.csv) — Per-cell-line lookup table mapping all **36 real Broad DepMap 24Q4 cell lines** to their cancer type and top off-patent generic hits in each individual cell line.
- [`data/top_generic_candidates.csv`](data/top_generic_candidates.csv) & [`.json`](data/top_generic_candidates.json) — 15 literature-audited off-patent generic hits in A549 lung adenocarcinoma.

### List 2 — Theoretical Evolved Molecular Redesigns *(Separate — Not Approved Drugs)*
- [`data/evolved_redesigns_longcovid_primary_22survivors.csv`](data/evolved_redesigns_longcovid_primary_22survivors.csv) & [`.json`](data/evolved_redesigns_longcovid_primary_22survivors.json) — 22 verified off-patent-seeded theoretical blueprints across 9 Long-COVID endotypes on non-cancerous primary human cells (`18/27` winning on both target cell and 3-cell mean).
- [`data/evolved_redesigns_12cancer_36cell.csv`](data/evolved_redesigns_12cancer_36cell.csv) & [`.json`](data/evolved_redesigns_12cancer_36cell.json) — 21 off-patent-seeded per-cell evolved blueprints across pediatric & adult cancers.
- [`data/evolved_redesigns_a549.csv`](data/evolved_redesigns_a549.csv) & [`.json`](data/evolved_redesigns_a549.json) — 3 clean A549 immunotherapy & antigen-sensitization redesigns.
- [`figures/longcovid_primary_top6_before_after.png`](figures/longcovid_primary_top6_before_after.png) & [`figures/longcovid_primary_27cell_gains.png`](figures/longcovid_primary_27cell_gains.png) — Primary human Long-COVID 2D molecular comparisons & 27-cell verified gain summary.
- [`figures/evolved_top6_before_after.png`](figures/evolved_top6_before_after.png) & [`figures/evolved_36cell_gains.png`](figures/evolved_36cell_gains.png) — 12-Cancer 2D molecular comparisons & 36-cell verified gain summary.

### Documentation & License
- [`docs/CELLGEMMA_FAST_RECIPE.md`](docs/CELLGEMMA_FAST_RECIPE.md) — Complete, reproducible inference speedup specification (`V2-Fast` lossless BF16 Judge, `B5-Align` Scout with `S1` sliding-window mask & mixed `FP4/FP8` quantization, and algebraic LSE zero-Transformer archive rescoring).
- [`docs/LONGCOVID_PRIMARY_REPORT.md`](docs/LONGCOVID_PRIMARY_REPORT.md) — Complete 9-endotype × 27-primary-human-cell Long-COVID (PASC) report, 20 clinical-trial benchmarks, curated off-patent generics vs. theoretical blueprints, and honest OOD caveats.
- [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) — Screening protocol, primary human LC-state baseline construction, BBB filters, evolutionary breeding rules, verification guards, and the `Furosemide` vs. `Bumetanide` loop-diuretic cross-check.
- [`docs/NOVELTY_AUDIT.md`](docs/NOVELTY_AUDIT.md) — Detailed literature prior-art audit for the A549 generic cohort.
- [`LICENSE`](LICENSE) — Creative Commons Attribution 4.0 International (**CC BY 4.0** — free for any use with attribution).

