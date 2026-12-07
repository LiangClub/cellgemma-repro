# OrganTox-NAM

**Failure modes and regulatory readiness of virtual cell foundation models (`google/cellgemma-e4b`) for human organ toxicity prediction**

**Author:** Shams Ur Rehman, MBBS — Consultant Nephrologist, Southend University Hospital, Mid and South Essex NHS Trust, UK  
**Competing Interests:** None declared | **Funding:** None

---

## Overview

Following the April 2025 U.S. Food and Drug Administration (FDA) *Roadmap to Reducing Animal Testing in Preclinical Safety Studies*, generative virtual cell foundation models have been proposed as human-relevant New Approach Methodologies (NAMs). **OrganTox-NAM** is a fully public, deterministic exact-`bfloat16` benchmark executing **2,178 inferences** on Google DeepMind's `google/cellgemma-e4b` across:

1. **Pan-Organ Operating-Envelope Atlas (`n = 228` runs):** 19 primary adult human cell lineages spanning 6 organs (CZ CELLxGENE Census `2025-11-08` + paired KPMP whole-cell scRNA-seq vs. snRNA-seq kidney proximal tubule controls) x 12 mechanistic probes.
2. **Five-Organ FDA Clinical Toxicity Benchmark (`n = 1,830` runs across `891` unique organic small molecules):** Harmonized from FDA NCTR DILIrank 2.0, FDA NCTR DICTrank (Structural Heart Damage vs. Biophysical Arrhythmia), ChEMBL v34 drug warnings/withdrawals, and OpenFDA boxed warnings, evaluated under strict 5-fold Bemis-Murcko chemical scaffold cross-validation against 1,718-feature multi-fingerprint chemistry QSAR ensembles and Open Targets `v26.9` human germline genetics.
3. **Drug-Name Blinding Ablation (`n = 120` paired runs) and 5x5 Cross-Organ Specificity Matrix:** Anonymizing `Drug name` to `Compound_0001`..`Compound_0060` with identical SMILES to isolate structural chemical generalization from English LLM lexical priors.

## Headline Findings

| Clinical FDA Endpoint | `n` (`Pos/Neg`) | Scale-Up Collapse | CellGemma Probe (`OOD`) | Chemistry QSAR (`OOD`) | Tri-Modal Fusion (`DeLong P` vs Chem) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Liver DILI | 485 (`215/270`) | 0.2% | 0.561 (`0.531`) | **0.740** (`0.748`) | 0.744 (`0.46`) |
| Heart DICT (All) | 564 (`337/227`) | 26.1% | 0.590 (`0.583`) | **0.767** (`0.778`) | 0.763 (`0.43`) |
| Heart Structural | 406 (`179/227`) | 25.1% | **0.612** (`0.606`) | **0.784** (`0.789`) | 0.777 (`0.28`) |
| Heart Arrhythmia | 322 (`95/227`) | 26.4% | 0.557 (`0.537`) | **0.781** (`0.799`) | 0.785 (`0.61`) |
| Kidney Nephrotox | 233 (`45/188`) | 0.9% | 0.549 (`0.538`) | **0.729** (`0.734`) | 0.712 (`0.43`) |
| Marrow Hematotox | 260 (`72/188`) | 42.3% | 0.472 (`0.508`) | **0.734** (`0.753`) | 0.717 (`0.044`) |
| Brain Neurotox | 288 (`100/188`) | 0.0% | 0.489 (`0.479`) | **0.694** (`0.679`) | 0.668 (`7.0e-5`) |
| **5-Organ Macro Mean** | **1,830 runs** | **13.9%** | **0.532 (`0.528`)** | **0.733 (`0.738`)** | **0.721 (`-0.012`)** |

- **Paradoxical Pre-Inference Collapse Gate:** Vascular/mesenchymal lineages collapsed in `60.0%` of pilot runs; higher Tahoe-100M top-1,000 nuclear/mesenchymal overlap strongly predicted higher collapse (19-fold LOLO-CV AUROC `0.949`, `P = 7.5e-4`), prospectively predicting 1,830-drug collapse (`r = +0.95`, `P = 0.014`).
- **Lexical Shortcutting on Unseen Drugs:** Masking English drug names preserved transcriptomes on seen Tahoe-100M drugs (median cosine `0.728`) but selectively disrupted unseen FDA drugs (median cosine `0.536`, Mann-Whitney `P = 4.32e-6`).
- **Absent Cross-Organ Specificity:** Organ-matched tissue context did not beat mismatched tissues (`0.532` vs. `0.531`, `P = 0.89`).

## Repository Structure

```text
organtox-nam/
├── scripts/                        # End-to-end reproducible pipeline (Steps 01-10)
├── src/cisprotect/                 # Shared exact-bfloat16 prompt, metrics & MLX engine modules
├── data/
│   ├── raw/                        # Public FDA DILIrank 2.0, DICTrank, ChEMBL, OpenFDA, Open Targets, Tahoe metadata
│   ├── processed/                  # Harmonized 2,157-drug master table, human genetics features & 18-lineage profiles
│   └── predictions/                # Complete raw exact-bfloat16 CellGemma prediction archives (2,178 runs)
├── results/                        # All Stage 1-4 summary CSVs, OOF predictions, and figures
└── submissions/
    ├── nejm_ai/                    # Self-contained NEJM AI Original Article package (DOCX, MD, Supp Tables, TIFF/PDF Figs)
    └── nature_biotechnology/       # Self-contained Nature Biotechnology Analysis package (DOCX, MD, Source Data, Reporting Summary, Figs)
```

## Reproducing the Analysis

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Re-run full Stage 1 operating-envelope analysis and Figure 1
PYTHONPATH=src python scripts/05_analyze_stage1_pan_organ_audit.py

# Re-run full 5-organ Stage 4 evaluation, blinding audit & 5x5 cross-organ specificity matrix
PYTHONPATH=src python scripts/07_evaluate_stage3_multiorgan_nam.py

# Re-render journal-specific TIFF/PDF figures, Supplementary Tables (S1-S6), and Source Data
PYTHONPATH=src python scripts/09_build_journal_figures_and_tables.py
```

*(Large regenerated prompt manifests in `data/prompts/` are excluded from version control to keep repository size lightweight and can be rebuilt deterministically via `scripts/03_prepare_stage1_pan_organ_audit.py` and `scripts/06_build_stage3_multiorgan_manifests.py`.)*

## License

MIT License (see `LICENSE`). All underlying datasets retain their respective public open-science licenses.

