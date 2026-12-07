# `cellgemma-gliostate-integration` — Deep-Read Audit, Native `bfloat16` Colab GPU Glioma Benchmark (`v2–v4`), `CGR-Logit v2` & `Bilinear cis-ATAC Hybrid` Suite

Standalone, non-destructive research and empirical benchmarking suite evaluating Google DeepMind's **CellGemma** (`google/cellgemma-e4b`, released December 1, 2026) in **100% native `torch.bfloat16` (zero 4-bit quantization)** on Google Colab GPUs (`5,464.4 s` total GPU time across `v2 + v3 + v4 + v5`, `4.44 CU` total, released to `0.00 CU/hr`) across:
- **ALL `n = 27`** primary surgical human glioblastoma organoids (`GSE185213`, `max_new_tokens = 2048` causal horizon ablation + `Mass-Weighted CGR-Logit v2` + `Sentinel-Pinned` ablation + `CellGemma-GlioState Bilinear Hybrid v4`),
- **`15` CNS/CAR-T small molecules** (`n = 7` `NeuroVasc-BBB` LOOCV-verified + `n = 8` literature/physicochemical) $\times$ `2` surgical GBM organoids $\times$ **`n = 3` stochastic replicates** (`90` `AR-512` runs + `30` `CGR-Logit` runs),
- **Isogenic `SF8628` `H3.3K27M` vs. `H3-WT` `PRC2-KO` & 4 single KDs (`GSE293771`)** $\times$ **`n = 3` replicates** (`30` `AR-1024` + `10` `CGR-Logit`) and pediatric `H3.3K27M` **`DIPGXIII`** (`Entinostat` vs unseen bifunctional `Corin`),
- **Real clinical `Navtemadlin` (`AMG-232`) surgical trial biopsies (`NCT03107780`, `n = 8` paired patients — exact `P4` cohort)** with 3-regime **Causal Surgical Admixture Purification** (`Raw` vs `-113` host-gene `Admixture-Purified` vs `50/50 GSC Projection`),
- **`n = 9` independent human `TP53-WT` GBM GSC / 3D lines** (`GSE291870` `7` GSCs + `GSE280891` `BT145/BT286`) + `1` normal `HBMEC` control (`HF3726`), and
- **Full-horizon `2048`-token 10-decoder sensitivity & 8-slot `task_oh` root-cause ablation**.

> **Strict Portfolio Governance**: All code, parsed technical reports, GPU JSON outputs, and dynamically bound figures reside exclusively inside `cellgemma-gliostate-integration/` and `../research_notes/`, leaving `100%` of locked Wave 1–4 `GlioState` repositories (`188/188` SHA-256 figure hashes and 205 submission files) untouched.

---

## Directory Layout

```text
cellgemma-gliostate-integration/
├── docs/
│   ├── cellgemma-report.pdf          # Official 92-page CellGemma technical report (Dec 1, 2026)
│   ├── cellgemma-report.md           # Full 92-page Markdown extraction via LiteParse 2.15.0
│   ├── hf_README.md                  # Official google/cellgemma-e4b Hugging Face card & decoder snippet
│   ├── inference.txt / model-card.txt
│   ├── kg_sentences.json             # STRING v12 top-20 PPI gene descriptions
│   └── tahoe_mean_delta_global.json  # Global Tahoe-100M mean shift vector (19,720 canonical genes)
├── scripts/
│   ├── 01_prepare_glioma_eval_bundle.py             # Aligns GSE185213 (n=27 GBOs) & GSE293771 (SF8628)
│   ├── 02_colab_cellgemma_glioma_benchmark.py       # v1 exploratory benchmark (archived for provenance)
│   ├── 03_generate_publication_figures.py                     # v2 100% dynamically-bound Fig 1–2 (300-DPI + Type0 PDF)
│   ├── 04_colab_cellgemma_bf16_full_and_logit_bridge.py       # v2 native bf16 full-horizon + CGR-Logit suite
│   ├── 05_prepare_v3_clinical_drug_bundle.py                  # v3 NCT03107780, GSE280891, DIPGXIII & PubChem SMILES
│   ├── 06_colab_v3_clinical_drugs_and_mass_logit.py           # v3 native bf16 clinical drug & Mass-Logit v2 suite
│   ├── 07_generate_v3_clinical_figure.py                      # v3 100% dynamically-bound Fig 3
│   ├── 08_prepare_v4_admixture_and_hybrid_bundle.py           # v4 GSE291870 (7 GSC + HBMEC), cis-ATAC & 113 admixture genes
│   ├── 09_colab_v4_admixture_causal_and_bilinear_hybrid.py    # v4 native bf16 9-GSC, causal purification & LOPO Hybrid v4
│   ├── 10_generate_v4_hybrid_figure.py                        # v4 100% dynamically-bound Fig 4
│   ├── 11_build_manuscript_tables_and_consistency_check.py    # v5 programmatic Tables S1-S5 (CSV/MD/TeX) & ledger
│   └── 12_colab_v5_nct03107780_purified_hybrid_sensitivity.py # v5 Regime 2 purified Bilinear Hybrid sensitivity run
├── manuscript/
│   ├── cellgemma_gliostate_brief_comm.{md,tex,pdf}            # Nature Methods Brief Communication working draft (12 pp PDF)
│   ├── reviewer_response_pack_for_gliostate.md                # Paper-by-paper P1-P5 2027 peer-review defense pack
│   ├── consistency_ledger.json                                # Machine-verifiable v2/v3/v4 numerical consistency ledger
│   └── tables/table_s1..s5.{csv,md,tex}                       # Programmatically bound Supplementary Tables S1-S5
├── results/
│   ├── cellgemma_v2_bf16_and_logit_results.json               # v2 merged native bf16 results (4002.3 s)
│   ├── cellgemma_v3_clinical_and_mass_logit_results.json      # v3 clinical Navtemadlin/Corin & Mass-Logit v2 (434.5 s)
│   ├── cellgemma_v4_admixture_and_hybrid_results.json         # v4 9-GSC, causal admixture & Bilinear Hybrid v4 (476.9 s)
│   ├── res_v2_stageA.json / res_v2_stageB.json                # Raw per-stage native bf16 outputs + hardware logs
│   ├── cellgemma_glioma_benchmark_results.json                # Archived v1 exploratory JSON
│   └── citation_validation_report.json                        # CrossRef/DataCite BibTeX verification (16/16 valid)
├── figures/
│   ├── fig1_cellgemma_gbo_ifng_and_chromatin.{png,pdf}
│   ├── fig2_gbm_cart_bbb_reranking_and_diagnostics.{png,pdf}
│   ├── fig3_v3_clinical_navtemadlin_dipg_and_mass_logit.{png,pdf}
│   └── fig4_v4_9gsc_admixture_and_bilinear_hybrid.{png,pdf}
└── tests/
    └── test_cellgemma_integration_audit.py                    # Automated pytest verification (v2+v3+v4 & governance)
```

Companion reviewer-defense dossier and verified `.bib`:
- `../research_notes/cellgemma_2026_deepread_and_defense.md`
- `../research_notes/cellgemma_2026.bib`

---

## Primary `v2` Quantitative Findings (100% Native `bfloat16`, Zero Quantization)

| Suite | Primary Cohort / Design | Native `bfloat16` `CellGemma` Result | `CGR-Logit Bridge` / Baseline Comparison | Mechanistic Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **Official `TISCH2` GBM Holdout** (`Table A.20`) | `Glioma_GSE141383` (`11k` cells, RT+TMZ; `0/11` glioma training cohorts) | `DEG R² (k=20) = 0.222 ± 0.036`; `ROC-AUC = 0.40` | `Mean Shift = 0.325`; `Control = 0.309` | Official benchmark itself documents zero-shot GBM transfer collapse. |
| **`E4A`: Rank-1,000 `Source:` Truncation** | `GSE185213` ALL `n = 27` untreated surgical GBM organoids | `100%` (`27/27`) truncate `IL13RA2`, `EPHA2`, `BIRC5`, `AURKB`, `CD274`, `IDO1`; `92.6%` `GPNMB`; `85.2%` `SOX10` | `P4` `CGR v2` `2–100 kb` cis-ATAC + `MicroAnchor_CGR` `k=7` | Top-1,000 RNA truncation erases low-abundance poised sentinels, CAR-T antigens, and checkpoints. |
| **`E1`: Horizon Collapse & Synapse Rescue** | `GSE185213` ALL `n = 27` surgical GBM organoids (`IFN-γ`), `max_new_tokens = 2048` | GW `Pearson Δ` drops monotonically: `0.172 (76)` $\to$ `0.155 (160)` $\to$ `0.096 (512)` $\to$ `0.077 (1024)` $\to$ **`0.069 (2048)`** (`1/27` wins vs. `MS = 0.182`, `p = 1.49e-7`); `IRF1`/`CD274` emitted in **`0/27`** | **`CGR-Logit Bridge`** (`3.68 s/GBO`, `19.1×` faster, `100%` vocab): rescues **`9/9`** core `MHC-I`/`IFN-γ`/checkpoint loci (`+8.6` to `+17.9` log-odds); LOPO-CV `MS+Logit = 0.159` beats `AR-2048` (`p = 3.77e-6`) | Eliminates short-truncation confounders; proves PBMC-to-GBM domain gap is structural while `CGR-Logit` eliminates sparse truncation. |
| **`E2`: 15-Drug × 3-Rep × BBB × 3-Body Screen** | `15` drugs (`7` LOOCV-verified BBB) × `2` surgical GBOs × `n = 3` seeds (`90` `AR-512` + `30` `CGR-Logit`) | `AR-512` emits `GPNMB` in `1/15`, `IL13RA2` in `0/15`, and `-EGFR` in `6/6` `Panobinostat` runs (`-0.368`, `MHC-I -0.134`); LOOCV-7 `1B vs 3B` `ρ = -0.267` | **`CGR-Logit`** breaks all ties (`All-15 ρ = +0.550`, `LOOCV-7 ρ = +0.571`): demotes `Tazemetostat` (`#1->#7`), `Marimastat` (`#2->#10`), `Panobinostat` (`#7->#11`), `NVP-BHG712` (`#13`); promotes **`#1 Vorasidenib`, `#4 Trotabresib`, `#5 Abemaciclib`, `#6 Paxalisib`** | Multi-seed `bf16` + dense logits confirm dish hits fail BBB/MHC/checkpoint gating in vivo. |
| **`E3`: Isogenic `H3K27M` vs `H3-WT` Audit** | `GSE293771` `SF8628` `PRC2-KO` + `4` single KDs × `n = 3` seeds (`AR-1024` + `CGR-Logit`) | `AR-1024` mean-vec `cos = 0.9246` (per-rep `0.856 ± 0.002`; KDs `0.940–0.959`), both-sign flip acc **`5.26%` (`1/19`)** | Observed `cos = 0.5466` (`19/297` flips); `CGR-Logit` `cos = 0.8096` (both-sign `26.3%` ≈ random `25%`, `interaction r = 0.0191`) | Somatic point-mutation blindness persists at `1,024` tokens and in dense `282K`-vocab logits (`B_geno` required). |
| **`E4B`: 10-Decoder & 8-Slot `task_oh` Audit** | Identical `2048`-token Stage-1 output across `10` decoders (`9,237` shared genes) + `slots 0..7` sweep | Full-horizon $L_2$ spans **`13.4×`** (`9.3×` scRNA); `slots {0,1,2,7}` trained (`bn ≈ 0.25`, `k562 r = +0.897`); `slots {3–6}` untrained (`L2 = 1,725`) | Self-corrects `v1`: `k562 r = -0.92` at `76` tokens was **`BatchNorm1d` short-list OOD sign-flip**, not a `slot 7` bug | Exposes both full-horizon cross-assay scale drift and short-generation `BatchNorm1d` fragility. |
| **`V3-A`: Clinical `Navtemadlin` (`NCT03107780` & `GSE280891`)** | `n = 8` paired surgical GBM trial biopsies (`pre` vs `onT` oral `AMG-232`) + `BT145`/`BT286` 3D gliomaspheres | Official `AR-512` fails both (`3D panel = -0.289`; `NCT03107780 GW = 0.0128`, `panel = -0.089`) | **`Mass-Weighted / Signed-Prob CGR-Logit v2`** rescues 3D (`panel = +0.629` zero-shot!), yet surgical biopsies remain negative (`-0.204` vs **`GlioState P4 = +0.776 / +0.515`**) | Direct clinical head-to-head proof of `P4`'s 3D-to-surgical Double Generalization Gap. |
| **`V3-B`: Pediatric `H3.3K27M` `DIPGXIII` (`Entinostat` vs Unseen `Corin`)** | `GSM3003393–3404` (`n = 3` reps each), PubChem-verified SMILES | Official `AR-512`: `Entinostat AUC = 0.504` (`0` down genes); unseen `Corin GW = 0.023` (`< MS 0.033`), `AUC = 0.592` | **`Mass-Weighted CGR-Logit v2` (0-shot)**: `Entinostat GW 4.0×` (`0.047`, **`AUC = 0.624`**); unseen `Corin GW 2.9×` (`0.067`, **`AUC = 0.655`**, `Top100 = 0.277`) | Consistently beats official `CellGemma AR` zero-shot on novel unseen SMILES scaffolds. |
| **`V3-C`: `Mass-Weighted CGR-Logit v2` & `Sentinel-Pinned` Ablation** | `GSE185213` ALL `n = 27` surgical GBM organoids (`Standard` vs `Sentinel-Pinned` `Source:`) | `AR-2048 GW = 0.0693`, `AUC = 0.7673` (`70.4 s/GBO`) | **`Mass-Weighted CGR-Logit v2 (τ=0.50)` LOPO-CV**: **`GW = 0.1850` (`27/27` wins vs `MS = 0.1820`, `p = 1.49e-8`)**, **`AUC = 0.7920` (`p = 1.37e-5`)**, `19.1×` faster; pinning 24 sentinels degrades (`GW 0.1834`, `IDO1 -53%`) | Solves tail-noise inflation to surpass `Mean Shift` on `100%` of patients & proves prompt-stuffing cannot replace `cis-ATAC` gating. |
| **`V4-A`: 9-Line Human `TP53-WT` GBM GSC Replication + `HBMEC` Control** | `GSE291870` (`7` GSCs + `1` normal `HBMEC`) + `GSE280891` (`BT145/BT286`) | `AR-512` 9-GSC `TP53/P4 panel = -0.2898`, `AUC = 0.4361` | **`Signed-Prob CGR-Logit v2` (0-shot)**: **`panel = +0.2311` (`8/9` GSCs win, Wilcoxon `p = 0.0117`)**, **`AUC = 0.5453` (`8/9`, `p = 0.0078`)**; `CDKN1A > 0` in `9/9` malignant GSCs vs `-1.33` in normal `HBMEC` | Replicates zero-shot `TP53` rescue across 9 independent human GBM GSCs with malignant vs endothelial cell-state specificity. |
| **`V4-B`: Causal Surgical Admixture Purification (`NCT03107780`, `n = 8`)** | 3-regime causal prompt intervention (`Raw` vs `−113` host-gene `Purified` vs `50/50 GSC Projected`) | `Raw`: `panel = -0.1891`, `CDKN1A = -3.02` (`1/8`), `GDF15 = -5.28` | **`Admixture-Purified`**: causally flips **`CDKN1A -> +3.52` (`4/8`), `MDM2 -> +3.53` (`5/8`), `GDF15 -> +9.16`, `panel -> +0.1227` (`5/8` rescued), `GW +50%`**; naive `50/50 GSC` blend fails (`-0.4745`) | Clean causal double-dissociation proving non-malignant host-brain admixture drives in vivo `CellGemma` sign inversion. |
| **`V4-C`: End-to-End `CellGemma-GlioState Bilinear Hybrid v4` (Strict LOPO-CV)** | Symmetric 5-model ablation (`0%` leakage) on `GSE185213` (`n=27`) & `NCT03107780` (`n=8`) | `GSE185213`: `MS 0.182`, `M1 0.188`, `M2 cis-ATAC 0.131`, `M3 (No CG) 0.2415` | **`M4 Bilinear Hybrid v4` on `GSE185213`**: **`GW = 0.2469` (`25/27` vs MS `p = 7.45e-8`; `23/27` vs `M3` `p = 1.59e-5`), `AUC = 0.8790`, `ml×open = +0.00616`**; on `NCT03107780`: `M4 0.2408 ≈ M3b 0.2404` (`p=0.844`, `ctrl_expr` dominates) | Proves genuine multiplicative `CellGemma × cis-ATAC` synergy on purified surgical GBOs while honestly bounding bulk surgical biopsies where patient-matched Multiome `P4` (`+0.776`) stays essential. |

---

## Reproducing Locally

```bash
# 1. Re-merge cached native bfloat16 Stage A + Stage B outputs
uv run --isolated --no-project --with numpy --with scipy python3 scripts/04_colab_cellgemma_bf16_full_and_logit_bridge.py merge

# 2. Regenerate dynamically bound 300-DPI PNG + Type0 vector PDF figures
uv run --isolated --no-project --with numpy --with scipy --with matplotlib python3 scripts/03_generate_publication_figures.py

# 3. Run automated v2 verification & portfolio non-modification audit
uv run --isolated --no-project --with pytest --with numpy python3 -m pytest tests/test_cellgemma_integration_audit.py -v
```

