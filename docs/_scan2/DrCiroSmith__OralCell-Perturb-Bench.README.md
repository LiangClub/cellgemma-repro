# OralCell-Perturb-Bench

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero_banner_dark.svg">
    <img src="assets/hero_banner_light.svg" alt="OralCell-Perturb-Bench: five-stage workflow and headline metrics" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://drcirosmith.github.io/OralCell-Perturb-Bench/"><img src="https://img.shields.io/badge/Interactive%20Studio-GitHub%20Pages-0F766E?style=for-the-badge" alt="Interactive Studio"></a>
  <a href="https://github.com/DrCiroSmith/OralCell-Perturb-Bench/actions/workflows/ci.yml"><img src="https://github.com/DrCiroSmith/OralCell-Perturb-Bench/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

## The 15-second answer

I tested whether `google/cellgemma-e4b`, with no fine-tuning, can predict how real human oral cells change in two diseases:

- **Oral squamous cell carcinoma (OSCC, `GSE103322`).** The input is cancer cells in partial epithelial-to-mesenchymal transition (p-EMT): the invasive-front cells linked to deeper invasion and lymph node spread.
- **Severe periodontitis (`GSE164241`).** The input is 60 immune cells (`PTPRC+` leukocytes) from healthy gingiva of 3 donors, compared against periodontitis gingiva (alveolar bone loss) from 3 other donors.

The answer splits in two:

1. **Better than random, but weak.** Placing the predicted change on the genes CellGemma chose beat 100 of 100 placements on random expressed genes (`p = 0.0099`) in 4 of 4 setups (on `parse` the model's own change still lowers r, only less than random placements do). This shows that gene placement matters, not that the biology is right: CellGemma's UP and DOWN calls agree with the biopsy direction for only 53% (OSCC) and 51% (periodontitis) of emitted genes, close to a coin flip.
2. **Effect sizes fail.** Mean per-cell Pearson r stays between `0.0117` and `0.1343` across setups (single cells span `-0.1138` to `0.2208`). On `parse` the baseline (`0.1868`) beats CellGemma (`0.1343`), which wins on only 7 of 60 cells; on the other three setups CellGemma leads by only `0.0067` to `0.1065`. Predicted changes are 1.8x to 69.9x smaller than the biopsy at their peak (22.7x on OSCC `tahoe`: `8.05` versus `0.354`).

**Required input.** Single-cell RNA sequencing of a tissue biopsy (19,720 genes per cell). Not a photo, saliva test, or radiograph. Research use only; not a diagnostic.

**Who uses this, and what next.** Translational labs deciding whether single-cell AI models are ready to guide oral experiments. Today, treat CellGemma's gene list as an unvalidated hypothesis list (its direction is often wrong) and do not use its predicted effect sizes.

## Does CellGemma's gene list point the right way?

The landmark oral genes CellGemma emits most often, scored against the true biopsy change. OSCC truth is non-p-EMT minus p-EMT cancer cells (the prompt asked the model to reverse p-EMT); periodontitis truth is periodontitis minus healthy leukocytes. A cell counts as right when its token sign matches the sign of the true change.

| Cohort | Gene | True change | Cells UP | Cells DOWN | Cells in the right direction |
| :--- | :--- | ---: | ---: | ---: | ---: |
| OSCC | `SLPI` | `+4.172` | 0 | 32 | 0 / 32 |
| OSCC | `S100A9` | `-1.015` | 21 | 9 | 9 / 30 |
| OSCC | `S100A2` | `-5.974` | 0 | 29 | 29 / 29 |
| OSCC | `CXCL13` | `-0.312` | 28 | 0 | 0 / 28 |
| OSCC | `KRT17` | `-5.303` | 0 | 28 | 28 / 28 |
| OSCC | `S100A8` | `-2.006` | 22 | 6 | 6 / 28 |
| OSCC | `DSP` | `-1.705` | 0 | 24 | 24 / 24 |
| OSCC | `EPCAM` | `+2.419` | 1 | 19 | 1 / 20 |
| Periodontitis | `HLA-A` | `+0.036` | 48 | 0 | 48 / 48 |
| Periodontitis | `HLA-B` | `+0.015` | 48 | 0 | 48 / 48 |
| Periodontitis | `B2M` | `-0.164` | 47 | 0 | 0 / 47 |
| Periodontitis | `S100A9` | `+0.902` | 22 | 21 | 22 / 43 |
| Periodontitis | `FCER1G` | `-1.257` | 8 | 31 | 31 / 39 |
| Periodontitis | `HLA-C` | `+0.351` | 38 | 0 | 38 / 38 |
| Periodontitis | `NFKBIA` | `-0.301` | 32 | 3 | 3 / 35 |
| Periodontitis | `ISG15` | `-0.330` | 34 | 0 | 0 / 34 |

Across every emitted token (genes with zero true change excluded): OSCC 2,787 of 5,228 agree (53%); periodontitis 3,144 of 6,122 (51%).

## Pipeline

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fig2_stage1_stage2_architecture_dark.svg">
    <img src="assets/fig2_stage1_stage2_architecture_light.svg" alt="Five-stage pipeline from oral biopsy to falsification gate" width="100%">
  </picture>
</p>

## Live benchmark results

Confidence intervals are cell-level bootstraps; cells from one donor are not independent, so they are narrower than donor-level intervals would be.

| Cohort | Decoder | Cells | CellGemma r (cell-level 95% CI) | Baseline r (cell-level 95% CI) | Cells won | Top-100 DEG r (CG / baseline) | Donor-level r (mean, range) | Perm p |
| :--- | :--- | ---: | :---: | :---: | ---: | :---: | :---: | ---: |
| GSE103322 OSCC p-EMT | `sciplex` | 50 | `0.0522` (`0.0456` to `0.0583`) | `0.0361` (`0.0334` to `0.0388`) | 40 / 50 | `-0.0020` / `0.0211` | not tracked | `0.0099` |
| GSE103322 OSCC p-EMT | `tahoe` | 50 | `0.0263` (`0.0138` to `0.0377`) | `-0.0802` (`-0.0835` to `-0.0768`) | 50 / 50 | `0.0632` / `0.0097` | not tracked | `0.0099` |
| GSE164241 Periodontitis | `dong` | 60 | `0.0117` (`0.0017` to `0.0215`) | `0.0051` (`0.0000` to `0.0092`) | 37 / 60 | `-0.1392` / `-0.2620` | `0.0117` (`-0.0094` to `0.0240`, N = 3) | `0.0099` |
| GSE164241 Periodontitis | `parse` | 60 | `0.1343` (`0.1217` to `0.1462`) | `0.1868` (`0.1805` to `0.1915`) | 7 / 60 | `0.1234` / `0.1586` | `0.1343` (`0.1070` to `0.1559`, N = 3) | `0.0099` |

On `dong`, CellGemma is ahead in 2 of 3 donors; cells from one donor are not independent.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fig1_cohort_vs_null_dark.svg">
    <img src="assets/fig1_cohort_vs_null_light.svg" alt="CellGemma E4B versus Delta_0 with 95% confidence intervals" width="100%">
  </picture>
</p>

## Glossary

- **Pearson r:** agreement between the predicted and the true 19,720-gene log-expression change (1 is perfect, 0 is no linear agreement).
- **Baseline (Delta_0):** emits zero gene tokens, so the decoder returns only its average training shift. It is not zero change. A model must beat it to justify its compute.
- **Perm p:** one test per setup on the cell-averaged prediction. The statistic is the gain in Pearson r that CellGemma's own change adds on top of the baseline; the same values are shuffled onto random expressed genes 100 times, and `p = (k + 1) / (n + 1)` where `k` counts shuffles that gain at least as much. `p = 0.0099` means none did. On `parse` the observed gain is negative, so there it only shows the model's change hurts r less than shuffled values. It tests Stage 1 and Stage 2 together, not the biology of the tokens alone.
- **Dir. conc.:** share of all genes with a non-zero true change whose full predicted change (baseline plus tokens) has the matching sign; every setup is at or below 0.335. A prediction of exactly zero counts as a miss, so 0.5 is not its chance level. It differs from the token-level direction figure above, which counts only emitted genes.
- **sciplex, tahoe:** decoders that learned from cancer cell lines treated with drugs in a dish (paired with OSCC).
- **dong, parse:** decoders that learned from blood immune cells stimulated with cytokines in a dish (paired with periodontitis).

## Red-team audit and limitations

1. **Donor and tumour pseudoreplication.** The 60 periodontitis input cells come from 3 healthy donors (GSM5005048, GSM5005049, GSM5005051), 20 cells each, and the target from 3 different periodontitis donors (GSM5005058, GSM5005059, GSM5005060): N = 6 people. The 50 OSCC input cells carry 9 sample-name prefixes as labelled in GSE103322 (formats are mixed, such as HN25 and HNSCC25, so the true tumour count may be lower), and HNSCC25 alone supplies 20. On the target side HNSCC18 supplies 33 of 50 cells while HNSCC25 supplies only 3, so the OSCC truth also carries tumour-to-tumour differences. Cell-level intervals understate this variance; the studio plots every periodontitis donor separately.
2. **Wrong-direction tokens.** Only 53% (OSCC) and 51% (periodontitis) of emitted UP / DOWN calls match the biopsy sign. On the 100 most-changed genes the split is 58% (OSCC) and 36% (periodontitis), the second below 50% (a token count; the same gene repeats across cells, so this is not an independent N). The permutation test is sign-aware, but it only asks whether the model beats shuffled copies of its own values, so it can pass while about half of all calls point the wrong way.
3. **Out-of-distribution domain shift.** All four decoders learned short in vitro perturbations, not chronic in vivo disease states. Peak amplitude compression spans 1.8x to 69.9x across setups (6.0x to 211x at the 99th percentile).
4. **Compositional confounding.** The periodontitis target compares unpaired healthy and diseased leukocyte pools. T cells make up 8 of 60 input cells but 17 of 60 target cells, so the target mixes cell-type proportion shifts with cell-intrinsic change.
5. **Correlation dilution and token horizon.** Correlations run over all 19,720 genes, and `max_completion_tokens = 256` caps Stage 1 at roughly 128 signed tokens per cell.

## Reproduce

```bash
pip install -e ".[dev]"
pytest -v
python scripts/build_docs_and_site.py
```

The build reads only cached results; it makes no model, GPU, or network call.

**Provenance:** `run_id = d800bf55-da91-48d6-94c2-c9c82b1395a5`, `dataset_sha256 = 7ca975910508b4f651df63d49d6eac0b44a4d79c4ffa53f1c4a243a169026427`, `total_tokens = 245,869`, `cache_hits = 110`, `live_http_calls = 0`, `laptop_gpu_watts = 0`.

