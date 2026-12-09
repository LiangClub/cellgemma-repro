# CellGemma, measured

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24933554.svg)](https://doi.org/10.5281/zenodo.24933554)

Preprint describing this work: *Measuring the setup, not the score: prompt format, rank-dominated magnitudes and evaluation-data ceilings in google/cellgemma-e4b*, [doi:10.5281/zenodo.24943842](https://doi.org/10.5281/zenodo.24943842).

What `google/cellgemma-e4b` actually does, with one measurement per claim and **not a single one
that needs a GPU to check**. A local copy of the model (revision `6212145e`), the scripts, the
findings, and the data each number is verified against.

## In five lines

1. **The number it outputs is not your cell.** Moving a gene from the top of the emitted list to
   the bottom changes the delta **17–23× more** than moving its baseline from the 10th to the 90th
   percentile. On a counterfactual rank × baseline grid, rank takes **85–91 %** of the variance and
   the cell **1 %** — a split that meets its preregistered criterion in tahoe and **fails in k562**,
   where only the delta-unit statement holds. How long the response happened to be weighs **nine
   times more** than the cell, and flips the sign. Read the list, not the numbers.
2. **Turning the model on adds no direction over a file you can read without a GPU.** With a
   properly formed prompt the emitted sign is right **86.4 %** of the time against real K562; the
   decoder's own `mean_delta_global`, with nothing switched on, is right **88.0 %**. With the **run**
   as the unit the file is not tied but ahead, by **2.19 pt** (95 % CI 1.08–3.34); the one batch
   where the model wins is the globin knockdowns over the whole list, by 1.29 pt. And "right against
   real K562" means right about a **mean over 236 CRISPRa perturbations**: for KLF1, the one
   perturbation whose own response we hold, agreement drops from 82.6 % to **50.2 %**.
3. **The benchmark it gets compared against cannot tell a model from a constant.** On the 20-pair
   gold standard, answering always "up" scores **13/20** and CellGemma **11/20** — and 13 against
   11 over the same pairs **is not a difference** (exact McNemar, bound p = 0.50). In the globin
   block the constant gets 6 of 8 rows for free by construction.
4. **What does hold: the signature identifies the compound.** Success **0.903** (p = 0.0001 over
   10,000 permutations) with no external label, and it survives six attacks. It replicates over
   **50 compounds** in four batches: 0.993 with 24, 0.999 with 12 that differ by a single
   substituent, 1.000 with real drug names and aromatic SMILES. Two runs of the same compound share
   **47 %** of their upregulated genes. Screening **by compound** fits; by chemical structure
   (ρ = +0.008) and for a single gene, it does not.
5. **Seventeen of our own headlines fell when we measured them again.** Each one is written down,
   dated, with the control that knocked it over:
   [`findings/what-fell-apart.md`](findings/what-fell-apart.md). Four of them had the same single
   cause: the prompt was not wrapped the way the model card requires — and the newest, #17, is the
   claim that the wrapper *also* raised sign accuracy, which did not survive holding the compounds
   and the list length fixed.

## Is this any use to you?

If you are considering CellGemma for something real, these are the four questions that cost months
and GPU hours, already answered, with the script to redo each one with your genes and your cell:

| what you want to do | what the measurement says | how to check it |
|---|---|---|
| Can the model see **my** gene in **my** cell? | Only if the gene falls inside the window of the 1,000 most expressed. If it does not, the model answers from memory | `preflight.py` — exits with code 1 if none make it, so you can use it as a **gate** before spending anything |
| Can I trust the number it gives? | No. Rank in the list moves it 17–23× more than your cell does. Compare **fractions**, never ranks, and use only the head of the list | `variance_split.py`, `decoder_inputs.py`, `control_rank_baseline_confound.py` |
| Does something simpler beat it? | **Slightly, yes**: the model's own file, with no GPU, is right 88.0 % against the model's 86.4 %, and with the run as the unit it is ahead by 2.19 pt (CI 1.08–3.34) | `prior_vs_real.py`, `sign_by_batch.py`, `sign_unit_is_the_run.py` |
| Can I screen compounds? | **By compound, yes** (two runs share 47 % of the genes); **by chemical structure, no** (ρ = +0.008); **for a single gene, no** (ATXN2 sits at rank 1,402 and is never emitted) | `run_reproducibility.py`, `chemistry_without_literature.py`, `atxn2_screen.py` |

**If you are about to read a paper or a benchmark on these models**, take two things with you: the
constant they are missing (always "up" scores 13/20) and the natural rival of any figure (the
decoder's own mean change, which needs no model at all). Without those, a percentile says nothing.

**If what interests you is the method**, this is a worked example of measuring a biology model
without a GPU and without fooling yourself: 37 commands anyone can run in minutes, preregistrations
carrying the SHA-256 seal of the data, and seventeen retractions of our own.

**And what cannot be verified from outside, said before anyone has to ask:** this repo's git
history starts on **7 Dec 2026**, so it does **not** prove the files in `preregistrations/` were
written before the data. What *is* verifiable is what each one seals: the chemistry one carries the
**SHA-256 of the compound list** and its script **aborts** if the seal does not match, and the
preregistered analyses validate themselves against synthetic data (`--smoke`). The Zenodo
archive of v1.0.0 ([10.5281/zenodo.24933555](https://doi.org/10.5281/zenodo.24933555), 7 Dec 2026)
gives a third-party date for the files as they stood that day. It says nothing about earlier dates:
the *date* a preregistration was written is still our word, and the *seal* is not.

**What this is not:** not a model, not an improvement on CellGemma, and not a verdict on whether
the approach has a future. It is what revision `6212145e` does when you measure it.

See also: what others had already measured, repo by repo
([`findings/compared-with-the-others.md`](findings/compared-with-the-others.md)); the research line
and next steps ([`RESEARCH-LINE.md`](RESEARCH-LINE.md)); how it got here, by date
([`HISTORY.md`](HISTORY.md)).

## The rules

The first three are the foundation; the other four were added after tripping over something. In
full, with the trip that paid for each, in [`RESEARCH-LINE.md`](RESEARCH-LINE.md).

1. **Every claim, a script.** If it cannot be run, it does not go in.
2. **Every measurement, a positive control.** A percentile means nothing until you have beside it
   the percentile of something that genuinely should show up.
3. **Try to knock it down before reporting it.** If it falls, write down that it fell, dated.
4. **The positive control covers the axis of the statistic**, not just the axis of the data: if you
   measure a correlation between A and B, check that **A varies**.
5. **Before publishing a negative number about a model**, check it is invoked the way its own model
   card requires. Four retractions here have that single cause.
6. **Measure power before reporting the headline.** Below 80 % it is a hypothesis: logged as open,
   not cited until it replicates. Two positives died that way.
7. **Comparing two batches means matching the perturbations and the length of the answers.**
   Otherwise the number measures which genes were named. Retraction #17 cost this one: a 17-point
   gap between prompt formats became 2 points once the compounds and the first-200-genes cut were
   held fixed.

## What has been measured

**Thirty-seven claims**, one row each, with the script that checks it in minutes without a GPU and
the finding carrying the full numbers, controls and limits. Each one has its finding in `findings/`
and its command among the 37 checked below. The short version of what holds and what does not is
in [`CONCLUSIONS.md`](CONCLUSIONS.md).

### How the apparatus is built

| claim | where |
|---|---|
| The decoder **cannot see which gene it is dealing with**: 12 inputs, 2,699 parameters | `probe_decoder.py` · [finding](findings/decoder-blind-to-the-gene.md) |
| The "sign bug" going round **is an artefact** of deltas of size one-millionth; with \|delta\| > 0.1 the sign is right 70.5 %, and the proposed three-line clamp is not warranted | `verify_real_sign.py`, `control_sign.py` · [finding](findings/sign-decoder-artefact.md) |
| How far down the list you can believe it: 167 genes in tahoe, 62 in k562. **The cut belongs to the decoder**, there is no single rule | `reliable_cut.py` |
| Rank moves the number **17–23× more** than the cell; on the grid, 85–91 % rank against 1 % cell, criterion met in tahoe and failed in k562 | `variance_split.py`, `control_rank_baseline_confound.py` · [finding](findings/how-much-is-your-cell.md) |
| **8.9 % is how long the response happened to be** — nine times the cell; the same gene at the same rank flips sign in 9 of 13 decoders when the list grows | `decoder_inputs.py` · [finding](findings/decoder-inputs.md) |

### What the model knows

| claim | where |
|---|---|
| The gene tokens are **new** (19,560 of 19,720 above the base vocabulary) and **do not copy their own name**: the biology in them was learned from the screens | `embeddings_were_new.py` · [findings](findings/the-embeddings-were-new.md), [prior](findings/the-prior-is-in-the-token.md) |
| An embedding **predicts how much a gene moves** (ρ = 0.93) — but underneath the prior there is biology: cholesterol 0.1135 against 0.0113 for the orthographic control | `probe_embedding_readout.py`, `probe_minus_the_prior.py` |
| How much biology, in bulk: **81 % of Reactome's 2,069 pathways**; the brain, 3rd from last of 29 domains | `pathway_map.py` · [finding](findings/pathway-map.md) |
| **No decoder is neural** (percentile ≤ 62 for brain markers against 74–92 for its own tissue) — **but that percentile is almost the gene's expression percentile**, and controlled for it everything flattens to 38–72 | `decoder_coverage.py`, `brain_deflation.py` · [finding](findings/brain-decoder.md) |
| **The public gold standard cannot tell a model from a constant**: 13/20 always "up" against 11/20, which is not a difference (McNemar bound p = 0.50). Saying the constant "wins" was retraction #16 | `score_gold_standard.py`, `mcnemar_bound_gold_standard.py` · [finding](findings/gold-standard-vs-a-constant.md) |
| **Fetal globin, all 64 runs: 7/8 counting everything, 5/8 under the benchmark's own rule**, against a 6/8 bar. Their published 5/8 reproduces exactly, and **the whole measurable margin is one perturbation** (p = 0.5) | `export_gold_standard.py`, `globin_futility.py`, `globin_position.py` · [finding](findings/globin-gold-standard.md) |
| **Norman's CRISPRa raises its own target in 355 of 361 cases** (p = 2.9e-93): the group-means pipeline is validated in both directions | `control_activation_target.py` · [finding](findings/control-activation-target.md) |
| **The signature identifies the compound: Success 0.903** (p = 0.0001), MRR 0.804, no external label — the most positive result in the repo | `analysis_identity.py` · [finding](findings/compound-identity.md) |
| **And it survives six attacks**: not length, not one compound, not the cut, not the aggregate, not drift — **and not direction**: without the sign it gives 0.908. It identifies by WHICH genes it names | `identity_robustness.py`, `control_identity_adjacency.py` · [finding](findings/identity-robustness.md) |
| **⚠ The 112 runs in `k562_v2_112` were generated with a MALFORMED prompt**, so their output has the wrong shape (61 of 112 emit only "+") and two replicates barely agree; everything measured on that batch alone carries this warning. **What the format does not change is the sign accuracy**: holding the compounds and the list length fixed, 74.7 % with the wrapper against 72.6 % without it, so the old "86.4 % instead of 71.0 %" is retraction #17 | `sign_by_batch.py`, `format_or_compounds.py` · [finding](findings/format-or-compounds.md), [earlier](findings/the-prompt-without-the-wrapper.md) |
| And that 86 % holds with the control over the **same** genes: 86.2 % against real and 57.4 % against brain (29 points of specificity, 95 % CI 84–91 %) | `sign_robustness.py` · [finding](findings/sign-robustness.md) |
| Its accuracy looks like its prior's accuracy: where emitted sign and prior disagree it goes with the prior 55.1 % against 44.9 % — **p = 0.111, so no resolution**, only the absence of any sign that it departs from the file | `emitted_sign_vs_real.py` · [finding](findings/emitted-sign-vs-real.md) |
| **Switching the model on does not improve the direction already written down**: 86.4 % against the prior's 88.0 %, 31 to 22 where they differ (p = 0.27) | `prior_vs_real.py` · [finding](findings/prior-vs-emitted.md) |
| **With the run as the unit the prior is ahead**: −2.19 pt for the emitted sign in the wrapped compound batch (CI −3.34 to −1.08) and −9.36 pt in the unwrapped one; **+1.29 pt for the model** in the globin knockdowns over the whole list (54 of 64 runs). Truncation explains none of it | `sign_unit_is_the_run.py` · [finding](findings/sign-unit-is-the-run.md) |
| **"Agrees with real K562" is agreement with an average, not with a response**: for KLF1, 82.6 % against the 236-perturbation mean and **50.2 %** against KLF1's own measured direction, 28th of 31 reference perturbations | `reference_is_a_mean.py` · [finding](findings/reference-is-a-mean.md) |
| **The identity result replicates over 50 compounds**: 0.993 with 24, 0.999 with 12 in near-identical pairs, 1.000 with real drug names and aromatic SMILES (all p = 0.0001) | `identity_other_batches.py` · [finding](findings/identity-other-batches.md) |
| **The neuron ceiling is not just "smaller effects"**: the typical Tian response equals its own split-half noise (ratio 1.00 against 3.15 in Norman), and in the shared response-size band the medians are +0.002 against +0.780 | `ceiling_effect_size.py` · [finding](findings/ceiling-effect-size.md) |
| **It does not read chemical structure: measured three times, headline withdrawn.** The +0.382 from 6 Dec had 54 % power and the preregistered replication (24 compounds, sealed list) gives ρ = +0.093, inside its null | `chemistry_without_literature.py` · [finding](findings/chemistry-without-literature.md), [the positive that did not hold](findings/chemistry-pairs.md) |
| **Two runs of the same compound share 47 % of their upregulated genes** (0.467 against 0.029, p = 5e-04; that median **pools the two conditions** — within the 60 `normal` tahoe runs alone it is 0.639 against 0.166, same p, so the pooled figure is the conservative one). With the prompt wrong it was 0.035: it was the prompt, and **not** the compounds or the length of the list — matched on both it is 0.338 against 0.050 ([format or compounds](findings/format-or-compounds.md)) | `run_reproducibility.py`, `format_or_compounds.py` · [finding](findings/reproducibility-with-the-wrapper.md) |
| **The compound is recovered with the cell swapped too**: 0.983 with tahoe's baseline, 0.853 with k562's | `identity_by_condition.py` · [finding](findings/identity-by-condition.md) |
| **Across cell types what is shared is HOW MUCH a gene moves, not WHICH WAY**: 97.8 % sign agreement within a line, 41.4 % A549 against K562, a coin flip against a neuron | [finding](findings/are-the-decoders-alike.md) |
| **Our code reconstructs one of the decoders with ρ = +0.935**: `mean_delta_global` is a per-gene average, not a trained black box | `validate_pipeline_norman.py` · [finding](findings/validate-pipeline-norman.md) |
| **The 13 decoders do not resemble each other** (median +0.013 over 91 pairs) and the brain one correlates with none (max +0.032) — **and it is not noise**: two halves of its perturbations give +0.949 | `are_the_decoders_alike.py` · [finding](findings/are-the-decoders-alike.md) |
| **In real human neurons, 170 of 184 perturbations have no reproducible response**: the knockdown works (170/181) but two halves of the same cells correlate +0.002. **On data like that you cannot score any model perturbation by perturbation** | `mean_change_ceiling.py`, `control_knockdown_target.py`, `control_ceiling_depth.py` · [finding](findings/reproducibility-ceiling.md) |
| **The brain `mean_delta_global` the model is missing can be built**: 19,326 genes from 32,300 public iPSC neurons, two minutes of CPU — and its neural markers land at their expression percentile | `brain_decoder.py` · [finding](findings/brain-decoder.md) |
| Which genes you can ask about: **9 of the neurology panel's 79** fall inside the window | `preflight.py` · [finding](findings/neurology-table.md) |

### What it does with what you give it

| claim | where |
|---|---|
| **When choosing which genes to name, the decoder's prior wins, not your cell's expression**: −1.72 pt in k562 (p = 0.039) and −2.17 pt in tahoe (p = 3.2e-06). In tahoe the sign flips within the run: head +1.29 pt, tail −3.47 pt | `four_fractions.py`, `head_and_tail.py` · [finding](findings/cell-swapped.md) |
| ~~The opposite result~~ **⚠ quarantined 6 Dec: does not reproduce.** The +2.72 pt of the 4-bit batch changes sign in another lot, p < 0.05 on both sides; outside the prompt's window it disappears (p = 0.172) — it was only the window | `control_discordant_v2.py`, `discordant_window.py`, `degeneracy_filter.py` · [finding](findings/discordant-genes-result.md) |
| And the effect size **does not transfer**: it grows with how long the response comes out (ρ = +0.62) | `length_and_discordant.py` |
| The emitted list **is not the prompt reordered** (ρ = +0.30), but only 31 % of the genes named were in the prompt — and coverage **falls with depth**, from 73 % in the first 25 to 14 % past rank 400. **From a response, you use the head of the list** | `prompt_order.py` · [finding](findings/only-the-head-is-your-cell.md) |
| In a knockdown, **the gene in the answer may already be in the prompt**: BCL11A's graph sentence names HBG1 (p = 5.5 × 10⁻⁶). But the graph holds a single relation: it gives away the gene, never the direction | `graph_leak.py` · [finding](findings/graph-leak.md) |

## Checking the whole thing

You need Python with `numpy`, `torch` and `tokenizers`. **None of this uses a GPU.** Each script
runs on its own, with `-I`:

    python -I scripts/probe_decoder.py
    python -I scripts/verify_real_sign.py results/identity tahoe
    python -I scripts/reliable_cut.py results/identity tahoe
    python -I scripts/variance_split.py results/identity
    python -I scripts/prompt_order.py results/identity
    python -I scripts/prior_vs_real.py
    python -I scripts/control_activation_target.py
    python -I scripts/analysis_cell_swapped.py
    python -I scripts/four_fractions.py
    python -I scripts/control_discordant_v2.py results/k562_v2_112
    python -I scripts/discordant_window.py results/k562_v2_112
    python -I scripts/decoder_inputs.py
    python -I scripts/length_and_discordant.py
    python -I scripts/graph_leak.py
    python -I scripts/preflight.py --cell tahoe --panel neurologia
    python -I scripts/decoder_coverage.py

The embedding ones need the embeddings **extracted first** (~200 MB, not stored in the repo). Order
matters: the four below read `emb.npy` and `genes.json`, which the first one creates.

    python -I scripts/extract_embeddings.py emb.npy genes.json
    python -I scripts/probe_embeddings.py
    python -I scripts/probe_embedding_readout.py emb.npy genes.json
    python -I scripts/probe_minus_the_prior.py emb.npy genes.json
    python -I scripts/pathway_map.py third_party_data/reactome/ReactomePathways.gmt emb.npy genes.json \
            model third_party_data/reactome/ReactomePathwaysRelation.txt \
            third_party_data/reactome/ReactomePathways.txt

The preregistered analyses validate themselves, without touching any data:

    python -I scripts/analysis_identity.py --smoke
    python -I scripts/analysis_cell_swapped.py --smoke
    python -I scripts/score_gold_standard.py --validate third_party_data/zhaojie-bench

The globin gold standard, from the runs to the score (the two figures the preregistration required):

    python -I scripts/globin_futility.py
    python -I scripts/export_gold_standard.py results/globin_gold_64 results/analysis/globin_all.csv --gold third_party_data/zhaojie-bench --all
    python -I scripts/score_gold_standard.py third_party_data/zhaojie-bench results/analysis/globin_all.csv
    # without --all you get the "only the ones that closed on their own" figure

The chemistry replication, which withdraws its own headline (it checks the list's seal first and
aborts if it does not match):

    python -I scripts/chemistry_without_literature.py results/chemistry_nolit

And the four controls added by the cold review of 7 Dec, each closing one objection to a result
that does stand:

    python -I scripts/control_identity_adjacency.py
    python -I scripts/control_ceiling_depth.py
    python -I scripts/control_rank_baseline_confound.py
    python -I scripts/mcnemar_bound_gold_standard.py

And the five of the audit of the preprint's limitations, same day. The first one retracts a
headline of ours (#17); the next two weaken results that stood; the last two strengthen them:

    python -I scripts/format_or_compounds.py
    python -I scripts/sign_unit_is_the_run.py
    python -I scripts/reference_is_a_mean.py third_party_data/scperturb_tian/NormanWeissman2019_filtered.h5ad
    python -I scripts/ceiling_effect_size.py third_party_data/scperturb_tian/TianKampmann2021_CRISPRi.h5ad third_party_data/scperturb_tian/NormanWeissman2019_filtered.h5ad
    python -I scripts/identity_other_batches.py

**Checked on 7 Dec 2026: 37 of 37 pass**, with
`.venv/Scripts/python.exe -I scripts/verify_the_readme.py`, which pulls the commands out of this
very page and runs them exactly as written. The slowest takes 3 min 16 s; the rest take seconds.
**Checking that it runs from scratch is part of the work**: a script that only works the way it was
launched one night is not reproducible.

## What lives where

| folder | what it is |
|---|---|
| `model/` | the local copy of `google/cellgemma-e4b`, revision `6212145e`: weights, decoders, `controls_sample.json`, `kg_sentences.json` |
| `findings/` | one finding per claim, with its raw output beside it (`*-output.txt`) |
| `preregistrations/` | what was going to be measured and by what criterion, **written before the data** |
| `results/` | the model's runs and the JSON of every analysis |
| `notebooks/` | the notebooks and GPU scripts that generate new runs. Nothing else in the repo needs a GPU |
| `scripts/` | every script: one per claim, plus the helpers. `verify_the_readme.py` runs the 37 commands this page promises and counts how many pass |
| `third_party_data/` | other people's data and repos (Reactome, the gold standard from `ZhaojieC/cellgemma-bench`, scPerturb's neuron h5ad). **Nothing in here is executed**: the files are passed as arguments to our scripts |

**A note on language.** The repo is in English. Two things are not: the field names inside the
stored JSON in `results/` (`corridas`, `salida`, `compuesto`...) and a few Python variable names,
because thousands of saved runs carry those keys and renaming them would make the code unable to
read its own data. The `findings/*.txt` are raw console output, kept as printed.

The two batches of runs are named by what differs between them -- **4-bit, without the turn
wrapper** and **bf16, with the wrapper** -- and not by the machine each was generated on. In six
captures that label is the only thing that was rewritten; no number was touched.

**What is not here, and why** (see [`.gitignore`](.gitignore) and [`LICENSES.md`](LICENSES.md)):
`model/` is 15 GB of Google's weights (Apache 2.0, left out for size; the download command is at the
end of `HISTORY.md`); the data folders belong to third parties and each carries its own `README.md`
with the link; `docs/` is the CellGemma paper; `emb_genes.npy` is 200 MB that
`extract_embeddings.py` regenerates. The recipe for generating new runs is the notebooks in
`notebooks/`.

## What is open

With the criterion written down, in `RESEARCH-LINE.md`. As of 8 Dec 2026:

- **The reproducibility clash with Hauser.** Two runs of the same prompt share a Jaccard of
  **0.124** in `cellgemma-microglia-eval` (FM5) and **0.467** here; with their metric our runs give
  0.511 (`hauser_jaccard_same_runs.py`), so it is not the metric; what was
  prompted and his longer lists (~550–1,000 genes against our ≤512) are not separated. Open.
- Separating sampling from model in the coverage drop.
- Fetal globin is **closed**: `globin_futility.py` gives 0 of 8 pairs within reach, so more
  replicates would change nothing.

## What will not be reopened

- **Screening new compounds by chemical structure.** Measured three times, the last with a sealed
  list: among non-analogue compounds ρ = **+0.008** (144 runs, 24 compounds).
- **Compound screening for a single gene.** The public labels are artefacts: 19 of 25 carry a flag,
  and ATXN2 appears in none of 100 runs.
- **Training a "brain" decoder.** It cannot see the gene: it would only recalibrate magnitudes.
- **Anything needing more GPU than is available** to produce its first number.
- The six clinical ideas from 3 and 4 December, each with its reason in `HISTORY.md`.

## Provenance and licences

Piece by piece in **[`LICENSES.md`](LICENSES.md)**. In short: the scripts are MIT
([`LICENSE`](LICENSE)), the findings CC BY 4.0, and **third-party material is not redistributed
here**, with one exception stated where you can see it: `data_viaB/` does hold third-party data, all
public domain (NCBI), with its provenance table in [`data_viaB/README.md`](data_viaB/README.md). The
model is Google DeepMind's (Apache 2.0); the gold standard is Chai and Karniadakis's
(`ZhaojieC/cellgemma-bench`, Apache 2.0); Reactome, CC BY 4.0; the Tahoe-100M metadata, CC0. The
measurements here are **about** CellGemma; they are not a Google product and not endorsed by Google.
