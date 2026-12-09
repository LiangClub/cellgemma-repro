# Osteoporosis treatment research

**Current decision.** No drug in the 2,265-structure screen cleared the full RNA confirmation rule. A measured bone-resorption benchmark is the next milestone.

[Research overview](RESEARCH.md) · [Candidate leaderboard](RESEARCH.md#candidate-leaderboard) · [Benchmark leaderboard](RESEARCH.md#benchmark-leaderboard) · [Branded report](https://difflabai.github.io/osteoporosis-perturb-gan/)

This project asks whether models of human bone-cell biology can help select existing drugs for a blinded resorption assay. We trained networks on human osteoclast and blood-monocyte expression, piloted Google DeepMind’s CellGemma on 14 drugs, then expanded the search to two drug registries. The decision, named compounds and limits of the evidence are in [STATUS.md](STATUS.md).

## Searching approved drugs

**The broad screen selected a group that ranked better than six comparison drugs, but no individual drug qualified for a resorption assay.** Technetium Tc-99m medronate ranked first in three of four settings and sixth in the fourth. The report includes the coverage, all 2,265 ranks and the 256 longer model responses. [Read the research report](results/catalog_screen/REPORT.md)

The [catalogue report](results/catalog_screen/REPORT.md) accounts for every ChEMBL phase-4 record and every active US Orange Book ingredient label in our snapshots. CellGemma scores each eligible structure on two human osteoclast profiles. The [complete ranking](results/catalog_screen/ranking.csv) orders drugs by agreement across both profiles and two maturation signatures. The [confirmation panel](results/catalog_screen/confirmation_panel.csv) compares six US-listed leaders with six US-listed compounds selected independently of their scores. Registry inputs supply names, structures and listing status. The ranking and confirmation use our model predictions and expression data.

From the project environment, reproduce the ranking, score the saved full responses and verify the decision on CPU.

```sh
python scripts/catalog_rank.py
python scripts/catalog_confirm.py score
python scripts/verify_catalog_screen.py
python scripts/plot_catalog_confirm.py
```

The frozen library, prompt inputs, first-pass results and all 256 confirmation responses are included. To rebuild the library from the pinned releases, run `python scripts/drug_catalog.py` followed by `python scripts/drug_catalog.py --extend`. The date and release checks protect against silently substituting newer source records. To regenerate the model outputs in a separate working copy, start with empty `first_pass`, `additional_pass` and `confirmation` subdirectories under `results/catalog_screen`. The commands below expose only GPU 0 and set a 12 GiB process budget. The recorded run began on two GPUs. After 1,456 structures it resumed on GPU 0 with the same batch shapes and frozen weights, staging decoder layers and looking up a 5.65 GiB embedding in system RAM. The confirmation uses the capped configuration.

```sh
export CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True
for shard in 0 1; do
    python scripts/catalog_infer.py --shard "$shard" --device cuda:0 --vram-gib 12
    python scripts/catalog_infer.py --shard "$shard" --additional --device cuda:0 --vram-gib 12
done
python scripts/catalog_rank.py
python scripts/catalog_confirm.py generate --device cuda:0 --vram-gib 12
python scripts/catalog_confirm.py score
python scripts/verify_catalog_screen.py
```

## The original 14-drug inference panel

The [matched drug screen](results/inference_drug_panel/REPORT.md) evaluates the original 14 marketed drugs on two human osteoclast profiles. CellGemma predicts each perturbation, then the scoring code compares it against untreated prompts across both measured maturation signatures. A separate sensitivity uses the project's donor-held-out neural trajectory models. The [frozen decision rule](protocols/inference_drug_panel.md) uses only these project inputs and outputs.

After installing the dependencies and fetching the expression data as described below, replay the completed study on CPU with the following commands.

```sh
python scripts/score_inference_panel.py
python scripts/verify_inference_panel.py
python scripts/plot_inference_panel.py
```

To generate predictions, run `python scripts/inference_panel.py prepare` followed by `python scripts/inference_panel.py generate --device cuda:0`. The generator resumes saved batches. For a full rerun, use a separate working copy and an empty `results/inference_drug_panel/generations/` directory. The recorded run used two RTX A6000s with seeds 211, 227, 233 and 241 on the first GPU and the alternating seeds on the second. Both input profiles for each seed ran on the same GPU.

## ParticleGAN for bounded monocyte expression ranks

The [application audit](results/particlegan_usage/REPORT.md) tests which aspects of the Alzheimer's ParticleGAN setup transfer to monocytes from people with low or high bone mineral density. The [frozen comparison](protocols/particlegan_usage.md) crosses a bounded output with a shared, BMD-conditioned model. It also evaluates the same three-checkpoint mixture and training-only calibration across all six generators. The report links the individual donor scores and the decision.

From the project root, activate the environment and fetch the public data as described below. These commands reproduce the audit with the included checkpoints. To repeat training from initialization, use a working copy with an empty `results/particlegan_usage/fits/` directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_PROC_BIND=false
python scripts/particlegan_host.py train --workers 8
python scripts/score_particlegan_usage.py
python scripts/verify_particlegan_usage.py
python scripts/plot_particlegan_usage.py
```

The shared bounded generator is the default ParticleGAN. To draw two low-BMD profiles from its final checkpoint, run the following. The output contains a percentile rank per selected probe. Use `--readout late_calibrated` to apply the three-state mixture and saved training-only calibration.

```sh
python scripts/particlegan_host.py sample --bmd low --seed 11 --n 2
```

## Extended neural training

The [40,000-update study](results/long_training/REPORT.md) compares ParticleGAN, a variational autoencoder and a generator trained with the energy score. It also checks training duration for the osteoclast trajectory and BMD classifiers. The [protocol](protocols/long_training.md) sets the final checkpoint and external comparison in advance. All saved fits and individual donor scores are included.

After installing the dependencies below and running `python scripts/fetch.py`, the following commands reproduce the extended study. Training uses CPU. The generator command resumes compatible checkpoints. To refit every generator from scratch, run in a fresh working copy with an empty `results/long_training/fits/` directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_PROC_BIND=false KMP_AFFINITY=disabled
python scripts/long_generators.py train --workers 6
python scripts/long_supervised.py --workers 3
python scripts/score_long.py
python scripts/plot_long_training.py
python scripts/verify_long_training.py
```

With the saved fits, `score_long.py` recomputes all generator scores and paired intervals without training. To draw two low-BMD profiles from the 40,000-update energy-trained generator, run the following.

```sh
python scripts/long_generators.py sample --family energy_mlp --bmd low --step 40000 --n 2
```

## Reproduce the pilot

Use Python 3.11. Network fitting and evidence checks run on CPU. The recorded drug screen used an NVIDIA RTX A6000 with BF16 support, PyTorch 2.14.1+cu130 and the Google weights at revision `6212145e0131d3744171739ea5232afc6aaa7c76`. Install the PyTorch wheel appropriate for the machine before installing the other pinned dependencies. All commands run from the project root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/fetch.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/train.py
OPENBLAS_NUM_THREADS=1 python scripts/generator.py train
python scripts/screen.py --batch-size 4
python scripts/score.py
python scripts/losartan_check.py
python scripts/plot_ranks.py
python scripts/audit.py
```

The repository includes all small trained checkpoints, generated drug responses, individual predictions and scores. With those artifacts and the six public inputs, skip training and GPU inference and run `scripts/score.py`, `scripts/losartan_check.py --rescore` and `scripts/audit.py`. The batch size and drug order affect the random draws. Completed batches can be resumed under the same settings. For an independent new screen, use a fresh checkout with an empty `results/generations/` directory. The published CellGemma weights are downloaded into the Hugging Face cache. [Google model card](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76)

To reproduce two synthetic bulk-monocyte profiles from the original 300-update low-BMD generator, run the following. Columns are the selected Affymetrix probe IDs. Values are model estimates on a within-sample percentile-rank scale. They can fall outside the physical range. The held-out comparison in the status report quantifies the model's fit.

```sh
python scripts/generator.py sample --bmd low --seed 11 --sample-seed 1981 --n 2
```

## Inputs and endpoints

| Study | Biological material | Use |
| --- | --- | --- |
| [GSE246769](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE246769) | 29 bulk RNA profiles from 8 human donors at up to four culture days | Predict the mean osteoclast maturation profile on a held-out donor. Five donors have both day 0 and day 9. Use their paired changes to score the drug predictions. |
| [GSE225974](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE225974) | 8 PBMC and 8 OC-like bulk profiles | Check agreement with the maturation signature using a group contrast. The precursor groups and culture conditions differ between studies. |
| [GSE56815](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE56815) | Circulating monocytes of 80 women selected for high or low hip BMD, balanced across menopausal status | Train donor-level BMD classifiers and high- and low-BMD profile generators. |
| [GSE7158](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE7158) | Monocytes of 26 younger Chinese women selected from the extremes of peak bone mass | External assessment of frozen high/low classification on a related Affymetrix platform. |

[Six source URLs and SHA-256 hashes](protocols/sources.json) pin the inputs. The [drug manifest](protocols/drugs.csv) records each PubChem CID, structure and source. The manifest is frozen for this analysis. `scripts/drug_panel.py` can resolve the structures again for a new study.

## Modeling details

- **Osteoclast maturation.** Compute log1p counts per 10,000 across the full library. Keep protein-coding genes and select the 512 most variable inside each training fold. Predict expression from culture day with a 12-hidden-unit tanh network. Average error within a donor, then across donors. The comparator is the day-specific training mean. The independent signature check uses the observed day 9 minus day 0 contrast.
- **BMD classification.** Rank intensities within each sample over shared non-control probes. In each training fold, select 32 probes by univariate F score and fit the scaler. Five folds balance BMD group and menopausal status. Average probabilities across three 8-hidden-unit networks. Logistic regression uses the same selected probes. Refit on all 80 women before scoring the external cohort. The reported stratified participant bootstrap intervals describe uncertainty conditional on the fitted predictions.
- **BMD generation.** Train two seeded ParticleGAN EMPF models per BMD group and evaluate against the empirical distribution for that group on a 16-donor development holdout. Inputs are bulk expression ranks over 32 training-selected probes. The drug-screening model uses observed osteoclast profiles.
- **Drug predictions.** Prompt CellGemma with the 1,000 top genes of the mean day 9 osteoclast profile and each drug's name, SMILES and hypothetical 1 µM concentration. Use the same source as its mean-shift reference because there are no matched drug-treated profiles in this assay. Score the leading signed residual genes directly. Positive scores indicate opposition to the measured maturation signature. The pretrained model was applied without bone-specific fine-tuning or an assay-calibrated decoder. [Google's input and output specification](https://gemma.ai/models/cellgemma/inference/)

## Result files

| Artifact | Contents |
| --- | --- |
| [Training summary](results/training.json) | Donor prediction errors, external signature agreement and BMD AUROCs |
| [BMD predictions](results/bmd_predictions.csv) and [osteoclast prediction errors](results/profile_folds.csv) | Individual classifier scores and per-donor/sample prediction errors |
| [ParticleGAN held-out study](results/generators/summary.json) | Generator and empirical energy scores for each group and seed |
| [Losartan follow-up](results/losartan_check/decision.json) and [rank figure](results/drug_ranks.png) | Four new seeds, rotated positions, second-cohort input and scoring signature |
| [Drug ranking](results/drug_ranking.csv) and [decision](results/screen_decision.json) | Compound scores, control recovery, repeatability and advancement decision |
| [Draw-level readout](results/drug_draws.csv), [raw responses](results/generations/) and [prompts](results/prompts.json) | Signed gene coverage and provenance for each score |

## Data and model attribution

The drug catalogue adapts ChEMBL release 37, produced by the ChEMBL team at EMBL-EBI. We selected phase-4 records, reconciled parents and salts, and joined active US ingredient labels and PubChem structures. The ChEMBL-derived catalogue data are distributed under the Creative Commons Attribution-ShareAlike 3.0 Unported license. [ChEMBL](https://www.ebi.ac.uk/chembl/) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) · [FDA Orange Book](https://open.fda.gov/data/orangebook/) · [PubChem](https://pubchem.ncbi.nlm.nih.gov/)

The four expression cohorts and their GEO accessions appear in the inputs table above. Google DeepMind provides CellGemma E4B under Apache 2.0. The scripts fetch the pinned Google weights separately. The small checkpoints in this repository are fits from this osteoporosis project. [CellGemma model and research-use guidance](https://huggingface.co/google/cellgemma-e4b) · [Expression input hashes](protocols/sources.json)
