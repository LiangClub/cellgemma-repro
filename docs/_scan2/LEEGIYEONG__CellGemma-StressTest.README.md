# CellGemma-StressTest

**When does a cell-response prediction earn your trust?**

An independent evaluation toolkit for [Google's CellGemma](https://huggingface.co/google/cellgemma-e4b). Compare predicted drug responses with measured expression changes, check whether a simple mean-shift baseline does just as well, and inspect where predictions fail.

[![Tests](https://github.com/LEEGIYEONG/CellGemma-StressTest/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/LEEGIYEONG/CellGemma-StressTest/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-607D8B)](LICENSE)

[Results](#what-we-found) · [Quick start](#try-it-without-a-gpu) · [Run your own study](#evaluate-your-own-data) · [Methods](docs/PROTOCOL.md)

## What we found

The first measured study uses **SciPlex3 · A549 · 24 hours · 18,205 genes**. Eight compounds supply a training-only prior; two compounds, UNC0379 and Sirtinol, are evaluated at 0.1 and 10 µM. Actual BF16 predictions were generated on Kaggle, then reconstructed and scored independently on CPU.

![CellGemma and mean-shift comparison across three protocols: small positive correlation differences in rep2, but higher CellGemma RMSE in every protocol.](docs/assets/pilot-comparison.png)

**CellGemma did not improve aggregate RMSE over mean shift in any of these three protocols.** The small correlation gains in rep2 come with worse magnitude error. These are pilot observations, not a verdict on the model across datasets.

| Protocol | Pearson r: CellGemma / mean shift ↑ | RMSE: CellGemma / mean shift ↓ | Outputs at token cap |
| :--- | ---: | ---: | ---: |
| Rep1 · pooled controls, 30 cells | 0.6721 / 0.6768 | 0.04542 / 0.04511 | 0 / 4 |
| Rep2 · plate-matched controls, 30 cells | 0.0966 / 0.0866 | 0.05855 / 0.05780 | 2 / 4 |
| Rep2 · plate-matched controls, 240 cells | 0.0490 / 0.0430 | 0.04850 / 0.04741 | 2 / 4 |

*Equal weight per compound, then per eligible condition. Pearson r measures agreement in expression changes; it is not percent accuracy. RMSE is in the processed expression space.*

There are only **two test compounds**. The rep2 arms share treated cells and nested controls. Rep1-to-rep2 changes source replicate, sampling and control matching together, so the score drop cannot be attributed to one cause. Checkpoint exposure is unknown: this is **not independent OOD validation**. Capped generations and conflicting gene signs remain in the results, with their decoding policy recorded.

Read the [first pilot](docs/MEASURED_PILOT_RESULTS.md), [replicate/control follow-up](docs/REPLICATE_ROBUSTNESS_RESULTS.md), or [raw tables and figure](results/sciplex3-robustness/). The [post-hoc assay check](results/sciplex3-assay-quality/) separately examines measured-versus-measured agreement; it is not a model accuracy score or experimental ceiling.

**Generation sensitivity follow-up:** the fixed four-condition × three-seed grid is now verified at2,048/4,096/8,192-token prefix budgets. RMSE remained worse than mean shift in all nine seed/budget comparisons;4/12 trajectories still reached the8,192-token cap. See [the full results](docs/GENERATION_SENSITIVITY_RESULTS.md) and [raw token/prediction archive](results/sciplex3-generation-sensitivity/). Complete-generation performance remains unresolved for the censored cases.

## Try it without a GPU

```bash
git clone https://github.com/LEEGIYEONG/CellGemma-StressTest.git
cd CellGemma-StressTest
python -m pip install -e ".[chemistry,dev]"
cellgemma-stresstest demo --output runs/demo
```

Open `runs/demo/evaluation/report.html` for a self-contained report. The demo uses **synthetic data** to exercise the pipeline. It downloads no model weights. For the NumPy/SciPy-only path, install `.[dev]` and add `--skip-chemistry` to the demo command.

To reproduce a measured result from the small public fixture:

```bash
python scripts/verify_published_pilot.py --output runs/check-pilot
python scripts/verify_published_pilot.py --source results/sciplex3-rep2-controls30 --output runs/check-c30
python scripts/verify_published_pilot.py --source results/sciplex3-rep2-controls240 --output runs/check-c240
```

These commands verify file hashes and recompute the saved predictions' scores. They do not rerun the language model. All three fixtures are checked in CI alongside the software tests.

## How the evaluation works

```mermaid
flowchart LR
    A[Measured counts + metadata] --> B[Match controls and align genes]
    B --> C[Training-only mean-shift prior]
    B --> D[Held-out measured responses]
    B -->|Control inputs| E
    C --> E[CellGemma + assay decoder]
    C --> F[Mean-shift baseline]
    E --> G[Paired comparison]
    F --> G
    D --> G
    G --> H[Gene errors · pathway agreement · failure strata]
```

| Question | What the toolkit reports |
| :--- | :--- |
| Does the model add value over a simple prior? | Paired expression-change Pearson r and RMSE against train-only mean shift |
| Are biological response patterns preserved? | The same pathway weights applied to measured and predicted changes, with coverage and direction agreement |
| Where does performance change? | Separate Morgan/Tanimoto and Murcko scaffold descriptors, context and response-strength strata |
| Does it recover dose-dependent changes? | Measured-versus-predicted differences between adjacent doses, without assuming universal monotonicity |
| Can someone inspect the result? | Input hashes, model/decoder revisions, raw generations, per-condition tables and HTML reports |

Pathway scores here are weighted RNA-response summaries, **not GSEA or calibrated PROGENy activity**. Cells and microbulks are not counted as independent compound validations. Bootstrap intervals are exploratory with small compound samples.

## Evaluate your own data

Prepare the [six-file data bundle](docs/DATA_CONTRACT.md), or import raw counts using the [NPZ/H5AD guide](docs/DATA_IMPORT.md). The importer and the measured pilot have different documented preprocessing paths; choose the one that matches your assay.

```bash
cellgemma-stresstest validate data/my-study/bundle
cellgemma-stresstest evaluate data/my-study/bundle --predictions runs/predictions.npz --output runs/evaluation
```

Prediction sidecars must identify the model, decoder, preprocessing and training-derived prior. Chemical distance is measured against **your study's training compounds**, not CellGemma's full training corpus. A new split of public data does not establish that the checkpoint has never seen it.

### Generate new predictions with BF16

Follow the [Kaggle guide](docs/KAGGLE.md) for the guarded companion notebook, or the [official GPU smoke guide](docs/OFFICIAL_GPU_SMOKE.md) for the operation-tested BF16 route. The native-BF16 preflight and the tested T4 route have different hardware requirements; successful T4 execution does not imply native T4 BF16 support. No automatic precision downgrade is used.

The local adapter expects a downloaded checkpoint, an assay-compatible ExpressionDecoder and a pinned revision. New-assay transfer requires matching normalization and decoder calibration. Start from the [official inference guide](https://gemma.ai/models/cellgemma/inference/) and keep generation diagnostics, including token-cap hits.

## Find your way around

| Path | Contents |
| :--- | :--- |
| [`src/cellgemma_stresstest/`](src/cellgemma_stresstest/) | Data validation, inference adapters, metrics and reports |
| [`results/`](results/) | Small public input/prediction fixtures, hashes and measured results |
| [`notebooks/`](notebooks/) | Kaggle companion notebook |
| [`scripts/`](scripts/) | Dataset preparation, verification, export and figure generation |
| [`tests/`](tests/) | Leakage, alignment, reconstruction and metric checks |
| [`docs/PROTOCOL.md`](docs/PROTOCOL.md) | Study design and metric decisions |
| [`docs/VALIDATION.md`](docs/VALIDATION.md) | Verified execution record and remaining gaps |

## Current limits and next steps

This project does not reproduce the paper's full 32-setting benchmark, estimate Normalized Recovery, infer toxicity from RNA, or validate sequential treatment. Following the completed budget/seed study, priorities are resolving the remaining censored generations under a separate protocol, more independently treated compounds and wells, and a checkpoint-exposure audit before stronger generalization claims.

Issues and contributions are welcome, especially reproducible failure cases and assay compatibility checks. Include the input schema, preprocessing, checkpoint/decoder revisions and expected behavior. Run the checks locally with `python -m pytest -q`.

## Sources and license

Built around the [CellGemma model card](https://huggingface.co/google/cellgemma-e4b), [technical report](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf) and [official inference documentation](https://gemma.ai/models/cellgemma/inference/). This is an independent project, unaffiliated with Google.

Software: [Apache 2.0](LICENSE). Public SciPlex3 subsets and pathway resources retain their upstream terms; see [data attribution](results/sciplex3-pilot-v1/ATTRIBUTION.md). Full raw datasets, checkpoint weights and credentials are excluded from the repository.

