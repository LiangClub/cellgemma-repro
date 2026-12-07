# CellGemma on SciLifeLab Serve

Predict how a human cell's gene expression changes after a drug, a CRISPR knockdown or
activation, a cytokine or a clinical treatment — using Google DeepMind's **CellGemma**
([`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b), Apache 2.0) running
**on CPU server hardware at [SciLifeLab Serve](https://serve.scilifelab.se)**.

> **Research use only.** Predictions are hypotheses that need laboratory validation. They
> must not be used for clinical diagnosis, patient care or medical decisions.

This project is a deployment adaptation of
[`robert-mcdermott/cellgemma-mlx`](https://github.com/robert-mcdermott/cellgemma-mlx)
(the macOS/MLX web app) for a headless Linux CPU service. Everything scientific in that
project — the exact training-format prompt builder, the NumPy expression decoder, the 13
dataset decoders, the bundled A549/K562 control cells, resumable CSV screens, control-profile
preprocessing and the offline test suite — ports unchanged. The one Apple-silicon-specific
piece, the MLX model server, is replaced by a tiny CPU inference server (`model_server/`)
that speaks the same two-endpoint OpenAI-style contract.

## Live app

`https://cellgemma.serve.scilifelab.se` (single container, one port, no login — see the
research-use notice; don't submit sensitive or personal data).

## What you can do in the app

| Tab | What it does |
|---|---|
| **Predict** | One perturbation → ranked up/down genes, chart, table, readout genes, CSV/JSON download with a full provenance record. The reference example (Panobinostat 0.5 µM on A549, Google's published case) is prefilled. |
| **Screens** | Many perturbations from a CSV as a queued job: progress, cancel, **resume after interruption**, screen-wide readout z-scores, vector `.npz` downloads. |
| **Control profiles** | Build a control profile from your own `.h5ad` of raw counts (pseudobulk → normalize to the decoder's library depth → log1p), or upload one built with the CLI. |
| **API and help** | The whole app is a JSON API (`/docs` for the interactive reference), with examples. |

## Repository layout

```
src/cellgemma_kit/   portable toolkit: prompts, NumPy decoder, 13 decoders, controls,
                     resumable screens, .h5ad preprocessing, CLI  (no torch)
model_server/        NEW: CPU inference server behind the 2-endpoint OpenAI contract
                     (transformers + PyTorch CPU; int8 default, bf16/int4 options)
service/             FastAPI web app: /v1/* API + job queue (SQLite) + browser UI
scripts/             model download (pinned revision), upload bundling, docker smoke,
                     dev launcher, Serve form deployer (Playwright)
tests/               offline suite (60 tests) + real-asset token-count checks +
                     model-server contract tests
e2e/                 Playwright checks against the UI (mock mode)
Dockerfile.serve     the single-container Serve image (uid 1000, port 8000, no weights)
start-script.sh      Serve entrypoint: verify weights → start engine → start app
```

## Quick start (development)

```bash
uv sync --extra dev                       # environment
scripts/run_dev.sh                        # mock engine, http://127.0.0.1:18792

# real model (~15.6 GB download, pinned revision):
.venv/bin/python scripts/download_model.py --local-dir models/cellgemma-e4b
CELLGEMMA_ENGINE=transformers CELLGEMMA_PRECISION=int8 scripts/run_dev.sh

# reference smoke test against the running server:
.venv/bin/python scripts/smoke_test.py    # asserts the 4,128-token golden prompt, etc.

# tests:
uv run pytest -q                          # offline suite
CELLGEMMA_MODEL_DIR=models/cellgemma-e4b uv run pytest tests/test_real_assets.py -q
```

## How it runs on Serve

```
https://cellgemma.serve.scilifelab.se
   └── one container (uid 1000, 12 vCPU / 24 GB)
        ├── start-script.sh: verify /home/data/models (sha256) → start model_server
        │                    (127.0.0.1:18790) → wait ready → exec uvicorn :8000
        ├── model_server  — transformers + PyTorch CPU, int8 ≈ 8.5 GB (bf16/int4 optional)
        ├── service       — FastAPI: API + job queue (SQLite) + static UI
        └── /home/data    — NAS volume: models (15.6 GB, uploaded once) + data/ (jobs,
                            controls, logs); survives image updates → instant rollbacks
```

Key properties (details in [docs/DEPLOY.md](docs/DEPLOY.md), [docs/CI_CD.md](docs/CI_CD.md),
[docs/OPS.md](docs/OPS.md)):

- **Slim image (~1.2 GB on disk)**: torch-CPU + the science stack only — the 15.6 GB of
  weights is *not* in the image (it lives on the volume). `scripts/docker_smoke.sh`
  enforces a < 4 GB size guard so CUDA-dep regressions fail CI loudly.
- **Least-memory design**: int8 quantization is the default (≈ 11 GB peak); bf16 full
  precision on the same tier; int4 as a documented exploration-only mode. Weights are
  never in the image — they live on the project volume, verified by manifest on every boot.
- **CI/CD**: immutable `YYYYMMDD-HHMMSS-<sha7>` tags, the real image passes a 12-check
  runtime smoke before it is pushed to public GHCR, and a headless browser updates the
  Serve app's image field (the platform has no write API) and health-polls the live URL.
- **Golden check**: the reference prompt must tokenize to exactly **4,128 tokens**
  (4,484 for the MYC knockdown) — enforced in CI from the real tokenizer, so any
  template/tokenizer drift fails the build.

## Requirements

- CPU-only deployment: 12 vCPU / 24 GB requested on Serve (int8 peak ≈ 11 GB; bf16 ≈ 18 GB)
- 20 GB project volume for weights + job data
- Model: `google/cellgemma-e4b` @ pinned revision `6212145e0131d3744171739ea5232afc6aaa7c76`

## Status

| | |
|---|---|
| Plan | [../PLAN.md](../PLAN.md) (v2, revised after self-critique) |
| Research notes | [../research-notes.md](../research-notes.md) |
| Work log | [WORKLOG.md](WORKLOG.md) |

## Credits & license

CellGemma is a Google DeepMind model released under Apache 2.0; see the
[model card](https://huggingface.co/google/cellgemma-e4b) and the
[technical report](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf).
The web app, toolkit and CI/CD structure adapt `robert-mcdermott/cellgemma-mlx` (Apache 2.0)
and the CI/CD/deployment patterns of the CBGE Mechanome project. This project is not
affiliated with or endorsed by Google, Apple or SciLifeLab. Code in this repository is
released under the [Apache License 2.0](LICENSE).
