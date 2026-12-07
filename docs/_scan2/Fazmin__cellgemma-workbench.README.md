<p align="center">
  <a href="docs/media/intro.mp4"><img src="docs/media/thumbnail.png" alt="CellGemma Workbench: predict how human cells respond to drugs and gene knockdowns" width="820"></a>
</p>

<p align="center">
  <a href="docs/media/intro.mp4"><b>Watch the 45-second tour</b></a>
</p>

# CellGemma Workbench

**Predict how human cells respond to drugs, gene knockdowns and cytokines, on your own computer.**

CellGemma Workbench is a desktop app for Google DeepMind's
[CellGemma](https://huggingface.co/google/cellgemma-e4b), an open AI model that predicts which genes switch
on or off when a cell is treated. You describe a treatment, pick a cell, and the app shows the genes CellGemma
expects to go up or down, with predicted fold changes. Everything runs locally on your GPU: no cloud account,
no data leaves your machine.

[![Download the latest release](https://img.shields.io/github/v/release/Fazmin/cellgemma-workbench?label=download&color=1b2228)](https://github.com/Fazmin/cellgemma-workbench/releases/latest)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-1b2228)](LICENSE)
![Platform: Windows](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-1b2228)

> **Research use only.** Predictions are hypotheses to test in the lab, not results. Do not use them for
> clinical decisions. This app is independent and not affiliated with Google.

## What you can do

| | |
|---|---|
| **Predict** | Describe a drug (name, SMILES structure, dose), a gene knockdown, a cytokine or a combination, and watch the ranked genes stream in. |
| **Screen** | Queue dozens or hundreds of perturbations against one cell and rank them by a gene you care about. |
| **Compare** | Put two predictions side by side: scatter plot, correlations and overlapping genes. |
| **Keep a record** | Every run is saved with its exact prompt, settings and output. Star, tag, take notes, export to CSV or JSON. |

<p align="center">
  <img src="docs/media/screenshot-screen.png" alt="A screen of six drugs ranked by their predicted effect on HSP90AA1" width="49%">
  <img src="docs/media/screenshot-run-dark.png" alt="A finished prediction in dark mode" width="49%">
</p>

## What you need

| | |
|---|---|
| Operating system | Windows 10 or 11, 64-bit |
| Graphics card | NVIDIA with 12 GB of memory or more (20 GB lets four predictions run at once). AMD and Intel cards should work through the Vulkan build (untested). |
| Disk space | 27 GB free during installation, 9.3 GB afterwards |
| Internet | Only for the first installation (about 16 GB download) |

## Get started

1. **Install the app.** Download `CellGemma-Workbench_x.y.z_x64-setup.exe` from the
   [latest release](https://github.com/Fazmin/cellgemma-workbench/releases/latest) and run it, or
   [build it from source](#build-from-source). The installer is not code-signed yet, so Windows may say
   "Windows protected your PC". Click **More info**, then **Run anyway**.
2. **Click Install.** On first launch the app sets itself up in one step:
   - finds your graphics card and downloads the matching [llama.cpp](https://github.com/ggml-org/llama.cpp) engine;
   - downloads CellGemma from Hugging Face and checks every file against its published checksum;
   - converts the model to the format llama.cpp uses, and confirms the result is identical to a verified reference;
   - loads the model and runs a short test prediction.

   This takes about 5 to 10 minutes, depending on your connection. Downloads resume if they are interrupted.
3. **Run your first prediction.** The Predict page starts with the example from CellGemma's model card
   (Panobinostat at 0.5 µM on a lung cancer cell). Press **Run prediction**. A prediction takes about
   four minutes on an RTX 4000 Ada.

<p align="center">
  <img src="docs/media/screenshot-install.png" alt="The one-click installer" width="70%">
</p>

## Using the app

- **Predict**: choose a dataset (each one has its own decoder trained on that experiment) and a control cell,
  then describe the perturbation. *Prompt* shows exactly what is sent to the model.
- **Screens**: paste a list of drugs with SMILES, or gene symbols, and optionally a gene to rank by.
  The queue keeps running in the background and survives restarts.
- **History**: search and filter every run. Select two to compare them.
- **Settings**: engine status and logs, parallel predictions, sampling defaults, theme, backups.

Datasets without sample cells (for example the cytokine and clinical datasets) need your own baseline:
use **Import profile** with a two-column CSV of gene symbol and raw count.

### Keyboard shortcuts

| Keys | Action |
|---|---|
| `Ctrl K` | Search and run any command |
| `Ctrl Enter` | Run the prediction |
| `G` then `P` / `S` / `H` / `,` | Go to Predict, Screens, History, Settings |
| `C` | New prediction |
| `Ctrl Shift L` | Switch between light and dark |

## How it works

```mermaid
flowchart LR
  A[Control cell<br/>top 1,000 genes] --> P[Prompt]
  B[Perturbation<br/>drug, knockdown, cytokine] --> P
  P --> M[CellGemma<br/>llama.cpp on your GPU]
  M --> R[Ranked genes<br/>+UP / -DOWN]
  R --> D[Decoder<br/>per dataset]
  D --> O[Predicted expression<br/>and fold changes]
```

1. The app builds the prompt exactly as the model card describes: the cell's most expressed genes, the
   dataset's average response, and your perturbation.
2. CellGemma, running in a local llama.cpp server, writes a ranked list of genes that move up or down
   beyond the average response.
3. A small decoder network for that dataset turns the ranking into predicted expression and log fold changes.

The app itself is written in Rust ([Tauri](https://tauri.app)) with a [Svelte](https://svelte.dev) interface.
Runs, screens and settings are stored in a local SQLite database.

## Is it accurate?

The app reproduces the reference implementation as closely as we could measure:

- **Tokens:** gene names are tokenised exactly as in Hugging Face transformers (identical token IDs on full prompts).
- **Model:** in a greedy test, llama.cpp at full precision matched transformers token for token (64 of 64); the
  8-bit model the app uses matched the first 47 tokens, then swapped two neighbouring genes.
- **Decoder:** the Rust decoder matches the PyTorch reference to within 5 × 10⁻⁷.
- **Conversion:** the model the app converts is byte-identical to a verified reference file.

CellGemma's own benchmark results are on its [model card](https://huggingface.co/google/cellgemma-e4b).
The full validation record is in [`scripts/PARITY.md`](scripts/PARITY.md).

## Build from source

You need [Rust](https://rustup.rs), [Node.js 22](https://nodejs.org) and [pnpm](https://pnpm.io).
Clone this repository, then:

```powershell
pnpm install
pnpm tauri dev      # run in development
pnpm tauri build    # create the Windows installer in src-tauri/target/release/bundle/nsis
```

Run the tests with `pnpm check` and `cargo test --release` in `src-tauri`.
The Python scripts in [`scripts/`](scripts) are only needed to regenerate the conversion recipe or repeat
the validation; the app itself does not use Python.

## Project layout

```
src/                  Svelte interface (pages in src/routes, components in src/lib)
src-tauri/src/        Rust core
  cellgemma/          prompt, preprocessing, parsing, decoder
  install.rs          one-click installer and downloads
  convert.rs          native safetensors to GGUF converter
  engine.rs           llama.cpp server process and streaming
  jobs.rs             persistent run queue
  store.rs, db.rs     SQLite storage
src-tauri/resources/  conversion recipe for google/cellgemma-e4b
scripts/              reference conversion and validation (Python)
docs/media/           video, thumbnail and screenshots
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests and guidelines.

### Contributors

- **Fazmin**, creator and maintainer

## License

CellGemma Workbench is released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for
attributions.

The CellGemma model is © Google DeepMind and released under the Apache License 2.0; the app downloads it
directly from Hugging Face and does not redistribute it. llama.cpp is © the ggml authors, MIT License.

## Acknowledgements

- [Google DeepMind](https://deepmind.google) for releasing CellGemma openly
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for fast local inference
- [Tauri](https://tauri.app), [Svelte](https://svelte.dev) and [SmilesDrawer](https://github.com/reymond-group/smilesDrawer)

