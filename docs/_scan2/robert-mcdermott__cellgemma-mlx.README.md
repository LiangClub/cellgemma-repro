# CellGemma on Mac

Run Google DeepMind's **CellGemma** on your own Apple silicon Mac with
[MLX](https://github.com/ml-explore/mlx): a web app, a Python toolkit, a command line,
Jupyter notebooks and R examples, set up with one command.

CellGemma ([`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b), Apache 2.0)
predicts how a human cell's gene expression changes after a drug, a CRISPR knockdown or
activation, a cytokine or a clinical treatment. Everything here runs locally: after the
one-time download, your inputs and results stay on your Mac and no account, API key or
cloud service is involved.

<p align="center"><img src="docs/images/web-app.png" width="760" alt="The CellGemma web app after a Research run: predicted gene expression changes for Panobinostat on an A549 cell, with a chart, readout genes and the gene table"></p>

> **Research use only.** Predictions are hypotheses that need laboratory validation. They must
> not be used for clinical diagnosis, patient care or medical decisions.

## Contents

- [What CellGemma is](#what-cellgemma-is)
- [What you need](#what-you-need)
- [Quick start](#quick-start)
- [Using the web app](#using-the-web-app)
- [Python, Jupyter, R and the command line](#python-jupyter-r-and-the-command-line)
- [Your own data](#your-own-data)
- [How it fits together](#how-it-fits-together)
- [Everyday commands](#everyday-commands)
- [Limits you should know](#limits-you-should-know)
- [More documentation](#more-documentation)

## What CellGemma is

CellGemma is an open-weights model that Google DeepMind released on 1 December 2026. It is
built on the Gemma 4 E4B language model.

**CellGemma isn’t a chatbot.** Even if you can load the weights in Ollama or LM Studio,
typing a question won’t give you a gene expression prediction. This project handles two
steps a standard chat interface skips.

1. **Build the prompt.** CellGemma expects gene rankings from a **control cell**’s
   normalized expression data and a description of the **perturbation**, all in the
   exact format used during training. One reference prompt is about 4,100 tokens long.
2. **Decode the reply.** CellGemma returns a ranked list of genes it expects to go up
   (`+GENE`) or down (`-GENE`). A separate, dataset-specific **decoder** turns that list
   into predicted expression values and log-fold changes for about 20,000 genes.

![How a prediction is made: a perturbation and a control cell become a fixed prompt, the CellGemma language model writes a ranked gene list, and a decoder turns it into log-fold changes](docs/images/how-it-works.png)

That makes it a tool for *in silico* experiments: ranking a compound panel by predicted effect
on a target gene, asking what a knockdown does in K562 or HepG2 cells, or comparing the
predicted signatures of drugs with different mechanisms, before committing bench time.
Google reports that it recovered more of the achievable signal than a population-mean
baseline in each of 32 held-out test settings; no independent benchmarks exist yet.

[docs/background.md](docs/background.md) explains the prompt format, the 13 decoders, the
published accuracy numbers and the model's limits.

## What you need

| | Requirement |
|---|---|
| **Mac** | Apple silicon: any M1, M2, M3, M4 or M5 chip. Intel Macs cannot run MLX. |
| **macOS** | 14 (Sonoma) or newer |
| **Memory** | 16 GB or more for the recommended 8-bit model. 8 GB Macs use a 4-bit model for exploration. |
| **Disk** | 27 GB free for setup (23 GB with the 4-bit model). About 9 GB stays in use if you remove the original download afterwards. |
| **Internet** | For setup only: one 15.6 GB model download from Hugging Face plus about 1 GB of software. No account needed. |
| **Software** | Nothing to preinstall. Setup installs [uv](https://docs.astral.sh/uv/), which provides Python 3.12 and the packages, inside this folder. R is optional and only needed for the R example. |

**Which model fits your Mac.** Setup picks this for you from the amount of memory.

| Your Mac's memory | Model | Disk | Memory in use | Notes |
|---|---|---:|---:|---|
| 16 GB or more | **MLX 8-bit** (default) | 8.2 GB | about 8.5 GB | Close to full precision on the one public example where it was compared |
| 8 GB | MLX 4-bit | 4.4 GB | about 5 GB | Faster, but gene rankings drift from full precision. Exploration only. |

**How long things take.** Samples are generated one at a time, and each prediction usually
uses 1 to 3 samples. On the M4 MacBook Pro (32 GB) this project was tested on, one sample of
512 tokens (about 256 genes) took roughly 40 seconds and 1,024 tokens (about 512 genes) a
little over a minute. Newer and Pro/Max chips are faster and older or base chips slower. See
[docs/setup-guide.md](docs/setup-guide.md#requirements-in-detail) for measured numbers, what
was and was not tested, and how to plan longer runs.

## Quick start

Open the **Terminal** app (press Command-Space, type `Terminal`, press Return) and run these
three commands one at a time.

**1. Get the code.**

```bash
git clone https://github.com/robert-mcdermott/cellgemma-mlx.git
```

```bash
cd cellgemma-mlx
```

If macOS offers to install the "command line developer tools" at this point, accept, wait
for it to finish and run the command again.

**2. Set up.** This checks your Mac, shows what it will install and download and how much
disk it needs, and asks before doing anything.

```bash
./setup.sh
```

Setup installs the Python environment (about 1 GB), downloads the model from Hugging Face
(15.6 GB, the slow part: about 10 minutes on a fast connection, much longer on a slow one)
and converts it to MLX on your Mac (under a minute). If it is interrupted, run it again and
it continues where it stopped.

**3. Start the app.**

```bash
./start.sh
```

Your browser opens [http://127.0.0.1:18792](http://127.0.0.1:18792). Select **Run prediction**
to try the prefilled example, Google's reference case of the drug Panobinostat on an A549
lung cancer cell. The first result appears in about half a minute on a recent Mac.

When you are done, stop the app to release the memory the model uses:

```bash
./stop.sh
```

From then on, `./start.sh` works offline and takes a few seconds.

New to the terminal, or want to do each step by hand? Follow the
[step-by-step setup guide](docs/setup-guide.md).

## Using the web app

**Predict** runs one perturbation and shows the ranked genes, a chart and a table.

1. Choose the perturbation type and fill it in: a drug (name, SMILES, concentration), one or
   more genes for a knockdown, activation or cytokine, or a treatment name.
2. Choose the **decoder**, which is the dataset context the prediction is made in, and a
   **control profile**, the unperturbed starting cell. Two decoders come with 100 example
   cells each (A549 for `tahoe`, K562 for `k562`). For any other you add your own profile.
3. Choose a run mode and select **Run prediction**.

| Run mode | Model samples | Tokens per sample | Seed |
|---|---|---|---|
| **Quick** (default) | 1 | 256 (about 128 genes) | unset |
| **Research** | 3 by default, up to 5 | 1,024 by default, up to 8,192 | 42 by default, editable |

**Why is there no chat box?** CellGemma only accepts its own structured prompt. **Preview
prompt** shows exactly what the model receives.

**Screens** runs many perturbations from a CSV file as a queued job, with optional readout
genes scored across the whole screen. You can close the browser while it runs. If the app is
stopped part-way, the screen is marked *interrupted* and **Resume** continues from the last
finished row. Example files are in [examples/screens](examples/screens).

![The Screens tab while a six-row dose-response screen is running, with the rows finished so far](docs/images/web-app-screen-running.png)

**Control profiles** builds a control profile from your own `.h5ad` file of raw counts, or
accepts one you made with the command line.

**Reading results.** With one sample the standard deviation shows as *not estimated*. With
several, it measures variation between model samples, not biological variability or accuracy.
The total log-fold change includes a shift shared by every perturbation in a dataset, so
compare perturbations on the **mean residual**. Download the JSON to keep the gene lists,
seeds and provenance record with your results.

[docs/web-app.md](docs/web-app.md) covers every tab, the CSV format, screen scores and how
to interpret them.

## Python, Jupyter, R and the command line

All of these use the same toolkit as the web app. If the app is running they use the model
it already holds in memory; otherwise the Python ones load the model themselves.

**Jupyter.** Five notebooks, saved with their output so you can read them on GitHub first.

```bash
./notebooks.sh
```

| Notebook | What it shows |
|---|---|
| [01_quickstart](notebooks/01_quickstart.ipynb) | a drug and a CRISPR knockdown, plots, saving results with provenance |
| [02_speed_and_memory](notebooks/02_speed_and_memory.ipynb) | how fast your Mac is and how much memory the model takes |
| [03_virtual_drug_screen](notebooks/03_virtual_drug_screen.ipynb) | a resumable drug panel, readout genes, comparing mechanisms |
| [04_bring_your_own_h5ad](notebooks/04_bring_your_own_h5ad.ipynb) | building a control profile from your own single-cell data |
| [05_web_app_api](notebooks/05_web_app_api.ipynb) | driving the web app from code, including queued screens |

![The quickstart notebook in JupyterLab, showing the code and the chart of top predicted genes for Panobinostat](docs/images/jupyter-notebook.png)

The notebooks save their results, and `scripts/make_figures.py` turns those into figures like
these two. First, the strongest predicted changes for a drug and for a knockdown (notebook 01).
Then six drugs compared on their drug-specific change (notebook 03).

![Top predicted gene expression changes for Panobinostat in A549 cells and for a MYC knockdown in K562 cells](docs/images/fig-top-genes.png)

![Heat map of the 40 genes whose predicted drug-specific change differs most across six drugs in A549 cells](docs/images/fig-drug-screen-heatmap.png)

**Python.**

```python
from cellgemma_kit import CellGemma, make_backend

cg = CellGemma(make_backend("auto"))    # the running web app's model, or load MLX here

control = cg.control("tahoe", 0)        # bundled A549 control cell
drug = cg.drug("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", 0.5)
result = cg.predict(drug, control, replicates=3, max_new_tokens=1024, seed=42)

print(result.to_dataframe(top=15))      # consensus genes across replicates
print(result.readout("MDM2"))           # one gene's predicted change
```

Run the scripts in [examples/python](examples/python) with this project's Python, for example:

```bash
.venv/bin/python examples/python/01_first_prediction.py
```

**R.** [examples/r/cellgemma_client.R](examples/r/cellgemma_client.R) calls the running web
app with the `curl` and `jsonlite` packages: one prediction, a plot and a queued screen.

```bash
Rscript examples/r/cellgemma_client.R
```

**Command line.**

```bash
.venv/bin/cellgemma predict --decoder k562 --knockdown MYC --replicates 3 --readout GYPB HBZ NPM1
```

More in [examples/shell](examples/shell), including `curl` calls to the app's API, and in
[docs/python-r-jupyter.md](docs/python-r-jupyter.md). The API itself is described in
[docs/api-reference.md](docs/api-reference.md).

## Your own data

The bundled control cells cover A549 and K562. For your own cell type, build a control
profile from single-cell **raw counts** of unperturbed cells. The toolkit pseudobulks them,
keeps the decoder's protein-coding genes, normalizes to the decoder's library depth and
applies log1p, as the model's training data was prepared.

```bash
.venv/bin/cellgemma preprocess --h5ad my_experiment.h5ad --decoder tahoe \
  --control-key treatment --control-value DMSO --layer counts --out my_control.json
```

Then predict with `--control-json my_control.json`, or add the file under **Control
profiles** in the web app. The app can also read the `.h5ad` directly. Pick the decoder that
matches your assay: decoders are not interchangeable between assay types. Notebook 04 walks
through the steps and the quality checks.

## How it fits together

```mermaid
flowchart LR
    B["Browser, R, curl"] --> S["CellGemma web app<br/>prompts, decoders, screens, API<br/>127.0.0.1:18792"]
    S --> M["MLX model server<br/>CellGemma on Apple silicon<br/>127.0.0.1:18790"]
    P["Python, notebooks, command line<br/>cellgemma_kit"] --> M
    P -. "or loads the model itself<br/>when the app is not running" .-> X["MLX in the same process"]
```

`./start.sh` starts two programs on your Mac: an MLX server that holds the model, and the
web app, which builds prompts, calls the model, applies the decoder and manages screens.
Both listen only on the loopback address `127.0.0.1`, so other computers cannot reach them,
and the app refuses requests that other web sites try to make through your browser.

```
setup.sh, start.sh, stop.sh, notebooks.sh   one-line commands for everyday use
scripts/          the launcher behind them, the model downloader, a self-test, the figure script
src/cellgemma_kit the Python toolkit: prompts, preprocessing, decoder, screens, CLI
service/          the web app (FastAPI) and its browser interface
notebooks/        five Jupyter notebooks
examples/         Python, R and shell examples, and screen CSV files
docs/             guides, reference and the image gallery
tests/            automated tests
models/           created by setup: the download and the MLX conversion (not in git)
data/             created by the app: screens, control profiles, logs (not in git)
```

## Everyday commands

| Command | What it does |
|---|---|
| `./start.sh` | start the app and open it in the browser |
| `./stop.sh` | stop the app and release its memory |
| `./notebooks.sh` | open the notebooks in JupyterLab |
| `./setup.sh` | install or repair; does only what is missing |
| `.venv/bin/python scripts/cellgemma_app.py status` | show whether the app is running and where its files are |
| `.venv/bin/python scripts/cellgemma_app.py slim` | delete the 15.5 GB original download once the model is converted |
| `.venv/bin/python scripts/smoke_test.py` | check that the running model answers the reference example correctly |

Closing the browser tab does not stop the app: the model stays in memory until `./stop.sh`
or you log out. Screens and control profiles are kept in the `data` folder between runs.
To remove everything, stop the app and delete this folder.

## Limits you should know

- **Research use only**, as Google's model card states. Every prediction is a hypothesis.
- **Outputs vary from run to run.** The model samples at temperature 0.7. Use replicates,
  look for genes that recur and record seeds.
- **Quantized weights are an approximation.** The 8-bit MLX model matched full precision
  closely on one public example in a community benchmark; that does not establish
  equivalence on other inputs. The 4-bit model drifts visibly. Confirm findings that matter
  at full precision or at the bench.
- **A laptop is for exploration and small screens.** The published workloads are thousands
  to millions of predictions and need GPU servers. Tens of perturbations are comfortable
  here; hundreds are an overnight run.
- **The decoder must match the assay**, and inputs must be prepared the way the training
  data was. `cellgemma preprocess` does this for you.
- **Tested on one machine**: an M4 MacBook Pro with 32 GB, macOS 27.2, 8-bit and 4-bit
  models. Other Apple silicon Macs should work but have not been measured here.

## More documentation

| Read | For |
|---|---|
| [docs/setup-guide.md](docs/setup-guide.md) | step-by-step setup, requirements in detail, manual setup, moving and removing |
| [docs/web-app.md](docs/web-app.md) | every tab of the web app, screen CSVs, scores and interpretation |
| [docs/python-r-jupyter.md](docs/python-r-jupyter.md) | the toolkit, notebooks, R, the command line, settings |
| [docs/api-reference.md](docs/api-reference.md) | the web app's HTTP API |
| [docs/background.md](docs/background.md) | what CellGemma is, how it works, how good it is |
| [docs/troubleshooting.md](docs/troubleshooting.md) | common problems and fixes |
| [docs/sources.md](docs/sources.md) | the papers, model card and benchmarks this is based on |
| [docs/gallery.md](docs/gallery.md) | screenshots, diagrams and figures you can reuse in articles and talks |

## Credits and license

CellGemma is a Google DeepMind model released under Apache 2.0; see the
[model card](https://huggingface.co/google/cellgemma-e4b) and the
[technical report](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf),
and cite them when you publish results. Inference uses Apple's
[MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm).
This project is not affiliated with or endorsed by Google or Apple.

The code in this repository is released under the [Apache License 2.0](LICENSE).

