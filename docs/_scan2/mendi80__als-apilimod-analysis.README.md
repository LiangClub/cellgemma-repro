# Apilimod and the TDP-43 knockdown signature

This exploratory ALS analysis asks whether apilimod shifts gene expression in the opposite direction to TDP-43 knockdown. It compares measured RNA from two public human motor-neuron studies. In the primary analysis, 393 of 662 genes shifted in the opposite direction (59.4%), compared with 56.5% in matched gene sets. The apilimod data came from a single donor line, and the result measures RNA changes in cell culture. [Analysis methods and results](analysis/results/report.md)

Install the Python dependencies for the component you want to run. [Analysis requirements](analysis/requirements.txt) · [Server requirements](cellgemma_server/requirements.txt)

## Reproduce the analysis

From the repository root, run the following with Python 3.11. The script downloads the two original NCBI GEO files and checks their SHA-256 hashes. It runs on a CPU and uses measured data from [GSE121569](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE121569) and [GSE221015](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE221015).

```sh
python -m pip install -r analysis/requirements.txt
python analysis/analyze_apilimod.py --output reproduced_signature.tsv
```

The repository includes the [recorded per-gene results](analysis/results/als_003_apilimod_signature.tsv).

## CellGemma server

The [local CellGemma server](cellgemma_server/README.md) exposes a small HTTP API for running Google's model on a CUDA GPU. Run it independently of the RNA analysis.

