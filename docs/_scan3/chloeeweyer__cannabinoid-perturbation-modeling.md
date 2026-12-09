# Cannabinoid Perturbation Modeling with CellGemma

An exploratory computational study of cannabinoid-induced
transcriptional perturbations in human keratinocytes using
a single-cell foundation model.

## Project Overview

This project investigates the application of CellGemma to
predicting transcriptional responses to pharmacological
perturbations in human keratinocytes.

The workflow integrates publicly available single-cell
transcriptomic data with molecular representations of
cannabinoids and endocannabinoids. Particular emphasis is
placed on model input compatibility, biological plausibility,
prediction quality, and computational reproducibility.

## Research Objectives

- Assess the applicability of a single-cell foundation model
  to pharmacological perturbation prediction.
- Establish a computational workflow for preparing
  cell-specific transcriptional inputs.
- Evaluate gene vocabulary compatibility between the
  biological dataset and the model reference vocabulary.
- Investigate predicted transcriptional responses to
  cannabinoid and endocannabinoid compounds.
- Identify limitations and potential failure modes in
  AI-generated biological predictions.

## Computational Workflow

1. Configure the local inference environment.
2. Implement and test CellGemma inference.
3. Construct a molecular library of cannabinoid compounds.
4. Preprocess publicly available HaCaT transcriptomic data.
5. Harmonize gene identifiers with the reference vocabulary.
6. Generate compound-specific perturbation predictions.
7. Audit and assess model-generated outputs.

## Dataset

The biological input is derived from publicly available
HaCaT keratinocyte single-cell transcriptomic data
(GEO accession GSE171772).

Initial preprocessing encompassed 5,935 cells and
20,368 genes. Gene vocabulary harmonization identified
14,200 genes shared with the Tahoe reference vocabulary.

## Technical Implementation

- CellGemma foundation model
- PyTorch and Hugging Face Transformers
- Apple Silicon MPS inference
- RDKit molecular informatics
- Pandas, NumPy, and SciPy
- Jupyter notebooks
- Computational provenance tracking

## Repository Structure

| Notebook | Purpose |
| --- | --- |
| 00_environment_setup | Environment and hardware verification |
| 01_cellgemma_inference | Model implementation and inference |
| 02_cannabinoid_library | Molecular library construction |
| 03_hacat_preprocessing | Transcriptomic preprocessing and harmonization |

## Model Evaluation and Limitations

Model-generated transcriptional responses represent
computational predictions rather than experimentally
observed biological outcomes.

Gene vocabulary coverage, compound representation,
cellular context, and inference behavior may influence
prediction quality. Experimental validation is necessary
before drawing mechanistic or pharmacological conclusions.

This project is exploratory and is not intended for
clinical decision-making.

## Reproducibility

Direct Python dependencies are documented in
requirements.txt. Development environment information
is provided in docs/ENVIRONMENT.md.

Model weights and large datasets are not distributed
with this repository.

## Project Status

Active independent research project. Methodological
development and evaluation are ongoing.

## Author

Chloe Weyer-Nichols
Biomedical Sciences | Computational Immunology

## Getting Started

Create a dedicated Python environment:

    conda create -n cellgemma python=3.12
    conda activate cellgemma
    pip install -r requirements.txt

The preprocessing workflow also requires R, Seurat,
and Matrix. See docs/ENVIRONMENT.md for recorded versions.

The intended notebook execution order is:

1. 00_environment_setup.ipynb
2. 02_cannabinoid_library.ipynb
3. 03_hacat_preprocessing.ipynb
4. 01_cellgemma_inference.ipynb

Model: google/cellgemma-e4b

Model access and downloads may require Hugging Face
authentication and acceptance of applicable model terms.

This repository is a research snapshot. Clean-environment
installation and end-to-end execution have not yet been
independently verified.
