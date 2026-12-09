# Same molecule, different SMILES: a CellGemma experiment

**Michał Babula**  
Exploratory computational experiment · 8 December 2026

**[Read the illustrated experiment — CellGemma_Experiment.pdf](atorvastatin/CellGemma_Experiment.pdf)**  
[HTML report](atorvastatin/RESULTS.html) · [Report text](atorvastatin/RESULTS.md) · [Data and methods](methods/README.md)

I used **atorvastatin** to explore a practical question: when four valid text representations describe the same molecule, how consistently does CellGemma produce outputs I can analyse?

The experiment taught me three things: **molecular input preparation matters; computational efficiency should include excluded outputs; and understanding the model's baseline helps explain its predictions.** The figures and saved records below show where those lessons come from.

## The experiment at a glance

SMILES is a way of describing a molecule as text. I tested four chemically equivalent strings for **neutral atorvastatin free acid**, including the same stereochemistry, verified with RDKit. All prompts used `Compound_X`, a concentration of **1.0 µM**, the same three bundled **A549** source profiles and the **Tahoe** expression decoder.

Four strings × three profiles × three sampling seeds gave **36 primary calls**, run in native BF16 on an NVIDIA L4. A separate exact replay checked repeatability. A549 is a lung cancer cell line; these are computational starting profiles, not treated biological replicates.

![Atorvastatin molecular structure and all four chemically equivalent SMILES strings](atorvastatin/figures/figure_1_identity.png)

Throughout this report, **usable means passing this experiment's strict quality checks**: completed generation, valid signed gene tokens in the decoder vocabulary, no gene assigned both residual directions, and finite reconstructed values. It does not mean that a prediction has been biologically validated. [Recorded settings and QC rules](methods/README.md)

## 1. Molecular input preparation matters

The four representations produced different numbers of outputs that passed those checks:

| Representation | Outputs passing strict QC |
|---|---:|
| A · Canonical aromatic | **7/9** |
| B · One Kekulé string, same atom order | **0/9** |
| C · Aromatic traversal 1 | **7/9** |
| D · Aromatic traversal 2 | **8/9** |

![Strict QC yield and the post-hoc vocabulary-filtering check](atorvastatin/figures/study/01_qc_yield.png)

A post-hoc check discarded out-of-vocabulary gene tokens while retaining the other rules. That changed B to **1/9**; the other counts stayed the same. The B result concerns **one exact Kekulé string**, not every string written in that notation. [Run-level evidence](atorvastatin/analysis/publication_run_qc.csv)

Using RDKit, I could convert all four strings to the same molecular text and obtain **identical tokenized prompts within each cell profile**. This removes one source of input variability before inference.

**What I would carry forward:** preserve both submitted and canonicalized strings, record the RDKit version, and check chemical identity before starting the model. Canonicalization was verified at the input level; I did not run a new normalized-inference experiment to measure reliability or time savings. The canonical input itself passed 7 of 9 attempts. [Normalization evidence](atorvastatin/analysis/publication_facts.json)

## 2. Computational efficiency deserves its own metric

**22 of 36 predictions passed strict QC: 61.1%.** But the excluded outputs accounted for **161.0 of 200.8 minutes of recorded generation time: 80.2%.**

![Share of attempts and generation time allocated to passing and excluded outputs](atorvastatin/figures/lessons/compute_efficiency.png)

Counting every primary attempt, the experiment required **9.13 generation minutes per usable output**:

**200.77 minutes across all attempts ÷ 22 outputs passing strict QC = 9.13 minutes per usable output.**

This differs from the average duration of a successful generation. It includes the generation time spent on outputs subsequently excluded. The timers cover model generation only; they exclude setup, downloads, reconstruction, analysis and the separate replay. [Timing data](atorvastatin/analysis/publication_runtime.csv)

**What I would carry forward:** track total generation time per usable output alongside completion and QC pass rates. For a larger screening workflow, this makes the computational cost of incomplete or unusable outputs visible.

## 3. Understanding the model helps interpret its predictions

CellGemma combines a shared assay baseline with an additional predicted component, called the **residual**. Looking at both makes it clearer what a prediction contains. [Official inference guide](https://gemma.ai/models/cellgemma/inference/)

![Baseline and residual components of the prediction, illustrated with HMGCR](atorvastatin/figures/lessons/baseline_components.png)

For **HMGCR**, all 22 outputs passing strict QC had **zero residual contribution**. Its small positive total change, approximately **+0.00489**, came entirely from the baseline. This describes the decoded predictions; it does not show that atorvastatin has no biological effect. Values are differences on a natural-log1p normalized-expression scale. [Gene-panel evidence](atorvastatin/analysis/publication_gene_summary.csv)

**What I would carry forward:** inspect total predicted change and the residual beyond the baseline before interpreting a gene-level result.

## What the experiment can support

This was an exploratory experiment involving **one molecule, four fixed strings, one concentration and three A549 profiles**, without validation against measured atorvastatin responses. Only **two of nine** planned expression comparisons had complete data; their differences were of the same order as ordinary sampling variation. Seven remained unresolved. The report retains the detailed comparisons and failed attempts.

The findings offer practical lessons about this workflow. They do not establish general SMILES invariance, biological accuracy or the model's internal chemical reasoning. A broader experiment would add more compounds and equivalent strings; evaluating biological accuracy would also require matched treated-cell measurements.

What I particularly appreciate about openly available models like CellGemma is the opportunity to investigate these questions directly, understand their behaviour and develop better research workflows around them.

## Data and methods

| Material | Link |
|---|---|
| Detailed methods and reproduction commands | [Methods](methods/README.md) |
| All primary attempts, replay and analysis tables | [Data guide](data/README.md) |
| Raw checkpoint | [Atorvastatin_v3_37.zip](atorvastatin/Atorvastatin_v3_37.zip) |
| CPU reproduction notebook | [Reanalyse the saved records](atorvastatin/reproduce/Reproduce_Study.ipynb) |
| Saved-record analysis code | [Reanalysis script](atorvastatin/reproduce/analyze_publication.py) |
| Executed inference notebook | [Recorded execution](atorvastatin/Atorvastatin_v3.saved.ipynb) |
| Original protocol and exact molecular inputs | [Protocol](atorvastatin/PROTOCOL.md) · [Input verification](atorvastatin/input_verification.csv) |

Download the [complete experiment repository ZIP](https://github.com/micababu/cellgemma-atorvastatin-smiles/archive/refs/heads/main.zip). Saved-record reanalysis and chart generation require no new GPU inference. The separate [panobinostat pilot](followup/RESULTS.md) is archived outside the atorvastatin denominators.

[Sources and attribution](THIRD_PARTY_NOTICES.md) · [Checksums](SHA256SUMS) · [Citation metadata](CITATION.cff)
