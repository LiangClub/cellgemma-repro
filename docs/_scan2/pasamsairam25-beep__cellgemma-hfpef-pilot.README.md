# CellGemma HFpEF Pilot

Virtual drug screening for heart failure with preserved ejection fraction (HFpEF) using Google DeepMind's [CellGemma](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/) — an open biological foundation model that predicts how a cell's transcriptome shifts after a drug or CRISPR perturbation.

## What this does

1. **Test 1 — sanity check:** reproduces Google's own Panobinostat example on a sample control cell.
2. **Test 2 — HFpEF drugs:** predicts the transcriptional response to empagliflozin and dapagliflozin (SGLT2 inhibitors with HFpEF outcome data), fetching SMILES live from PubChem.
3. **Step 3 — a real cardiomyocyte baseline:** swap in a published human cardiomyocyte single-cell dataset as the baseline cell, and score drugs by how much they reverse an HFpEF disease signature. No unpublished data is used anywhere in this repo.

## Run it

1. Open `cellgemma_hfpef_pilot.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Set **Runtime → Change runtime type → T4 GPU**.
3. Run all cells. The model loads in 4-bit so it fits the free tier; expect ~10 minutes for the drug predictions.

## Honest limits

- CellGemma ships **no cardiomyocyte decoder**. The drug decoder used here (`tahoe`) was trained on cancer cell lines — predictions on heart cells are out-of-distribution until validated in the lab.
- It predicts **RNA only**, not contractility, calcium handling, or stiffness — the readouts that define HFpEF.
- HFpEF is multi-cellular (cardiomyocytes, fibroblasts, endothelium, immune cells). One cardiomyocyte's RNA shift is one slice of the disease.
- 4-bit loading is not formally benchmarked — re-run top hits in full bfloat16 before trusting them.

A CellGemma hit is a hypothesis, not a result. Validate top candidates in iPSC-cardiomyocytes: contractility, calcium transients, NPPB, COL1A1, cell stiffness.

## Roadmap

- [ ] Run Tests 1–2 on a published human cardiomyocyte dataset
- [ ] Expand the screen: GLP-1 RAs, finerenone, anti-fibrotics
- [ ] Fine-tune a cardiomyocyte-specific ExpressionDecoder on published cardiomyocyte perturbation data

## References

- CellGemma inference guide: https://gemma.ai/models/cellgemma/inference/
- Model card: https://huggingface.co/google/cellgemma-e4b
- DeepMind blog: https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/

## License

MIT — see `LICENSE`.

