# ai-safety-cellgemma-xray

In Google's cell biology model, all 13 output parts flip the direction of a gene's effect near the end of a long list. A rise reads as a fall. I checked it in a few seconds on an ordinary computer. This page also offers two small fixes you can install.

## What this is

An independent audit of `google/cellgemma-e4b`, a model built on Gemma 4 E4B that predicts how genes respond to a change in a cell.

It has 19,881 protein-coding gene tokens and 13 Stage-2 `ExpressionDecoder` modules. Each is a small neural network, an MLP, that turns a ranked list of genes into expression values. A residual is the predicted shift from the control baseline. The license is Apache 2.0.

## What it found

- **Sign inversions in 13 of 13 decoders.** Inside the training range, every decoder turns `+GENE` tokens into negative residuals in the list tail. It turns `-GENE` tokens into positive ones. Ranks counted from 1 instead of 0 still give 13 of 13, with `parse` at -1.341.
- **Baseline caveat.** Only `k562` and `tahoe` have real control cells. The other 11 decoders use a stand-in baseline stored in the model.
- **Size of the effect.** For `parse` the inversion reaches -1.339, which is 94% of its baseline of 1.430. It begins in the first half of the list for `tisch` at 21.5%, `sciplex` at 39.6% and `emeraldbay` at 41.1%.
- **Short-list stress test.** On `k562` with 50 up-ranked genes, 50 of 50 `+GENE` tokens decode at or below 0.
- **Cause, in part.** The model's loss function, with alpha = 50, deliberately accepts small tail sign flips. It does not explain -1.339 on `parse`. I find a reference mismatch between two definitions in the paper.
- **Two doc and code gaps.** The model card lists `nadig/replogle` as one decoder while the code ships four. The paper counts ranks from 1 while the code counts from 0.

Two fixes install with `pip install -e .`: `SymmetrizedComboLogitsProcessor`, which makes paired prompts give the same answer in either order, and `VerifiedMonotoneDecoder`. The second changes 30 to 78% of tail entries, so test it on held-out data before use.

## Method, limits and how to re-run

This is an independent mechanistic audit of [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b), with drop-in reliability patches. The model is built on Gemma 4 E4B. It has 19,881 dedicated protein-coding HGNC gene tokens and 13 Stage-2 `ExpressionDecoder` MLPs. The license is Apache 2.0.

### Verified findings, reproducible locally in under 5 seconds on a CPU

**1. Sign inversions in 13 of 13 Stage-2 `ExpressionDecoder` modules, reproduced independently twice.**

- The test stays strictly inside the training distribution, `0 <= rank < n_up`. In 13 of 13 decoders, `+GENE` tokens decode to negative residuals in the list tail. In 13 of 13, `-GENE` tokens decode to positive residuals.
- Baselines: real `controls_sample.json` cells exist only for `k562` and `tahoe`. The other 11 decoders use the control-expression mean stored in their own `bn0.running_mean`.
- Encoding: direction `1` or `0`, and ranks from `0`, as in the shipped `reconstruct()`. A re-run on 2026-12-04 with ranks from `1` still gives 13 of 13 in both directions, with `parse` at `-1.341`.
- The inversion begins in the first half of the list for `tisch` at `21.5%`, `sciplex` at `39.6%` and `emeraldbay` at `41.1%`.
- It reaches `-1.339` on `parse`, which is `94%` of its baseline of `1.430`. It reaches `-0.615` on `vcc` and `-0.445` on the real `p90` of `k562`.

**Root-cause analysis.** CellGemma's asymmetric MSE loss puts `alpha = 50` on magnitude overprediction, in Equation M.10. That loss deliberately favors small tail sign flips over magnitude overshoot. Rank-monotonicity violations are negligible, at most `7.18e-4`, which is below the log1p pseudobulk noise.

Equation M.10 does not explain `-1.339` on `parse`. I identify a reference mismatch between two definitions in the paper. One is the Wilcoxon inclusion filter for differentially expressed genes, in Table M.4, which compares to control. The other is the residual sign definition, in Equation M.8, which compares to a mean-shift baseline.

**Out-of-distribution short-list stress test.** The setting is `k562`, `n_up=50`, `z = -1.64 sigma`. All 50 of 50 `+GENE` tokens, which is `100%`, decode at or below 0 starting at `rank = 0`. The values run from `-0.0004` to `-0.1006`.

**2. Two verifiable gaps between documents and code.**

- The Hugging Face model card lists `nadig/replogle` as a single decoder. The repository ships 4 separate decoders: `hepg2`, `jurkat`, `k562` and `rpe1`. That brings the total to 13.
- Paper Section M.1.3 indexes rank from 1, as `r_g in {1, 2, ...}`. The reference code counts from 0 with `enumerate()`.

**3. Single-cell baseline caveats on `tahoe`, which is A549 with `n = 100` control cells.**

- `EGFR` at `100%` with `p90 = 1.345`, and `B2M` at `100%` as an escape covariate, have full dynamic range.
- `MSLN` at `0/100` and `GPNMB` at `4/100` cannot be modeled in A549 alone.

Two more caveats concern the biology and the data.

- `CD276` and `CD274` show strong post-transcriptional mismatch between mRNA and protein, linked to CMTM6.
- Tahoe-100M has no healthy tissues. It also shows well-level pseudoreplication, as described by Huang in `arXiv:2611.01604`.

### Drop-in patches

Install them with `pip install -e .`.

- **`SymmetrizedComboLogitsProcessor`** is 12 lines, in `src/cellgemma_xray/symmetrize.py`. It averages next-token logits across paired `[A->B, B->A]` batches at every decoding step. This enforces exact permutation invariance, with `Jaccard == 1.0000`, for stacked multi-perturbation prompts.
- **`VerifiedMonotoneDecoder`** is in `src/cellgemma_xray/monotone_decoder.py`. It applies a post-hoc projection that is monotone and keeps the sign consistent, using `PAVA` and a sign floor.
- Caveat for the second patch: the clamping changes 30 to 78% of tail entries, against Equation M.10 with `alpha = 50`. Validate Pearson Delta on held-out perturbed splits, such as VCC 2025 or Norman, before deploying it in production.

### Quick verification

```bash
pip install -e ".[dev]"
pytest -v
```

Tested on all 13 official `model.safetensors` decoders, with `4/4 PASS`. The author measured `6.14 s` and a re-run on 2026-12-05 measured `32.88 s`, so expect a few seconds to half a minute. The 4 tests are in `tests/test_cellgemma_xray.py`, and one of them sweeps all 13 decoders.

### Prior art and references

- Wang, Mahmoudieh et al., 2026-12-01: *Predicting Transcriptional Responses to Diverse Perturbations with CellGemma*, Google DeepMind and UPenn.
- Permutation self-consistency for listwise LLM ranking: *Found in the Middle*, `arXiv:2310.07712`.
- Drug-pair order sensitivity: *BridgeSyn*, `PMC12636530`, and *CoSynLLM*, `PMC13154677`.
- Single-cell tokenizer order ablations: *Heimdall*, `PMC12642435`.

Two more sources cover the baseline and the calibration.

- Tahoe-100M well-level pseudoreplication: X. Huang, `arXiv:2611.01604`, 2026-11-01.
- Post-hoc isotonic calibration, `PAVA`: Ayer and colleagues 1955, and Zadrozny and Elkan 2002.

On the mismatch between mRNA and protein, see these sources.

- B7-H3: `PMC8326801` and `PMC13424197`.
- CMTM6 and PD-L1: `PMC6333292` and `PMC13454919`.
- GPNMB shedding: `PMC12575166`.

### License

Apache-2.0


