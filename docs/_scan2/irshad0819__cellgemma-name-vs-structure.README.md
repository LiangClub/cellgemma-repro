# Does CellGemma read a drug's name, or its structure?

A small behavioural audit of [CellGemma](https://huggingface.co/google/cellgemma-e4b),
Google DeepMind's open model for predicting cellular responses to perturbations,
run on **5 December 2026 — four days after its release**.

**This is a pilot, not a benchmark, and the second result is not novel.**
It applies established tests from the chemistry-LLM literature
([prior work](#this-is-not-a-new-finding)) to a model that had not yet been
independently checked. Read the [limitations](#limitations) before the results:
the model was quantised to 4-bit to fit a free GPU, and only two drugs were used.

---

## The question

CellGemma's prompt describes each small molecule **twice** — once by name, once
by chemical structure:

```
Drug name: Panobinostat
Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1
Concentration: 0.5 uM
```

The model's stated purpose is virtual screening of compounds it has not seen,
which requires reasoning from structure. But it was trained on large drug
screens in which the same named drugs recur many times, so recalling a name is
also sufficient to score well on familiar compounds. From the outside the two
are indistinguishable.

So: feed it a **contradiction** and see which field wins.

## Design

| Condition | Name | Structure | Expected of a structure-driven model |
|---|---|---|---|
| `A_reference` | real | correct | — sets the noise floor |
| `B_rewritten` | real | **same molecule**, different SMILES string | answer as in A |
| `C_swap_diff` | real | a **different drug's** molecule | follow the structure |
| `C_swap_same` | real | a same-class drug's molecule | weaker version of the above |
| `D_no_name` | `Compound 1` | correct | answer as in A |
| `E_nonsense` | real | characters shuffled; not a molecule | not answer confidently |

Two design choices do the real work:

**The model is stochastic.** Google's recommended settings are `temperature=0.7,
do_sample=True`, so identical prompts give different answers. `A_reference` is
repeated five times per drug to measure that, and **no condition is interpreted
unless it moves further than the model's own run-to-run spread.**

**Rewrites are verified.** Every `B_rewritten` SMILES is confirmed by RDKit
round-trip to be the identical molecule; every `E_nonsense` string is confirmed
*not* to parse. Google's documented SMILES for panobinostat canonicalises
exactly to PubChem's, confirming the pipeline uses standard canonical forms.

Answers are compared by the overlap of their leading 100 up- and down-regulated
genes. The decoder stage is deliberately not used — the comparison is on the
gene lists the model itself emits.

## Results

35 generations, 85 minutes, 4-bit on a free Colab T4.

### The noise floor

Identical prompts, repeated, agree **76%** of the time (range 68–83%).
Nothing below is interpreted unless it clears that.

### 1. The name is ignored; the structure drives the answer

Panobinostat's **name** with dexamethasone's **molecule**:

| The answer agrees with… | |
|---|---|
| a real **panobinostat** run | **8%** |
| a real **dexamethasone** run | **77%** |
| *(for scale)* two real dexamethasone runs, with each other | **76%** |

The swapped prompt is **indistinguishable from the real thing**. Removing the
drug name entirely also changes nothing (72% and 67%, at the noise floor).

The memorisation hypothesis is not supported. This is a positive result for the
model.

### 2. But it is sensitive to *how* the structure is written

Chemically identical input, rewritten:

| | Panobinostat | Dexamethasone |
|---|---|---|
| identical prompt repeated | 76% | 76% |
| **same molecule, rewritten** | **20%** | **45%** |
| a different molecule entirely | 8% | 37% |

For panobinostat, rewriting the molecule is nearly as disruptive as substituting
a different drug. The three rewrites do not agree with **each other** either
(50% and 37%, against the 76% floor).

A plausible explanation, **not established here**: training used canonical
SMILES, so alternative valid spellings are out of distribution.

**Practical consequence:** structures drawn from a toolkit or database that
canonicalises differently may yield different predictions for the same
compounds. This is not mentioned in the model documentation.

## This is not a new finding

Representation sensitivity in chemistry language models is established. In
particular:

- **[MolecularIQ](https://arxiv.org/abs/2601.15279)** states the hypothesis
  directly: *"If an LLM truly reasons over structure, canonicalization should be
  irrelevant; conversely, a drop from canonical to non-canonical SMILES would
  indicate reliance on memorized canonical patterns."*
- **Runcie et al. (2025)**, cited therein, report large drops on ChemIQ tasks
  with randomised SMILES.
- **[SAT](https://arxiv.org/abs/2611.41215)** notes that equivalent SMILES can
  yield different predictions, and tests invariance across 20 notations.
- **[Question Rephrasing for Quantifying Uncertainty](https://arxiv.org/abs/2408.03732)**
  substitutes equivalent SMILES into prompts to measure input sensitivity.

The contribution here is only that these tests had not been run on CellGemma,
and that the effect is measured **against the model's own sampling variance** —
a figure not previously reported for a model of this type.

## Limitations

1. **4-bit quantisation.** Google's docs state full bfloat16 needs ~18 GB VRAM
   and that 4-bit *"is intended for lightweight demos—its accuracy has not been
   formally benchmarked."* Acceptable here only because every condition is
   quantised identically and the model is compared against itself, never against
   ground truth. **Confirm at full precision before relying on result 2.**
2. **The swap test rests on one drug pair.** The condition builder assigned
   dexamethasone a partner (nutlin-3a) that was not run, so only panobinostat
   has a reciprocal comparison. Result 1's margin (8% vs 77%) is large, but
   `n = 1` pair.
3. **Two drugs, one control cell** (tahoe, index 0), one concentration (0.5 µM).
4. **Answers truncated** at 1024 new tokens, identically in every condition, so
   comparisons are over the leading portion of each answer.
5. Comparison is set overlap of the top 100 genes; rank is not weighted.

## Reproducing it

```bash
# 1. conditions (needs rdkit)
python -I src/build_conditions.py <pubchem_dir> results/conditions.json

# 2. build the Colab notebook from Google's own, so the prompt format is exact
python -I src/make_notebook.py vendor/cellgemma-inference.ipynb \
        results/conditions.json notebooks/cellgemma_name_vs_structure.ipynb
python -I src/check_notebook.py notebooks/cellgemma_name_vs_structure.ipynb

# 3. run the notebook on a GPU, then
python -I src/analyse.py results/cellgemma_name_vs_structure.csv results/analysis
```

Structures are fetched from PubChem by name. `vendor/` holds Google's inference
notebook **unmodified**; `make_notebook.py` copies its helper cells verbatim so
the prompt template is never retyped, and refuses to build if the preamble is
missing. `analyse.py` was validated against synthetic data with three known
outcomes (name-driven, structure-driven, and a deliberate tie) before being run
on real results.

## Files

| Path | |
|---|---|
| `src/build_conditions.py` | builds and verifies the prompt conditions |
| `src/make_notebook.py` | generates the experiment from Google's notebook |
| `src/check_notebook.py` | resolves names in each cell, not just syntax |
| `src/analyse.py` | noise floor, per-condition comparison, decisive test |
| `notebooks/` | the notebook to run on Colab |
| `results/` | conditions, raw answers, analysis output |
| `vendor/` | Google's notebook, unmodified, Apache 2.0 — see `NOTICE` |

## Licence

MIT for this code. `vendor/cellgemma-inference.ipynb` is Copyright 2026 Google
LLC under Apache 2.0. CellGemma itself is Apache 2.0.

