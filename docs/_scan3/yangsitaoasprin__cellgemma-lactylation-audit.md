# CellGemma lactylation audit — reproduction package

Deposit for the manuscript *Baseline, not knockdown: a controlled audit of lactylation
reporting in CellGemma, a released cellular foundation model*.

Repository: https://github.com/yangsitaoasprin/cellgemma-lactylation-audit
Licence: MIT for code, CC BY 4.0 for the dumps and the docs (`LICENSE`, `LICENSE-DATA`).
Every input and its origin: `DATA_SOURCES.md`. The manuscript and its figures are not posted here.

Contact: Sitao Yang, School of Pharmaceutical Sciences, Dali University, and Dali Bai Autonomous
Prefecture People's Hospital, Yunnan, China — yangsitaoasprin@swu.edu.cn / yangsitaoasprin@126.com

## One command

```
python reproduce_all.py
```

Reads `data/dumps/` and `data/artifacts/` and writes into `ledger/`:

- `ledger/DERIVED_NUMBERS.json` — the machine-readable ledger
- `ledger/NUMBER_PROVENANCE.md` — the same ledger as a table

Nothing outside this repository is needed for that command. Four rows still read `not-verified`
because they depend on two third-party files that are not redistributed: the released sample file
and a Hallmark gene set. Drop them into the repository root and those rows verify too; the script
names whichever is missing.

Each row records the quantity, the value recomputed from the dump, the direction convention
(UP-only for hit counts, UP-union-DOWN for Jaccard sets), the number of seeds, the source file
and an evidential status:

| status | meaning |
|---|---|
| `verified-exact` | recomputed from a deposited dump and equal to what the text prints |
| `verified-descriptive` | recomputed; no inferential claim is attached to it |
| `not-verified` | the intermediate output is not in this deposit, so the number cannot be checked here |

## Layout

```
reproduce_all.py                 the entry point: rebuilds the ledger
src/analysis/
  build_dumps_manifest.py          hashes every dump and re-checks its header
  annotate_dumps.py                writes the protocol header into a dump (already applied)
  recompute_hallmark.py            recomputes the Section 4.8 pathway counts
src/generation/                  the scripts that produced the dumps (need the weights)
  cellgemma_panel12_reset.py       twelve-gene panel, three seeds, seed reset per gene
  cellgemma_empty_multiseed.py     K562 and A549 empty prompt, five seeds
  cellgemma_empty_greedy.py        eight greedy empty-prompt runs (Section 4.8)
  cellgemma_slot_and_empty_all.py  the 2x2 controls and the six constructed sentences
  cellgemma_prompt_semantics.py    description 2x2
  cellgemma_drug_panel_seed.py     beta-alanine and daunorubicin runs
  cellgemma_gene_panel.py          gene and drug panels
data/dumps/                      prediction dumps, one block per condition
data/sources/                    the six constructed cell sentences, GEO accession in each file
data/artifacts/                  the pathway and machinery artifacts the ledger cites
docs/                            the per-prediction table behind 35/585
ledger/                          the generated ledger and the dump manifest
```

## What the deposit supports, claim by claim

| Claim in the manuscript | Where it is checked |
|---|---|
| 19,831-gene background | `controls_sample.json`, needed as a download |
| K562 visibility, 1 of 19 genes, HDAC1 at 386 | same file |
| 5 to 19 of 50 pathways, strongest p = 4.2e-10 | `empty_controls.json` + the Hallmark GMT |
| 10/29 raw and 2/29 corrected hypothesis hits | `data/artifacts/corrected_pathway_eval.json` |
| 76 of 94 predictions untouched, 9 of 21 genes | `data/artifacts/custom_geneset_eval.json` |
| 35/585 = 6.0% pooled pairs | `docs/` table, whose thirteen rows sum to the total |
| hit counts, Jaccard values, seed-to-seed spreads | `data/dumps/` |

## Regenerating a prediction

`docs/DEPLOYMENT.md` covers the whole path: what the model ships, how to download and install it,
the software versions that were tested, a smoke test, and the pitfalls that cost time here.

The generation scripts need the released weights (15.6 GB) and a GPU. They read `MODEL_DIR`
(default `/home/yang/models/cellgemma-e4b`, override with `CELLGEMMA_DIR`) and the sentences in
`data/sources/` (override with `CELLGEMMA_SRC`). Every dump they write opens with a header that
records the protocol and a SHA-256 of the lists below it; `build_dumps_manifest.py` re-checks
those hashes.

## Notes on the numbers

- Hit counts use the up-regulated list only. A member that appears in the down-regulated list is
  not counted; this is the convention the twelve-gene panel is printed under (Section 3.6).
- Jaccard values use the union of the up- and down-regulated sets at full precision, rounded once.
  Rounding each pair before averaging moves the third decimal (0.291 vs 0.292 for SIRT1, 0.547 vs
  0.546 for HDAC3).
- The Section 4.8 pathway counts sum the up- and down-regulated sides, so a pathway enriched on
  both sides counts twice. Without that detail the printed counts cannot be reproduced.
- The manuscript cites CellGemma e4b weights, the released sample file and the per-dataset
  decoders from Google DeepMind; they are not redistributed here.

## Requirements

Python 3.10 or newer. `reproduce_all.py`, `build_dumps_manifest.py` and `annotate_dumps.py` use
the standard library only. `recompute_hallmark.py` also needs `scipy`; regenerating predictions
needs `torch` and `transformers`.
