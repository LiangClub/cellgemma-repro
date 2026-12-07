# CellGemma knockdown check

**A small, independent test of Google's open CellGemma model on 20 gene knockdowns
from the held-out lists of the Virtual Cell Challenge. In this test, CellGemma did not
beat simple averages.**

[CellGemma](https://huggingface.co/google/cellgemma-e4b) (released 2026-12-01) predicts how
human cells respond to drugs and gene changes. A Gemma 4 language model writes a ranked list
of genes that go up or down, and a small decoder turns that list into expression values.
This repo runs an 8-bit copy of the released weights on a laptop, scores its predictions
against real K562 Perturb-seq data, and asks 2 questions:

1. Does it beat simple averages?
2. Does each prediction fit the gene that was knocked down better than it fits other genes?

The plan, code and scorer were committed before any of the 20 answers existed
([PLAN.md](PLAN.md)). One later scorer change, which only adds the Test-list and
Validation-list rows, was committed after the answers existed but before they were scored.
Later changes are dated in PLAN.md. This is a small proof of concept, not a replication of
Google's benchmark. Independent work, not affiliated with Google, the Arc Institute or the
data authors.

## Result

**Not shown.** CellGemma's predictions matched the real changes less well than either
average, and the right-gene test did not pass.

| Prediction for each knockdown | Average correlation with the real change (20 genes) |
|---|---|
| CellGemma | 0.110 |
| The average shift shipped with CellGemma, which is its starting point | 0.152 |
| The average of 2,128 other K562 knockdown profiles | 0.170 |
| CellGemma, scored against a different gene's real change | 0.083 |

| Comparison | Difference | 95% interval |
|---|---|---|
| CellGemma minus the shipped shift | -0.042 | -0.074 to -0.011 |
| CellGemma minus the knockdown average | -0.060 | -0.094 to -0.026 |
| Right gene minus wrong gene | +0.027 | -0.031 to +0.097 |

The pass rule needed all 3 intervals above 0. CellGemma also scores below both averages for
the 9 knockdowns with strong effects, for the 12 genes that Google's report says were kept
out of training, and when the knocked-down genes are left out of the correlation.
Full output: [results/t4_summary.txt](results/t4_summary.txt). Per gene:
[results/t4_per_gene.csv](results/t4_per_gene.csv).

Some lines in that summary are easy to over-read. The checks below were written after
scoring ([scripts/t4_extra.py](scripts/t4_extra.py), output in
[results/t4_extra.txt](results/t4_extra.txt)), so they are exploratory:

- Its label-shuffle test (p = 0.009) is not part of the pass rule. It rests mostly on the 2
  genes with the largest right-gene gaps, MED19 and MAX. Without them, p = 0.135.
- In the strong-effect rows, the right-gene intervals, including the "specific part only"
  ones, are above 0. But predictions that ignore which gene was knocked down also clear 0
  there.

## What else the 20 answers show

These checks come from the same script, written after scoring, so they are exploratory too.

- **Half the answers never stopped.** 10 of 20 ran to the 8,192-token limit (about 4,095
  entries each) and kept repeating genes: 43% to 57% of their entries after the first 3,000
  were repeats. The other 10 stopped on their own after 231 to 1,697 entries, with few
  repeats (0% to 7% of entries). Both groups trail the shipped shift by about the same
  amount (-0.040 and -0.043).
- **Its lists mostly follow the shift, and in the long answers its decoded changes swamp
  it.** Its first 50 listed genes point the same way as the shipped shift 87% of the time.
  Its decoded changes spread 3.2 times as wide as the shift (median), mostly because of the
  answers that hit the limit (4.0, against 1.2 for answers that stopped). Keeping only the
  first 100 or 200 entries of each answer, up and down together, brings it level with the
  shift (-0.004), but not above it.
- **The decoder reverses the end of every list.** With the model card's own decoding code,
  no gene in the last quarter of any up or down list moves the way it is listed. In the third
  quarter, 24% do in the answers that stopped and 45% in the answers that hit the limit
  (pooled). When a gene is listed more than once, the copy decoded last wins: a later copy in
  the same list, or any down copy over an up copy. CYCS is listed first in its down list, but
  a later copy in that list decodes to an increase, so CellGemma predicts CYCS goes up while
  it really fell.
- **It names the knocked-down gene as down in 7 of 20 answers, and the decoded value
  follows in 3.** In the real data every target went down (median 20% of its expression
  left). 4 of the 7 listings are within the first 10 down entries. After decoding, the target
  ends up below the shift alone in 3 of the 7 (ARPC2, ARID3A and UQCRB). In the 12 answers
  that do not list it, the decoder leaves it at the shift, and 1 target is not in the
  model's K562 gene list.

## What this does and does not show

- **Small.** 20 genes, 1 cell line (K562), 1 control cell and 1 sample per gene. CellGemma
  samples its answer (temperature 0.7), so 1 sample from 1 control cell is noisier than an
  average over many, while the 2 averages involve no sampling.
- **Not a replication.** Here the real changes come from whole-condition bulk profiles, and
  the only starting point the release ships is the average shift used above.
- **8-bit weights**, checked against the original weights on 1 prompt: same top token 92% of
  the time, median KL divergence 0.0007. The prompts and decoding match the model card's
  code exactly, and sampling uses its settings.
- **Not run:** repeatability, the drug test and the memorization check from PLAN.md.

## Reproduce

Needs an Apple Silicon Mac (MLX), Python 3.12 and about 25 GB of disk.

```bash
python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
sh scripts/get_files.sh                         # model, 8-bit copy, K562 data, VCC gene lists
python scripts/t1_official.py MYC_kd            # the model card's MYC example prompt
T0_TMP=/tmp python scripts/t0_fidelity.py orig  # then mlx, then compare
python scripts/t4_run.py                        # 20 knockdowns, about 3.6 hours on a 24 GB M5
python scripts/t4_score.py
python scripts/t4_extra.py
```

`t4_run.py` resumes from `results/t4.jsonl`, which holds the 20 answers used here, so move
that file away to generate new ones. Scoring takes seconds.

## Credits and licenses

- Model: `google/cellgemma-e4b`, Apache 2.0. Code adapted from its model card is listed in [NOTICE](NOTICE).
- Real data: K562 essential-gene Perturb-seq, Replogle et al. 2022, CC BY 4.0,
  [figshare](https://doi.org/10.25452/figshare.plus.20029387).
- Gene lists: Arc Institute Virtual Cell Challenge 2025.
- Everything else here: MIT. Model weights and raw data are not included; `scripts/get_files.sh` downloads them.

