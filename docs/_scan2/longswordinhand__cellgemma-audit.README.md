# CellGemma independent audit — reproducibility archive

Pre-registered independent audit of Google DeepMind's CellGemma
(`google/cellgemma-e4b`, rev. 6212145e), accompanying the manuscript
"CellGemma's pathway discrimination tracks fine-tuning pair coverage:
a pre-registered independent audit" (Guo, 2026).

## Contents
- `manuscript_v6.md` — manuscript text (submission version; `manuscript_v5.md`
  retained for the Genome Biology submission record)
- `results/BOUNDED_INVESTIGATION_RESULTS.md` — post-hoc bounded check of the
  failed Gate 1 pilot (sign correction, oracle utility, pathway bridge),
  integrated into manuscript v6 as the bounded-check paragraph
- `PREREG_LOCKED_v1.0.md` + `SHA256SUMS_LOCK.txt` — protocol hash-locked 2026-12-02,
  before any benchmark generation
- `APPENDIX_A_compounds_v1.0.csv`, `APPENDIX_B_line_lists_v0.3.csv` — locked appendices
- `analysis_score.py` — frozen scoring script (unit-tested before unblinding)
- `UNBLIND_LOG.md` — single logged unblinding step, 2026-12-04
- `READOUT_VALIDATION_MINILOCK_v1.0.md` — post-unblinding supplementary mini-lock (v1.0–v1.2)
- `code/` — generation runner and all scoring scripts (phase 1, tiers, readout
  validation strata A/B, paired model scores, robustness suite, input baselines)
- `results/` — all result tables (phase 1, tier stratification, readout validation,
  robustness battery)

## Raw model outputs
3,390 benchmark generations (+ concordance and smoke controls; 3,401 records,
~91 MB) are archived with SHA-256 hashes in `results/` documentation and on
Zenodo [DOI to be added]; per-file hashes:
- outputs_arm1.jsonl cb2faeafccf3f5c39aabb700c96f372c9b42775c1f7b2c6dfb356e4f8e486e7c
- outputs_arm2.jsonl 5e06ea3c2ce8601357abb3d8487830337d4d64caf8275052f71bc14ec3e87747
- outputs_arm3.jsonl 587ac1b7effacad214dfc8e9933f66f360ae6e317836e9135ed43fa06949895f
- outputs_arm4.jsonl 9e02d9c6f4d6216f745629599e01ab9b53fc8de69e6caf5d11a6d2e618c8ae47
- outputs_concord.jsonl cea1531394705686d938f758c8e728e74bf2a26c29eb8571adb580c5a8bafa75

## Headline results
Pooled arms fail; tier T1 (pair in fine-tuning corpora) AUROC 0.701 vs T2 0.416;
direct contrast Δ=0.285 [0.063–0.496], permutation p=0.0033; within-drug
stratified 0.622 vs 0.414; input-only baselines show no tier pattern.

