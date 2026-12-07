# VCIA - Virtual-Cell Integrity Audit (FLORA upgrade arm)

Falsifiable, third-party audit of virtual-cell / perturbation-response models
(CellGemma, Arc State, scGPT, Geneformer, TxPert, GEARS, Tahoe-x1, C2S-Scale)
using the ecosystem's existing machinery: matched-random-null + base-rate-aware PPV
+ pre-registered KILL + metric-weight sensitivity + five-level evidence ceiling.

**This is NOT a clone of any frontier model.** It builds ON Apache-2.0 / MIT open models
(attribution in NOTICE) and occupies the seat none of them hold: independent, reproducible
adjudication of how much real signal each model injects beyond the mean-shift / linear baseline.

## Layout
- `LANDSCAPE.md` - verified model+license landscape (2026-12-05) and the field's own baseline-skepticism evidence
- `FLORA_upgrade_plan.md` - architecture, 3-tier evidence ladder, compliance red lines, roadmap
- `vcell_killtest.py` - zero-dep audit harness (run: `python vcell_killtest.py`; `... selftest`)
- `vcell_audit_results.json` - current verdicts (CellGemma=SURVIVES/machine_checked; rivals self-report-only=NOT-AUDITABLE)

## Status
Under Suspicion. Verdicts are from PUBLISHED held-out metrics (ceiling = machine_checked).
numerically_reproduced requires re-running public checkpoints on GPU/Colab (see plan step 4).

