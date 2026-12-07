# Arc STATE & CellGemma-E4B `M=32` — Cloud TPU Trillium (`v6e-1`) & Free-Colab (`v5e-1`) Runtime

**Co-Authors:** `bespoke ontology`, `Baidu ERNIE 5.5 Flash Preview`, and `Google Gemini`  
**License:** `Apache-2.0` (see [LICENSE](./LICENSE), [NOTICE](./NOTICE), and [CITATION.cff](./CITATION.cff); upstream `arcinstitute/*` weights remain governed by `MODEL_LICENSE.md` and `MODEL_ACCEPTABLE_USE_POLICY.md` with zero weight redistribution)  
**Repository:** [`bespokeontology/arc-state-tpu`](https://github.com/bespokeontology/arc-state-tpu)

---

## Overview

Companion Google Cloud TPU Trillium (`v6e-1`, `31.25 GiB` HBM, `128 MiB` `VMEM`) and Google Colab (`v5e-1`, `16 GiB` HBM, `16 MiB` `VMEM`) runtime for **Suite 1** of the Uveitis Triad (`GSE178833` + `Zenodo 20783773` ocular-immunology 3rd-silicon consensus):

- **`CellGemma-E4B` (`Gemma 4 E4B`) `M=32` Shared-Prefix Split-KV (`scale = 1.0`):** Exact two-pass online-softmax merge across `KV_prefix` and per-seed `KV_delta` (`D_sliding = 256`, `D_full = 512`, `8Q / 2KV`), plus `WHT128-HLUT4` Pallas Mosaic `VMEM` `LUT16` decompression (`256x256` tiles on `v6e`, `128x128` on `v5e`).
- **`Arc STATE` (`SE-600M` + `ST-SE-Parse` + `ST-SE-Tahoe`) `100% BF16/FP32`:** `16L` gene/protein encoder (`d_model=2048, nhead=16, D=128`) and `8L` cell-set transition backbone (`hidden=384/768, nhead=12, D=64, softplus` residual predictor) batched at `M=32` for `GSE178833` perturbation screening (`Arm A` anti-TNF +/- methotrexate exit, `Arm B` dexamethasone vs. JAK1 vs. IL-17A/F).
- **Exact `FP64` Kolmogorov Metrics:** `D_KS`, `W_1`, `CVaR_0.96`, `J_4`, skewness, excess kurtosis, and `D_KL` matching bare-metal `cg_stats.hpp` / `st_stats.hpp`.
- **Pure-C++17 Zero-Cache Streaming & Zero-PII Gate:** `tools/hf_pull.cpp` streams directly into `/dev/shm` over parallel HTTP/2 byte ranges (`0` `~/.cache/huggingface` writes) and `tools/tpu_sanitize_verifier.cpp` enforces `0` PII/secret/provenance leaks.

## Quick Start

```bash
# 1. Build pure-C++17 HF streamer & Zero-PII verifier
make all && make verify-pii

# 2. Local 8-device virtual-CPU XLA lowering & numerical parity dry-run (0 Cloud TPU cost)
env -u LIBTPU_INIT_ARGS JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=8" \
  python3 tpu/state_tpu_all_hbm.py --dry-run-lower

# 3. Validate Cloud TPU EXIT-trap + 40-min watchdog + 5-zone cleanup locally
bash scripts/launch_trillium_uveitis_triad.sh --self-test
```

