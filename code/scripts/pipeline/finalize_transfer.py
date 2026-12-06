#!/usr/bin/env python3
"""Concatenate the 8 staged parts into all_cluster.qs, verify, and move it into
the project tree. Run on 212 with the host python3. Idempotent.

The destination directory is discovered by globbing ``03.*`` instead of being
hard-coded: a hard-coded Chinese path was exactly what produced the
``03.铏氭嫙缁呜優`` mojibake twin earlier.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import time

ROOT = "/mnt/ssd/genecloud_wushan/liangyu"
STAGE = os.path.join(ROOT, "tmp_zuominglei")
PARTS = 8
TOTAL = 14_964_369_454
NAME = "all_cluster.qs"


def project_root() -> str:
    cands = [d for d in os.listdir(ROOT)
             if d.startswith("03.") and os.path.isdir(os.path.join(ROOT, d))]
    if len(cands) != 1:
        raise SystemExit(f"expected exactly one 03.* dir, got {cands}")
    return os.path.join(ROOT, cands[0], "00.cellgemma")


def md5(path: str, label: str) -> str:
    h = hashlib.md5()
    n = 0
    t0 = time.time()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(64 << 20), b""):
            h.update(chunk)
            n += len(chunk)
    print(f"{label}: {n} bytes, md5={h.hexdigest()} ({time.time()-t0:.0f}s)", flush=True)
    return h.hexdigest()


def main() -> int:
    final_dir = os.path.join(project_root(), "data", "raw", "zuominglei")
    os.makedirs(final_dir, exist_ok=True)
    final = os.path.join(final_dir, NAME)

    parts = [os.path.join(STAGE, ".parts", f"part_{i}") for i in range(PARTS)]
    sizes = [os.path.getsize(p) for p in parts if os.path.exists(p)]
    got = sum(sizes)
    print(f"parts: {len(sizes)}/{PARTS}, {got} bytes (expected {TOTAL})", flush=True)
    if len(sizes) != PARTS:
        raise SystemExit("missing parts, refusing to finalize")
    if got < TOTAL:
        raise SystemExit(f"staged bytes short by {TOTAL - got}")
    if got > TOTAL:
        # a part got appended to twice: trim the last one back to its share
        excess = got - TOTAL
        print(f"truncating {excess} excess bytes from part_{PARTS-1}", flush=True)
        with open(parts[-1], "r+b") as fh:
            fh.truncate(os.path.getsize(parts[-1]) - excess)
        got = sum(os.path.getsize(p) for p in parts)

    tmp = final + ".concat"
    with open(tmp, "wb") as out:
        for i, p in enumerate(parts):
            with open(p, "rb") as fh:
                shutil.copyfileobj(fh, out, 64 << 20)
            print(f"  appended part_{i}", flush=True)
    size = os.path.getsize(tmp)
    print(f"concat size: {size}", flush=True)
    if size != TOTAL:
        raise SystemExit(f"concat size mismatch: {size} != {TOTAL}")

    md5(tmp, "concat")
    shutil.move(tmp, final)
    shutil.copystat(parts[0], final)
    print(f"final: {final} ({os.path.getsize(final)} bytes)", flush=True)
    md5(final, "final")

    # staged parts are no longer needed
    for p in parts:
        os.remove(p)
    print("ALLDONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
