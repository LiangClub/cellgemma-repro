#!/usr/bin/env python3
"""Move staged transfer parts into the project tree and verify size.

Run on 212 (host python3). Idempotent: safe to re-run.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import time

STAGE = "/mnt/ssd/genecloud_wushan/liangyu/tmp_zuominglei"
FINAL = "/mnt/ssd/genecloud_wushan/liangyu/03.虚拟细胞/00.cellgemma/data/raw/zuominglei"
PARTS = 8
TOTAL = 14_964_369_454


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
    parts = sorted(os.listdir(os.path.join(STAGE, ".parts")))
    parts = [p for p in parts if p.startswith("part_")]
    sizes = [os.path.getsize(os.path.join(STAGE, ".parts", p)) for p in parts]
    print("parts:", dict(zip(parts, sizes)))
    if sum(sizes) != TOTAL:
        print(f"size mismatch: sum(parts)={sum(sizes)} total={TOTAL}")
        return 2

    os.makedirs(FINAL, exist_ok=True)
    joined = os.path.join(STAGE, "all_cluster.qs")
    with open(joined, "wb") as out:
        for p in parts:
            with open(os.path.join(STAGE, ".parts", p), "rb") as fh:
                shutil.copyfileobj(fh, out, 64 << 20)
    print("joined:", os.path.getsize(joined))

    dst = os.path.join(FINAL, "all_cluster.qs")
    if os.path.exists(dst):
        os.remove(dst)
    shutil.move(joined, dst)
    print("moved ->", dst, os.path.getsize(dst))
    md5(dst, "dest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
