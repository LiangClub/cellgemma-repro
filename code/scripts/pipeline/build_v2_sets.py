"""P1 (docs/41 T-03..T-05): rebuild the locked analysis sets after excluding P14.

Rules (locked by the requester on 2026-12-07):
  * drop every Group=Normal cell (never enters a paired product)
  * drop sub-cohort B patients (P30, P33-P45)
  * drop patient P14 entirely (its Pre sample Z230 failed QC; its Post has no partner)
  => 17 paired patients, 79 patient x celltype pairs, 237 replicate conditions (79 x 3)

Outputs (all under data/curated/zuominglei/):
  rep_npz/pairs_rep_v2.npz     237 conditions, Pre-only control mean, x_ctrl recomputed
  rep_npz/gen_v2/              237 list files (the 3 replicates of one condition share md5)
  pairs/cohort_pairs_v2.npz    79 conditions (condition means)
  pairs/gen_v2/                79 list files (link to the mean-condition lists)
and a machine-checkable report: rep_npz/build_v2_report.json
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil

import numpy as np

W = "/work"
CUR = os.path.join(W, "data/curated/zuominglei")
DROP_PATIENTS = {"P14"}
SUBC = {"P30", "P33", "P34", "P35", "P36", "P37", "P38", "P39", "P40", "P41", "P42", "P43", "P44", "P45"}
EXPECT_PAIRS = 79
EXPECT_REP = 237
EXPECT_PATIENTS = 17


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def filter_npz(src: str, dst: str, keep) -> dict:
    z = np.load(src, allow_pickle=True)
    out = {"genes": z["genes"]}
    conds = [str(c) for c in z["conds"]]
    for key in z.files:
        if key in ("genes", "conds", "task_index", "x_ctrl"):
            continue
        arr = np.asarray(z[key])
        out[key] = arr[keep]
    out["conds"] = np.array([conds[i] for i in keep], dtype=object)
    # control mean must be Pre-only and must only see retained patients
    pre = np.asarray(z["pre_pb"], float)[keep]
    out["x_ctrl"] = pre.mean(axis=(0, 1)).astype(np.float32)
    out["task_index"] = z["task_index"] if "task_index" in z.files else np.array(7)
    np.savez(dst, **out)
    return {"n": len(keep), "genes": int(out["genes"].shape[0])}


def link_lists(base_cond: str, cond: str, src_dir: str, dst_dir: str) -> list:
    srcs = sorted(glob.glob(os.path.join(src_dir, f"gen_{base_cond}_s*.txt")))
    made = []
    for i, src in enumerate(srcs):
        dst = os.path.join(dst_dir, f"gen_{cond}_s{i}.txt")
        if os.path.islink(dst) or os.path.exists(dst):
            os.remove(dst)
        os.symlink(os.path.relpath(src, dst_dir), dst)
        made.append(dst)
    return made


def main() -> int:
    rep_src = os.path.join(CUR, "rep_npz/pseudobulk_rep.npz")
    z = np.load(rep_src, allow_pickle=True)
    conds = [str(c) for c in z["conds"]]
    keep = [i for i, c in enumerate(conds)
            if c.split("__")[0] not in DROP_PATIENTS | SUBC]
    got_pat = sorted({c.split("__")[0] for c in (conds[i] for i in keep)})
    assert len(keep) == EXPECT_REP, f"rep conditions {len(keep)} != {EXPECT_REP}"
    assert len(got_pat) == EXPECT_PATIENTS, f"patients {len(got_pat)} != {EXPECT_PATIENTS}"

    info_rep = filter_npz(rep_src, os.path.join(CUR, "rep_npz/pairs_rep_v2.npz"), keep)

    rep_gen_src = os.path.join(CUR, "rep_npz/gen")   # 246 pre-existing replicate lists
    pairs_gen_src = os.path.join(CUR, "pairs/gen")   # 82 mean-condition lists
    for d in ("rep_npz/gen_v2", "pairs/gen_v2"):
        p = os.path.join(CUR, d)
        shutil.rmtree(p, ignore_errors=True)
        os.makedirs(p, exist_ok=True)

    md5_groups: dict = {}
    for i in keep:
        cond = conds[i]
        base = "__".join(cond.split("__")[:2])
        files = link_lists(base, cond, pairs_gen_src, os.path.join(CUR, "rep_npz/gen_v2"))
        md5_groups[cond] = [md5(f) for f in files]
    # replicates of one condition must carry identical lists
    per_base: dict = {}
    for cond, hs in md5_groups.items():
        per_base.setdefault("__".join(cond.split("__")[:2]), set()).add(tuple(hs))
    bad = {b: v for b, v in per_base.items() if len(v) > 1}
    assert not bad, f"replicates of one condition differ: {bad}"

    # mean-condition product (79 pairs)
    mean_src = os.path.join(CUR, "pairs/cohort_pairs.npz")
    zm = np.load(mean_src, allow_pickle=True)
    mconds = [str(c) for c in zm["conds"]]
    mkeep = [i for i, c in enumerate(mconds) if c.split("__")[0] not in DROP_PATIENTS | SUBC]
    assert len(mkeep) == EXPECT_PAIRS, f"mean conditions {len(mkeep)} != {EXPECT_PAIRS}"
    info_mean = filter_npz(mean_src, os.path.join(CUR, "pairs/cohort_pairs_v2.npz"), mkeep)
    for i in mkeep:
        link_lists(mconds[i], mconds[i], pairs_gen_src, os.path.join(CUR, "pairs/gen_v2"))

    report = {
        "dropped_patients": sorted(DROP_PATIENTS),
        "sub_cohort_b": sorted(SUBC),
        "patients_kept": got_pat,
        "rep": info_rep, "mean": info_mean,
        "rep_conditions": EXPECT_REP, "mean_conditions": EXPECT_PAIRS,
        "x_ctrl": "recomputed as mean over retained Pre pseudobulks",
        "normal_rows": 0,
    }
    out = os.path.join(CUR, "rep_npz/build_v2_report.json")
    json.dump(report, open(out, "w"), indent=2)
    print(json.dumps(report, indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
