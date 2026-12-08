"""rank 斜率诊断 v3：成对比较 final_a_v3（训练不截断）与 final_a_v3cap（训练 cap150，推理截 150）。

对每个 decoder、每种推理口径（full / cap150），输出：
  - 桶均值 δ̂：rank 1–50 / 51–150 / 151–300 / 301–600 / >600，并汇总 ≤150 与 >150
  - in-cap rank Pearson（rank ≤ 150 的列表行）与全列表 rank Pearson
  - 逐条件 Spearman 均值（rank vs δ̂，列表内）
用法：
  python code/scripts/pipeline/diag_rank_v3.py \
    --pairs datasets/.../cohort_hold15.npz --prior-from datasets/.../cohort_train67.npz \
    --gen-dir runs/final/gen_a_hold \
    --decoder v3=model/decoders_local/final_a_v3 \
    --decoder v3cap=model/decoders_local/final_a_v3cap \
    --decoder official=model/decoders_local/final_a_v2u1000 \
    --out reports/rank_diag_v3.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, "/work/code/scripts/pipeline")
sys.path.insert(0, "/work/code")

from eval_final import (  # noqa: E402
    cond_parts, find_list_files, load_pairs, parse_gene_list, pearson, spearman,
)
from cellgemma_qa.decoder import Decoder  # noqa: E402

TASK_INDEX = 7
BUCKETS = [(1, 50), (51, 150), (151, 300), (301, 600), (601, 10 ** 9)]


def dedup(items):
    seen = set()
    out = []
    for s, g in items:
        if g in seen:
            continue
        seen.add(g)
        out.append((s, g))
    return out


def cap_list(items, cap):
    cnt = {1: 0, -1: 0}
    out = []
    for s, g in items:
        k = 1 if s > 0 else -1
        if cnt[k] < cap:
            cnt[k] += 1
            out.append((s, g))
    return out


def rank_of(items, rank_scope="sign"):
    """按 decoder 的口径给列表内每个基因算 rank（1-based）。"""
    cnt = {1: 0, -1: 0}
    out = []
    for s, g in items:
        k = 1 if s > 0 else -1
        cnt[k] += 1
        out.append((s, g, cnt[k] if rank_scope == "sign" else len(out) + 1))
    return out


def summarize(records):
    """records: list of (rank, delta_hat)。"""
    r = np.array([x[0] for x in records], dtype=np.float64)
    d = np.array([x[1] for x in records], dtype=np.float64)
    ok = np.isfinite(d)
    r, d = r[ok], d[ok]
    out = {"n_rows": int(r.size)}
    if r.size == 0:
        return out
    out["rank_pearson_full"] = float(pearson(r, d))
    inc = r <= 150
    out["n_in_cap"] = int(inc.sum())
    out["rank_pearson_in_cap"] = float(pearson(r[inc], d[inc])) if inc.sum() > 2 else float("nan")
    out["rank_spearman_full"] = float(spearman(r, d))
    rows = []
    for lo, hi in BUCKETS:
        m = (r >= lo) & (r <= hi)
        if m.sum() > 0:
            rows.append({"rank_lo": lo, "rank_hi": (None if hi > 10 ** 8 else hi),
                         "n": int(m.sum()),
                         "mean_delta": float(np.mean(d[m])),
                         "std_delta": float(np.std(d[m], ddof=1)) if m.sum() > 1 else float("nan"),
                         "median_delta": float(np.median(d[m]))})
    out["buckets"] = rows
    m150 = r <= 150
    mgt = r > 150
    out["mean_delta_le150"] = float(np.mean(d[m150])) if m150.any() else float("nan")
    out["mean_delta_gt150"] = float(np.mean(d[mgt])) if mgt.any() else float("nan")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--prior-from", required=True)
    ap.add_argument("--prior-exclude-patients", default="P12,P13,P16")
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--decoder", action="append", required=True, help="name=path")
    ap.add_argument("--rank-scope", default="sign", choices=("sign", "all"))
    ap.add_argument("--cap-cut", type=int, default=150)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ev = load_pairs(args.pairs)
    genes = ev["genes"]
    gi = ev["gene_index"]
    pr = load_pairs(args.prior_from)
    excl = tuple(p.strip() for p in args.prior_exclude_patients.split(",") if p.strip())
    pid = np.array([cond_parts(c)[0] for c in pr["conds"]])
    sel = ~np.isin(pid, excl)
    prior_global = pr["true_delta"][sel].mean(axis=0)

    decs = {}
    for spec in args.decoder:
        name, path = spec.split("=", 1)
        decs[name] = (path, Decoder.from_dir(path))

    per_dec: dict[str, dict] = {}
    for name, (path, dec) in decs.items():
        full_records: list[tuple[float, float]] = []
        cut_records: list[tuple[float, float]] = []
        per_cond_sp: dict[str, float] = {}
        per_cond_sp_cut: dict[str, float] = {}
        n_lists = 0
        for ci, cond in enumerate([str(c) for c in ev["conds"]]):
            files, _pat = find_list_files(args.gen_dir, cond)
            if not files:
                continue
            x_base = np.clip(ev["pre"][ci] + prior_global, 0.0, None)
            sps, sps_cut = [], []
            for fn in files:
                items = dedup(parse_gene_list(Path(fn).read_text(encoding="utf-8", errors="replace"))[0])
                if not items:
                    continue
                n_lists += 1
                # full
                items_r = rank_of(items, args.rank_scope)
                d_full = np.asarray(dec.reconstruct(
                    [(s, g) for s, g, _r in items_r], gi, x_base, TASK_INDEX,
                    rank_scope=args.rank_scope, sign_clamp=True)["delta"], dtype=np.float64)
                rec = [(float(r), float(d_full[gi[g]])) for s, g, r in items_r if g in gi]
                full_records.extend(rec)
                if len(rec) > 2:
                    sps.append(spearman(np.array([x[0] for x in rec]),
                                        np.array([x[1] for x in rec])))
                # cap150
                items_c = cap_list(items, args.cap_cut)
                items_cr = rank_of(items_c, args.rank_scope)
                d_cut = np.asarray(dec.reconstruct(
                    [(s, g) for s, g, _r in items_cr], gi, x_base, TASK_INDEX,
                    rank_scope=args.rank_scope, sign_clamp=True)["delta"], dtype=np.float64)
                rec_c = [(float(r), float(d_cut[gi[g]])) for s, g, r in items_cr if g in gi]
                cut_records.extend(rec_c)
                if len(rec_c) > 2:
                    sps_cut.append(spearman(np.array([x[0] for x in rec_c]),
                                            np.array([x[1] for x in rec_c])))
            if sps:
                per_cond_sp[cond] = float(np.mean(sps))
            if sps_cut:
                per_cond_sp_cut[cond] = float(np.mean(sps_cut))
        per_dec[name] = {
            "decoder_path": path,
            "rank_scope": args.rank_scope,
            "n_lists": n_lists,
            "full": summarize(full_records),
            "cap_aligned": summarize(cut_records),
            "per_cond_spearman_full_mean": float(np.nanmean(list(per_cond_sp.values())))
            if per_cond_sp else float("nan"),
            "per_cond_spearman_cap_mean": float(np.nanmean(list(per_cond_sp_cut.values())))
            if per_cond_sp_cut else float("nan"),
            "per_cond_spearman_full": per_cond_sp,
            "per_cond_spearman_cap": per_cond_sp_cut,
        }
        print(f"[{name}] full in-cap r={per_dec[name]['full'].get('rank_pearson_in_cap'):.4f} "
              f"full r={per_dec[name]['full'].get('rank_pearson_full'):.4f} "
              f"cap in-cap r={per_dec[name]['cap_aligned'].get('rank_pearson_in_cap'):.4f}",
              flush=True)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "inputs": {"pairs": args.pairs, "prior_from": args.prior_from,
                   "gen_dir": args.gen_dir, "cap_cut": args.cap_cut,
                   "rank_scope": args.rank_scope},
        "per_decoder": per_dec,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
