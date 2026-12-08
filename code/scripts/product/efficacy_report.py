#!/usr/bin/env python3
"""Product report #2: patient-level MPR probability from pre-treatment profiles.

Encodes the one result that survived every honest check: the **expression
signature route**. A fixed, equal-weight composite of four immune signatures
(IFN-gamma, cytolytic, exhaustion, T-cell-inflamed), each scored per cell type
and cell-count weighted, plus a two-parameter logistic calibration, gives a
patient-level MPR probability. On the internal 17-patient cohort the signature
model reaches LOOCV AUC 0.635-0.673; the same fixed composite transfers to
GSE343205 (0.667 train / 0.746 validation) and GSE207422 (0.850).

This script deliberately does **not** retrain a multi-feature model: with 17
patients and 4 non-responders, anything larger is not defensible. It emits

* per-patient MPR probability + 95% bootstrap CI (patient resampling),
* the top-3 driving signatures with their z values (and the per-cell-type z of
  the strongest driver),
* the AUC / Brier / calibration slope when labels are available.

Inputs (either mode)
--------------------
``--pseudobulk DIR``   ``genes.txt`` + ``groups.csv`` + ``pseudobulk_mean.mtx``
                       (the canonical ``datasets/atlas-zuominglei/pseudobulk/celltype``),
``--npz PATH``         a pseudobulk npz with ``genes`` / ``pre_pb`` / ``pid`` / ``celltype``
                       (e.g. ``pairs/micro_pairs.npz``; pairs are averaged per patient).

Labels come from ``--labels`` (csv with ``patient,effect``) or ``--meta``
(``02_metadata.csv.gz``, parsed by column position: Group, PEffect2, P_ID).
Missing labels degrade to a fixed, uncalibrated mapping and say so in ``warnings``.

CPU only, numpy (+ scipy only to read the .mtx).

Usage
-----
    python code/scripts/product/efficacy_report.py \
        --pseudobulk datasets/atlas-zuominglei/pseudobulk/celltype \
        --labels datasets/atlas-zuominglei/qc/labels.csv \
        --out-json projects/zuominglei/product/efficacy_report.json \
        --out-md   projects/zuominglei/product/efficacy_report.md
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = "cellgemma.efficacy_report/1"
PIPELINE_DIR = os.path.abspath(os.path.join(HERE, "..", "pipeline"))

# The fixed 4-signature composite. Keys match code/scripts/pipeline/signatures.json.
DEFAULT_SIG_KEYS = ["ifng_18", "cytolytic", "exhaustion", "t_cell_inflamed"]
FALLBACK_SIGS = {
    "ifng_18": ["IDO1", "CXCL10", "CXCL9", "HLA-DRA", "STAT1", "IFNG", "CCL5", "CXCR6", "TIGIT",
                "CD274", "PDCD1LG2", "LAG3", "CD8A", "CMKLR1", "NKG7", "PSMB10", "HLA-E", "CD276"],
    "cytolytic": ["GZMA", "PRF1", "GZMB", "GNLY", "NKG7"],
    "exhaustion": ["PDCD1", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "TOX", "CXCL13"],
    "t_cell_inflamed": ["CXCL9", "CXCL10", "CXCL11", "CCL5", "CD8A", "GZMA", "GZMB", "PRF1", "IFNG"],
}
CELL_TYPES = ["Myeloid", "Tcell", "Epithelial", "Bcell", "Stromal"]


# ------------------------------------------------------------------------- input
def load_signatures(path: str, keys: list[str], warnings: list[str]) -> dict[str, list[str]]:
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        missing = [k for k in keys if k not in raw]
        if missing:
            warnings.append(f"signatures.json lacks {missing}; embedded fallback used for those")
        return {k: [g.upper() for g in raw.get(k, FALLBACK_SIGS[k])] for k in keys}
    warnings.append("signatures.json not found; embedded fallback signature lists used")
    return {k: list(FALLBACK_SIGS[k]) for k in keys}


def load_pseudobulk_dir(d: str, group: str, warnings: list[str]):
    """Read genes.txt / groups.csv / pseudobulk_mean.mtx -> profiles and cell counts."""
    from scipy.io import mmread  # local import: the npz path does not need scipy

    genes = [ln.strip().upper() for ln in open(os.path.join(d, "genes.txt"), encoding="utf-8") if ln.strip()]
    mat = mmread(os.path.join(d, "pseudobulk_mean.mtx")).toarray()  # genes x groups
    with open(os.path.join(d, "groups.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    groups = [r.get("group") or r.get("Group") for r in rows]
    available = sorted(set(g for g in groups if g))
    use = group
    if group not in available:
        warnings.append(f"group '{group}' not in {available}; using the first available group")
        use = available[0] if available else group
    acc: dict[tuple[str, str], list] = {}
    for j, r in enumerate(rows):
        if groups[j] != use:
            continue
        pid = r.get("patient") or r.get("P_ID")
        ct = r.get("celltype") or r.get("cell_type")
        n = float(r.get("n_cells") or r.get("n") or 1.0)
        key = (pid, ct)
        cur = acc.setdefault(key, [np.zeros(mat.shape[0]), 0.0])
        cur[0] += mat[:, j] * n  # cell-count weighted merge of same (patient, celltype)
        cur[1] += n
    profiles = {k: v[0] / max(v[1], 1e-9) for k, v in acc.items()}
    counts = {k: v[1] for k, v in acc.items()}
    if not profiles:
        warnings.append(f"no profiles for group '{use}'")
    return genes, profiles, counts, use


def load_npz_profiles(path: str, warnings: list[str]):
    """Aggregate per-condition pre_pb rows into (patient, celltype) profiles."""
    z = np.load(path, allow_pickle=True)
    genes = [str(g).upper() for g in z["genes"]]
    pre = np.asarray(z["pre_pb"], dtype=np.float64).reshape(len(z["conds"]), -1)
    pid = [str(p) for p in z["pid"]] if "pid" in z.files else [str(c).split("__")[0] for c in z["conds"]]
    cts = [str(c) for c in z["celltype"]] if "celltype" in z.files else [str(c).split("__")[1] for c in z["conds"]]
    acc: dict[tuple[str, str], list] = {}
    for i, key in enumerate(zip(pid, cts)):
        cur = acc.setdefault(key, [np.zeros(pre.shape[1]), 0.0])
        cur[0] += pre[i]
        cur[1] += 1.0
    profiles = {k: v[0] / max(v[1], 1e-9) for k, v in acc.items()}
    counts = {k: v[1] for k, v in acc.items()}
    warnings.append(
        f"npz mode: pre_pb averaged over {len(pre)} pair conditions, "
        "cell weights are pair counts (not cell counts)"
    )
    return genes, profiles, counts


def read_labels_csv(path: str) -> dict[str, int]:
    out: dict[str, int] = {}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            eff = (r.get("effect") or r.get("PEffect2") or "").strip().lower()
            pid = (r.get("patient") or r.get("P_ID") or "").strip()
            if not pid:
                continue
            if eff in ("mpr", "pcr"):
                out[pid] = 1
            elif eff in ("non-mpr", "nonmpr", "np"):
                out[pid] = 0
    return out


def read_labels_meta(path: str) -> dict[str, int]:
    """qc/02_metadata.csv.gz has one extra value per row vs. headers; parse from the right."""
    from collections import Counter, defaultdict

    per: dict[str, Counter] = defaultdict(Counter)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        r = csv.reader(fh)
        next(r, None)
        for vals in r:
            if len(vals) < 5:
                continue
            group, eff, pid = vals[-5].strip(), vals[-4].strip(), vals[-3].strip()
            if pid and eff in ("MPR", "non-MPR") and group in ("Pre", "Post", "Normal"):
                per[pid][eff] += 1
    return {p: (1 if c["MPR"] > c["non-MPR"] else 0) for p, c in per.items() if sum(c.values()) > 0}


# ---------------------------------------------------------------------- numerics
def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def fit_platt(x: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 200) -> tuple[float, float]:
    """Two-parameter logistic calibration: p = sigmoid(a * x + b), newton/IRLS."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    X = np.column_stack([x, np.ones_like(x)])
    w = np.zeros(2)
    for _ in range(iters):
        p = _sig(X @ w)
        g = X.T @ (p - y) / len(y) + l2 * np.array([w[0], 0.0]) / len(y)
        H = (X * (p * (1 - p))[:, None]).T @ X / len(y) + l2 * np.diag([1.0, 1e-6]) / len(y)
        try:
            step = np.linalg.solve(H + 1e-10 * np.eye(2), g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return float(w[0]), float(w[1])


def auroc(y: np.ndarray, s: np.ndarray) -> float | None:
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def zscore(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    sd = float(v.std())
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


# -------------------------------------------------------------------- core model
def build_features(genes, profiles, counts, sigs, patients, cts):
    """Return {sig: {ct: (P,)}} and per-patient cell shares."""
    g2i = {g: i for i, g in enumerate(genes)}
    sig_idx = {k: np.array([g2i[g] for g in v if g in g2i], dtype=int) for k, v in sigs.items()}
    for k, v in sigs.items():
        if sig_idx[k].size == 0:
            raise SystemExit(f"signature '{k}' has no genes in the matrix")
    feat = {k: {} for k in sigs}
    for ct in cts:
        for k in sigs:
            vals = [float(profiles[(p, ct)][sig_idx[k]].mean()) if (p, ct) in profiles else np.nan
                    for p in patients]
            feat[k][ct] = np.array(vals, dtype=np.float64)
    share = np.zeros((len(patients), len(cts)))
    for j, ct in enumerate(cts):
        share[:, j] = [counts.get((p, ct), 0.0) for p in patients]
    tot = share.sum(1, keepdims=True)
    share = share / np.where(tot > 0, tot, 1.0)
    return feat, share


def composite(feat, share, cts, keys):
    """Cell-share weighted signature means -> z across patients -> equal-weight mean."""
    per_sig = {}
    for k in keys:
        num = np.zeros(share.shape[0])
        den = np.zeros(share.shape[0])
        for j, ct in enumerate(cts):
            v = feat[k][ct]
            ok = ~np.isnan(v)
            num[ok] += share[ok, j] * v[ok]
            den[ok] += share[ok, j]
        per_sig[k] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    z = {k: zscore(np.nan_to_num(v, nan=np.nanmean(v))) for k, v in per_sig.items()}
    zmat = np.column_stack([z[k] for k in keys])
    return z, zmat.mean(1), per_sig, zmat


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pseudobulk", help="dir with genes.txt/groups.csv/pseudobulk_mean.mtx")
    src.add_argument("--npz", help="pseudobulk npz with genes/pre_pb/pid/celltype")
    ap.add_argument("--labels", default="", help="csv with patient,effect")
    ap.add_argument("--meta", default="", help="qc/02_metadata.csv.gz")
    ap.add_argument("--group", default="Pre")
    ap.add_argument("--signatures", default=os.path.join(PIPELINE_DIR, "signatures.json"))
    ap.add_argument("--sig-keys", default=",".join(DEFAULT_SIG_KEYS))
    ap.add_argument("--calib-json", default="", help="reuse {'a':..,'b':..} from a previous run")
    ap.add_argument("--save-calib", default="", help="write the fitted a/b here")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()

    t0 = time.time()
    warnings: list[str] = []
    keys = [k.strip() for k in args.sig_keys.split(",") if k.strip()]

    try:
        if args.pseudobulk:
            genes, profiles, counts, used_group = load_pseudobulk_dir(args.pseudobulk, args.group, warnings)
            source = {"mode": "pseudobulk_dir", "path": os.path.abspath(args.pseudobulk),
                      "group": used_group}
        else:
            genes, profiles, counts = load_npz_profiles(args.npz, warnings)
            used_group = args.group
            source = {"mode": "npz", "path": os.path.abspath(args.npz), "group": used_group}
    except (OSError, KeyError, ValueError) as exc:
        warnings.append(f"could not load the expression input ({exc})")
        print(f"[efficacy_report] FATAL: no usable expression input ({exc})", file=sys.stderr)
        return 2

    sigs = load_signatures(args.signatures, keys, warnings)

    labels: dict[str, int] = {}
    if args.labels:
        try:
            labels = read_labels_csv(args.labels)
        except (OSError, ValueError) as exc:  # missing/!malformed labels must not kill the run
            warnings.append(f"could not read --labels ({exc}); continuing without labels")
    elif args.meta:
        try:
            labels = read_labels_meta(args.meta)
        except (OSError, ValueError) as exc:
            warnings.append(f"could not read --meta ({exc}); continuing without labels")
    else:
        warnings.append("no labels given: probabilities use a FIXED mapping, not a calibrated one")

    by_patient: dict[str, dict[str, float]] = {}
    for (p, ct), n in counts.items():
        cur = by_patient.setdefault(p, {})
        cur[ct] = cur.get(ct, 0.0) + n
    patients = sorted(by_patient)
    if labels:
        keep = [p for p in patients if p in labels]
        dropped = [p for p in patients if p not in labels]
        if dropped:
            warnings.append(f"{len(dropped)} patients without a label excluded: "
                            f"{dropped[:8]}{f' ... (+{len(dropped) - 8} more)' if len(dropped) > 8 else ''}")
        patients = keep
    if len(patients) < 3:
        raise SystemExit(f"only {len(patients)} usable patients; need at least 3")

    cts = [ct for ct in CELL_TYPES if any((p, ct) in profiles for p in patients)]
    missing_ct = [ct for ct in CELL_TYPES if ct not in cts]
    if missing_ct:
        warnings.append(f"cell types absent from the input: {missing_ct}")

    feat, share = build_features(genes, profiles, counts, sigs, patients, cts)
    z, comp, per_sig, zmat = composite(feat, share, cts, keys)
    y = np.array([labels[p] for p in patients], dtype=int) if labels else None

    # ---- calibration
    calib_source = "fixed"
    a, b = 0.8, 0.0
    if args.calib_json and os.path.exists(args.calib_json):
        with open(args.calib_json, encoding="utf-8") as fh:
            cj = json.load(fh)
        a, b = float(cj["a"]), float(cj["b"])
        calib_source = f"reused:{os.path.basename(args.calib_json)}"
        warnings.append("calibration reused from a previous cohort; verify the transfer before use")
    elif y is not None and len(set(y.tolist())) == 2 and len(y) >= 8:
        a, b = fit_platt(comp, y)
        calib_source = "fitted_in_sample"
        warnings.append(
            "calibration is fitted IN-SAMPLE on this cohort (optimistic); "
            "for a new cohort pass --calib-json with the delivered a/b"
        )
    else:
        if y is not None and len(set(y.tolist())) < 2:
            warnings.append("labels contain a single class: no AUC; fixed mapping sigmoid(0.8 * composite) used")
        elif y is None:
            warnings.append("no labels: fixed mapping sigmoid(0.8 * composite) used, p is a ranking, not a probability")
        else:
            warnings.append(
                f"only {len(y)} patients (<8): the 2-parameter calibration is not fitted; "
                "fixed mapping sigmoid(0.8 * composite) used"
            )

    p = _sig(a * comp + b)
    auc = auroc(y, p) if y is not None else None
    brier = float(np.mean((p - y) ** 2)) if y is not None else None
    # calibration slope in logit space (least squares, small-n friendly)
    slope = None
    if y is not None and len(y) >= 5:
        lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        A = np.vstack([lg, np.ones(len(lg))]).T
        slope = float(np.linalg.lstsq(A, y.astype(float), rcond=None)[0][0])

    # ---- patient bootstrap (resample patients, refit z-stats and calibration)
    rng = np.random.default_rng(args.seed)
    n = len(patients)
    boot_p = np.full((args.boot, n), np.nan)
    boot_auc = []
    if args.boot > 0:
        for bi in range(args.boot):
            idx = rng.integers(0, n, n)
            f2 = {k: {ct: feat[k][ct][idx] for ct in cts} for k in keys}
            _z2, comp2, _ps2, _zm2 = composite(f2, share[idx], cts, keys)
            a2, b2 = a, b
            if y is not None and len(set(y[idx].tolist())) == 2 and calib_source == "fitted_in_sample":
                a2, b2 = fit_platt(comp2, y[idx])
            p2 = _sig(a2 * comp2 + b2)
            boot_p[bi] = p2
            if y is not None:
                av = auroc(y[idx], p2)
                if av is not None:
                    boot_auc.append(av)
    ci_lo = np.nanpercentile(boot_p, 2.5, axis=0) if args.boot > 0 else np.full(n, np.nan)
    ci_hi = np.nanpercentile(boot_p, 97.5, axis=0) if args.boot > 0 else np.full(n, np.nan)

    # ---- per-patient rows + drivers
    rows = []
    for i, pid in enumerate(patients):
        order = sorted(keys, key=lambda k: -abs(float(zmat[i, keys.index(k)])))
        drivers = []
        for k in order[:3]:
            j = keys.index(k)
            ct_breakdown = {}
            for ct in cts:
                v = feat[k][ct]
                ct_z = zscore(np.nan_to_num(v, nan=float(np.nanmean(v))))
                ct_breakdown[ct] = float(ct_z[i])
            drivers.append({
                "signature": k,
                "z": float(zmat[i, j]),
                "share_of_composite": float(zmat[i, j] / max(1, len(keys))),
                "celltype_z": ct_breakdown,
                "top_celltype": max(ct_breakdown, key=lambda c: abs(ct_breakdown[c])),
            })
        rows.append({
            "patient": pid,
            "label": int(y[i]) if y is not None else None,
            "composite_z": float(comp[i]),
            "p_mpr": float(p[i]),
            "ci95": [None if np.isnan(ci_lo[i]) else float(ci_lo[i]),
                     None if np.isnan(ci_hi[i]) else float(ci_hi[i])],
            "n_cells": float(sum(counts.get((pid, ct), 0.0) for ct in cts)),
            "cell_share": {ct: float(share[i, j]) for j, ct in enumerate(cts)},
            "drivers": drivers,
        })

    payload = {
        "schema": SCHEMA,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "inputs": {
            **source,
            "n_genes": len(genes),
            "n_patients": n,
            "signature_keys": keys,
            "labels": os.path.abspath(args.labels) if args.labels else (os.path.abspath(args.meta) if args.meta else None),
            "calibration": {"a": a, "b": b, "source": calib_source},
            "n_boot": int(args.boot),
            "runtime_s": round(time.time() - t0, 2),
        },
        "summary": {
            "n_patients": n,
            "n_mpr": int(y.sum()) if y is not None else None,
            "auc": auc,
            "auc_ci95": [float(np.percentile(boot_auc, 2.5)), float(np.percentile(boot_auc, 97.5))] if len(boot_auc) > 20 else None,
            "auc_boot_gt_half": float(np.mean(np.array(boot_auc) > 0.5)) if len(boot_auc) > 20 else None,
            "brier": brier,
            "calibration_slope": slope,
            "composite_means": {k: float(np.mean(per_sig[k])) for k in keys},
        },
        "patients": rows,
        "warnings": warnings,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, default=float)
    if args.save_calib:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_calib)) or ".", exist_ok=True)
        with open(args.save_calib, "w", encoding="utf-8") as fh:
            json.dump({"a": a, "b": b, "source": calib_source, "n_patients": n,
                       "created": payload["created"]}, fh, indent=1)

    md = render_markdown(payload)
    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)) or ".", exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(md)
    print(md)
    print(f"\n[efficacy_report] {n} patients, AUC={auc if auc is None else round(auc, 3)}, "
          f"wrote {args.out_json} ({time.time() - t0:.1f}s)")
    return 0


def render_markdown(p: dict) -> str:
    s = p["summary"]
    L: list[str] = []
    L.append("# 疗效分层报告（efficacy_report）\n")
    L.append(f"- 生成时间：{p['created']}")
    L.append(f"- 输入：`{p['inputs']['path']}`（{p['inputs']['n_genes']} 基因，组 `{p['inputs'].get('group')}`）")
    L.append(f"- 复合分：{' + '.join(p['inputs']['signature_keys'])}（等权 z 均值，细胞数加权）")
    cal = p["inputs"]["calibration"]
    L.append(f"- 校准：a={cal['a']:.4f}, b={cal['b']:.4f}（{cal['source']}）\n")
    L.append("> 研究用途分层，不是临床诊断；单队列 17 例（13 MPR / 4 non-MPR），置信区间很宽。\n")

    auc_txt = "n/a" if s["auc"] is None else f"{s['auc']:.3f}"
    ci = s["auc_ci95"]
    ci_txt = "n/a" if not ci else f"[{ci[0]:.3f}, {ci[1]:.3f}]"
    brier_txt = "n/a" if s["brier"] is None else f"{s['brier']:.3f}"
    slope_txt = "n/a" if s["calibration_slope"] is None else f"{s['calibration_slope']:.2f}"
    frac_txt = "n/a" if s["auc_boot_gt_half"] is None else f"{s['auc_boot_gt_half']:.3f}"

    L.append("## 队列指标\n")
    L.append("| 指标 | 值 |")
    L.append("|---|---:|")
    L.append(f"| 病人数 | {s['n_patients']} |")
    L.append(f"| MPR | {s['n_mpr'] if s['n_mpr'] is not None else 'n/a'} |")
    L.append(f"| AUC（样本内；非 LOOCV） | {auc_txt} |")
    L.append(f"| AUC 95% CI（病人 bootstrap） | {ci_txt} |")
    L.append(f"| bootstrap 中 AUC>0.5 的比例 | {frac_txt} |")
    L.append(f"| Brier | {brier_txt} |")
    L.append(f"| 校准斜率（logit 空间最小二乘） | {slope_txt} |")
    L.append("")
    L.append("## 病人分层\n")
    L.append("按 MPR 概率降序；95% CI 来自病人重采样 bootstrap（每次重估 z 标准化与校准参数，"
             "因此反映的是队列构成 + 校准的不确定性，不含表达测量噪声）。\n")
    L.append("| 名次 | 病人 | 标签 | 复合分 z | MPR 概率 | 95% CI | 主驱动签名（z） |")
    L.append("|---:|---|---|---:|---:|---|---|")
    ranked = sorted(p["patients"], key=lambda r: -r["p_mpr"])
    for i, r in enumerate(ranked, 1):
        lab = "n/a" if r["label"] is None else ("MPR" if r["label"] == 1 else "non-MPR")
        ci = "n/a" if r["ci95"][0] is None else f"{r['ci95'][0]:.2f}–{r['ci95'][1]:.2f}"
        drv = "; ".join(f"{d['signature']} ({d['z']:+.2f})" for d in r["drivers"][:2])
        L.append(f"| {i} | {r['patient']} | {lab} | {r['composite_z']:+.2f} | {r['p_mpr']:.3f} | {ci} | {drv} |")
    L.append("")
    L.append("## 主驱动签名（每病人 top-3）\n")
    for r in p["patients"][:6]:
        L.append(f"**{r['patient']}** — p(MPR)={r['p_mpr']:.3f}")
        for d in r["drivers"]:
            L.append(f"- {d['signature']}: z={d['z']:+.3f}，最强细胞区室 `{d['top_celltype']}`"
                     f"（z={d['celltype_z'][d['top_celltype']]:+.2f}）")
        L.append("")
    if len(p["patients"]) > 6:
        L.append(f"（其余 {len(p['patients']) - 6} 个病人见 JSON）\n")
    if p["warnings"]:
        L.append("## warnings\n")
        for w in p["warnings"]:
            L.append(f"- {w}")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())
