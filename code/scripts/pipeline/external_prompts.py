"""外部队列 → prompt 输入（CPU，无 GPU 依赖）。

把 GSE343205（NSCLC 新辅助化疗+免疫，bulk TPM，129 例）与 GSE207422（bulk
log2TPM，24 例）转成 Stage-1 的 prompt 输入，并输出解码用的基线矩阵：

    TPM → CP10K 近似（TPM/100）→ log1p → 限定到模型基因空间 → top-1000

口径要点（与内部微伪 bulk 流水线对齐的地方和不对齐的地方都写死）：

* **基因空间**：默认用 ``data/samples/k562_vocab_tokens.txt`` 的 18,238 个 symbol
  （= ``model/weights/controls_sample.json`` 的 k562 基因集，顺序不同）。这样 Source
  里每个名字都能编成单 token；内部流水线用的是 cohort npz 的 36,129 空间，top-1000 里
  只有 878 个在词表内（12.2% 会被 tokenizer 拆成碎片）。用 ``--gene-space npz`` 可以
  复刻内部口径做敏感性。
* **CP10K**：TPM 的列和实测 ≈ 1e6，所以 TPM/100 就是全转录组尺度的 CP10K；另外也报
  「限定到基因空间后重新归一到 1e4」的口径（``--norm renormalize``）的差异。
* **log1p 严格单调** ⇒ top-1000 的选择与是否 log1p 无关；log1p 只影响数值（影响
  decoder 的 x_base 量级，见 docs/96a 第 5 节）。
* **prompt**：``build_drug_text(DRUG, None, "clinical standard dose", None,
  "NSCLC tumor", DESC)`` + ``build_prompt(..., prior_expr=Delta-bar_global,
  regime="global", k_source=1000)``。与内部只有 Cell name / 描述不同（内部是
  ``patient tissue`` + 单细胞描述），因为外部是 bulk、没有细胞类型。
  ``--regime unconditioned`` 保留旧行为（无先验块），仅作敏感性分析用。

输出（默认 ``reports/external_prompts/<cohort>/``）：

    prompts.jsonl   每样本一行：标签 + 覆盖率 + 完整 prompt + Source 基因
    baseline.npz    X（n×G，log1p CP10K）、genes、samples、y、以及标签数组
    stats.json      队列级统计（覆盖率、分布、top-1000 重叠、与内部的 Jaccard）

用法（容器内，cwd=/work）::

    python code/scripts/pipeline/external_prompts.py --cohort gse343205
    python code/scripts/pipeline/external_prompts.py --cohort gse207422 --limit 4
    python code/scripts/pipeline/external_prompts.py --cohort gse207422-scrna --inventory
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from cellgemma_qa import prompt as P  # noqa: E402

EXT = "datasets/external"
VOCAB = "data/samples/k562_vocab_tokens.txt"
NPZ = "datasets/atlas-zuominglei/pairs/cohort_hold15.npz"
OUTROOT = "reports/external_prompts"

DRUG = "chemotherapy + tislelizumab"
CELL_NAME = "NSCLC tumor"
CELL_DESC = ("NSCLC patient; pre-treatment tumor biopsy; bulk RNA-seq; standard "
             "clinical dose of platinum chemotherapy plus tislelizumab.")
# 内部（gen_pairs_bulk.py）用的对照描述，仅用于文档对比
INTERNAL_CELL = ("patient tissue", "Patient-derived tumor tissue; pre-treatment single-cell "
                                    "RNA-seq; standard clinical dose of chemotherapy plus tislelizumab.")


# ---------------------------------------------------------------- io helpers
def opengz(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def tsv(path: str) -> list[list[str]]:
    with opengz(path) as fh:
        return [ln.rstrip("\n").split("\t") for ln in fh]


def one(pattern: str) -> str:
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"没找到 {pattern}")
    return hits[0]


def read_space(kind: str) -> list[str]:
    if kind == "vocab":
        genes = [ln.strip() for ln in open(VOCAB, encoding="utf-8", errors="replace")
                 if ln.strip()]
        genes = [g.upper() for g in genes]
        if len(set(genes)) != len(genes):
            raise ValueError(f"{VOCAB} 有重复 symbol")
        return genes
    z = np.load(NPZ, allow_pickle=True)
    return [str(g).upper() for g in z["genes"]]


# ---------------------------------------------------------------- cohort load
def load_gse343205() -> tuple[list[dict], np.ndarray, list[str]]:
    """返回 (样本列表, 原始矩阵 samples×genes_raw, 原始基因名)。"""
    base = os.path.join(EXT, "GSE343205")
    meta_path = one(os.path.join(base, "*sample_metadata*"))
    rows = tsv(meta_path)
    head = rows[0]
    meta = {r[head.index("library_name")]: dict(zip(head, r)) for r in rows[1:] if r and r[0]}

    mats, genes = [], None
    for fn in sorted(glob.glob(os.path.join(base, "*TPM*"))):
        rr = tsv(fn)
        g = [x[0].strip() for x in rr[1:]]
        names = rr[0][1:]
        X = np.array([[float(v) if v not in ("", "NA", "na") else 0.0 for v in x[1:]]
                      for x in rr[1:]], dtype=np.float64)
        # 两份矩阵基因顺序不同（集合相同），按并集顺序对齐
        if genes is None:
            genes = g
            mats.append((names, X, "Training68" if "Training" in fn else "Validation61"))
            continue
        pos = {x: i for i, x in enumerate(genes)}
        new = [x for x in g if x not in pos]
        widened = np.zeros((len(genes) + len(new), X.shape[1]), dtype=np.float64)
        for j, x in enumerate(g):
            widened[pos[x] if x in pos else len(genes) + new.index(x)] = X[j]
        genes = genes + new
        mats.append((names, widened, "Training68" if "Training" in fn else "Validation61"))
    names = [n for names_, _, _ in mats for n in names_]
    X = np.hstack([X_ for _, X_, _ in mats]).T  # samples × genes
    split = {n: s for names_, _, s in mats for n in names_}

    samples = []
    for s in names:
        m = meta.get(s, {})
        resp = (m.get("pathological_response") or "").strip()
        mpr = m.get("MPR", "")
        if mpr in ("0", "1"):
            y = int(mpr)
        elif resp.lower() in ("mpr", "pcr", "pathologic complete response"):
            y = 1
        elif resp:
            y = 0
        else:
            y = -1
        samples.append({
            "sample": s, "cohort": "GSE343205", "split": split[s], "y": y,
            "mpr_raw": mpr, "pathologic_response": resp,
            "histology": (m.get("histology") or "").strip(),
            "regimen": (m.get("neoadjuvant_regimen") or "").strip(),
            "tissue": (m.get("tissue") or "").strip(),
            "tni_group": (m.get("TNI_group") or "").strip(),
            "mapping_rate": m.get("unique_mapping_rate_percent", ""),
        })
    return samples, X, genes


def load_gse207422() -> tuple[list[dict], np.ndarray, list[str]]:
    base = os.path.join(EXT, "GSE207422")
    path = one(os.path.join(base, "*bulk*log2TPM*"))
    rr = tsv(path)
    head = rr[0]
    genes = [x[0].strip() for x in rr[1:]]
    names = head[1:]
    X = np.array([[float(v) if v not in ("", "NA", "na") else 0.0 for v in x[1:]]
                  for x in rr[1:]], dtype=np.float64).T  # samples × genes
    X = np.power(2.0, X) - 1.0  # log2TPM → TPM

    meta = {}
    for p in sorted(glob.glob(os.path.join(base, "*.xlsx"))):
        try:
            import openpyxl
            wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
            ws = wb[wb.sheetnames[0]]
            rows = [list(r) for r in ws.iter_rows(values_only=True)]
            wb.close()
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 读 {p} 失败: {exc}")
            continue
        h = [str(c).strip() if c is not None else "" for c in rows[0]]
        if "Sample" not in h:
            continue
        for r in rows[1:]:
            if not r or r[0] is None:
                continue
            d = {h[i]: (r[i] if i < len(r) else None) for i in range(len(h))}
            meta[str(r[0]).strip()] = d

    samples = []
    for s in names:
        m = meta.get(s, {})
        resp = str(m.get("Pathologic Response") or "").strip()
        low = resp.lower()
        pcr = bool("pcr" in low)
        is_nmpr = low.startswith("nmpr")
        is_mpr_any = low.startswith("mpr")  # "MPR" or "MPR (pCR)"
        # clinical = MPR ∪ pCR (pCR ⊂ MPR in the neoadjuvant setting, the main口径);
        # strict = the literal "MPR" string only, pCR counted as non-MPR (sensitivity口径).
        # Never emit -1 for a known-but-different label: -1 is reserved for "no annotation".
        y_strict = 1 if (is_mpr_any and not pcr) else (0 if (is_nmpr or (is_mpr_any and pcr)) else -1)
        y_clin = 1 if is_mpr_any else (0 if is_nmpr else -1)
        samples.append({
            "sample": s, "cohort": "GSE207422", "split": "bulk",
            "y": y_clin, "y_strict": y_strict, "pcr": int(pcr),
            "pathologic_response": resp,
            "resource": str(m.get("Resource") or "").strip(),
            "histology": str(m.get("Pathology") or "").strip(),
            "regimen": ("%s + %s" % (m.get("PD1 Antibody") or "", m.get("Chemotherapy") or "")).strip(" +"),
            "patient": str(m.get("Patient") or "").strip(),
            "tissue": "pretreatment biopsy",
            "tni_group": "", "mapping_rate": "",
        })
    return samples, X, genes


def inventory_gse207422_scrna() -> dict:
    """GSE207422 scRNA：只做可用性盘点（治疗前 + 有 MPR 标签）。"""
    base = os.path.join(EXT, "GSE207422")
    out: dict = {}
    xls = sorted(glob.glob(os.path.join(base, "**", "*metadata*.xlsx"), recursive=True))
    xls = [p for p in xls if "bulk" not in os.path.basename(p).lower()]
    for p in xls:
        import openpyxl
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        ws = wb[wb.sheetnames[0]]
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        wb.close()
        h = [str(c).strip() if c is not None else "" for c in rows[0]]
        recs = []
        for r in rows[1:]:
            if not r or r[0] is None:
                continue
            recs.append({h[i]: (r[i] if i < len(r) else None) for i in range(len(h))})
        res_col = next((c for c in h if c.lower() in ("resource", "treatment")), None)
        lab_col = next((c for c in h if "response" in c.lower()), None)
        pre, post = [], []
        for d in recs:
            res = str(d.get(res_col) or "")
            is_pre = "pre" in res.lower()
            (pre if is_pre else post).append(d)
        pre_lab = [d for d in pre
                   if str(d.get(lab_col) or "").strip()
                   and str(d.get(lab_col) or "").strip().upper() not in ("NE", "NA", "NAN", "NONE")]
        out[os.path.basename(p)] = {
            "n_rows": len(recs), "columns": h,
            "resource_counts": _counts([str(d.get(res_col) or "") for d in recs]),
            "n_pre": len(pre), "n_post": len(post), "n_pre_labeled": len(pre_lab),
            "pre_labeled": [{"sample": d.get(h[0]), "label": d.get(lab_col),
                             "patient": d.get("Patient")} for d in pre_lab],
            "label_counts_all": _counts([str(d.get(lab_col) or "") for d in recs]),
        }
    # 矩阵规模（UNI 矩阵是 184MB gz，只数行与列）
    mat = sorted(glob.glob(os.path.join(base, "**", "*UMI*matrix*"), recursive=True))
    for p in mat:
        n_row, n_col, head = 0, 0, []
        with opengz(p) as fh:
            for i, ln in enumerate(fh):
                n_row += 1
                if i == 0:
                    n_col = ln.count("\t")
                    head = ln.rstrip("\n").split("\t")[:6]
        out.setdefault("matrix", {})[os.path.basename(p)] = {
            "rows": n_row, "header_cols": n_col, "header_head": head,
            "size_mb": round(os.path.getsize(p) / 1e6, 1)}
    return out


def _counts(xs: list[str]) -> dict:
    d: dict[str, int] = {}
    for x in xs:
        d[x] = d.get(x, 0) + 1
    return dict(sorted(d.items(), key=lambda kv: -kv[1]))


# ---------------------------------------------------------------- transform
def to_cp10k(X_raw: np.ndarray) -> tuple[np.ndarray, dict]:
    """TPM → CP10K（TPM/100）→ log1p，并记录尺度诊断。"""
    tot = X_raw.sum(1)
    frac = tot / 1e4  # 相对 1e4 的倍率
    x = np.log1p(np.maximum(X_raw, 0.0) / 100.0)
    info = {
        "colsum_min": float(tot.min()), "colsum_med": float(np.median(tot)),
        "colsum_max": float(tot.max()),
        "frac_of_1e4_min": float(frac.min()), "frac_of_1e4_med": float(np.median(frac)),
        "frac_of_1e4_max": float(frac.max()),
        "zero_frac": float((X_raw <= 0).mean()),
        "max_log1p": float(x.max()),
    }
    return x, info


def build(space: list[str], genes_raw: list[str], X_tpm: np.ndarray):
    """把原始矩阵投到基因空间，返回 (X_space_tpm, 覆盖率信息)。"""
    g2i = {g: i for i, g in enumerate(space)}
    dup = {}
    for j, g in enumerate(genes_raw):
        gu = g.upper()
        if gu in g2i:
            dup.setdefault(g2i[gu], []).append(j)
    cols = sorted(dup)
    X = np.zeros((X_tpm.shape[0], len(space)), dtype=np.float64)
    for ci in cols:
        X[:, ci] = X_tpm[:, dup[ci]].sum(1)
    info = {
        "n_genes_cohort": len(genes_raw), "n_genes_unique": len({g.upper() for g in genes_raw}),
        "n_genes_in_space": len(cols),
        "pct_of_cohort": 100.0 * len(cols) / max(1, len(genes_raw)),
        "pct_of_space": 100.0 * len(cols) / len(space),
        "n_space_missing": len(space) - len(cols),
        "n_dup_symbols": int(sum(1 for v in dup.values() if len(v) > 1)),
        "space_missing_examples": [space[i] for i in range(len(space)) if i not in dup][:10],
    }
    return X, info


def topk(vec: np.ndarray, k: int) -> list[int]:
    """降序取前 k 个 value>0 的列（ties 按列号，稳定）。"""
    idx = np.flatnonzero(vec > 0)
    if idx.size <= k:
        return list(idx[np.argsort(-vec[idx], kind="stable")])
    part = idx[np.argsort(-vec[idx], kind="stable")[:k]]
    return list(part)


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b)) if (a or b) else float("nan")


# ---------------------------------------------------------------- main
SPACE: list[str] = []
GINDEX: dict[str, int] = {}


def main() -> int:
    global SPACE, GINDEX
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default="gse343205",
                    choices=("gse343205", "gse207422", "gse207422-scrna"))
    ap.add_argument("--gene-space", default="vocab", choices=("vocab", "npz"))
    ap.add_argument("--norm", default="cp10k", choices=("cp10k", "renormalize"),
                    help="cp10k=TPM/100；renormalize=限定空间后归一到 1e4")
    ap.add_argument("--k-source", type=int, default=1000)
    ap.add_argument("--regime", default="global",
                    choices=("global", "cellline", "perturbation", "unconditioned"),
                    help="与内部 Stage-1 一致：默认 global（Mean Global prediction 先验块）")
    ap.add_argument("--prior-npz",
                    default="datasets/atlas-zuominglei/pairs/cohort_pairs.npz",
                    help="Delta-bar 的来源；与 gen_pairs_bulk.py --prior-npz 同义")
    ap.add_argument("--prior-exclude-patients", default="P12,P13,P16",
                    help="与内部生成一致：67 个训练条件 = 全部条件减去留出病人")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--compare-internal", action="store_true",
                    help="与内部 15 个留出条件的 top-1000 列表比 Jaccard（域偏移）")
    ap.add_argument("--inventory", action="store_true", help="只盘点不建 prompt")
    args = ap.parse_args()

    if args.cohort == "gse207422-scrna":
        inv = inventory_gse207422_scrna()
        print(json.dumps(inv, indent=1, ensure_ascii=False))
        out = args.out_dir or os.path.join(OUTROOT, "gse207422-scrna")
        os.makedirs(out, exist_ok=True)
        json.dump(inv, open(os.path.join(out, "inventory.json"), "w", encoding="utf-8"),
                  indent=1, ensure_ascii=False)
        return 0

    SPACE = read_space(args.gene_space)
    GINDEX = {g: i for i, g in enumerate(SPACE)}
    print(f"[space] {args.gene_space}: {len(SPACE)} genes", flush=True)

    if args.cohort == "gse343205":
        samples, X_tpm, genes_raw = load_gse343205()
    else:
        samples, X_tpm, genes_raw = load_gse207422()
    print(f"[cohort] {args.cohort}: {len(samples)} samples × {len(genes_raw)} genes", flush=True)

    Xs, cov = build(SPACE, genes_raw, X_tpm)
    if args.norm == "renormalize":
        s = Xs.sum(1, keepdims=True)
        Xs = Xs / np.maximum(s, 1e-9) * 1e4
        X_tpm_eff = Xs
        X = np.log1p(Xs)
        norm_info = {"norm": "renormalize", "colsum_med": float(np.median(Xs.sum(1)))}
    else:
        X_tpm_eff = Xs
        X = np.log1p(np.maximum(Xs, 0.0) / 100.0)
        norm_info = {"norm": "cp10k", "colsum_med": float(np.median(Xs.sum(1)))}
    cov.update(norm_info)
    cov["zero_frac_in_space"] = float((X <= 0).mean())
    cov["log1p_mean"] = float(X.mean())
    cov["log1p_p99"] = float(np.percentile(X, 99))
    cov["frac_mass_in_space"] = float(np.median(X_tpm_eff.sum(1) /
                                                np.maximum(X_tpm.sum(1), 1e-9)))

    sel = range(len(samples)) if not args.limit else range(min(args.limit, len(samples)))

    drug = P.build_drug_text(DRUG, None, "clinical standard dose", None, CELL_NAME, CELL_DESC)

    # ---- Mean Global prediction prior (lead decision, 2026-12-08 17:0x):
    # the external lists must be generated under the *same* Stage-1 regime as the
    # internal ones, i.e. regime="global" with the dataset-wide mean shift Delta-bar
    # as the prior block.  External patients are not part of the internal cohorts,
    # so there is nothing to exclude: use the internal 67 training conditions
    # (all of cohort_pairs.npz minus P12/P13/P16) exactly as gen_pairs_bulk.py does.
    prior, prior_meta = None, {"regime": args.regime, "prior": None}
    if args.regime != "unconditioned":
        if not os.path.exists(args.prior_npz):
            raise SystemExit(f"regime={args.regime} 需要 --prior-npz，但 {args.prior_npz} 不存在")
        pz = np.load(args.prior_npz, allow_pickle=True)
        pgenes = [str(g) for g in pz["genes"]]
        pconds = [str(c) for c in pz["conds"]]
        excl = {p.strip() for p in args.prior_exclude_patients.split(",") if p.strip()}
        selc = [i for i, c in enumerate(pconds) if c.split("__")[0] not in excl]
        d = (np.asarray(pz["pert_pb"], float)[selc].mean(1)
             - np.asarray(pz["pre_pb"], float)[selc].mean(1))
        dbar = d.mean(0)                     # (n_npz_genes,) mean shift over conditions
        pg = {g: i for i, g in enumerate(pgenes)}
        pg_up = {g.upper(): i for i, g in enumerate(pgenes)}
        prior = np.zeros(len(SPACE), np.float32)
        n_map = 0
        for j, g in enumerate(SPACE):
            i = pg.get(g, pg_up.get(g.upper()))
            if i is not None:
                prior[j] = dbar[i]
                n_map += 1
        prior_meta = {"regime": args.regime, "prior": args.prior_npz,
                      "n_conditions": len(selc), "excluded_patients": sorted(excl),
                      "n_genes_mapped": n_map, "n_genes_space": len(SPACE),
                      "mean_abs_dbar": float(np.abs(prior).mean()),
                      "n_positive": int((prior > 0).sum()),
                      "definition": "mean over training conditions of pert_pb - pre_pb"}
        print(f"[prior] regime={args.regime} conds={len(selc)} mapped={n_map}/{len(SPACE)} "
              f"mean|d|={prior_meta['mean_abs_dbar']:.4f}", flush=True)

    recs, src_sets, prompt_lens = [], [], []
    for i in sel:
        vec = X[i]
        idx = topk(vec, args.k_source)
        genes_src = [SPACE[j] for j in idx]
        prompt = P.build_prompt(drug, SPACE, vec, prior_expr=prior,
                                regime=args.regime, k_source=args.k_source)
        s = dict(samples[i])
        s.update({
            "regime": args.regime,
            "n_space_genes_measured": int((vec > 0).sum()),
            "n_source": len(genes_src),
            "source_head": genes_src[:12],
            "source_genes": genes_src,
            "prompt_len": len(prompt),
            "prompt_sha1": hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16],
            "prompt": prompt,
        })
        recs.append(s)
        src_sets.append(set(genes_src))
        prompt_lens.append(len(prompt))

    y = np.array([s["y"] for s in samples], dtype=np.int16)
    stats = {
        "cohort": args.cohort, "gene_space": args.gene_space, "space_size": len(SPACE),
        "n_samples_built": len(recs), "n_samples_total": len(samples),
        "coverage": cov,
        "regime": args.regime,
        "prior": prior_meta,
        "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()), "n_unknown": int((y == -1).sum()),
        "prompt_len_med": int(np.median(prompt_lens)) if prompt_lens else 0,
        "n_source_med": int(np.median([len(s) for s in src_sets])) if src_sets else 0,
        "n_distinct_source_genes": len(set().union(*src_sets)) if src_sets else 0,
        "drugext": {"drug_name": DRUG, "concentration": "clinical standard dose",
                    "cell_name": CELL_NAME, "cell_line_description": CELL_DESC,
                    "internal_cell_name": INTERNAL_CELL[0],
                    "internal_description": INTERNAL_CELL[1],
                    "drug_text": drug},
    }
    if len(src_sets) > 1:
        m = min(40, len(src_sets))
        jac = [jaccard(src_sets[a], src_sets[b]) for a in range(m) for b in range(a + 1, m)]
        stats["topk_jaccard_mean"] = float(np.mean(jac))
        stats["topk_jaccard_min"] = float(np.min(jac))
        stats["topk_jaccard_max"] = float(np.max(jac))
    # 标签分组的 top-1000 频率（哪些基因几乎人人都有）
    freq: dict[str, int] = {}
    for st in src_sets:
        for g in st:
            freq[g] = freq.get(g, 0) + 1
    stats["source_freq_top20"] = sorted(freq.items(), key=lambda kv: -kv[1])[:20]
    stats["source_freq_n50pct"] = sum(1 for v in freq.values() if v >= 0.5 * len(src_sets))

    if args.compare_internal and os.path.exists(NPZ):
        z = np.load(NPZ, allow_pickle=True)
        igenes = [str(g).upper() for g in z["genes"]]
        ipre = np.asarray(z["pre_pb"], float)[:, 0, :]
        isets = [set(igenes[j] for j in topk(ipre[k], args.k_source)) for k in range(ipre.shape[0])]
        jac = [jaccard(a, b) for a in src_sets for b in isets]
        stats["internal_compare"] = {
            "npz": NPZ, "n_internal_conds": len(isets),
            "jaccard_mean": float(np.mean(jac)), "jaccard_med": float(np.median(jac)),
            "n_shared_genes_mean": float(np.mean([len(a & b) for a in src_sets for b in isets])),
            "internal_source_in_vocab_frac": (
                float(np.mean([[1.0 if g in GINDEX else 0.0 for g in s] for s in isets])))}
    if args.inventory:
        print(json.dumps(stats, indent=1, ensure_ascii=False)[:3000])
        return 0

    out = args.out_dir or os.path.join(OUTROOT, args.cohort)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "prompts.jsonl"), "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.savez_compressed(
        os.path.join(out, "baseline.npz"),
        X=X.astype(np.float32), genes=np.array(SPACE), samples=np.array([s["sample"] for s in samples]),
        y=y, prompt_sha1=np.array([r["prompt_sha1"] for r in recs]),
        n_pos=np.int32(stats["n_pos"]))
    json.dump(stats, open(os.path.join(out, "stats.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in stats.items() if k != "coverage"}, indent=1,
                     ensure_ascii=False)[:2000])
    print("[coverage]", json.dumps(cov, ensure_ascii=False))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
