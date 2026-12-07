
"""外部验证：15 个微环境签名 → MPR（GSE343205，NSCLC 新辅助免疫+化疗，bulk TPM）。

打分：每基因在队列内做 z-score（log2 TPM+1），签名为其基因 z 的均值（等价 ssGSEA 的简化版）。
先看单签名方向与 AUC（训练/验证/合并），再用训练集拟合 3 签名逻辑回归、在验证集上外部测试。
"""
import csv, gzip, json, math, sys
from collections import defaultdict
import numpy as np

BASE = "/work/data/raw/external/GSE343205"
SIGS = json.load(open("/work/code/scripts/pipeline/signatures.json", encoding="utf-8"))


def read_tsv(path):
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        rows = [r.rstrip("\n").split("\t") for r in fh]
    return rows


def auroc(y, s):
    from scipy.stats import rankdata
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return 0.5
    r = rankdata(s)
    return float((r[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def load_meta():
    rows = read_tsv(f"{BASE}/GSE343205_TNI_NSCLC_sample_metadata.tsv.gz")
    hdr = rows[0]
    recs = []
    for r in rows[1:]:
        if len(r) < len(hdr):
            continue
        recs.append(dict(zip(hdr, r)))
    return recs


def load_tpm(path):
    rows = read_tsv(path)
    hdr = rows[0]
    samples = hdr[1:]
    genes, mat = [], []
    for r in rows[1:]:
        if len(r) < 2:
            continue
        genes.append(r[0].strip().upper())
        mat.append([float(x) if x not in ("", "NA") else 0.0 for x in r[1:]])
    return genes, samples, np.array(mat, float)  # genes x samples


def scores(genes, samples, X):
    Z = np.log2(X + 1.0)
    mu = Z.mean(1, keepdims=True); sd = Z.std(1, keepdims=True); sd[sd == 0] = 1
    Z = (Z - mu) / sd
    g2i = {g: i for i, g in enumerate(genes)}
    out = {}
    for k, v in SIGS.items():
        ii = [g2i[g.upper()] for g in v if g.upper() in g2i]
        if len(ii) < 3:
            continue
        out[k] = Z[ii].mean(0)
    return out


def main():
    meta = load_meta()
    print("meta cols:", list(meta[0].keys()), "n:", len(meta))
    lab = {}
    for m in meta:
        sid = m.get("library_name") or m.get("sample_id") or list(m.values())[0]
        eff = (m.get("MPR") or "").strip()
        lab[sid] = 1 if eff in ("1", "MPR", "yes", "YES", "True") else 0
    print("labels:", sum(lab.values()), "/", len(lab))

    res = {"signatures": {}, "n": len(lab)}
    for split, fn in (("train", "GSE343205_TNI_NSCLC_Training68_TPM.tsv.gz"),
                      ("valid", "GSE343205_TNI_NSCLC_Validation61_TPM.tsv.gz")):
        genes, samples, X = load_tpm(f"{BASE}/{fn}")
        sc = scores(genes, samples, X)
        keep = [i for i, s in enumerate(samples) if s in lab]
        y = np.array([lab[samples[i]] for i in keep])
        print(split, "samples", len(samples), "with label", len(keep), "MPR", int(y.sum()))
        res[split] = {"n": len(keep), "mpr": int(y.sum()), "auc": {}}
        for k, v in sc.items():
            s = v[keep]
            res[split]["auc"][k] = auroc(y, s)
        print(" ", {k: round(v, 2) for k, v in sorted(res[split]["auc"].items(), key=lambda kv: -kv[1])})
    json.dump(res, open("/work/projects/zuominglei/reports/external_gse343205.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("wrote json")


if __name__ == "__main__":
    raise SystemExit(main())
