
"""第三方 NSCLC bulk 验证：零样本 CellGemma → 训练好的 decoder → 预测 T 细胞签名变化 → AUC(MPR)。

口径说明：外部 bulk TPM → CP10K 近似（TPM/100）→ log1p，与内部伪 bulk 同量级。
"""
import argparse, glob, gzip, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from cellgemma_qa import decoder as dec, prompt as P
from scripts import infer

BASE = "/work/data/raw/external/GSE343205"
SIGS = json.load(open("/work/code/scripts/pipeline/signatures.json", encoding="utf-8"))
IMM = ["ifng_18", "cytolytic", "exhaustion", "t_cell_inflamed"]
DRUG = "chemotherapy + tislelizumab"
CELL = ("NSCLC patient; pre-treatment tumor biopsy; bulk RNA-seq; "
        "standard clinical dose of platinum chemotherapy plus tislelizumab.")


def rows(p):
    with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
        return [r.rstrip("\n").split("\t") for r in fh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--decoder", default="model/decoders_local/zuominglei/cellline_ho")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    meta = rows(f"{BASE}/GSE343205_TNI_NSCLC_sample_metadata.tsv.gz")
    h = meta[0]; lab = {}
    for r in meta[1:]:
        try:
            lab[r[h.index("library_name")]] = int(r[h.index("MPR")])
        except Exception:
            pass

    samples, genes, mat = [], None, []
    for split, fn in (("train", "GSE343205_TNI_NSCLC_Training68_TPM.tsv.gz"),
                      ("valid", "GSE343205_TNI_NSCLC_Validation61_TPM.tsv.gz")):
        rr = rows(f"{BASE}/{fn}")
        genes = [x[0].upper() for x in rr[1:]]
        X = np.array([[float(v) if v not in ("", "NA") else 0.0 for v in x[1:]] for x in rr[1:]], float)
        names = rr[0][1:]
        X = np.log1p(X / 100.0)  # TPM → CP10K 近似 + log1p
        for j, s in enumerate(names):
            if s in lab: samples.append((s, split, X[:, j]))
    print("samples with labels:", len(samples))
    sel = samples[: args.n]
    genes_u = np.array(genes)
    gi = {g: i for i, g in enumerate(genes)}

    tok, model = infer.load_model("model/weights", "auto")
    deco = dec.Decoder.from_dir(args.decoder)
    prompts = []
    for s, split, vec in sel:
        txt = P.build_drug_text(DRUG, None, "clinical standard dose", None, "patient tumor", CELL)
        prompts.append(P.build_prompt(txt, list(genes), vec, prior_expr=None, regime="unconditioned", k_source=1000))
    outs = infer.generate_batch(tok, model, prompts, 1, 1024, 0, batch_size=min(4, len(prompts)))
    print("generated", len(outs))

    res = []
    for (s, split, vec), txt in zip(sel, outs):
        items = [(1 if t[0] == "+" else -1, t[1:].upper()) for t in txt.replace("\n", " ").split()
                 if t[:1] in "+-" and len(t) > 1 and t[1:].upper() in gi]
        if len(items) < 20: continue
        delta = deco.reconstruct(items, gi, x_base=vec, task_index=7, rank_scope="sign")["delta"]
        pred = vec + delta
        def sm(v, lst):
            idx = [gi[x.upper()] for x in lst if x.upper() in gi]
            return float(np.mean(v[idx])) if idx else float("nan")
        score = float(np.mean([sm(pred, SIGS[k]) - sm(vec, SIGS[k]) for k in IMM]))
        res.append({"sample": s, "split": split, "mpr": lab[s], "score": score, "n": len(items)})
    y = np.array([r["mpr"] for r in res]); sc = np.array([r["score"] for r in res])
    def auc(y, s):
        from scipy.stats import rankdata
        if y.sum() == 0 or (1 - y).sum() == 0: return float("nan")
        r = rankdata(s); pos = y == 1
        return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (1 - pos).sum()))
    out = {"n": len(res), "mpr": int(y.sum()), "auc": auc(y, sc),
           "note": "external bulk GSE343205; zero-shot list -> our celltype decoder -> predicted T-cell signature delta"}
    print(json.dumps(out, indent=1))
    json.dump({"summary": out, "rows": res}, open(os.path.join(args.out, "external_decoder_validate.json"), "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
