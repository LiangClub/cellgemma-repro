
"""先验 + alpha*残差 的混合扫描：找是否有任何 alpha 能超过先验（单药留出病人）。

用法：
  python code/scripts/eval_blend.py --pairs .../cohort_pairs_v2.npz --gen-dir .../gen_cellline_queue \
      --decoder model/decoders_local/zuominglei/cellline_ho --patients P12,P13,P16 --out .../blend.json
"""
import argparse, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--patients", default="P12,P13,P16")
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=500)
    ap.add_argument("--alphas", default="0,0.25,0.5,0.75,1,1.5,2,3,4")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    z = np.load(args.pairs, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    pre = np.asarray(z["pre_pb"], float).reshape(len(z["conds"]), -1)
    delta = np.asarray(z["pert_pb"], float).reshape(len(z["conds"]), -1) - pre
    conds = [str(c) for c in z["conds"]]
    hold = set(p.strip() for p in args.patients.split(",") if p.strip())
    dec = Decoder.from_dir(args.decoder)
    alphas = [float(a) for a in args.alphas.split(",")]

    rows = []
    for ci, cond in enumerate(conds):
        if cond.split("__")[0] not in hold:
            continue
        files = sorted(glob.glob(os.path.join(args.gen_dir, f"gen_{cond}_s*.txt")))
        items = []
        for f in files:
            got, _ = parse_gene_list(open(f, encoding="utf-8", errors="replace").read())
            items.extend(got)
        if not items:
            continue
        td = delta[ci]
        prior = (delta.sum(0) - td) / max(1, len(delta) - 1)
        xb = np.clip(pre[ci] + prior, 0, None)
        dhat = dec.reconstruct(items, g2i, xb, args.task_index, rank_scope="sign", sign_clamp=True)["delta"]
        mask = np.zeros(len(td), bool)
        mask[np.argsort(-np.abs(td))[: args.top_k]] = True
        row = {"cond": cond, "r_prior": pearson(prior[mask], td[mask]),
               "r_listed_prior": pearson(prior[td != 0], td[td != 0])}
        for a in alphas:
            pred = prior + a * dhat
            row[f"r_a{a:g}"] = pearson(pred[mask], td[mask])
            row[f"rs_a{a:g}"] = pearson(pred[td != 0], td[td != 0])
        rows.append(row)

    keys = [k for k in rows[0] if k.startswith(("r_", "rs_"))]
    out = {"n": len(rows), "mean": {k: float(np.nanmean([r[k] for r in rows])) for k in keys},
           "per_condition": rows}
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"n={out['n']} " + " ".join(f"{k}={v:.4f}" for k, v in out["mean"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
