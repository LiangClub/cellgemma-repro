"""Single-pass (logit readout) perturbation ranking for CellGemma.

Two forward passes per prompt instead of a 400-800 entry generation (65 s):

    prompt + "+"  -> next-token distribution over gene tokens (up score)
    prompt + "-"  -> next-token distribution over gene tokens (down score)

signed score(gene) = logit(gene | "+") - logit(gene | "-"), rank top-k, hand to the
Stage-2 decoder with ``rank_scope="sign", sign_clamp=True``, and compare the decoded
delta with the measured pre/post delta on a DEG mask.

Inside the cellgemma container::

    python code/scripts/quick_rank.py --decoder model/decoders/tisch \
        --pb data/curated/zuominglei_pb --patients P12,P13,P16 \
        --out projects/zuominglei/quickrank_tisch
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.io import mmread

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cellgemma_qa import decoder as dec  # noqa: E402
from cellgemma_qa import prompt as P  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model/weights")
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--pb", default="data/curated/zuominglei_pb")
    ap.add_argument("--patients", default="")
    ap.add_argument("--top-k", type=int, default=500)
    ap.add_argument("--task-index", type=int, default=7)
    ap.add_argument("--max-conditions", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    genes = [ln.strip() for ln in open(os.path.join(args.pb, "genes.txt"), encoding="utf-8") if ln.strip()]
    groups = list(csv.DictReader(open(os.path.join(args.pb, "groups.csv"), encoding="utf-8")))
    mat = mmread(os.path.join(args.pb, "pseudobulk_mean.mtx")).toarray().T  # cond x gene
    pidx = {g: i for i, g in enumerate(genes)}
    deco = dec.Decoder.from_dir(args.decoder)
    prior_json = os.path.join(args.decoder, "mean_delta_global.json")
    prior = np.zeros(len(genes), dtype=np.float32)
    if os.path.exists(prior_json):
        pm = json.load(open(prior_json, encoding="utf-8"))
        prior = np.array([float(pm.get(g, 0.0)) for g in genes], dtype=np.float32)

    idx_of = {(r["patient"], r["group"], r["celltype"]): i for i, r in enumerate(groups)}
    conds = []
    for r in groups:
        if r["group"] != "Pre":
            continue
        if args.patients and r["patient"].upper() not in {p.strip().upper() for p in args.patients.split(",")}:
            continue
        if (r["patient"], "Post", r["celltype"]) not in idx_of:
            continue
        conds.append(r)
    if args.max_conditions:
        conds = conds[: args.max_conditions]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 device_map="auto", trust_remote_code=True).eval()

    gene_ids = {}
    for g in genes:
        ids = tok(g, add_special_tokens=False).input_ids
        if len(ids) == 1:
            gene_ids[g] = ids[0]
    print(f"[info] {len(gene_ids)}/{len(genes)} single-token genes; {len(conds)} conditions", flush=True)

    out_rows = []
    for k, r in enumerate(conds):
        pre = mat[idx_of[(r["patient"], "Pre", r["celltype"])]]
        post = mat[idx_of[(r["patient"], "Post", r["celltype"])]]
        x_pre = np.asarray(pre, dtype=np.float32)
        x_base = np.maximum(0.0, x_pre + prior)
        prompt = P.build_prompt(
            P.build_gene_text("Gene activation", "ACTB", ("ACTB functional ACTG1",),
                              "CRISPR activation", "K562", ""),
            genes, x_pre, prior, regime="global", k_source=1000)
        text = P.wrap_turns(prompt)
        scores = np.zeros(len(genes), dtype=np.float32)
        for sign_tok, sgn in (("+", 1.0), ("-", -1.0)):
            enc = tok(text + sign_tok, return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.no_grad():
                logits = model(**enc).logits[0, -1].float()
            for g, gid in gene_ids.items():
                scores[pidx[g]] += sgn * float(logits[gid])
        order = np.argsort(-scores)[: args.top_k]
        items = [(1 if scores[j] > 0 else -1, genes[j]) for j in order]
        res = deco.reconstruct(items, pidx, x_base=x_base, task_index=args.task_index,
                              rank_scope="sign", sign_clamp=True)
        true_delta = np.asarray(post, dtype=np.float32) - x_pre
        out_rows.append({"cond": f"{r['patient']}|{r['celltype']}",
                         "pred": np.asarray(res["delta"], dtype=np.float32),
                         "true": true_delta})
        print(f"[{k+1}/{len(conds)}] {r['patient']}|{r['celltype']} n={len(items)} "
              f"top={scores[order[0]]:.2f}", flush=True)

    preds = np.stack([o["pred"] for o in out_rows])
    trues = np.stack([o["true"] for o in out_rows])

    def deg_mask(td: np.ndarray) -> np.ndarray:
        z = np.abs(td)
        thr = np.quantile(z[z > 0], 0.95) if (z > 0).any() else 0.0
        return z >= max(thr, 0.05)

    def pearson(a: np.ndarray, b: np.ndarray) -> float:
        if a.std() < 1e-8 or b.std() < 1e-8:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    r_pred, r_prior, r_shuf = [], [], []
    rng = np.random.default_rng(0)
    for i, o in enumerate(out_rows):
        m = deg_mask(o["true"])
        if m.sum() < 20:
            continue
        r_pred.append(pearson(o["pred"][m], o["true"][m]))
        r_prior.append(pearson(prior[m], o["true"][m]))
        r_shuf.append(pearson(np.roll(o["pred"], rng.integers(1, len(genes)))[m], o["true"][m]))

    summary = {
        "decoder": args.decoder, "n_conditions": len(r_pred),
        "r_model": float(np.nanmean(r_pred)),
        "r_prior": float(np.nanmean(r_prior)),
        "r_shuffled": float(np.nanmean(r_shuf)),
        "conditions": [o["cond"] for o in out_rows],
    }
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(args.out, "vectors.npz"), pred=preds, true=trues,
                        conds=np.array([o["cond"] for o in out_rows], dtype=object))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
