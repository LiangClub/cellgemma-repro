#!/usr/bin/env python
"""Score the regimen A/B: r on listed genes and vs residual, same decoder/prior."""
import argparse, glob, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from cellgemma_qa.decoder import Decoder
from cellgemma_qa.output_qa import parse_gene_list
from cellgemma_qa.metrics import pearson_delta


def parse(txt):
    items, _ = parse_gene_list(txt.replace("\n", " "))
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="datasets/atlas-zuominglei/pairs/cohort_hold15.npz")
    ap.add_argument("--prior-pairs", default="datasets/atlas-zuominglei/pairs/cohort_pairs.npz")
    ap.add_argument("--decoder", default="model/decoders_local/final_a_v2u1000")
    ap.add_argument("--root", default="runs/ab_regimen")
    ap.add_argument("--task-index", type=int, default=7)
    args = ap.parse_args()

    h = np.load(args.pairs, allow_pickle=True)
    genes = np.asarray(h["genes"]).astype(str)
    conds = np.asarray(h["conds"]).astype(str)
    pre = np.asarray(h["pre_pb"], dtype=np.float32)[:, 0, :]
    post = np.asarray(h["pert_pb"], dtype=np.float32)[:, 0, :]

    pz = np.load(args.prior_pairs, allow_pickle=True)
    pcond = np.asarray(pz["conds"]).astype(str)
    tr = np.array([p.split("__")[0] not in {"P12", "P13", "P16"} for p in pcond])
    d = np.asarray(pz["pert_pb"], dtype=np.float32)[:, 0, :] - np.asarray(pz["pre_pb"], dtype=np.float32)[:, 0, :]
    prior = d[tr].mean(0)

    dec = Decoder.from_dir(args.decoder)
    gidx = {g: i for i, g in enumerate(genes)}
    rows = []
    for tag in sorted(os.listdir(args.root)):
        dd = os.path.join(args.root, tag)
        if not os.path.isdir(dd):
            continue
        for f in sorted(glob.glob(os.path.join(dd, "gen_*_s0.txt"))):
            cond = os.path.basename(f)[4:-7]
            j = int(np.where(conds == cond)[0][0])
            items = parse(open(f, encoding="utf-8").read())
            if not items:
                continue
            xb = np.clip(pre[j] + prior, 0, None)
            res = dec.reconstruct(items, gidx, xb, task_index=args.task_index,
                                  rank_scope="sign", sign_clamp=True)
            delta = res["delta"]
            true = post[j] - pre[j]
            resid = true - prior
            sel = np.array([gidx.get(g, -1) for _, g in items])
            sel = sel[sel >= 0]
            rows.append(dict(tag=tag, cond=cond, n=len(items),
                             r_listed=pearson_delta(delta[sel], true[sel]),
                             r_resid=pearson_delta(delta[sel], resid[sel])))
    print(f"{'variant':6s} {'cond':18s} {'n':>5s} {'r_listed':>9s} {'r_resid':>8s}")
    for r in rows:
        print(f"{r['tag']:6s} {r['cond']:18s} {r['n']:5d} {r['r_listed']:9.4f} {r['r_resid']:8.4f}")
    for tag in sorted({r["tag"] for r in rows}):
        sub = [r for r in rows if r["tag"] == tag]
        print(f"[mean] {tag}: r_listed {np.mean([s['r_listed'] for s in sub]):+.4f} "
              f"r_resid {np.mean([s['r_resid'] for s in sub]):+.4f} (n={len(sub)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
