#!/usr/bin/env python
"""A/B: legacy regimen text vs structured NCCN-style regimen (SMILES + doses)."""
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from cellgemma_qa import prompt as P
from scripts import infer

OLD = dict(
    name="chemotherapy + tislelizumab",
    smiles=None,
    conc="clinical standard dose",
    desc=None,
    cell="patient tissue",
    cld=("Patient-derived tumor tissue; pre-treatment single-cell RNA-seq; "
         "standard clinical dose of chemotherapy plus tislelizumab."),
)
NEW = dict(
    name="tislelizumab + pemetrexed + carboplatin",
    smiles=("pemetrexed: C1=CC(=CC=C1CCC2=CNC3=C2C(=O)NC(=N3)N)C(=O)N[C@@H](CCC(=O)O)C(=O)O; "
            "carboplatin: C1CC(C1)(C(=O)O)C(=O)O.[NH2-].[NH2-].[Pt+2]; "
            "tislelizumab: anti-PD-1 monoclonal antibody, no small-molecule SMILES"),
    conc=("tislelizumab 200 mg every 3 weeks; pemetrexed 500 mg/m2 every 3 weeks; "
          "carboplatin AUC 5 every 3 weeks; 2-4 cycles"),
    desc=("First-line platinum-based chemotherapy (pemetrexed plus carboplatin) combined with the "
          "anti-PD-1 monoclonal antibody tislelizumab, 2-4 cycles before surgery."),
    cell="patient tissue",
    cld=("Patient-derived tumor tissue; pre-treatment single-cell RNA-seq from a treatment-naive "
         "NSCLC patient; regimen as described above."),
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="datasets/atlas-zuominglei/pairs/cohort_hold15.npz")
    ap.add_argument("--prior-pairs", default="datasets/atlas-zuominglei/pairs/cohort_pairs.npz")
    ap.add_argument("--prior-exclude-patients", default="P12,P13,P16")
    ap.add_argument("--conds", default="P12__Bcell,P13__Myeloid,P16__Epithelial")
    ap.add_argument("--model", default="model/weights")
    ap.add_argument("--out", default="runs/ab_regimen")
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--min-new-tokens", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--k-source", type=int, default=1000)
    args = ap.parse_args()

    h = np.load(args.pairs, allow_pickle=True)
    genes = np.asarray(h["genes"]).astype(str)
    conds = np.asarray(h["conds"]).astype(str)
    pre = np.asarray(h["pre_pb"], dtype=np.float32)[:, 0, :]
    want = [c.strip() for c in args.conds.split(",") if c.strip()]
    idx = [int(np.where(conds == c)[0][0]) for c in want]

    pz = np.load(args.prior_pairs, allow_pickle=True)
    pcond = np.asarray(pz["conds"]).astype(str)
    excl = {p.strip() for p in args.prior_exclude_patients.split(",") if p.strip()}
    tr = np.array([p.split("__")[0] not in excl for p in pcond])
    d = np.asarray(pz["pert_pb"], dtype=np.float32)[:, 0, :] - np.asarray(pz["pre_pb"], dtype=np.float32)[:, 0, :]
    prior = d[tr].mean(0)
    print(f"[prior] {int(tr.sum())} train conditions, mean|d|={np.abs(prior).mean():.4f}", flush=True)

    tok, model = infer.load_model(args.model, "auto")
    os.makedirs(args.out, exist_ok=True)
    for tag, spec in (("old", OLD), ("new", NEW)):
        od = os.path.join(args.out, tag)
        os.makedirs(od, exist_ok=True)
        prompts = []
        for i in idx:
            txt = P.build_drug_text(spec["name"], spec["smiles"], spec["conc"], spec["desc"],
                                    spec["cell"], spec["cld"])
            prompts.append(P.build_prompt(txt, genes, pre[i], prior_expr=np.clip(pre[i] + prior, 0, None),
                                          regime="global", k_source=args.k_source))
        t0 = time.time()
        outs = infer.generate_batch(tok, model, prompts, 1, args.max_new_tokens,
                                    batch_size=args.batch, min_new_tokens=args.min_new_tokens, seed=0)
        dt = time.time() - t0
        for c, o in zip(want, outs):
            txt = o if isinstance(o, str) else o[0]
            with open(os.path.join(od, f"gen_{c}_s0.txt"), "w", encoding="utf-8") as f:
                f.write(txt)
            n = len([t for t in txt.replace("\n", " ").split() if t[:1] in "+-"])
            print(f"[{tag}] {c}: {n} entries, {len(txt)} chars, {dt/len(prompts):.1f}s/cond", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
