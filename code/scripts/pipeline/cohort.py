#!/usr/bin/env python
"""Cohort pipeline: build dataset -> generate -> features -> efficacy / fine-tune.

Subcommands
-----------
build     : pseudobulk .mtx (from qs_export.R) -> dataset .npz
gen       : drug-perturbation generations for pre-treatment pseudobulks
features  : parse generations with one or more decoders -> feature table
efficacy  : patient-grouped CV of efficacy classifiers on the feature table
finetune  : train a cohort-specific ExpressionDecoder on paired deltas

Everything is dataset-agnostic; paths come from CLI.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cellgemma_qa import output_qa  # noqa: E402
from cellgemma_qa.decoder import Decoder  # noqa: E402
from cellgemma_qa.prompt import build_drug_text, build_prompt, wrap_turns  # noqa: E402
from cellgemma_qa.replication.dataset import PerturbationDataset  # noqa: E402


# ---------------------------------------------------------------- helpers
def read_mtx(path):
    from scipy.io import mmread
    return mmread(path).tocsr()


def load_pseudobulk(out_dir):
    out = Path(out_dir)
    genes = [g.strip() for g in (out / "genes.txt").read_text().splitlines() if g.strip()]
    X = read_mtx(out / "pseudobulk_mean.mtx").T.tocsr()  # cells x genes
    import csv
    rows = []
    with open(out / "groups.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            r["n_cells"] = int(r["n_cells"])
            rows.append(r)
    return genes, X, rows


# ---------------------------------------------------------------- build
def cmd_build(args):
    genes, X, rows = load_pseudobulk(args.pseudobulk)
    labels = np.array([f"{r['patient']}|{r['group']}|{r['celltype']}" for r in rows], dtype=object)
    meta = {k: [str(r[k]) for r in rows] for k in ("patient", "group", "celltype")}
    meta["n_cells"] = [int(r["n_cells"]) for r in rows]
    Xd = np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)
    ds = PerturbationDataset(name=args.name, X=Xd, genes=genes, labels=labels,
                             control_label="__none__", meta=meta)
    ds.save(args.out)
    print(f"saved {args.out}: {X.shape[0]} conditions x {X.shape[1]} genes")


# ---------------------------------------------------------------- gen
def _drug_text(args):
    return build_drug_text(
        name=args.drug_name,
        smiles=args.drug_smiles or None,
        concentration=args.drug_concentration,
        description=args.drug_description,
        cell_name=args.cell_name,
        cell_line_description=args.cell_line_description,
    )


def cmd_gen(args):
    import torch
    from scripts.infer import load_model, generate_batch

    genes, X, rows = load_pseudobulk(args.pseudobulk)
    gene2i = {g.upper(): i for i, g in enumerate(genes)}
    wanted = [r for r in rows if r["group"] == args.group]
    if args.max_samples:
        wanted = wanted[: args.max_samples]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "prompts").mkdir(exist_ok=True)

    prior = None
    if args.prior_json:
        raw = json.loads(Path(args.prior_json).read_text())
        prior = {k.upper(): float(v) for k, v in raw.items()}

    prompts, keys = [], []
    for r in wanted:
        label = f"{r['patient']}|{r['group']}|{r['celltype']}"
        i = rows.index(r)
        expr = np.asarray(X[i].todense()).ravel().astype(np.float32)
        prior_vec = None
        if prior is not None:
            prior_vec = np.array([prior.get(g.upper(), 0.0) for g in genes], dtype=np.float32)
        p = build_prompt(_drug_text(args), genes, expr, prior_expr=prior_vec,
                         regime=args.regime, k_source=args.k_source)
        prompts.append(p)
        keys.append(label)
        (out / "prompts" / (label.replace("|", "__") + ".txt")).write_text(p)

    tok, model = load_model(args.model, args.device_map)
    gens = generate_batch(tok, model, prompts, n_samples=args.samples,
                          max_new_tokens=args.max_new_tokens, seed=args.seed,
                          batch_size=args.batch_size)
    n = args.samples
    for ki, k in enumerate(keys):
        for j in range(n):
            s = gens[ki * n + j]
            (out / f"gen_{k.replace('|', '__')}_s{j}.txt").write_text(s)
    (out / "keys.json").write_text(json.dumps(keys, ensure_ascii=False, indent=1))
    print(f"generated {len(keys)} x {args.samples} -> {out}")


# ---------------------------------------------------------------- features
def parse_gen(path):
    text = Path(path).read_text()
    items, _invalid = output_qa.parse_gene_list(text.replace("\n", " "))
    return items


def cmd_features(args):
    genes, X, rows = load_pseudobulk(args.pseudobulk)
    gene2i = {g.upper(): i for i, g in enumerate(genes)}
    row_by_label = {f"{r['patient']}|{r['group']}|{r['celltype']}": i for i, r in enumerate(rows)}
    gen_dir = Path(args.gen_dir)
    keys = json.loads((gen_dir / "keys.json").read_text())

    decoders = [d.strip() for d in args.decoders.split(",") if d.strip()]
    sig_path = Path(args.signatures) if args.signatures else Path(__file__).with_name("signatures.json")
    sigs = {}
    if sig_path.exists():
        raw = json.loads(sig_path.read_text())
        for name, sig_genes in raw.items():
            if name.startswith("_"):
                continue
            idx = [gene2i[g.upper()] for g in sig_genes if g.upper() in gene2i]
            if idx:
                sigs[name] = np.array(idx, dtype=int)
    recs = []
    for dec_name in decoders:
        dec = Decoder.from_dir(Path(args.decoder_root) / dec_name)
        prior_path = Path(args.decoder_root) / dec_name / "mean_delta_global.json"
        prior = {}
        if prior_path.exists():
            prior = {k.upper(): float(v) for k, v in json.loads(prior_path.read_text()).items()}
        for key in keys:
            i = row_by_label[key]
            x_base = np.asarray(X[i].todense()).ravel().astype(np.float32)
            prior_vec = np.array([prior.get(g.upper(), 0.0) for g in genes], dtype=np.float32)
            gen_files = sorted(gen_dir.glob(f"gen_{key.replace('|', '__')}_s*.txt"))
            lists = [parse_gen(p) for p in gen_files]
            deltas = []
            for items in lists:
                out = dec.reconstruct(items, gene2i, x_base, args.task_index,
                                      rank_scope="sign", sign_clamp=True)
                deltas.append(out["delta"])
            if not deltas:
                continue
            delta = np.mean(deltas, axis=0)
            listed = np.abs(delta) > 0
            recs.append(dict(
                key=key, patient=key.split("|")[0], celltype=key.split("|")[2],
                decoder=dec_name, task=args.task_index,
                n_listed=int(np.sum(listed)),
                pred_l2=float(np.linalg.norm(delta)),
                pred_mean_abs=float(np.mean(np.abs(delta))),
                pred_up=int(np.sum(delta > 0.1)), pred_down=int(np.sum(delta < -0.1)),
                prior_corr=float(np.corrcoef(delta, prior_vec)[0, 1]) if np.std(delta) > 0 and np.std(prior_vec) > 0 else 0.0,
                **{f"sig_{name}": float(np.mean(delta[idx])) for name, idx in sigs.items()},
                **{f"sigfrac_{name}": float(np.mean(delta[idx] > 0)) for name, idx in sigs.items()},
            ))
    import csv
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
        w.writeheader(); w.writerows(recs)
    print(f"features -> {out} ({len(recs)} rows)")


# ---------------------------------------------------------------- efficacy
def cmd_efficacy(args):
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    feat = pd.read_csv(args.features)
    lab = pd.read_csv(args.labels)
    lab = lab.rename(columns={args.patient_col: "patient", args.label_col: "y"})
    lab = lab.dropna(subset=["y"]).drop_duplicates("patient")
    df = feat.merge(lab[["patient", "y"]], on="patient", how="inner")
    if df.empty:
        raise SystemExit("no overlapping patients between features and labels")
    df["y"] = (df["y"].astype(str).str.lower().str.strip()
               .isin(["1", "true", "yes", "r", "responder", "有效", "cr", "pr",
                      "pcr", "mpr", "pathologic complete response"])).astype(int)
    print(f"patients: {df.patient.nunique()}, positive: {df.y.sum()}/{len(df)}")

    cols = [c for c in args.feature_cols.split(",") if c]
    X = df.pivot_table(index=["patient", "celltype"], columns="decoder", values=cols)
    X.columns = [f"{a}__{b}" for a, b in X.columns]
    X = X.reset_index()
    agg = X.groupby("patient").mean(numeric_only=True)
    y = df.groupby("patient")["y"].first()
    common = agg.index.intersection(y.index)
    Xm, ym = agg.loc[common].values, y.loc[common].values
    if len(set(ym)) < 2:
        raise SystemExit("labels are single-class; cannot fit a classifier")

    aucs = []
    n_splits = max(2, min(args.folds, len(ym), int(np.bincount(ym).min())))
    for seed in range(args.repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof = np.zeros(len(ym))
        for tr, te in cv.split(Xm, ym, groups=common):
            sc = StandardScaler().fit(Xm[tr])
            clf = LogisticRegression(C=args.C, max_iter=2000, class_weight="balanced")
            clf.fit(sc.transform(Xm[tr]), ym[tr])
            oof[te] = clf.predict_proba(sc.transform(Xm[te]))[:, 1]
        aucs.append(roc_auc_score(ym, oof))
    print(f"AUROC mean {np.mean(aucs):.3f} sd {np.std(aucs):.3f} (n={len(ym)} patients, "
          f"{Xm.shape[1]} features, {args.repeats} repeats)")
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(aucs=aucs, mean=float(np.mean(aucs)), n=int(len(ym)),
                                   n_features=int(Xm.shape[1])), indent=1))
    print("wrote", out)


# ---------------------------------------------------------------- finetune
def cmd_finetune(args):
    """Train a cohort decoder on paired deltas using generations as features."""
    # delegated to scripts/train_decoder.py for the actual optimisation step
    raise SystemExit("use scripts/train_decoder.py with the cohort .npz for now")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--pseudobulk", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--name", default="cohort")
    b.set_defaults(func=cmd_build)

    g = sub.add_parser("gen")
    g.add_argument("--pseudobulk", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--group", default="pre")
    g.add_argument("--max-samples", type=int, default=0)
    g.add_argument("--drug-name", default="chemotherapy + tislelizumab")
    g.add_argument("--drug-smiles", default="")
    g.add_argument("--drug-concentration", default="clinical standard dose")
    g.add_argument("--drug-description", default="platinum-based chemotherapy combined with anti-PD-1 (tislelizumab)")
    g.add_argument("--cell-name", default="patient tumor")
    g.add_argument("--cell-line-description", default="primary tumor sample from a patient treated with chemotherapy plus tislelizumab")
    g.add_argument("--regime", default="cellline")
    g.add_argument("--k-source", type=int, default=1000)
    g.add_argument("--prior-json", default="")
    g.add_argument("--model", default="/work/model/weights")
    g.add_argument("--device-map", default="auto")
    g.add_argument("--samples", type=int, default=3)
    g.add_argument("--max-new-tokens", type=int, default=2048)
    g.add_argument("--batch-size", type=int, default=2)
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(func=cmd_gen)

    f = sub.add_parser("features")
    f.add_argument("--pseudobulk", required=True)
    f.add_argument("--gen-dir", required=True)
    f.add_argument("--decoder-root", default="/work/model/decoders")
    f.add_argument("--decoders", default="tahoe,sciplex,l1000,dong,parse,tisch")
    f.add_argument("--task-index", type=int, default=7)
    f.add_argument("--signatures", default="", help="signature JSON (default: pipeline/signatures.json)")
    f.add_argument("--out", required=True)
    f.set_defaults(func=cmd_features)

    e = sub.add_parser("efficacy")
    e.add_argument("--features", required=True)
    e.add_argument("--labels", required=True)
    e.add_argument("--patient-col", default="patient")
    e.add_argument("--label-col", default="PEffect2")
    e.add_argument("--feature-cols", default="n_listed,pred_l2,pred_up,pred_down,prior_corr")
    e.add_argument("--folds", type=int, default=5)
    e.add_argument("--repeats", type=int, default=20)
    e.add_argument("--C", type=float, default=1.0)
    e.add_argument("--out", required=True)
    e.set_defaults(func=cmd_efficacy)

    t = sub.add_parser("finetune")
    t.set_defaults(func=cmd_finetune)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
