#!/usr/bin/env python
"""TF-Sapiens embedding + patient-level MPR classification probe.

Only uses Pre single cells + efficacy labels. TF weights frozen.
Strict LOOCV by patient; no cell-level leakage.
"""
import argparse, json, os, sys
import numpy as np
import anndata as ad
from omegaconf import OmegaConf
from transcriptformer.model.inference import run_inference
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


def loocv_auc(X, y, seed=0, ncomp=10):
    """Strict LOOCV: scaler + PCA + logreg all fit inside each training fold."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    preds = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[i:i + 1])
        k = min(ncomp, Xtr.shape[0] - 1, Xtr.shape[1])
        pca = PCA(n_components=k, random_state=seed).fit(Xtr)
        clf = LogisticRegression(C=1.0, class_weight="balanced",
                                 max_iter=2000, random_state=seed)
        clf.fit(pca.transform(Xtr), y[tr])
        preds[i] = clf.predict_proba(pca.transform(Xte))[0, 1]
    return float(roc_auc_score(y, preds)), preds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", default="/work/tf_pre_16.h5ad")
    ap.add_argument("--ckpt", default="/work/tf_ckpt/tf_sapiens")
    ap.add_argument("--conf", default=None)
    ap.add_argument("--out", default="/work/tf_efficacy.json")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--ncomp", type=int, default=10)
    ap.add_argument("--n-shuffle", type=int, default=20)
    args = ap.parse_args()

    import transcriptformer
    pkgdir = os.path.dirname(transcriptformer.__file__)
    conf_path = args.conf or os.path.join(pkgdir, "cli", "conf", "inference_config.yaml")
    cfg = OmegaConf.load(conf_path)
    with open(os.path.join(args.ckpt, "config.json"), encoding="utf-8") as f:
        model_cfg = OmegaConf.create(json.load(f))
    cfg = OmegaConf.merge(model_cfg, cfg)
    cfg.model.inference_config.load_checkpoint = os.path.join(args.ckpt, "model_weights.pt")
    cfg.model.data_config.aux_vocab_path = os.path.join(args.ckpt, "vocabs")
    cfg.model.data_config.esm2_mappings_path = os.path.join(args.ckpt, "vocabs")
    cfg.model.inference_config.emb_type = "cell"
    cfg.model.inference_config.batch_size = args.batch_size
    cfg.model.inference_config.precision = "16-mixed"

    print(f"[load] {args.h5ad}", flush=True)
    adata = ad.read_h5ad(args.h5ad)
    print(f"[data] shape={adata.shape} obs={list(adata.obs.columns)} "
          f"var={list(adata.var.columns)}", flush=True)

    print("[infer] running TF-Sapiens...", flush=True)
    out = run_inference(cfg, data_files=[adata])
    E = np.asarray(out.obsm["embeddings"], dtype=np.float32)
    obs = out.obs.copy()
    print(f"[emb] {E.shape} obs={list(obs.columns)}", flush=True)

    pat_col = "patient" if "patient" in obs else "P_ID"
    lab_col = "label" if "label" in obs else "PEffect2"
    lab_num = {"MPR": 1, "pCR": 1, "non-MPR": 0, 1: 1, 0: 0}
    obs["_lab"] = obs[lab_col].map(lambda v: lab_num.get(v, int(v) if isinstance(v, (int, np.integer)) else -1))
    ok = obs["_lab"].isin([0, 1]).values
    E, obs = E[ok], obs[ok]
    print(f"[filter] {ok.sum()}/{len(ok)} cells kept", flush=True)

    patients = sorted(obs[pat_col].astype(str).unique())
    y = np.array([int(obs.loc[obs[pat_col].astype(str) == p, "_lab"].iloc[0]) for p in patients])
    print(f"[cohort] n={len(patients)} MPR={int(y.sum())} nonMPR={int((1-y).sum())}", flush=True)

    # Scheme A: mean over all pre cells per patient
    XA = np.vstack([E[(obs[pat_col].astype(str) == p).values].mean(0) for p in patients])
    auc_a, _ = loocv_auc(XA, y, ncomp=args.ncomp)

    # Scheme B: cell-type-specific means, concatenated
    ctypes = sorted(obs["celltype"].astype(str).unique()) if "celltype" in obs else []
    if ctypes:
        XB = np.vstack([
            np.concatenate([
                E[((obs[pat_col].astype(str) == p) & (obs["celltype"].astype(str) == c)).values].mean(0)
                if np.any((obs[pat_col].astype(str) == p) & (obs["celltype"].astype(str) == c)).values
                else np.zeros(E.shape[1], dtype=np.float32)
                for c in ctypes])
            for p in patients])
        auc_b, _ = loocv_auc(XB, y, ncomp=args.ncomp)
    else:
        auc_b, XB = None, None

    # Cell-type proportion baseline (no TF)
    if ctypes:
        P = np.vstack([
            np.array([np.mean((obs["celltype"].astype(str) == c).values &
                              (obs[pat_col].astype(str) == p).values) for c in ctypes])
            for p in patients])
        prop_preds = np.vstack([P[:, i] for i in range(len(ctypes))]).T
        auc_prop, _ = loocv_auc(prop_preds, y, ncomp=min(3, len(ctypes)))
    else:
        auc_prop = None

    # Shuffle-label negative control on scheme A
    rng = np.random.default_rng(0)
    sh = []
    for _ in range(args.n_shuffle):
        ys = rng.permutation(y)
        a, _ = loocv_auc(XA, ys, ncomp=args.ncomp)
        sh.append(a)

    result = dict(
        scheme_A_allcells_auc=auc_a,
        scheme_B_celltype_auc=auc_b,
        celltype_proportion_auc=auc_prop,
        shuffle_mean=float(np.mean(sh)),
        shuffle_sd=float(np.std(sh)),
        shuffle_max=float(np.max(sh)),
        n_patients=len(patients),
        n_cells=int(ok.sum()),
        n_celltypes=len(ctypes),
        signature_baseline_auc=0.6041666666666666,
        emb_dim=int(E.shape[1]),
        patients=patients,
        labels=y.tolist(),
    )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
