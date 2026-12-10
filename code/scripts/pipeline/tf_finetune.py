#!/usr/bin/env python
"""TranscriptFormer fine-tune for patient-level efficacy classification.

Design
------
- Backbone: TF-Sapiens (v0.6.0 checkpoint), unchanged architecture.
- Readout: forward hook on ``transformer_encoder`` -> masked mean pool over gene
  positions -> LayerNorm -> Linear(2048, 1) -> patient/cell MPR logit.
- Supervision: cell-level BCE with patient label (weak/multiple-instance), then
  patient-level probability = mean over that patient's cells.
- Freezing policies (mirrors the community ``transcriptformer train`` PR #61):
    * ``--freeze-transformer``      : head only
    * ``--unfreeze-last-n N``       : unfreeze last N transformer blocks + head
    * default                       : full fine-tune
- Evaluation: patient-grouped K-fold (default 4), report per-fold + pooled AUC.

Usage (inside the image, /work mounted):
    python tf_finetune.py --h5ad /work/tf_sub24k.h5ad --ckpt /work/tf_ckpt/tf_sapiens \
        --folds 4 --epochs 2 --cell-cap 150 --batch-size 2 --max-len 512 \
        --freeze-transformer --out /work/ft_head.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import anndata as ad
import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from transcriptformer.data.dataloader import AnnDataset
from transcriptformer.model.model import Transcriptformer
from transcriptformer.tokenizer.vocab import load_vocabs_and_embeddings


def build_cfg(ckpt_dir: str):
    import transcriptformer.cli as _cli_pkg
    base = OmegaConf.load(os.path.join(os.path.dirname(_cli_pkg.__file__), "conf", "inference_config.yaml"))
    cfg = OmegaConf.load(os.path.join(ckpt_dir, "config.json"))
    cfg = OmegaConf.merge(cfg, base)
    # same path fixups as transcriptformer/cli/inference.py
    cfg.model.checkpoint_path = ckpt_dir
    cfg.model.inference_config.load_checkpoint = os.path.join(ckpt_dir, "model_weights.pt")
    cfg.model.data_config.aux_vocab_path = os.path.join(ckpt_dir, "vocabs")
    cfg.model.data_config.esm2_mappings_path = os.path.join(ckpt_dir, "vocabs")
    return cfg


def build_model(cfg, ckpt_dir: str):
    import copy

    (gene_vocab, aux_vocab), emb_matrix = load_vocabs_and_embeddings(cfg)
    model = Transcriptformer(
        # deepcopy: the model keeps references to these dataclasses, and we mutate
        # model.loss_config at runtime (gene_id_loss_weight=0). Without a copy the
        # mutation leaks back into cfg and the next fold builds a model without the
        # gene_id_head, which then fails to load the checkpoint.
        data_config=copy.deepcopy(cfg.model.data_config),
        model_config=copy.deepcopy(cfg.model.model_config),
        loss_config=copy.deepcopy(cfg.model.loss_config),
        inference_config=cfg.model.inference_config,
        gene_vocab_dict=gene_vocab,
        aux_vocab_dict=aux_vocab,
        emb_matrix=emb_matrix,
    )
    sd = torch.load(os.path.join(ckpt_dir, "model_weights.pt"), weights_only=True)
    model.load_state_dict(sd)
    return model, gene_vocab, aux_vocab


class PooledHead(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, 1)

    def forward(self, x):
        return self.fc(self.norm(x)).squeeze(-1)


class Capture:
    """Forward hook that keeps the encoder output (grad-preserving)."""

    def __init__(self):
        self.out = None

    def __call__(self, module, inputs, output):
        self.out = output
        return None


def make_dataset(h5, gene_vocab, aux_vocab, cfg, max_len):
    return AnnDataset(
        [h5],
        gene_vocab,
        aux_vocab=aux_vocab,
        max_len=max_len,
        normalize_to_scale=cfg.model.data_config.normalize_to_scale,
        sort_genes=cfg.model.data_config.sort_genes,
        randomize_order=False,
        pad_zeros=cfg.model.data_config.pad_zeros,
        gene_col_name=cfg.model.data_config.gene_col_name,
        filter_to_vocab=cfg.model.data_config.filter_to_vocabs,
        clip_counts=cfg.model.data_config.clip_counts,
        obs_keys=["patient", "label"],
        use_raw=cfg.model.data_config.use_raw,
        remove_duplicate_genes=True,
    )


def pool_from_hook(cap, batch, model):
    """Masked mean pool over gene positions (drop aux tokens)."""
    x = cap.out  # (B, L, D)
    aux = batch.aux_token_indices
    n_aux = aux.shape[1] if aux is not None else 0
    valid = model._pad_mask(batch.gene_token_indices, aux, dtype="bool")  # True = keep
    valid_gene = valid[:, n_aux:]
    x = x[:, n_aux:, :]
    m = valid_gene.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


def set_freeze(model, freeze_transformer: bool, unfreeze_last_n: int):
    if freeze_transformer:
        for p in model.parameters():
            p.requires_grad = False
    elif unfreeze_last_n > 0:
        for p in model.parameters():
            p.requires_grad = False
        layers = model.transformer_encoder.encoder_layers
        for blk in layers[-unfreeze_last_n:]:
            for p in blk.parameters():
                p.requires_grad = True
    # gene embedding table is frozen by design (pretrained ESM-2)
    for p in model.gene_embeddings.parameters():
        p.requires_grad = False
    if getattr(model, "aux_embeddings", None) is not None:
        for p in model.aux_embeddings.parameters():
            p.requires_grad = False


def subset_by_patients(h5, patients):
    mask = h5.obs["patient"].astype(str).isin(patients).values
    sub = h5[mask].copy()
    return sub


def move_batch(batch, device="cuda"):
    batch.gene_counts = batch.gene_counts.to(device, non_blocking=True)
    batch.gene_token_indices = batch.gene_token_indices.to(device, non_blocking=True)
    if batch.aux_token_indices is not None:
        batch.aux_token_indices = batch.aux_token_indices.to(device, non_blocking=True)
    return batch


def run_fold(args, cfg, fold, train_pats, val_pats, h5, gene_vocab, aux_vocab):
    t0 = time.time()
    model, _, _ = build_model(cfg, args.ckpt)
    model.to("cuda")
    model.loss_config.gene_id_loss_weight = 0  # skip gene-id head
    set_freeze(model, args.freeze_transformer, args.unfreeze_last_n)
    dim = cfg.model.model_config.model_dim
    head = PooledHead(dim).to("cuda")
    cap = Capture()
    handle = model.transformer_encoder.register_forward_hook(cap)

    tr = subset_by_patients(h5, train_pats)
    va = subset_by_patients(h5, val_pats)
    ds_tr = make_dataset(tr, gene_vocab, aux_vocab, cfg, args.max_len)
    ds_va = make_dataset(va, gene_vocab, aux_vocab, cfg, args.max_len)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True,
                       num_workers=0, collate_fn=ds_tr.collate_fn, drop_last=False)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False,
                       num_workers=0, collate_fn=ds_va.collate_fn, drop_last=False)

    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr},
        {"params": head.parameters(), "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    # class balance: 12 MPR vs 4 non-MPR patients. Unweighted BCE collapses to the
    # majority class (all cell scores ~1, AUC meaningless). pos_weight = n_neg/n_pos.
    if args.pos_weight == "auto":
        y_tr = np.array([float(h5.obs.loc[h5.obs["patient"] == p, "label"].iloc[0])
                         for p in train_pats])
        n_pos = float((y_tr > 0.5).sum())
        n_neg = float((y_tr <= 0.5).sum())
        pw = torch.tensor([n_neg / max(n_pos, 1.0)], device="cuda")
    elif args.pos_weight == "none":
        pw = None
    else:
        pw = torch.tensor([float(args.pos_weight)], device="cuda")
    pw_text = "none" if pw is None else f"{float(pw):.3f}"
    print(f"[fold{fold}] pos_weight={pw_text} "
          f"train_cells={len(tr)} val_cells={len(va)}", flush=True)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)

    best = {"auc": -1.0, "epoch": -1, "scores": None}
    for ep in range(args.epochs):
        model.train()
        head.train()
        tot, n = 0.0, 0
        for batch in dl_tr:
            batch = move_batch(batch)
            out = model(batch)
            pooled = pool_from_hook(cap, batch, model)
            logit = head(pooled)
            y = np.asarray(batch.obs["label"], dtype=np.float32).reshape(-1)
            y = torch.as_tensor(y, device=logit.device)
            loss = lossf(logit, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += float(loss.detach()) * len(y)
            n += len(y)
        # eval
        model.eval()
        head.eval()
        probs, labels, pats = [], [], []
        with torch.no_grad():
            for batch in dl_va:
                batch = move_batch(batch)
                model(batch)
                pooled = pool_from_hook(cap, batch, model)
                p = torch.sigmoid(head(pooled)).detach().cpu().numpy()
                probs.append(p)
                labels.append(np.asarray(batch.obs["label"], dtype=float).reshape(-1))
                pats.append(np.asarray(batch.obs["patient"]).reshape(-1).astype(str))
        probs = np.concatenate(probs); labels = np.concatenate(labels); pats = np.concatenate(pats)
        upats = sorted(set(pats))
        pp = np.array([probs[pats == u].mean() for u in upats])
        yy = np.array([labels[pats == u][0] for u in upats])
        try:
            auc = float(roc_auc_score(yy, pp)) if len(set(yy)) > 1 else float("nan")
        except Exception:
            auc = float("nan")
        spread = float(np.std(pp))
        print(f"[fold{fold}] ep{ep} loss={tot/max(n,1):.4f} val_auc={auc:.4f} "
              f"spread={spread:.4f} ({len(upats)} pats, {time.time()-t0:.0f}s)", flush=True)
        if auc > best["auc"]:
            best = {"auc": auc, "epoch": ep, "scores": dict(zip(upats, pp.tolist()))}
    handle.remove()
    if best["epoch"] < 0:  # every epoch had a single-class val fold -> no AUC
        best = {"auc": float("nan"), "epoch": -1, "scores": None}
    # last-epoch scores: no epoch selection, so the pooled number is not optimistic
    final = {"auc": auc, "epoch": ep, "scores": dict(zip(upats, pp.tolist()))}
    return {"fold": fold, "val_patients": val_pats, "train_patients": train_pats,
            "n_train_params": int(n_train), "best": best, "final": final,
            "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--cell-cap", type=int, default=150, help="max cells per patient")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=512, help="genes per cell fed to TF")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--head-lr", type=float, default=3e-4)
    ap.add_argument("--pos-weight", default="auto",
                    help="'auto' = n_neg/n_pos from training patients, 'none' or a float")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--freeze-transformer", action="store_true")
    ap.add_argument("--unfreeze-last-n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-labels", action="store_true",
                    help="control: permute patient labels (destroys the signal)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    cfg = build_cfg(args.ckpt)
    h5 = ad.read_h5ad(args.h5ad)
    h5.obs["patient"] = h5.obs["patient"].astype(str)

    # cell cap per patient
    if args.cell_cap > 0:
        keep = []
        rng = np.random.default_rng(args.seed)
        for p in sorted(h5.obs["patient"].unique()):
            idx = np.where(h5.obs["patient"].values == p)[0]
            if len(idx) > args.cell_cap:
                idx = rng.choice(idx, args.cell_cap, replace=False)
            keep.append(idx)
        keep = np.sort(np.concatenate(keep))
        h5 = h5[keep].copy()
    print(f"cells={h5.n_obs} patients={h5.obs['patient'].nunique()}", flush=True)

    pats = sorted(h5.obs["patient"].unique())
    lab = h5.obs.groupby("patient")["label"].first()
    if args.shuffle_labels:
        _labs = lab.loc[pats].values.copy()
        np.random.default_rng(args.seed + 991).shuffle(_labs)
        lab = dict(zip(pats, _labs))
        # rewrite cell labels to the permuted patient labels
        h5.obs["label"] = h5.obs["patient"].map(lab).astype(float).values
        print("labels permuted:", dict(zip(pats, _labs)), flush=True)
    rng = np.random.default_rng(args.seed)
    order = list(pats); rng.shuffle(order)
    folds = [order[i::args.folds] for i in range(args.folds)]
    if args.smoke:
        folds = folds[:1]

    (gene_vocab, aux_vocab), _ = load_vocabs_and_embeddings(cfg)
    results = []
    for k, val_pats in enumerate(folds):
        train_pats = [p for p in pats if p not in val_pats]
        r = run_fold(args, cfg, k, train_pats, val_pats, h5, gene_vocab, aux_vocab)
        results.append(r)
        # checkpoint after every fold: a late aggregation error must not lose hours of training
        with open(args.out + ".partial", "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # pooled patient scores across folds (best-epoch and last-epoch)
    all_scores, all_labels = {}, {}
    for r in results:
        for p, s in (r["best"]["scores"] or {}).items():
            all_scores[p] = s
            all_labels[p] = float(lab[p])
    pooled_auc = None
    if len(set(all_labels.values())) > 1:
        pooled_auc = float(roc_auc_score([all_labels[p] for p in all_scores],
                                         [all_scores[p] for p in all_scores]))
    fin_scores, fin_labels = {}, {}
    for r in results:
        for p, s in (r.get("final", {}).get("scores") or {}).items():
            fin_scores[p] = s
            fin_labels[p] = float(lab[p])
    pooled_auc_final = None
    if len(fin_scores) > 1 and len(set(fin_labels.values())) > 1:
        pooled_auc_final = float(roc_auc_score([fin_labels[p] for p in fin_scores],
                                               [fin_scores[p] for p in fin_scores]))
    summary = {
        "config": vars(args),
        "n_patients": len(pats),
        "folds": results,
        "fold_auc_mean": float(np.nanmean([r["best"]["auc"] for r in results])),
        "fold_auc_sd": float(np.nanstd([r["best"]["auc"] for r in results])),
        "pooled_auc": pooled_auc,
        "pooled_auc_final": pooled_auc_final,
        "patient_scores": all_scores,
        "patient_scores_final": fin_scores,
        "patient_labels": all_labels,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("SUMMARY", json.dumps({k: summary[k] for k in
          ("n_patients", "fold_auc_mean", "fold_auc_sd", "pooled_auc",
           "pooled_auc_final")}, ensure_ascii=False))


if __name__ == "__main__":
    main()




