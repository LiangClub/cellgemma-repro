"""Train a dataset-specific ExpressionDecoder (the 2.5k-parameter MLP).

The decoder never sees genes: it maps a 13-dim feature vector

    [sign, rank (1-based within sign), N_up, N_down, task_one_hot(8), x_base]

to a bounded residual ``delta`` that is added to ``x_base``.  So "fine-tuning the
MLP for my own data" means:

1. build pseudobulk profiles (``build_pseudobulk.py``) -> control mean + per-condition delta
2. run CellGemma on every condition -> signed gene lists (``gen_<cond>_s*.txt``)
3. turn list + target delta into training rows (this script)
4. fit the MLP with the paper loss (asymmetric MSE, alpha=50), 1 epoch
5. validate against mean-shift (NR) before using it

Example (on the box, inside the container):

    python code/scripts/train_decoder.py \
        --pseudobulk runs/20261203-1730-pb-k562/pseudobulk.npz \
        --outputs runs/20261203-1800-paper-k562 \
        --out model/decoders/k562_finetuned \
        --task-index 7 --epochs 1
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402
from cellgemma_qa.safetensors_io import write_safetensors_f32  # noqa: E402

EPS = 1e-6


def inverse_shift(delta_hat: np.ndarray, x_base: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Invert ``bounded_shift`` so the target lives in the MLP's raw output space."""
    x_base = np.asarray(x_base, dtype=np.float64)
    d = np.asarray(delta_hat, dtype=np.float64) - eps
    ctrl_safe = x_base + eps
    raw_pos = d
    ratio = np.clip(1.0 + d / ctrl_safe, 1e-6, None)
    raw_neg = ctrl_safe * np.log(ratio)
    return np.where(d > 0, raw_pos, raw_neg)


def conds_list(groups, pseudobulk):
    """Map condition indices back to their names (used for patient-level splits)."""
    z = np.load(pseudobulk, allow_pickle=True)
    names = [str(c) for c in z["conds"]]
    return [names[g].split("__")[0] for g in groups]


def cond_names(pseudobulk: str):
    z = np.load(pseudobulk, allow_pickle=True)
    return [str(c) for c in z["conds"]]


def build_rows(pseudobulk: str, outputs: str, task_index: int, prior_mode: str,
               x_base_mode: str = "prior", min_delta: float = 0.0, cap: int = 0,
               prior_conds=None):
    """prior_conds: condition indices allowed to enter the Delta-bar estimate.

    Only the training folds may contribute (A6/C2 in the review): the held-out
    patients' own post-treatment profiles must never leak into the prior that
    is then used as x_base for those same patients.
    """
    z = np.load(pseudobulk, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    index = {g: i for i, g in enumerate(genes)}
    x_ctrl = np.asarray(z["x_ctrl"], float)
    conds = [str(c) for c in z["conds"]]
    pert_pb = np.asarray(z["pert_pb"], float)
    paired = "pre_pb" in z.files
    pre_pb = np.asarray(z["pre_pb"], float) if paired else None
    ctrl_pb = np.asarray(z["ctrl_pb"], float) if "ctrl_pb" in z.files else None
    deltas = pert_pb.mean(1) - x_ctrl
    # both arrays must live in the same (log1p) space; raw counts would blow past this
    if float(np.max(x_ctrl)) > 30.0:
        raise SystemExit("x_ctrl looks like raw counts (max>30); rebuild pseudobulk in log1p space "
                         "so that x_ctrl and pert_pb share one scale")
    if paired:
        print(f"paired mode: {len(conds)} conditions with their own pre-treatment baseline")

    rows, targets, groups = [], [], []
    used = 0
    prior_used = None
    for ci, cond in enumerate(conds):
        files = sorted(glob.glob(os.path.join(outputs, f"gen_{cond}_s*.txt")))
        if not files:
            continue
        if paired:
            pre = np.clip(pre_pb[ci].mean(0), 0, None)
            post = pert_pb[ci].mean(0)
            if x_base_mode == "prior":
                # paper residual mode: x_base = max(0, x_ctrl + Delta-bar)
                sel = (np.arange(len(conds)) if prior_conds is None
                       else np.asarray([i for i in prior_conds if i < len(conds)], dtype=np.int64))
                if sel.size == 0:
                    raise SystemExit("prior_conds is empty - cannot estimate Delta-bar without any "
                                     "training-fold condition")
                prior_used = sel
                prior = (pert_pb[sel].mean(1) - pre_pb[sel].mean(1)).mean(0)
                x_base = np.clip(pre + prior, 0, None)
            else:
                # standard mode: x_base is the unperturbed control
                x_base = pre
            true_delta = post - x_base
        else:
            loo = np.delete(deltas, ci, 0).mean(0) if prior_mode == "cellline" else deltas.mean(0)
            x_base = np.clip(loo, 0, None)
            true_delta = deltas[ci]
        target_delta = true_delta
        target_delta = np.maximum(target_delta, -x_base)  # y >= 0

        for path in files:
            items, _bad = parse_gene_list(open(path, encoding="utf-8").read())
            if not items:
                continue
            n_up = sum(1 for s, _ in items if s > 0)
            n_down = len(items) - n_up
            seen_up = seen_down = 0
            taken_up = taken_down = 0
            for sign, gene in items:
                gi = index.get(gene)
                if gi is None:
                    continue
                if sign > 0:
                    seen_up += 1
                    rank = seen_up
                else:
                    seen_down += 1
                    rank = seen_down
                # brain-style target filter: only learn genes with a real, sizeable shift
                if min_delta > 0 and abs(float(target_delta[gi])) < min_delta:
                    continue
                if cap > 0:
                    if sign > 0 and taken_up >= cap:
                        continue
                    if sign < 0 and taken_down >= cap:
                        continue
                if sign > 0:
                    taken_up += 1
                else:
                    taken_down += 1
                feat = np.zeros(13, dtype=np.float32)
                feat[0] = 1.0 if sign > 0 else 0.0
                feat[1] = float(rank) - 1.0  # decoder.encode expects 1-based, subtracts 1
                feat[2] = float(n_up)
                feat[3] = float(n_down)
                if 0 <= task_index < 8:
                    feat[4 + task_index] = 1.0
                feat[12] = float(x_base[gi])
                rows.append(feat)
                targets.append(float(inverse_shift(target_delta[gi], max(x_base[gi], 0.0))))
                groups.append(ci)
            used += 1
    return (np.asarray(rows, np.float32), np.asarray(targets, np.float32), used,
            np.asarray(groups, np.int64), prior_used)


def set_duplicate_bn_identity(model):
    """Pin the shipped-but-redundant second BatchNorm to identity.

    Official decoders contain ``mlp.0`` with exactly the same five tensors as
    ``bn0``; ``Decoder`` inference dedupes them by finger-print.  We keep the key
    (so checkpoints load with strict=True and the file layout stays compatible)
    but make it an identity map, so training and inference evaluate the SAME
    single-BN function instead of two independently learned normalizations.
    """
    import torch

    dupe = model[1]
    with torch.no_grad():
        dupe.weight.fill_(1.0)
        dupe.bias.zero_()
        dupe.running_mean.zero_()
        dupe.running_var.fill_(1.0)
    dupe.track_running_stats = False
    dupe.eval()
    for p_ in dupe.parameters():
        p_.requires_grad_(False)


def architecture_checks(model, X, n_rank: int = 300):
    """G-E self-check: ``rank_range`` (delta spread over rank) and ``sign_effect``.

    Official decoders measure 1.44-4.21 and 0.0155-0.3014 respectively; a decoder
    built with two independent BNs collapses to ~0.01 here.
    """
    import torch

    model.eval()
    med = np.median(np.asarray(X, dtype=np.float32), axis=0)
    grid = np.tile(med, (n_rank, 1)).astype(np.float32)
    grid[:, 1] = np.arange(1, n_rank + 1)
    grid[:, 2] = float(n_rank)
    grid[:, 3] = float(n_rank)
    grid[:, 0] = 0.0
    with torch.no_grad():
        up = model(torch.from_numpy(grid)).squeeze(-1).numpy()
    grid[:, 0] = 1.0
    with torch.no_grad():
        dn = model(torch.from_numpy(grid)).squeeze(-1).numpy()
    rank_range = float(max(up.max() - up.min(), dn.max() - dn.min()))
    probe = np.tile(med, (2, 1)).astype(np.float32)
    probe[:, 1] = 50.0
    probe[:, 2] = 200.0
    probe[:, 3] = 200.0
    probe[0, 0], probe[1, 0] = 0.0, 1.0
    with torch.no_grad():
        s = model(torch.from_numpy(probe)).squeeze(-1).numpy()
    model.train()
    set_duplicate_bn_identity(model)
    return {"rank_range": rank_range, "sign_effect": float(abs(float(s[0]) - float(s[1])))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pseudobulk", required=True)
    ap.add_argument("--outputs", required=True, help="run dir with gen_<cond>_s*.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-index", type=int, default=7)
    ap.add_argument("--prior", default="cellline", choices=["cellline", "global"])
    ap.add_argument("--prior-mode", default="train_only", choices=["train_only", "full"],
                    help="train_only: estimate Delta-bar only on training-fold patients (no leak); "
                         "full: legacy behaviour (all conditions, leaks held-out patients)")
    ap.add_argument("--x-base", default="prior", choices=["prior", "control"],
                    help="paper residual mode uses prior (x_ctrl + Delta-bar); control = standard mode")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--updates", type=int, default=0,
                    help="if >0, run this many optimizer steps (batch=--batch) instead of epochs")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=50.0, help="weight on over-shoot (paper: 50)")
    ap.add_argument("--count-const", type=str, default="", help="e.g. 454,429: use constant N_up/N_down (paper/S4: condition-level counts)")
    ap.add_argument("--min-delta", type=float, default=0.0,
                    help="only train on genes with |true delta| >= this (brain uses ~0.05)")
    ap.add_argument("--cap", type=int, default=0,
                    help="max genes per sign per list (brain uses 150)")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="L2; 1e-2 recommended for tiny cohorts (<=a few hundred conditions)")
    ap.add_argument("--freeze-hidden", action="store_true",
                    help="train only the final Linear (needs --init); the small-data recipe")
    ap.add_argument("--freeze-bn", action="store_true",
                    help="keep BN running stats/affine from --init (recommended when n < 1k conditions)")
    ap.add_argument("--hidden", default="32,32,32")
    ap.add_argument("--init", default="", help="warm start from an existing decoder dir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--holdout-patients", default="",
                    help="comma-separated patient ids to hold out (overrides random pick)")
    ap.add_argument("--split-by", default="condition", choices=["condition", "row", "patient"],
                    help="'condition' keeps one generated list entirely in train or val; "
                         "'patient' holds out whole patients (conds like 'P01|Tcell')")
    args = ap.parse_args()

    import torch

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    conds_all = cond_names(args.pseudobulk)
    pat_all = [c.split("__")[0] for c in conds_all]
    rng = np.random.default_rng(args.seed)
    val_p: list = []
    prior_conds = None
    if args.split_by == "patient":
        uniq = np.unique(pat_all)
        n_val_p = max(1, int(round(len(uniq) * args.val_frac)))
        if args.holdout_patients:
            val_p = sorted({p.strip() for p in args.holdout_patients.split(",") if p.strip()})
        else:
            val_p = sorted(rng.choice(uniq, size=n_val_p, replace=False).tolist())
        if args.prior_mode == "train_only":
            train_p = set(uniq.tolist()) - set(val_p)
            prior_conds = [i for i, c in enumerate(pat_all) if c in train_p]
            print(f"prior (Delta-bar) estimated on {len(prior_conds)} training-fold conditions "
                  f"from {len(train_p)} patients; held-out patients {','.join(val_p)} excluded")

    X, y, n_lists, groups, prior_used = build_rows(
        args.pseudobulk, args.outputs, args.task_index, args.prior,
        args.x_base, args.min_delta, args.cap, prior_conds=prior_conds)
    assert X.shape[1] == 13, f"expected 13 features, got {X.shape[1]}"
    print(f"rows={X.shape[0]} from {n_lists} lists, target mean={y.mean():.4f} std={y.std():.4f}")
    if X.shape[0] < 1000:
        raise SystemExit("too few rows - need more generated lists before training a decoder")

    if args.split_by == "patient":
        codes = np.array([pat_all[g] for g in groups])
        mask = np.array([c in set(val_p) for c in codes])
        val, train = np.where(mask)[0], np.where(~mask)[0]
        print(f"split by patient: {len(val_p)}/{len(np.unique(pat_all))} patients held out "
              f"({','.join(str(x) for x in val_p)}), train rows={len(train)} val rows={len(val)}")
    elif args.split_by == "condition":
        uniq = np.unique(groups)
        n_val_cond = max(1, int(round(len(uniq) * args.val_frac)))
        val_conds = set(rng.choice(uniq, size=n_val_cond, replace=False).tolist())
        mask = np.array([g in val_conds for g in groups])
        val, train = np.where(mask)[0], np.where(~mask)[0]
        print(f"split by condition: {len(val_conds)}/{len(uniq)} conditions held out, "
              f"train rows={len(train)} val rows={len(val)}")
    else:
        n_val = int(len(X) * args.val_frac)
        perm = rng.permutation(len(X))
        val, train = perm[:n_val], perm[n_val:]

    widths = [int(h) for h in args.hidden.split(",")]
    layers: list = [torch.nn.BatchNorm1d(13), torch.nn.BatchNorm1d(13)]
    prev = 13
    for w in widths:
        layers += [torch.nn.Linear(prev, w), torch.nn.ReLU()]
        prev = w
    layers += [torch.nn.Linear(prev, 1)]
    model = torch.nn.Sequential(*layers)
    set_duplicate_bn_identity(model)
    if args.init:
        from cellgemma_qa.decoder import Decoder

        base = Decoder.from_dir(args.init)
        state = model.state_dict()
        # decoder params -> torch Sequential keys: bn0->0, mlp.1->1, mlp.3->3, mlp.5->5, mlp.7->7
        # (mlp.0 is the duplicate BatchNorm the paper ships with identical tensors; we keep
        #  the key for checkpoint compatibility but pin it to identity so training and the
        #  finger-print-deduped inference use the SAME single-BN function)
        pmap = {"bn0": "0", "mlp.1": "1", "mlp.3": "3", "mlp.5": "5", "mlp.7": "7"}
        loaded = 0
        for k, v in base.params.items():
            head, _, rest = k.partition(".")
            if head not in pmap or rest == "num_batches_tracked":
                continue
            tk = f"{pmap[head]}.{rest}"
            if tk in state and state[tk].shape == torch.Size(v.shape):
                state[tk] = torch.from_numpy(v)
                loaded += 1
        model.load_state_dict(state)
        set_duplicate_bn_identity(model)
        n_expected = sum(1 for k in base.params if k.split(".")[0] in pmap)
        print(f"warm start: {loaded} tensors from {args.init} (of {n_expected} tensors in that "
              f"decoder; mlp.0 is the duplicate BN and is pinned to identity)")

    if args.freeze_hidden:
        last = None
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear):
                last = mod
        for p_ in model.parameters():
            p_.requires_grad_(True)
        for mod in model.modules():
            if isinstance(mod, torch.nn.Linear) and mod is not last:
                for p_ in mod.parameters():
                    p_.requires_grad_(False)
        n_trainable = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
        print(f"freeze-hidden: trainable params={n_trainable} (final Linear only)")
    opt = torch.optim.Adam([p_ for p_ in model.parameters() if p_.requires_grad],
                           lr=args.lr, weight_decay=args.weight_decay)
    if args.freeze_bn:
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
        print("BN frozen (eval mode, affine params fixed)")
    Xt = torch.from_numpy(X[train])
    yt = torch.from_numpy(y[train])
    model.train()
    model[1].eval()  # identity duplicate stays in eval so it never normalizes by batch stats
    if args.freeze_bn:
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                m.eval()
    n_updates = int(getattr(args, "updates", 0) or 0)
    if n_updates > 0:
        rng = np.random.default_rng(args.seed)
        total = 0.0
        for u in range(n_updates):
            sel = rng.integers(0, len(Xt), size=min(args.batch, len(Xt)))
            xb, yb = Xt[sel], yt[sel]
            pred = model(xb).squeeze(-1)
            w = torch.where(pred.abs() > yb.abs(), torch.full_like(yb, args.alpha), torch.ones_like(yb))
            loss = (w * (pred - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
            if (u + 1) % 200 == 0:
                print(f"update {u + 1}/{n_updates} loss={total / (u + 1):.5f}")
        print(f"trained {n_updates} updates, mean loss={total / n_updates:.5f}")

    for epoch in range(args.epochs if n_updates == 0 else 0):
        idx = np.random.permutation(len(Xt))
        total = 0.0
        for start in range(0, len(idx), args.batch):
            sel = idx[start : start + args.batch]
            if len(sel) < 2:
                continue
            xb, yb = Xt[sel], yt[sel]
            pred = model(xb).squeeze(-1)
            w = torch.where(pred.abs() > yb.abs(), torch.full_like(yb, args.alpha), torch.ones_like(yb))
            loss = (w * (pred - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(sel)
        print(f"epoch {epoch + 1}/{args.epochs} loss={total / len(idx):.5f}")

    checks = architecture_checks(model, X)
    os.makedirs(args.out, exist_ok=True)
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    write_safetensors_f32(os.path.join(args.out, "model.safetensors"), sd)
    json.dump({"input_dim": 13, "hidden_dims": widths,
               "feature_layout": "sign,rank0,n_up,n_down,task0..7,x_base",
               "note": "input_dim is 13 including x_base; upstream config files may say 12",
               "duplicate_bn": "mlp.0 pinned to identity; decoder.py dedupe keeps single-BN math"},
              open(os.path.join(args.out, "config.json"), "w"), indent=2)

    model.eval()
    with torch.no_grad():
        pred_val = model(torch.from_numpy(X[val])).squeeze(-1).numpy()
    rmse = float(np.sqrt(np.mean((pred_val - y[val]) ** 2)))
    r = float(np.corrcoef(pred_val, y[val])[0, 1]) if pred_val.std() > 0 else 0.0
    print(f"val rmse={rmse:.5f} r={r:.3f} (raw target space); "
          f"G-E rank_range={checks['rank_range']:.3f} sign_effect={checks['sign_effect']:.4f}")
    summary = {
        "rows": int(X.shape[0]), "lists": n_lists,
        "val_rows": int(len(val)), "train_rows": int(len(train)),
        "val_rmse": rmse, "val_r": r,
        "epochs": args.epochs, "updates": n_updates, "batch": args.batch,
        "lr": args.lr, "alpha": args.alpha, "weight_decay": args.weight_decay,
        "task_index": args.task_index, "prior": args.prior, "prior_mode": args.prior_mode,
        "x_base": args.x_base, "min_delta": args.min_delta, "cap": args.cap,
        "hidden": widths, "split_by": args.split_by, "seed": args.seed,
        "val_patients": val_p if args.split_by == "patient" else [],
        "prior_conditions": int(len(prior_used)) if prior_used is not None else -1,
        "n_params": int(sum(p_.numel() for p_ in model.parameters())),
        "freeze_hidden": bool(args.freeze_hidden), "freeze_bn": bool(args.freeze_bn),
        "init": args.init or None,
        "architecture_checks": checks,
        "pseudobulk": os.path.abspath(args.pseudobulk),
        "outputs": os.path.abspath(args.outputs),
    }
    json.dump(summary, open(os.path.join(args.out, "train_summary.json"), "w"), indent=2)
    print(f"saved decoder to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
