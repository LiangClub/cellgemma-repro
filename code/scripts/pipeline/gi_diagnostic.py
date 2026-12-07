"""R-06' / G-I: does the CellGemma list add information beyond x_base?

Three arms, identical data, split and seed:
  A  full 13-dim features (sign, within-sign rank, N_up, N_down, task, x_base)
  B  list statistics replaced by their training-fold constants (only task + x_base survive)
  C  length-only (N_up/N_down kept, sign and rank constant)

G-I passes when r_A - r_B >= 0.02 on held-out patients.  If it fails, the list
carries no usable information for this cohort and the CellGemma line has to be
justified by something other than "the model predicted a ranking".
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

EPS = 1e-6


def inverse_shift(delta_hat, x_base, eps: float = EPS):
    x_base = np.asarray(x_base, dtype=np.float64)
    d = np.asarray(delta_hat, dtype=np.float64) - eps
    ctrl_safe = x_base + eps
    ratio = np.clip(1.0 + d / ctrl_safe, 1e-6, None)
    return np.where(d > 0, d, ctrl_safe * np.log(ratio))


def build(pseudobulk: str, outputs: str, task: int, min_delta: float, cap: int,
          prior_patients):
    z = np.load(pseudobulk, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    index = {g: i for i, g in enumerate(genes)}
    conds = [str(c) for c in z["conds"]]
    pert = np.asarray(z["pert_pb"], float)
    pre = np.asarray(z["pre_pb"], float)
    pats = [c.split("__")[0] for c in conds]
    use = [i for i, p in enumerate(pats) if p in prior_patients]
    prior = (pert[use].mean(1) - pre[use].mean(1)).mean(0)

    rows, y, pat, files_n = [], [], [], 0
    for ci, cond in enumerate(conds):
        files = sorted(glob.glob(os.path.join(outputs, f"gen_{cond}_s0.txt")))
        if not files:
            continue
        files_n += 1
        b = np.clip(pre[ci].mean(0) + prior, 0, None)
        true_delta = pert[ci].mean(0) - b
        items, _ = parse_gene_list(open(files[0], encoding="utf-8").read())
        if not items:
            continue
        n_up = sum(1 for s, _ in items if s > 0)
        n_dn = len(items) - n_up
        up = dn = 0
        taken_up = taken_dn = 0
        for sign, g in items:
            gi = index.get(g)
            if gi is None:
                continue
            if sign > 0:
                up += 1
                rank = up
            else:
                dn += 1
                rank = dn
            if abs(float(true_delta[gi])) < min_delta:
                continue
            if sign > 0 and taken_up >= cap:
                continue
            if sign < 0 and taken_dn >= cap:
                continue
            if sign > 0:
                taken_up += 1
            else:
                taken_dn += 1
            f = np.zeros(13, np.float32)
            f[0] = 1.0 if sign > 0 else 0.0
            f[1] = float(rank) - 1.0
            f[2] = float(n_up)
            f[3] = float(n_dn)
            f[4 + task] = 1.0
            f[12] = float(b[gi])
            rows.append(f)
            y.append(float(inverse_shift(max(true_delta[gi], -b[gi]), max(b[gi], 0.0))))
            pat.append(pats[ci])
    return np.asarray(rows, np.float32), np.asarray(y, np.float32), np.asarray(pat), files_n


def train_eval(X, y, pat, val_p, seed=0, updates=1000, batch=256):
    import torch

    torch.manual_seed(seed)
    val = np.isin(pat, list(val_p))
    Xt, yt = torch.from_numpy(X[~val]), torch.from_numpy(y[~val])
    Xv, yv = torch.from_numpy(X[val]), torch.from_numpy(y[val])
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.BatchNorm1d(13), torch.nn.BatchNorm1d(13),
        torch.nn.Linear(13, 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(),
        torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
    dupe = net[1]
    with torch.no_grad():
        dupe.weight.fill_(1.0); dupe.bias.zero_(); dupe.running_mean.zero_(); dupe.running_var.fill_(1.0)
    dupe.track_running_stats = False
    dupe.eval()
    for p in dupe.parameters():
        p.requires_grad_(False)
    net.train(); net[1].eval()
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for _ in range(updates):
        sel = rng.integers(0, len(Xt), size=min(batch, len(Xt)))
        xb, yb = Xt[sel], yt[sel]
        pred = net(xb).squeeze(-1)
        w = torch.where(pred.abs() > yb.abs(), torch.full_like(yb, 50.0), torch.ones_like(yb))
        loss = (w * (pred - yb) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        pv = net(Xv).squeeze(-1).numpy()
    r = float(np.corrcoef(pv, yv.numpy())[0, 1]) if pv.std() > 0 else 0.0
    return r, float(np.sqrt(np.mean((pv - yv.numpy()) ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pseudobulk", default="data/curated/zuominglei/rep_npz/pairs_rep_v2.npz")
    ap.add_argument("--outputs", default="data/curated/zuominglei/rep_npz/gen_v2")
    ap.add_argument("--holdout", default="P12,P13,P16")
    ap.add_argument("--min-delta", type=float, default=0.05)
    ap.add_argument("--cap", type=int, default=150)
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--out", default="projects/zuominglei/reports/gi_diagnostic.json")
    args = ap.parse_args()

    val_p = {p.strip() for p in args.holdout.split(",") if p.strip()}
    z = np.load(args.pseudobulk, allow_pickle=True)
    all_pat = {str(c).split("__")[0] for c in z["conds"]}
    train_p = all_pat - val_p
    X, y, pat, n = build(args.pseudobulk, args.outputs, 7, args.min_delta, args.cap, train_p)
    print(f"rows={len(X)} conditions={n} train_pat={len(train_p)} val_pat={sorted(val_p)}")

    # constants from the training fold only
    med = np.median(X[~np.isin(pat, list(val_p))], axis=0)
    XB = X.copy()
    for c in (0, 1, 2, 3):
        XB[:, c] = med[c]
    XC = X.copy()
    XC[:, 0] = med[0]
    XC[:, 1] = med[1]

    out = {}
    for name, M in (("A_full", X), ("B_xbase_only", XB), ("C_length_only", XC)):
        r, rmse = train_eval(M, y, pat, val_p, updates=args.updates)
        out[name] = {"r": round(r, 4), "rmse": round(rmse, 4)}
        print(f"{name}: r={r:.4f} rmse={rmse:.4f}")
    out["G-I"] = {"delta_AB": round(out["A_full"]["r"] - out["B_xbase_only"]["r"], 4),
                  "threshold": 0.02,
                  "pass": bool(out["A_full"]["r"] - out["B_xbase_only"]["r"] >= 0.02)}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
