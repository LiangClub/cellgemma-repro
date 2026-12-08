#!/usr/bin/env python3
"""v2 归因：模型到底学到了什么？

三个变体，同一套 5 折患者级 CV：
  full      : sign, rank, N_up, N_down, task(8), x_base
  no_xbase  : 把 x_base 置 0（去掉「回均值」信息）
  only_xbase: 只用 x_base（其余置 0），检验「回均值伪信号」本身有多强
另加一个**免训练**基线 meanrev：pred = -(pre - 同病人平均 pre)，逐基因。

如果 full ≈ only_xbase，或 no_xbase 掉到先验以下，则 v2 的 0.47 是伪信号。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402

SAMPLE_RE = re.compile(r"^gen_(.+)_s(\d+)\.txt$")


def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--updates", type=int, default=600)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    z = np.load(a.pairs, allow_pickle=True)
    conds = [str(c) for c in z["conds"]]
    genes = np.asarray(z["genes"]).astype(str)
    pre = z["pre_pb"][:, 0, :].astype(np.float32)
    true = z["pert_pb"][:, 0, :].astype(np.float32) - pre
    gidx = {g: i for i, g in enumerate(genes)}
    pats = [c.split("__")[0] for c in conds]

    by_cond = {}
    for f in glob.glob(os.path.join(a.gen_dir, "gen_*_s*.txt")):
        mt = SAMPLE_RE.match(os.path.basename(f))
        if mt:
            by_cond.setdefault(mt.group(1), []).append(f)

    rows, gene_all, pair_all, cond_all = [], [], [], []
    pair_pat = []
    for i, c in enumerate(conds):
        fl = sorted(by_cond.get(c, []))
        if not fl:
            continue
        with open(fl[0], encoding="utf-8", errors="replace") as fh:
            items = parse_gene_list(fh.read())[0]
        if not items:
            continue
        up = sum(1 for s, _ in items if s > 0)
        dn = len(items) - up
        k = len({*pair_all}) if pair_all else 0
        k = max(pair_all) + 1 if pair_all else 0
        pair_pat.append(pats[i])
        su = sd = 0
        n = 0
        for s, g in items:
            gi = gidx.get(g)
            if gi is None:
                continue
            if s > 0:
                su += 1
                r = su
            else:
                sd += 1
                r = sd
            rows.append([1.0 if s > 0 else 0.0, float(r), float(up), float(dn)]
                        + [0.0] * 7 + [1.0] + [float(pre[i, gi])])
            gene_all.append(gi)
            pair_all.append(k)
            cond_all.append(i)
            n += 1
    X = np.asarray(rows, np.float32)
    gene_all = np.asarray(gene_all)
    pair_all = np.asarray(pair_all)
    cond_all = np.asarray(cond_all)
    pat_of_pair = np.array(pair_pat)

    uniq = sorted(set(pat_of_pair.tolist()))
    rng.shuffle(uniq)
    folds = np.array_split(np.array(uniq), a.folds)

    def train_eval(Xuse, tag):
        Xn = (Xuse - Xuse.mean(0)) / (Xuse.std(0) + 1e-6)
        rs = []
        for hold in folds:
            hold = set(hold.tolist())
            pids = [k for k, p in enumerate(pat_of_pair) if p in hold]
            te = np.isin(pair_all, pids)
            tr = ~te
            net = torch.nn.Sequential(
                torch.nn.BatchNorm1d(13), torch.nn.Linear(13, 32), torch.nn.ReLU(),
                torch.nn.Linear(32, 32), torch.nn.ReLU(),
                torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            Xt = torch.tensor(Xn[tr]); yt = torch.tensor(true[cond_all[tr], gene_all[tr]])
            net.train()
            n = Xt.shape[0]
            print(f"  {tag} fold={len(rs)} train_rows={n} test_rows={int(te.sum())}", flush=True)
            if n == 0:
                continue
            for _ in range(a.updates):
                idx = torch.randint(0, n, (a.batch,))
                pred = net(Xt[idx]).squeeze(-1)
                yb = yt[idx]
                w = torch.where(pred.abs() > yb.abs(), torch.full_like(yb, 50.0), torch.ones_like(yb))
                loss = (w * (pred - yb) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                p = net(torch.tensor(Xn[te])).squeeze(-1).numpy()
            pred_row = np.full(Xn.shape[0], np.nan, np.float32)
            pred_row[te] = p
            per = []
            for k in sorted(set(pair_all[te].tolist())):
                sel = te & (pair_all == k)
                if sel.sum() < 10:
                    continue
                gi = gene_all[sel]
                pv = np.zeros(len(genes), np.float32)
                tv = np.zeros(len(genes), np.float32)
                np.add.at(pv, gi, pred_row[sel])
                tv[gi] = true[cond_all[sel][0], gi]
                m = tv != 0
                if m.sum() > 10:
                    per.append(pearson(pv[m], tv[m]))
            rs.append(float(np.nanmean(per)))
        return float(np.mean(rs)), rs

    out = {}
    r_full, _ = train_eval(X, "full")
    out["full"] = r_full
    X2 = X.copy(); X2[:, -1] = 0.0
    r_nox, _ = train_eval(X2, "no_xbase")
    out["no_xbase"] = r_nox
    X3 = np.zeros_like(X); X3[:, -1] = X[:, -1]
    r_onlyx, _ = train_eval(X3, "only_xbase")
    out["only_xbase"] = r_onlyx

    # 免训练 mean-reversion 基线
    per = []
    for k in sorted(set(pair_all.tolist())):
        i = cond_all[pair_all == k][0]
        sel = pair_all == k
        gi = gene_all[sel]
        same = [j for j in range(len(conds)) if pats[j] == pats[i]]
        mu_pre = pre[same].mean(0)
        pv = -(pre[i] - mu_pre)
        tv = np.zeros(len(genes), np.float32)
        tv[gi] = true[i, gi]
        m = tv != 0
        per.append(pearson(pv[m], tv[m]))
    out["meanrev"] = float(np.nanmean(per))

    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
