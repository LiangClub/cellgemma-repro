#!/usr/bin/env python3
"""v2: 鍐荤粨 CellGemma锛屽彧璁?Stage-2 decoder 鈥斺€?5 鎶樻偅鑰呯骇 CV + case/control A/B銆?
鍗忚
  * CellGemma 鏉冮噸鍐荤粨锛涘彧璁?2,619 鍙傛暟鐨?ExpressionDecoder锛?  * 杈撳叆 14 缁达細sign, rank(鍚岀鍙峰唴 1-based), N_up, N_down, task_one_hot(8), x_base锛?  * 鐩爣锛歱air 绾?true delta = post - pre锛坙og1p 浼?bulk锛屽悓涓€缁嗚優绫诲瀷閰嶅锛夛紱
  * 鎹熷け锛氶潪瀵圭О MSE锛堥珮浼扮綒 50脳锛夛紝Adam 1e-3锛宐atch 256锛?,000 updates銆?
璇勪及锛堟瘡涓暀鍑虹梾浜猴級
  * r_model : 未虃 vs 鐪?未 鐨?Pearson锛坧air 绾э紝鍙湪璇?pair 鍒楀嚭鐨勫熀鍥犱笂绠楋級銆?  * r_prior : 鍚岀梾浜虹暀涓€鏉′欢 螖虅_cell vs 鐪?未銆?  * A/B     : 未虃 涓庣湡 未 鐨勪綑寮?浼樹簬 涓庛€屽彟涓€鐥呬汉鐨?未銆嶇殑浣欏鸡 鐨勬瘮渚嬶紙AUC锛夈€?
鐢ㄦ硶锛堝鍣ㄥ唴锛夛細
  python code/scripts/pipeline/v2_decoder_cv.py \
    --pairs datasets/atlas-zuominglei/pairs/micro_pairs.npz \
    --gen-dir datasets/atlas-zuominglei/pairs/gen_micro \
    --out projects/zuominglei/qc/v2_decoder_cv.json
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


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def auc_score(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty(allv.size, float)
    ranks[order] = np.arange(1, allv.size + 1)
    return float((ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    z = np.load(a.pairs, allow_pickle=True)
    conds = [str(c) for c in z["conds"]]
    genes = np.asarray(z["genes"]).astype(str)
    pre = z["pre_pb"][:, 0, :].astype(np.float32)
    true = z["pert_pb"][:, 0, :].astype(np.float32) - pre
    gidx = {g: i for i, g in enumerate(genes)}
    pats = [c.split("__")[0] for c in conds]

    by_cond: dict[str, list[str]] = {}
    for f in glob.glob(os.path.join(a.gen_dir, "gen_*_s*.txt")):
        mt = SAMPLE_RE.match(os.path.basename(f))
        if mt:
            by_cond.setdefault(mt.group(1), []).append(f)

    rows_all, gene_all, pair_all = [], [], []
    pair_ids, pair_cond = [], []
    for i, c in enumerate(conds):
        fl = sorted(by_cond.get(c, []))
        if not fl:
            continue
        for f in fl:
            with open(f, encoding="utf-8", errors="replace") as fh:
                items = parse_gene_list(fh.read())[0]
            if not items:
                continue
            up = sum(1 for s, _ in items if s > 0)
            dn = len(items) - up
            seen_up = 0
            seen_dn = 0
            k = len(pair_ids)
            n = 0
            for s, g in items:
                gi = gidx.get(g)
                if gi is None:
                    continue
                if s > 0:
                    seen_up += 1
                    r = seen_up
                else:
                    seen_dn += 1
                    r = seen_dn
                rows_all.append([1.0 if s > 0 else 0.0, float(r), float(up), float(dn)]
                                + [0.0] * 7 + [1.0] + [float(pre[i, gi])])
                gene_all.append(gi)
                pair_all.append(k)
                n += 1
            if n:
                pair_ids.append(k)
                pair_cond.append(i)

    if not rows_all:
        print("no features", file=sys.stderr)
        return 1
    X = np.asarray(rows_all, dtype=np.float32)
    gene_all = np.asarray(gene_all)
    pair_all = np.asarray(pair_all)
    pair_cond = np.asarray(pair_cond)

    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    pat_of_pair = np.array([pats[c] for c in pair_cond])
    print(f"samples {X.shape}, pairs {len(pair_ids)}, patients {len(set(pat_of_pair.tolist()))}")

    uniq = sorted(set(pat_of_pair.tolist()))
    rng = np.random.default_rng(a.seed)
    rng.shuffle(uniq)
    folds = np.array_split(np.array(uniq), a.folds)

    results = []
    for fi, hold in enumerate(folds):
        hold = set(hold.tolist())
        tr_pair = ~np.isin(pair_all, [k for k, p in enumerate(pat_of_pair) if p in hold])
        te_pair = ~tr_pair
        net = torch.nn.Sequential(
            torch.nn.BatchNorm1d(13), torch.nn.Linear(13, 32), torch.nn.ReLU(),
            torch.nn.Linear(32, 32), torch.nn.ReLU(),
            torch.nn.Linear(32, 32), torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
        )
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        Xt = torch.tensor(Xn[tr_pair]); yt = torch.tensor(true[pair_cond[pair_all[tr_pair]], gene_all[tr_pair]])
        net.train()
        n = Xt.shape[0]
        for _ in range(a.updates):
            idx = torch.randint(0, n, (min(a.batch, n),))
            pred = net(Xt[idx]).squeeze(-1)
            yb = yt[idx]
            w = torch.where(pred.abs() > yb.abs(), torch.full_like(yb, a.alpha), torch.ones_like(yb))
            loss = (w * (pred - yb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pred_te = net(torch.tensor(Xn[te_pair])).squeeze(-1).numpy()
        pred_row = np.full(Xn.shape[0], np.nan, np.float32)
        pred_row[te_pair] = pred_te

        r_m, r_p, cos_real, cos_shuf = [], [], [], []
        te_pairs = sorted(set(pair_all[te_pair].tolist()))
        for k in te_pairs:
            cond_i = int(pair_cond[k])
            sel = te_pair & (pair_all == k)
            if sel.sum() < 10:
                continue
            gi = gene_all[sel]
            pred_vec = np.zeros(len(genes), np.float32)
            true_vec = np.zeros(len(genes), np.float32)
            np.add.at(pred_vec, gi, pred_row[sel])
            true_vec[gi] = true[cond_i, gi]
            m = true_vec != 0
            if m.sum() < 10:
                continue
            r_m.append(pearson(pred_vec[m], true_vec[m]))
            same = [j for j in range(len(conds)) if pats[j] == pats[cond_i] and j != cond_i]
            if same:
                r_p.append(pearson(true[same].mean(0)[m], true_vec[m]))
                other = [j for j in range(len(conds)) if pats[j] != pats[cond_i]]
                if other:
                    jj = int(np.random.default_rng(cond_i).integers(len(other)))
                    cos_real.append(cosine(pred_vec[m], true_vec[m]))
                    cos_shuf.append(cosine(pred_vec[m], true[other[jj]][m]))
        results.append({"fold": fi, "holdout": sorted(hold),
                        "n_pairs": int(len(te_pairs)),
                        "r_model": float(np.nanmean(r_m)) if r_m else None,
                        "r_prior": float(np.nanmean(r_p)) if r_p else None,
                        "ab_auc": auc_score(cos_real, cos_shuf) if cos_real else None,
                        "n_ab": len(cos_real)})
        print(json.dumps(results[-1], ensure_ascii=False))

    out = {"folds": results, "summary": {
        "r_model_mean": float(np.nanmean([r["r_model"] for r in results if r["r_model"] is not None])),
        "r_prior_mean": float(np.nanmean([r["r_prior"] for r in results if r["r_prior"] is not None])),
        "ab_auc_mean": float(np.nanmean([r["ab_auc"] for r in results if r["ab_auc"] is not None])),
    }}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps(out["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

