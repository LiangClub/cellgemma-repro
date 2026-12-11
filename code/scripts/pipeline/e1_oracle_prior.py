# -*- coding: utf-8 -*-
'''E1: efficacy-conditioned prior -- oracle ceiling diagnostic.

Question: if we KNEW each patient's efficacy class at inference time, would a
class-conditional prior d_bar (MPR vs non-MPR) beat the single pooled prior?
If the oracle gain is tiny, the D2 (p_hat-mixed) variant cannot work.

Outputs: reports/e1_oracle_prior.json  (+ markdown table on stdout)
'''
import csv, glob, json, os, sys
import numpy as np

sys.path.insert(0, "/work/code")
from cellgemma_qa.decoder import Decoder
from cellgemma_qa.output_qa import parse_gene_list

W = "/work"
PB = f"{W}/datasets/atlas-zuominglei/pairs/cohort_pairs.npz"
LAB = f"{W}/datasets/atlas-zuominglei/qc/labels.csv"
DEC = f"{W}/model/decoders_local/final_a_v2u1000"
GEN_DIRS = [f"{W}/runs/final/gen_a_train", f"{W}/runs/final/gen_a_hold"]
OUT = f"{W}/reports/e1_oracle_prior.json"


def load_labels():
    lab = {}
    with open(LAB, newline="") as f:
        for r in csv.DictReader(f):
            e = (r.get("effect") or "").strip()
            lab[r["patient"]] = 1 if e in ("MPR", "pCR") else (0 if e in ("non-MPR", "NMPR") else None)
    return lab


def cond_lists(cond):
    out = []
    for d in GEN_DIRS:
        out += sorted(glob.glob(os.path.join(d, f"gen_{cond}_s*.txt")))
    return out


def pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def boot_ci(x, n=2000, seed=0):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if x.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, x.size), replace=True).mean(1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def main():
    z = np.load(PB, allow_pickle=True)
    genes = np.asarray(z["genes"]).astype(str)
    pre = np.asarray(z["pre_pb"], dtype=np.float64).reshape(len(z["conds"]), -1)
    post = np.asarray(z["pert_pb"], dtype=np.float64).reshape(len(z["conds"]), -1)
    conds = [str(c) for c in z["conds"]]
    gidx = {g: i for i, g in enumerate(genes)}
    lab = load_labels()
    dec = Decoder.from_dir(DEC)

    # condition -> (patient, pre, post)
    C = {}
    for i, c in enumerate(conds):
        p = c.split("__")[0]
        C[c] = dict(patient=p, pre=pre[i], post=post[i], delta=post[i] - pre[i], cls=lab.get(p))

    labeled = sorted({v["patient"] for v in C.values() if v["cls"] is not None})
    paired = sorted({v["patient"] for v in C.values() if v["cls"] is not None})
    print(f"labeled patients with conditions: {len(paired)} -> {paired}")

    def prior(patients, exclude):
        ds = [C[c]["delta"] for c in C if C[c]["patient"] in patients and C[c]["patient"] != exclude]
        return np.mean(ds, axis=0) if ds else None

    # --- prior diagnostics (pooled over all labeled patients, LOO per patient) ---
    mpr = {p for p in labeled if lab[p] == 1}
    non = {p for p in labeled if lab[p] == 0}
    d_mpr = prior(mpr, None); d_non = prior(non, None)
    diag = dict(
        n_mpr=len(mpr), n_nonmpr=len(non),
        corr_mpr_non=pearson(d_mpr, d_non),
        rel_l2_diff=float(np.linalg.norm(d_mpr - d_non) / (np.linalg.norm(d_mpr) + 1e-12)),
        mean_abs_mpr=float(np.mean(np.abs(d_mpr))),
        mean_abs_non=float(np.mean(np.abs(d_non))),
    )
    print("prior diag:", json.dumps(diag, ensure_ascii=False, indent=2))

    # --- per-patient oracle evaluation ---
    rows = []
    for p in paired:
        cls = lab[p]
        pr_pool = prior(set(labeled), p)
        pr_cls = prior(mpr if cls == 1 else non, p)
        if pr_pool is None or pr_cls is None:
            continue
        for c in [c for c in C if C[c]["patient"] == p]:
            files = cond_lists(c)
            if not files:
                continue
            for f in files:
                txt = open(f, encoding="utf-8", errors="replace").read()
                items, _ = parse_gene_list(txt)
                items = [(s, g) for (s, g) in items if g in gidx]
                if len(items) < 20:
                    continue
                true_d = C[c]["delta"]
                for arm, pr in (("pooled", pr_pool), ("oracle_class", pr_cls)):
                    xb = np.clip(C[c]["pre"] + pr, 0.0, None)
                    res = dec.reconstruct(items, gidx, xb, task_index=7,
                                          rank_scope="sign", sign_clamp=True)
                    delta_hat = np.asarray(res["delta"], dtype=np.float64).reshape(-1)
                    idx = [gidx[g] for (_, g) in items]
                    d_pred = (xb[idx] - C[c]["pre"][idx]) + delta_hat[idx]
                    rows.append(dict(
                        patient=p, cls=cls, cond=c, arm=arm, n=len(items),
                        r_listed=pearson(d_pred, true_d[idx]),
                        r_model_only=pearson(delta_hat[idx], C[c]["post"][idx] - xb[idx]),
                    ))
    # aggregate
    def agg(arm):
        v = [r["r_listed"] for r in rows if r["arm"] == arm and np.isfinite(r["r_listed"])]
        m = [r["r_model_only"] for r in rows if r["arm"] == arm and np.isfinite(r["r_model_only"])]
        return dict(n=len(v), mean_r_listed=float(np.mean(v)) if v else float("nan"),
                    ci=boot_ci(v), mean_r_model_only=float(np.mean(m)) if m else float("nan"))

    a_pool, a_orc = agg("pooled"), agg("oracle_class")
    # paired diff per (patient, cond, file order)
    keys = {}
    for r in rows:
        keys.setdefault((r["patient"], r["cond"], r["arm"]), []).append(r["r_listed"])
    diffs = []
    for (p, c, arm), vals in keys.items():
        pass
    # simpler: pair by (cond, index-in-cond)
    per_cond = {}
    for r in rows:
        per_cond.setdefault((r["cond"], r["arm"]), []).append(r["r_listed"])
    for (c, arm), vals in list(per_cond.items()):
        if arm == "pooled":
            o = per_cond.get((c, "oracle_class"))
            if o and len(o) == len(vals):
                diffs += [b - a for a, b in zip(vals, o)]
    out = dict(diag=diag, pooled=a_pool, oracle_class=a_orc,
               delta_r_listed=float(np.mean(diffs)) if diffs else float("nan"),
               delta_ci=boot_ci(diffs) if diffs else (float("nan"), float("nan")),
               n_pairs=len(diffs), per_row=rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "per_row"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
