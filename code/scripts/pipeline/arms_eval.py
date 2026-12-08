"""E-77 · 三臂反事实的 10 程序有符号支持度比较（CPU）。

对每个留出条件（P12/P13/P16 × 5 细胞类型）比较三条生成列表：
  chemotherapy / chemo_pd1(化疗+替雷利珠单抗) / pd1(替雷利珠单抗单药)

支持度定义沿用 program_eval.py：
    support_s = Σ_{(sign,g) ∈ list, g ∈ s} sign / rank        (rank 从 1 起)
极性按 cellline_ho 在留出条件上的标定翻转（polarity_eval.py 的 flip 分支），
因为留出条件上 flip 后 r_listed 明显更高（见 qc/polarity_arms.json）。

主假设（配对，n=15）：PD-1 单药臂在 ifng_18 / cytolytic / t_cell_inflamed
三个 T 细胞相关程序上的支持度高于化疗臂 → 单侧精确符号检验。
附带描述性对照：chemo_damage / apoptosis 应偏化疗臂；combo 臂居中。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cellgemma_qa.output_qa import parse_gene_list  # noqa: E402

HOLD = ("P12", "P13", "P16")
CELLTYPES = ("Bcell", "Epithelial", "Myeloid", "Stromal", "Tcell")
ARMS = ("chemotherapy", "chemo_pd1", "pd1")
HYP = ("ifng_18", "cytolytic", "t_cell_inflamed")
EXTRA = ("chemotherapy_damage", "apoptosis", "proliferation")

DEFAULT_NPZ = "/work/datasets/atlas-zuominglei/pairs/micro_pairs.npz"
DEFAULT_GEN = "/work/projects/zuominglei/runs/gen_arms"
DEFAULT_OUT = "/work/projects/zuominglei/qc/arms_eval.json"


def binom_p(k: int, n: int, side: str = "greater") -> float:
    """精确二项检验（p=0.5），n≤15，无需 scipy。"""
    if n == 0:
        return float("nan")
    from math import comb

    def pmf(i: int) -> float:
        return comb(n, i) / 2.0 ** n

    p_ge = sum(pmf(i) for i in range(k, n + 1))
    p_le = sum(pmf(i) for i in range(0, k + 1))
    if side == "greater":
        return float(min(1.0, p_ge))
    if side == "less":
        return float(min(1.0, p_le))
    return float(min(1.0, 2 * min(p_ge, p_le)))


def support(items: list[tuple[int, str]], sig: set[str], flip: bool) -> tuple[float, int]:
    """有符号支持度 Σ s/rank，返回 (support, 命中基因数)。"""
    tot, hit = 0.0, 0
    for rank, (s, g) in enumerate(items, start=1):
        if g in sig:
            tot += s / rank
            hit += 1
    return (-tot if flip else tot), hit


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=DEFAULT_NPZ)
    ap.add_argument("--gen-dir", default=DEFAULT_GEN)
    ap.add_argument("--signatures", default="code/scripts/pipeline/signatures.json")
    ap.add_argument("--polarity", default="/work/projects/zuominglei/qc/polarity_arms.json")
    ap.add_argument("--flip", default="auto", choices=("auto", "true", "false"))
    ap.add_argument("--min-bytes", type=int, default=3000,
                    help="小于该字节数的生成文件视为退化输出，排除出配对分析")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    flip = None
    pol_sel = None
    if args.flip == "auto":
        try:
            pol = json.load(open(args.polarity, encoding="utf-8"))
            best = max(
                (v for k, v in pol.items() if isinstance(v, dict) and v.get("r_listed") is not None),
                key=lambda v: v["r_listed"],
            )
            # polarity_eval 只按排名（r_listed）选分支：留出条件上 flip 更优
            pol_sel = {k: v for k, v in pol.items() if v is best}
            flip = "flip" in next(iter(pol_sel))
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 读极性标定失败({exc})，默认 flip=True", flush=True)
            flip = True
    else:
        flip = args.flip == "true"

    z = np.load(args.pairs, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    gidx = {g: i for i, g in enumerate(genes)}
    pid = np.array([str(p) for p in z["pid"]])
    ct = np.array([str(c) for c in z["celltype"]])
    pre = np.asarray(z["pre_pb"], dtype=np.float32).reshape(len(pid), -1)
    pert = np.asarray(z["pert_pb"], dtype=np.float32).reshape(len(pid), -1)

    conds = sorted({f"{p}__{c}" for p, c in zip(pid, ct) if p in HOLD})
    sigs_raw = json.load(open(args.signatures, encoding="utf-8"))
    sigs = {k: {g for g in v if g in gidx} for k, v in sigs_raw.items()}
    progs = list(sigs)

    gen_dir = Path(args.gen_dir)
    rows: list[dict] = []
    stat = {a: {"n_items": [], "listed": []} for a in ARMS}
    lists: dict[tuple[str, str], set[str]] = {}
    sgns: dict[tuple[str, str], dict[str, int]] = {}
    missing = []
    for cond in conds:
        p, c = cond.split("__")
        m = (pid == p) & (ct == c)
        true_delta = (pert[m] - pre[m]).mean(0)
        for arm in ARMS:
            f = gen_dir / arm / f"gen_{cond}_s0.txt"
            if not f.exists():
                missing.append({"file": str(f), "reason": "absent"})
                continue
            size = f.stat().st_size
            if size < args.min_bytes:
                # 立即 EOS 的空/残列表：不进主分析（会系统性压低该臂支持度）
                missing.append({"file": str(f), "reason": "degenerate", "bytes": size})
                continue
            items, _ = parse_gene_list(f.read_text(encoding="utf-8", errors="replace"))
            sup = {}
            hit = {}
            for pr in progs:
                s, h = support(items, sigs[pr], flip)
                sup[pr] = s
                hit[pr] = h
            stat[arm]["n_items"].append(len(items))
            stat[arm]["listed"].append({g for _, g in items})
            lists[(cond, arm)] = {g for _, g in items}
            sgns[(cond, arm)] = {g: s for s, g in items}
            rows.append({"cond": cond, "arm": arm, "n_items": len(items),
                         "support": sup, "hits": hit,
                         "true": {pr: float(true_delta[[gidx[g] for g in sigs[pr]]].mean())
                                  if sigs[pr] else float("nan") for pr in progs}})

    if not rows:
        raise SystemExit("no generated files found")

    idx = {(r["cond"], r["arm"]): r for r in rows}
    conds_ok = [c for c in conds if all((c, a) in idx for a in ARMS)]
    print(f"conditions with all 3 arms: {len(conds_ok)}/{len(conds)}  flip={flip}", flush=True)
    if not conds_ok:
        raise SystemExit("三臂齐全的条件为 0，生成还没到可评阶段")

    def series(cond: str, arm: str, pr: str) -> float:
        return idx[(cond, arm)]["support"][pr]

    arms_summary = {}
    for arm in ARMS:
        per = {pr: np.array([series(c, arm, pr) for c in conds_ok]) for pr in progs}
        arms_summary[arm] = {
            "programs": {pr: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))
                              if len(v) > 1 else 0.0, "n": int(len(v))}
                         for pr, v in per.items()},
            "n_items_median": float(np.median(stat[arm]["n_items"])) if stat[arm]["n_items"] else 0.0,
            "n_items_mean": float(np.mean(stat[arm]["n_items"])) if stat[arm]["n_items"] else 0.0,
            "n_files_used": len(stat[arm]["n_items"]),
            "coverage": {pr: float(np.mean([
                len(sigs[pr] & stat[arm]["listed"][i]) / max(1, len(sigs[pr]))
                for i in range(len(stat[arm]["listed"]))])) for pr in progs},
        }

    def paired(a: str, b: str) -> dict:
        out = {}
        for pr in progs:
            d = np.array([series(c, a, pr) - series(c, b, pr) for c in conds_ok])
            nz = d[d != 0]
            k = int((d > 0).sum())
            n = int(len(nz))
            k_nz = int((nz > 0).sum())
            out[pr] = {
                "mean_diff": float(d.mean()),
                "median_diff": float(np.median(d)),
                "n_pos": k, "n_neg": int((d < 0).sum()), "n_tie": int((d == 0).sum()),
                "sign_concordance": float(k / len(d)) if len(d) else float("nan"),
                "sign_concordance_nonzero": float(k_nz / n) if n else float("nan"),
                "p_one_sided": binom_p(k_nz, n, "greater"),
                "p_two_sided": binom_p(k_nz, n, "two-sided"),
            }
        return out

    pairs = {
        "pd1_vs_chemo": paired("pd1", "chemotherapy"),
        "combo_vs_chemo": paired("chemo_pd1", "chemotherapy"),
        "combo_vs_pd1": paired("chemo_pd1", "pd1"),
    }

    # 真值参照（观察性，不是反事实）：实际接受治疗的 Δ = pert - pre
    ref = {pr: float(np.mean([idx[(c, ARMS[0])]["true"][pr] for c in conds_ok])) for pr in progs}
    ref_corr = {}
    for arm in ARMS:
        ls, ts = [], []
        for pr in progs:
            v = float(np.mean([series(c, arm, pr) for c in conds_ok]))
            ls.append(v)
            ts.append(ref[pr])
        if np.std(ls) > 0 and np.std(ts) > 0:
            ref_corr[arm] = float(np.corrcoef(ls, ts)[0, 1])

    # 三臂列表本身的重叠度：检验「模型是否真的区分了方案」
    def overlap(a: str, b: str) -> dict:
        js, sa = [], []
        for c in conds_ok:
            A, B = lists[(c, a)], lists[(c, b)]
            js.append(len(A & B) / max(1, len(A | B)))
            sh = A & B
            if sh:
                sa.append(float(np.mean([1.0 if sgns[(c, a)][g] == sgns[(c, b)][g] else 0.0
                                         for g in sh])))
        return {"jaccard_mean": float(np.mean(js)) if js else float("nan"),
                "same_sign_rate_mean": float(np.mean(sa)) if sa else float("nan")}

    div = {"chemo_vs_pd1": overlap("chemotherapy", "pd1"),
           "chemo_vs_combo": overlap("chemotherapy", "chemo_pd1"),
           "combo_vs_pd1": overlap("chemo_pd1", "pd1")}

    hyp = {}
    for pr in HYP:
        d = pairs["pd1_vs_chemo"][pr]
        hyp[pr] = {"mean_diff": d["mean_diff"], "sign_concordance": d["sign_concordance"],
                   "p_one_sided": d["p_one_sided"], "supported": bool(
                       d["mean_diff"] > 0 and d["p_one_sided"] < 0.05)}
    all_three = sum(1 for c in conds_ok
                    if all(series(c, "pd1", pr) > series(c, "chemotherapy", pr) for pr in HYP))
    n_hyp_ok = sum(v["supported"] for v in hyp.values())

    res = {
        "meta": {
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "pairs": args.pairs, "gen_dir": str(gen_dir),
            "n_conditions": len(conds_ok), "conditions": conds_ok,
            "flip": bool(flip), "polarity_choice": list(pol_sel) if pol_sel else None,
            "support_def": "sum over listed program genes of sign/rank, sign-flipped by "
                           "cellline_ho holdout polarity",
        },
        "arms": arms_summary,
        "arm_divergence": div,
        "paired": pairs,
        "hypothesis": {
            "programs": list(HYP), "per_program": hyp,
            "n_programs_supported": int(n_hyp_ok),
            "n_conditions_all3_positive": int(all_three),
            "verdict": "supported" if n_hyp_ok == len(HYP) and all_three >= 10 else
                       ("partial" if n_hyp_ok >= 1 else "not supported"),
        },
        "reference_true_delta": {"program_mean_delta": ref,
                                 "list_vs_true_corr": ref_corr,
                                 "note": "observational treated delta; no counterfactual GT"},
        "per_condition": [{"cond": r["cond"], "arm": r["arm"], "n_items": r["n_items"],
                           "support": r["support"]} for r in rows],
    }
    if missing:
        res["excluded"] = missing
        res["meta"]["n_excluded"] = len(missing)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)

    print(f"flip={flip}  hypothesis={res['hypothesis']['verdict']} "
          f"({n_hyp_ok}/{len(HYP)} programs, all3 {all_three}/{len(conds_ok)})", flush=True)
    for pr in progs:
        row = []
        for arm in ARMS:
            row.append(f"{arms_summary[arm]['programs'][pr]['mean']:+.3f}")
        d = pairs["pd1_vs_chemo"][pr]
        print(f"{pr:22s} " + " ".join(row) +
              f"  pd1-chemo={d['mean_diff']:+.3f} p1={d['p_one_sided']:.3f}", flush=True)
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
