#!/usr/bin/env python3
"""虚拟细胞报告（L1/L2/L3）：输入一个病人的治疗前伪 bulk，输出三层证据 + 中文报告。

本脚本把 `docs/75-virtual-cell-product.md` 的产品定义落成一个可直接运行的演示：

    L1  有符号候选基因列表（top-N up / top-N down，带名次，标注是否落在该病人的 Source 内）；
    L2  10 个免疫/增殖程序的**方向 + 支持度**（极性标定后），r 与 p 直接取
        `program_eval_flip.json`（缺失时现场计算）；
    L3  与两条免训练基线的并排对比：`mean-shift`（同病人留一 Δ 均值）与
        `meanrev`（同病人均值 − 该组基线，即「回归到均值」）。

输入
----
``--pairs``    伪 bulk npz（``genes`` / ``pre_pb`` / ``pert_pb`` / ``conds``，可选 ``pid`` / ``celltype``）；
``--gen-dir``  生成列表目录（``gen_<cond>_s*.txt``，内容形如 ``+GENE -GENE ...``）；
目标病人三选一：
  ``--patient P12 --celltype Tcell``   该病人×细胞类型的全部条件聚合（产品口径：病人级伪 bulk）；
  ``--condition P12__Tcell``           同上，显式写前缀；
  ``--condition P12__Tcell__001``      单个条件（与 ``program_eval_flip.json`` 的标定口径完全一致）。

输出
----
``--out <dir>``：``report.json`` + ``report.md``（中文）。

口径（必须与 docs/75 一致）
--------------------------
* 只输出**排序 + 方向 + 支持度**，不输出绝对 LFC、不预测疗效；
* 极性按 ``program_eval_flip.json`` 的约定：程序分 = ``−Σ sign/(rank+1)``
  （该 decoder 的列表符号与 ``pert − pre`` 方向相反，见 `docs/65` §8）；
* 任何缺失/退化输入都写进 ``warnings``，报告照常产出，绝不静默插补；
* CPU / numpy only，不触碰 GPU。

用法
----
    python code/scripts/product/virtual_cell_report.py \
        --pairs datasets/atlas-zuominglei/pairs/micro_pairs.npz \
        --gen-dir datasets/atlas-zuominglei/pairs/gen_micro \
        --patient P12 --celltype Tcell \
        --out projects/zuominglei/product/p12_tcell
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def _first_existing(paths) -> str:
    """The script may be copied to /tmp inside the container: fall back to the repo (/work)."""
    for p in paths:
        if p and os.path.exists(p):
            return p
    return paths[0]


DEFAULT_SIGS = _first_existing([
    os.path.join(REPO, "code", "scripts", "pipeline", "signatures.json"),
    os.path.join(os.getcwd(), "code", "scripts", "pipeline", "signatures.json"),
    "/work/code/scripts/pipeline/signatures.json",
])
DEFAULT_PEVAL = _first_existing([
    os.path.join(REPO, "projects", "zuominglei", "qc", "program_eval_flip.json"),
    os.path.join(os.getcwd(), "projects", "zuominglei", "qc", "program_eval_flip.json"),
    "/work/projects/zuominglei/qc/program_eval_flip.json",
])
SCHEMA = "cellgemma.virtual_cell_report/1"

# Same token grammar as code/cellgemma_qa/output_qa.py and product/rank_report.py.
_GENE_TOKEN = re.compile(r"([+-])\s*([A-Za-z0-9][A-Za-z0-9\-\.@]{0,24})")

DISCLAIMER = ("本报告为**研究用途 / 非诊断用途**（research use only, not for diagnostic use）的方法学演示，"
              "不是诊断结论、不构成任何临床决策依据；"
              "所有排序与方向均为模型输出，未经前瞻性验证。")
LIMITS = [
    "不输出绝对 LFC / 逐基因效应量：程序层 r≈0.2、p≈0.07（`program_eval_flip.json`），"
    "L2 属**探索性**，只能当方向假设，不能当结论。",
    "不预测疗效：疗效概率由治疗前基线模型独立承担（`docs/74`），本报告不与其混算。",
    "L1 的名次是**生成列表自己的顺序**，不是效应量；列表只覆盖约 5–10% 的基因。",
    "L3 的「观测 Δ」只在回顾性场景存在（本演示数据集同时有 pre/post）；真实产品输入没有 post，"
    "L3 只剩「模型 vs 两条基线」的预测值对比。",
    "反事实（同一病人同时接受两种方案）没有 ground truth，L3 仅做符号合理性与跨条件一致性核查。",
]


# --------------------------------------------------------------------------- io
def parse_gene_list(text: str) -> tuple[list[tuple[int, str]], int]:
    """Parse ``+GENE -GENE ...`` into [(sign, gene)]; first occurrence within a list wins."""
    items: list[tuple[int, str]] = []
    invalid = 0
    for m in _GENE_TOKEN.finditer(text or ""):
        sign_s, gene = m.group(1), m.group(2).upper()
        if not re.fullmatch(r"[A-Z][A-Z0-9\-\.@]{0,24}", gene):
            invalid += 1
            continue
        items.append((1 if sign_s == "+" else -1, gene))
    return items, invalid


def load_pairs(path: str, warnings: list[str]):
    z = np.load(path, allow_pickle=True)
    genes = [str(g).upper() for g in z["genes"]]
    conds = [str(c) for c in z["conds"]]
    pre = np.asarray(z["pre_pb"], dtype=np.float32).reshape(len(conds), -1)
    pert = np.asarray(z["pert_pb"], dtype=np.float32).reshape(len(conds), -1)
    if pre.shape[1] != len(genes):
        raise SystemExit(f"pre_pb width {pre.shape[1]} != n_genes {len(genes)}")
    pid = [str(p) for p in z["pid"]] if "pid" in z.files else [c.split("__")[0] for c in conds]
    ct = [str(c) for c in z["celltype"]] if "celltype" in z.files else [c.split("__")[1] for c in conds]
    n_zero = int((pre.sum(1) == 0).sum())
    if n_zero:
        warnings.append(f"{n_zero}/{len(conds)} 个条件的 pre_pb 全为 0（该条件无可用基线）")
    return genes, pre, pert, conds, pid, ct


def load_programs(path: str, warnings: list[str]) -> dict[str, list[str]]:
    if not os.path.exists(path):
        raise SystemExit(f"programs json not found: {path}")
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    progs = {k: [g.upper() for g in v] for k, v in raw.items()
             if not k.startswith("_") and isinstance(v, list) and v}
    if not progs:
        raise SystemExit(f"no usable program in {path}")
    return progs


def load_program_eval(path: str, warnings: list[str]) -> dict | None:
    """r/p per program from program_eval_flip.json (r computed on the *flipped* score)."""
    if not path or not os.path.exists(path):
        warnings.append(
            f"program_eval_flip.json 不存在（{path or '未指定'}）：r/p 改为现场计算（同一 flip 约定，置换检验）"
        )
        return None
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    out = {}
    for k, v in raw.items():
        if not isinstance(v, dict):
            continue
        r = v.get("r_flipped", v.get("r"))
        p = v.get("p_perm", v.get("p"))
        if r is None:
            continue
        out[k] = {"r_flipped": float(r), "p_perm": None if p is None else float(p),
                  "n": v.get("n")}
    if not out:
        warnings.append("program_eval_flip.json 里没有可解析的 r：r/p 改为现场计算")
        return None
    return out


def group_of(cond: str) -> str:
    parts = cond.split("__")
    return "__".join(parts[:2]) if len(parts) >= 2 else cond


# ----------------------------------------------------------------- list handling
_FILE_CACHE: dict[str, list[tuple[int, str]]] = {}


def read_list_file(path: str) -> list[tuple[int, str]]:
    """Parse one list file, memoised on the real path (gen_micro is a wall of symlinks)."""
    key = os.path.realpath(path)
    if key not in _FILE_CACHE:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            _FILE_CACHE[key], _bad = parse_gene_list(fh.read())
    return _FILE_CACHE[key]


def lists_for_rows(rows, conds, gen_dir, glob_pat, warnings, label) -> list[list[tuple[int, str]]]:
    """All sample lists for the given condition rows (deduplicated by real file)."""
    seen: set[str] = set()
    out: list[list[tuple[int, str]]] = []
    for i in rows:
        files = sorted(glob.glob(os.path.join(gen_dir, glob_pat.format(cond=conds[i]))))
        if not files:
            # group-level list dirs (e.g. gen_oracle) carry one file per patient×celltype
            g = group_of(conds[i])
            if g != conds[i]:
                files = sorted(glob.glob(os.path.join(gen_dir, glob_pat.format(cond=g))))
        if not files:
            warnings.append(f"{label}: 条件 {conds[i]} 没有匹配 {glob_pat} 的列表文件，跳过")
            continue
        for f in files:
            rk = os.path.realpath(f)
            if rk in seen:
                continue
            seen.add(rk)
            items = read_list_file(f)
            if items:
                out.append(items)
            else:
                warnings.append(f"{label}: {os.path.basename(f)} 解析为空列表，跳过")
    return out


def consensus(lists: list[list[tuple[int, str]]], g2i: dict[str, int],
              genes: list[str]) -> dict:
    """Majority-sign consensus over the sample lists, ranked by earliest position.

    Returns ``items`` [(sign, gene)] in consensus order, ``rank_of`` (1-based list
    position, min over samples), ``sign_frac`` (fraction of samples voting with the
    consensus sign) and the conflict count.
    """
    votes: dict[int, int] = defaultdict(int)
    per_sign: dict[int, list[int]] = defaultdict(list)
    pos: dict[int, list[int]] = defaultdict(list)
    for items in lists:
        local: dict[int, tuple[int, int]] = {}
        for r, (s, g) in enumerate(items, 1):
            j = g2i.get(g)
            if j is None or j in local:
                continue
            local[j] = (s, r)
        for j, (s, r) in local.items():
            votes[j] += s
            per_sign[j].append(s)
            pos[j].append(r)
    rank_of: dict[int, int] = {}
    merged: list[tuple[int, str]] = []
    for j in sorted((j for j in votes if votes[j] != 0),
                    key=lambda j: (min(pos[j]), j)):
        sign = 1 if votes[j] > 0 else -1
        rank_of[j] = min(pos[j])
        merged.append((sign, genes[j]))
    n_conflict = sum(1 for j in votes if votes[j] == 0)
    sign_frac = {j: float(np.mean([1.0 if s == np.sign(votes[j]) else 0.0 for s in ss]))
                 for j, ss in per_sign.items() if ss and votes[j] != 0}
    return {"items": merged, "rank_of": rank_of, "sign_frac": sign_frac,
            "n_conflict": n_conflict, "n_listed": sum(len(x) for x in lists)}


# ---------------------------------------------------------------------- programs
def program_scores(items, rank_of, progs, g2i, polarity: str) -> dict[str, dict]:
    """Per-program list score ``w = Σ sign/(rank+1)``, then the polarity flip.

    The sign convention is the one calibrated in ``program_eval_flip.json``:
    the raw list sign is *inverted* w.r.t. ``pert − pre`` (docs/65 §8), so the
    reported score is ``−w``.  ``as-listed`` keeps ``+w`` and reports ``−r``
    (exactly the same information, opposite sign convention).
    """
    sign_of = {g2i[g]: s for s, g in items}
    prog_idx = {k: np.array([g2i[g] for g in v if g in g2i], dtype=int) for k, v in progs.items()}
    out = {}
    for k, idx in prog_idx.items():
        w = 0.0
        w_abs = 0.0
        n_hit = 0
        for j in idx:
            if j not in sign_of:
                continue
            n_hit += 1
            term = 1.0 / (rank_of.get(j, 1) + 1.0)
            w += sign_of[j] * term
            w_abs += term
        sgn = -1.0 if polarity == "flipped" else 1.0
        out[k] = {
            "score": sgn * w,
            "score_raw": w,
            "support_weight": w_abs,
            "n_genes": int(len(progs[k])),
            "n_hit": n_hit,
            "frac_hit": (n_hit / len(progs[k])) if progs[k] else None,
        }
    return out


def confidence_of(r: float | None, p: float | None) -> str:
    """A/B/C/D support tier from the cohort-level calibration statistic."""
    if r is None:
        return "D"
    ar = abs(r)
    if p is not None and p <= 0.05 and ar >= 0.20:
        return "A"
    if p is not None and p <= 0.10 and ar >= 0.15:
        return "B"
    if p is not None and p <= 0.20 and ar >= 0.10:
        return "C"
    return "D"


TIER_TEXT = {
    "A": "显著且够强（p≤0.05, |r|≥0.20）",
    "B": "边缘显著（p≤0.10, |r|≥0.15）",
    "C": "弱支持（p≤0.20, |r|≥0.10）",
    "D": "不构成方向声明（探索性）",
}


# ------------------------------------------------------------------------- utils
def pearson(a, b) -> float | None:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return None
    return float(np.corrcoef(a[m], b[m])[0, 1])


def fmt(x, nd: int = 3) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "是" if x else "否"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{float(x):.{nd}f}"


def fmt_d(x, nd: int = 5) -> str:
    return "n/a" if x is None else f"{float(x):+.{nd}f}"


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, help="伪 bulk npz（genes/pre_pb/pert_pb/conds）")
    ap.add_argument("--gen-dir", required=True, help="生成列表目录（gen_<cond>_s*.txt）")
    ap.add_argument("--patient", default="", help="病人 ID，如 P12")
    ap.add_argument("--celltype", default="", help="细胞类型，如 Tcell")
    ap.add_argument("--condition", default="", help="P12__Tcell（聚合）或 P12__Tcell__001（单条件）")
    ap.add_argument("--programs", default=DEFAULT_SIGS, help="程序基因集 json")
    ap.add_argument("--program-eval", default=DEFAULT_PEVAL, help="program_eval_flip.json（r/p 来源）")
    ap.add_argument("--polarity", default="flipped", choices=["flipped", "as-listed"],
                    help="flipped = program_eval_flip.json 的约定（默认）")
    ap.add_argument("--top-n", type=int, default=30, help="L1 每个方向的候选数")
    ap.add_argument("--source-k", type=int, default=1000, help="Source = 基线表达 top-k")
    ap.add_argument("--sample-glob", default="gen_{cond}_s*.txt")
    ap.add_argument("--min-tokens", type=int, default=50,
                    help="共识列表 token 数低于此值视为「生成退化」并告警（默认 50）")
    ap.add_argument("--no-retrospective", action="store_true",
                    help="即使 npz 里有 post，也不做回顾性核查（纯产品口径）")
    ap.add_argument("--perm", type=int, default=2000, help="现场计算 r/p 时的置换次数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="输出目录（report.json + report.md）")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()

    t0 = time.time()
    warnings: list[str] = []
    rng = np.random.default_rng(args.seed)

    genes, pre, pert, conds, pid, ct = load_pairs(args.pairs, warnings)
    g2i = {g: i for i, g in enumerate(genes)}
    progs = load_programs(args.programs, warnings)
    peval = load_program_eval(args.program_eval, warnings)

    # ---------------- target selection
    idx_all = np.arange(len(conds))
    if args.condition:
        want = args.condition.strip()
        if want in conds:
            rows = [conds.index(want)]
            mode = "condition"
            label = want
        else:
            rows = [i for i, c in enumerate(conds) if c.startswith(want + "__") or c == want]
            mode = "group"
            label = want
    elif args.patient and args.celltype:
        label = f"{args.patient}__{args.celltype}"
        rows = [i for i, c in enumerate(conds) if group_of(c) == label]
        mode = "group"
    elif args.patient:
        raise SystemExit("--patient 需要同时给 --celltype（或直接用 --condition）")
    else:
        raise SystemExit("必须给 --patient + --celltype，或 --condition")
    if not rows:
        raise SystemExit(f"没有匹配的条件：{label}（前 5 个条件示例：{conds[:5]}）")

    rows = [int(i) for i in rows]
    n_genes = len(genes)

    def delta_mean(idx) -> np.ndarray:
        """Mean of ``pert - pre`` over the given condition rows (chunked, float64)."""
        idx = np.asarray(list(idx), dtype=int)
        acc = np.zeros(n_genes, dtype=np.float64)
        for s in range(0, len(idx), 256):
            blk = idx[s:s + 256]
            acc += (pert[blk].astype(np.float64) - pre[blk]).sum(0)
        return acc / max(1, len(idx))

    def pre_mean(idx) -> np.ndarray:
        return pre[np.asarray(list(idx), dtype=int)].mean(0, dtype=np.float64)

    pre_c = pre_mean(rows)
    delta_c = delta_mean(rows)
    pid_c = pid[rows[0]]
    ct_c = ct[rows[0]]

    # ---------------- lists (target group) + consensus
    lists = lists_for_rows(rows, conds, args.gen_dir, args.sample_glob, warnings, label)
    if not lists:
        raise SystemExit(f"{label} 没有任何可用列表，无法出报告")
    cons = consensus(lists, g2i, genes)
    if "oracle" in os.path.basename(os.path.normpath(args.gen_dir)):
        warnings.append(
            f"列表目录 {args.gen_dir} 形如 gen_oracle：这是**标签上限参考**，不是 CellGemma 生成结果；"
            "L1/L2/L3 只能用于「上限对照」，不能当产品输出解读"
        )
    items, rank_of = cons["items"], cons["rank_of"]
    n_listed, n_unique = cons["n_listed"], len(rank_of)
    if cons["n_conflict"]:
        warnings.append(f"{label}: {cons['n_conflict']} 个基因在样本列表之间符号冲突，不计入方向声明")
    M = len(lists)
    if M < 2:
        warnings.append(
            f"{label}: 只有 {M} 条（去重后的）列表，样本均值化/不确定性不可估；"
            "该数据集的 gen_* 均为 symlink，同病人同细胞类型共享同一条 M3 列表"
        )
    n_up = sum(1 for s, _ in items if s > 0)
    n_dn = len(items) - n_up
    cap_note = f"list 共 {len(items)} 条 token（up {n_up} / down {n_dn}）"
    list_degenerate = len(items) < max(1, args.min_tokens)
    if list_degenerate:
        warnings.append(
            f"{label}: 共识列表只有 {len(items)} 条 token（阈值 {args.min_tokens}）——**疑似生成退化**；"
            "L1 只能给出这少数候选、L2 的程序命中为 0、L3 的 CellGemma 列恒为 0。"
            "请检查该组在 gen 目录里的列表文件（本仓库 `gen_micro`/`gen_ot`/`gen_v2` 多指向 "
            "`gen_cellline_m3` 的共享列表，部分分组只有几字节），或改用 `--gen-dir gen_oracle` 看上限参考"
        )

    # ---------------- source = top-k by the patient's own baseline
    src_order = np.argsort(-pre_c, kind="mergesort")
    src_set = set(int(j) for j in src_order[: max(1, args.source_k)])
    src_rank = {int(j): r + 1 for r, j in enumerate(src_order)}

    # ---------------- L1
    top_n = max(1, args.top_n)
    l1_up, l1_dn = [], []
    dir_rank = {1: 0, -1: 0}
    for sign, gene in items:
        j = g2i[gene]
        dir_rank[sign] += 1
        bucket = l1_up if sign > 0 else l1_dn
        if len(bucket) >= top_n:
            continue
        bucket.append({
            "rank": dir_rank[sign],
            "list_rank": rank_of.get(j),
            "gene": gene,
            "direction": "up" if sign > 0 else "down",
            "score": float(sign / np.sqrt(max(1, dir_rank[sign]))),
            "in_source": bool(j in src_set),
            "source_rank": src_rank.get(j),
            "baseline_expr": float(pre_c[j]),
            "sample_sign_agreement": float(cons["sign_frac"].get(j, 1.0)),
        })
    in_src = sum(1 for j in rank_of if j in src_set)
    l1 = {
        "description": ("有符号候选；名次 = 共识列表自己的顺序（不是效应量）；"
                        f"in_source = 落在该病人基线 top-{args.source_k} 内"),
        "source_k": args.source_k,
        "coverage": {
            "n_listed_tokens": n_listed,
            "n_unique_listed": n_unique,
            "n_direction_conflicts": cons["n_conflict"],
            "listed_in_source": in_src,
            "frac_of_source": in_src / max(1, len(src_set)),
            "frac_of_all_genes": n_unique / max(1, len(genes)),
            "n_genes": len(genes),
        },
        "up": l1_up,
        "down": l1_dn,
    }

    # ---------------- group-level profiles (slope fitting / polarity check / live r)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(conds):
        groups[group_of(c)].append(i)
    prof: dict[str, dict] = {}
    for gk, rws in groups.items():
        gl = lists_for_rows(rws, conds, args.gen_dir, args.sample_glob, [], gk)
        if not gl:
            continue
        gc = consensus(gl, g2i, genes)
        prof[gk] = {
            "pre": pre_mean(rws),
            "delta": delta_mean(rws),
            "score": program_scores(gc["items"], gc["rank_of"], progs, g2i, args.polarity),
            "n_lists": len(gl),
            "n_rows": len(rws),
        }
    scores = program_scores(items, rank_of, progs, g2i, args.polarity)
    if label not in prof:
        prof[label] = {"pre": pre_c, "delta": delta_c, "score": scores,
                       "n_lists": M, "n_rows": len(rows)}

    prog_keys = [k for k in progs if k in scores]
    prog_idx = {k: np.array([g2i[g] for g in progs[k] if g in g2i], dtype=int) for k in prog_keys}
    for gk, d in prof.items():
        d["obs"] = {k: (float(d["delta"][prog_idx[k]].mean()) if prog_idx[k].size else None)
                    for k in prog_keys}

    # ---------------- L2 (target group) + live r/p fallback
    if peval is None:
        others0 = [gk for gk in prof if gk != label]
        peval = {}
        for k in prog_keys:
            fit = [g for g in others0 if prof[g]["obs"].get(k) is not None]
            xs = np.array([prof[g]["score"][k]["score"] for g in fit], dtype=np.float64)
            ys = np.array([prof[g]["obs"][k] for g in fit], dtype=np.float64)
            r = pearson(xs, ys)
            p = None
            if r is not None and args.perm > 0 and xs.size >= 8:
                perm = np.array([abs(pearson(rng.permutation(xs), ys) or 0.0)
                                 for _ in range(args.perm)])
                p = float((np.sum(perm >= abs(r)) + 1) / (len(perm) + 1))
            peval[k] = {"r_flipped": r, "p_perm": p, "n": int(xs.size), "source": "computed"}

    l2_rows = []
    for k in prog_keys:
        sc = scores[k]
        ev = peval.get(k, {})
        r_flip = ev.get("r_flipped")
        p = ev.get("p_perm")
        # peval holds r computed on the FLIPPED score, so it matches polarity=flipped
        # as-is; the as-listed convention is its exact negation.
        sign_flip = 1.0 if args.polarity == "flipped" else -1.0
        r = None if r_flip is None else sign_flip * float(r_flip)
        tier = confidence_of(r, p)
        direction_from_score = "up" if sc["score"] > 0 else ("down" if sc["score"] < 0 else "flat")
        row = {
            "program": k,
            "direction": (direction_from_score
                          if (tier in ("A", "B", "C") and direction_from_score != "flat")
                          else "uncertain"),
            "direction_from_score": direction_from_score,
            "score": sc["score"],
            "score_raw": sc["score_raw"],
            "support_weight": sc["support_weight"],
            "n_genes": sc["n_genes"],
            "n_hit": sc["n_hit"],
            "frac_hit": sc["frac_hit"],
            "r": r,
            "p": p,
            "r_flipped_source": r_flip,
            "n_calib": ev.get("n"),
            "confidence": tier,
            "confidence_text": TIER_TEXT[tier],
            "calibration_source": ev.get("source", "program_eval_flip.json"),
        }
        obs = prof.get(label, {}).get("obs", {}).get(k)
        if not args.no_retrospective and obs is not None:
            row["retrospective"] = {
                "observed_delta": obs,
                "sign_ok": (None if direction_from_score == "flat"
                            else bool(np.sign(obs) == np.sign(sc["score"]))),
                "note": "回顾性核查（仅本数据集有 post）；真实产品输入没有此项，不参与任何参数拟合",
            }
        l2_rows.append(row)
    l2_rows.sort(key=lambda d: (-abs(d["r"]) if d["r"] is not None else 0.0))
    n_directional = sum(1 for d in l2_rows if d["direction"] != "uncertain")
    l2 = {
        "description": ("10 个程序的方向 + 支持度；r/p 为队列级标定统计（极性按 %s），"
                        "方向由本病人列表的分值符号给出；confidence ≤ C 才给方向声明，D 记 uncertain"
                        % args.polarity),
        "polarity": args.polarity,
        "polarity_note": "flipped = 列表符号取反（与 program_eval_flip.json 一致，见 docs/65 §8）",
        "n_directional": n_directional,
        "programs": l2_rows,
    }

    # ---------------- L3: model vs mean-shift vs meanrev
    same = [i for i in idx_all if pid[i] == pid_c and i not in set(rows)]
    prior_vec = delta_mean(same) if len(same) else None
    mr_vec = (pre_mean(same) - pre_c) if len(same) else None
    if prior_vec is None:
        warnings.append(f"{label}: 该病人没有其它条件，mean-shift 无法留一构建；"
                        "改用全队列 Δ 均值（会用到其他病人，仅作演示）")
        prior_vec = delta_mean(range(len(conds)))
    if mr_vec is None:
        warnings.append(f"{label}: 该病人没有其它条件，meanrev 无法构建（同病人均值缺失），置 None")

    others = [gk for gk in prof if gk != label]
    l3_rows = []
    pred_model, pred_prior, pred_mr, obs_v = [], [], [], []
    for k in prog_keys:
        if not prog_idx[k].size:
            continue
        fit_groups = [g for g in others if prof[g]["obs"].get(k) is not None]
        xs = np.array([prof[g]["score"][k]["score"] for g in fit_groups], dtype=np.float64)
        ys = np.array([prof[g]["obs"][k] for g in fit_groups], dtype=np.float64)
        denom = float(np.sum(xs ** 2))
        slope = float(np.sum(xs * ys) / denom) if denom > 1e-12 and xs.size >= 8 else None
        pm = None if slope is None else slope * scores[k]["score"]
        obs = float(delta_c[prog_idx[k]].mean())
        pp = float(prior_vec[prog_idx[k]].mean())
        pr = None if mr_vec is None else float(mr_vec[prog_idx[k]].mean())
        l3_rows.append({
            "program": k,
            "model": pm,
            "mean_shift": pp,
            "meanrev": pr,
            "observed": obs,
            "model_minus_mean_shift": None if pm is None else pm - pp,
            "model_minus_meanrev": None if (pm is None or pr is None) else pm - pr,
            "slope_score_to_delta": slope,
            "n_fit_groups": int(xs.size),
            "n_genes": int(prog_idx[k].size),
        })
        if pm is not None:
            pred_model.append(pm)
        pred_prior.append(pp)
        if pr is not None:
            pred_mr.append(pr)
        obs_v.append(obs)
    obs_v = np.array(obs_v)
    l3_metrics = {}
    for name, arr in (("model", pred_model), ("mean_shift", pred_prior), ("meanrev", pred_mr)):
        a = np.array(arr, dtype=np.float64)
        if a.size != obs_v.size or a.size < 3:
            l3_metrics[name] = {"pearson": None, "sign_acc": None, "mae": None, "n": int(a.size)}
            continue
        l3_metrics[name] = {
            "pearson": pearson(a, obs_v),
            "sign_acc": float(np.mean(np.sign(a) == np.sign(obs_v))),
            "mae": float(np.mean(np.abs(a - obs_v))),
            "n": int(a.size),
        }
    inc = {}
    for base in ("mean_shift", "meanrev"):
        m0, b0 = l3_metrics.get("model", {}), l3_metrics.get(base, {})
        if m0.get("pearson") is not None and b0.get("pearson") is not None:
            inc[base] = {
                "delta_r": m0["pearson"] - b0["pearson"],
                "delta_sign_acc": (None if (m0.get("sign_acc") is None or b0.get("sign_acc") is None)
                                   else m0["sign_acc"] - b0["sign_acc"]),
            }
    l3 = {
        "description": ("同一病人上三条路径的程序层 Δ 并排：CellGemma 分值经逐程序斜率映射到 Δ 单位"
                        "（斜率只用其它组拟合，目标组不参与）；mean-shift = 同病人留一 Δ 均值；"
                        "meanrev = 同病人均值基线 − 该组基线。单位同 pre/pert（log1p 归一化）。"),
        "n_groups_fit": len(others),
        "rows": l3_rows,
        "metrics": l3_metrics,
        "increment_vs_baseline": inc,
    }

    # ---------------- polarity live check (sign only, no fitting)
    pol = {"flipped": [0, 0], "as-listed": [0, 0]}
    for gk, d in prof.items():
        for k in prog_keys:
            s = d["score"][k]["score"]
            y = d["obs"].get(k)
            if y is None or s == 0:
                continue
            pol["flipped"][0] += int(np.sign(s) == np.sign(y))
            pol["flipped"][1] += 1
            pol["as-listed"][0] += int(np.sign(-s) == np.sign(y))
            pol["as-listed"][1] += 1

    qc = {
        "n_genes": len(genes),
        "n_conditions_in_npz": len(conds),
        "n_groups": len(prof),
        "target_mode": mode,
        "target": label,
        "patient": pid_c,
        "celltype": ct_c,
        "n_rows_in_target": len(rows),
        "n_lists": M,
        "list_tokens": len(items),
        "list_side_counts": {"up": n_up, "down": n_dn},
        "list_file_note": cap_note,
        "list_degenerate": bool(list_degenerate),
        "min_tokens": args.min_tokens,
        "source_k": args.source_k,
        "polarity": args.polarity,
        "polarity_live_check": {
            "flipped_sign_acc": pol["flipped"][0] / max(1, pol["flipped"][1]),
            "as_listed_sign_acc": pol["as-listed"][0] / max(1, pol["as-listed"][1]),
            "n_pairs": pol["flipped"][1],
            "note": "池化（组 × 程序）符号一致率，含目标组；仅用于确认 flip 约定，不参与任何拟合",
        },
        "program_eval_source": ("program_eval_flip.json"
                                if os.path.exists(args.program_eval) else "computed"),
        "truncation": {"top_n": top_n, "listed_tokens": len(items)},
        "runtime_s": round(time.time() - t0, 2),
    }

    payload = {
        "schema": SCHEMA,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "inputs": {
            "pairs": args.pairs,
            "gen_dir": args.gen_dir,
            "programs": args.programs,
            "program_eval": args.program_eval if os.path.exists(args.program_eval) else None,
            "target": {"mode": mode, "patient": args.patient or pid_c,
                       "celltype": args.celltype or ct_c, "condition": args.condition or None},
        },
        "L1_candidates": l1,
        "L2_programs": l2,
        "L3_baselines": l3,
        "qc": qc,
        "limitations": LIMITS,
        "disclaimer": DISCLAIMER,
        "warnings": warnings,
    }

    out_json = args.out_json or os.path.join(args.out, "report.json")
    out_md = args.out_md or os.path.join(args.out, "report.md")
    os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, default=float)

    md = render_markdown(payload)
    os.makedirs(os.path.dirname(os.path.abspath(out_md)) or ".", exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as fh:
        fh.write(md)

    print(f"[virtual_cell_report] {label}: L1 {len(l1_up)}up/{len(l1_dn)}down, "
          f"L2 {n_directional}/{len(l2_rows)} directional, "
          f"L3 r_model={fmt(l3_metrics['model']['pearson'])} "
          f"mean_shift={fmt(l3_metrics['mean_shift']['pearson'])} "
          f"meanrev={fmt(l3_metrics['meanrev']['pearson'])}")
    print(f"[virtual_cell_report] wrote {out_json} and {out_md} ({time.time() - t0:.1f}s)")
    return 0


# ---------------------------------------------------------------------- markdown
def render_markdown(p: dict) -> str:
    l1, l2, l3, qc = p["L1_candidates"], p["L2_programs"], p["L3_baselines"], p["qc"]
    L: list[str] = []
    L.append(f"# 虚拟细胞报告 · {qc['target']}\n")
    L.append(f"> {p['disclaimer']}\n")
    L.append(f"- 生成时间：{p['created']}")
    L.append(f"- 病人 / 细胞类型：`{qc['patient']}` / `{qc['celltype']}`"
             f"（{qc['n_rows_in_target']} 个条件聚合，{qc['n_lists']} 条列表）")
    L.append(f"- 伪 bulk：`{p['inputs']['pairs']}`（{qc['n_genes']:,} 基因 / "
             f"{qc['n_conditions_in_npz']:,} 条件）")
    L.append(f"- 列表目录：`{p['inputs']['gen_dir']}`"
             + ("（⚠ **标签上限参考 gen_oracle，不是模型输出**）"
                if "oracle" in os.path.basename(os.path.normpath(p['inputs']['gen_dir'])) else ""))
    L.append(f"- 程序集：`{p['inputs']['programs']}`；标定：`{qc['program_eval_source']}`\n")

    # ---- headline conclusions
    top = [d for d in l2["programs"] if d["r"] is not None][:3]
    L.append("## 1. 结论摘要\n")
    if qc.get("list_degenerate"):
        L.append(f"- ⚠️ **生成列表退化**：该分组只有 {qc['list_tokens']} 条 token（阈值 {qc['min_tokens']}）。"
                 "L1 只能给出这少数候选、L2 十程序命中为 0、L3 的 CellGemma 列为 0 —— "
                 "**本报告在该分组上没有可用的模型信号**，请先修数据生成，或改用 `--gen-dir gen_oracle` 看上限。\n")
    if top:
        best = top[0]
        L.append(f"- **L2 最强程序**：`{best['program']}`，方向 **{_dir_cn(best['direction'])}**"
                 f"（分值 {best['score']:+.3f}，r={fmt(best['r'])}，p={fmt(best['p'])}，"
                 f"置信度 {best['confidence']}：{best['confidence_text']}）。")
        n_conf = sum(1 for d in l2["programs"] if d["confidence"] in ("A", "B", "C"))
        weak = "、".join(f"`{d['program']}` r={fmt(d['r'])}"
                        for d in l2["programs"] if d["confidence"] == "D")
        L.append(f"- 10 个程序里 **{l2['n_directional']} 个**给出了非「不确定」的方向，"
                 f"达 A/B/C 级的有 {n_conf} 个（分值为 0 时方向一律记 uncertain，即便 r 达标）；"
                 f"其余（{weak or '无'}）按探索性处理，不出方向。")
    L.append(f"- **L1**：清单共 {l1['coverage']['n_unique_listed']:,} 个基因，"
             f"覆盖该病人 Source（top-{l1['source_k']}）的 "
             f"{l1['coverage']['frac_of_source']:.1%}；报告给出 top-{qc['truncation']['top_n']} up / down。")
    m = l3["metrics"]
    L.append(f"- **L3（回顾性）**：10 个程序上 CellGemma 分值 vs 观测 Δ 的 r={fmt(m['model']['pearson'])}，"
             f"mean-shift {fmt(m['mean_shift']['pearson'])}，meanrev {fmt(m['meanrev']['pearson'])}；"
             f"符号一致率 {fmt(m['model']['sign_acc'])} / {fmt(m['mean_shift']['sign_acc'])} / "
             f"{fmt(m['meanrev']['sign_acc'])}。")
    pol = qc["polarity_live_check"]
    ok = pol["flipped_sign_acc"] > pol["as_listed_sign_acc"]
    L.append(f"- **极性核查**：池化符号一致率 flipped {pol['flipped_sign_acc']:.3f} vs "
             f"as-listed {pol['as_listed_sign_acc']:.3f}（n={pol['n_pairs']} 个「组×程序」）→ "
             f"{'取反约定成立' if ok else '取反约定**不成立**，需重新标定'}。\n")

    # ---- L1
    L.append("## 2. L1 · 有符号候选\n")
    cov = l1["coverage"]
    L.append(f"列表 token {cov['n_listed_tokens']:,} 条、去重 {cov['n_unique_listed']:,} 基因"
             f"（占全基因 {cov['frac_of_all_genes']:.1%}）；其中 {cov['listed_in_source']} 个落在 "
             f"Source top-{l1['source_k']}（{cov['frac_of_source']:.1%} 的 Source）。"
             + (f"跨样本符号冲突 {cov['n_direction_conflicts']} 个（已剔除）。"
                if cov["n_direction_conflicts"] else "")
             + "\n")
    L.append("名次 = 共识列表自己的顺序；`score` = 方向内 `±1/√rank`（只用于排序，**不是效应量**）。\n")
    for side, key, title, num in (("up", "up", "上调候选", "1"), ("down", "down", "下调候选", "2")):
        rows = l1[key]
        L.append(f"### 2.{num} {title}（top {len(rows)}）\n")
        L.append("| # | 基因 | list_rank | score | 在 Source | Source 名次 | 基线表达 | 样本同号率 |")
        L.append("|---:|---|---:|---:|---|---:|---:|---:|")
        for d in rows:
            L.append(f"| {d['rank']} | {d['gene']} | {d['list_rank']} | {d['score']:+.3f} | "
                     f"{fmt(d['in_source'])} | {fmt(d['source_rank'])} | "
                     f"{d['baseline_expr']:.3f} | {d['sample_sign_agreement']:.2f} |")
        L.append("")

    # ---- L2
    L.append("## 3. L2 · 程序层方向与支持度\n")
    n_calib = l2["programs"][0]["n_calib"] if l2["programs"] else None
    L.append(f"极性约定：**{l2['polarity']}**（{l2['polarity_note']}）。"
             f"程序分 = `Σ sign/(rank+1)` 后按约定取号；r/p 为队列级标定（n={fmt(n_calib)} 个条件），"
             "方向由**本病人列表**的分值符号给出。\n")
    L.append("| 程序 | 方向 | 分值 | 命中/程序基因 | r | p | 置信度 | 回顾性观测Δ | 符号对 |")
    L.append("|---|---|---:|---:|---:|---:|---|---:|---|")
    for d in l2["programs"]:
        ret = d.get("retrospective") or {}
        L.append(f"| `{d['program']}` | {_dir_cn(d['direction'])} | {d['score']:+.3f} | "
                 f"{d['n_hit']}/{d['n_genes']} | {fmt(d['r'])} | {fmt(d['p'])} | "
                 f"{d['confidence']} | {fmt_d(ret.get('observed_delta'))} | "
                 f"{_sign_cn(ret.get('sign_ok'))} |")
    L.append("")
    L.append("置信度：A = p≤0.05 且 |r|≥0.20；B = p≤0.10 且 |r|≥0.15；C = p≤0.20 且 |r|≥0.10；"
             "D = 不构成方向声明（`uncertain`）。**本队列没有任何程序达到 A**，"
             "因此 L2 整体按**探索性**解读。\n")

    # ---- L3
    L.append("## 4. L3 · 与 mean-shift / meanrev 基线并排\n")
    L.append("三条路径都落在同一病人、同一程序层，单位为 pre/pert 的 log1p 归一化尺度。"
             "CellGemma 的分值无量纲，报告用**其它组**拟合的逐程序斜率映射到 Δ 单位"
             "（目标组不参与拟合）。\n")
    L.append("| 程序 | CellGemma | mean-shift | meanrev | 观测 Δ | 模型−ms | 模型−mr |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for d in l3["rows"]:
        L.append(f"| `{d['program']}` | {fmt_d(d['model'])} | {fmt_d(d['mean_shift'])} | "
                 f"{fmt_d(d['meanrev'])} | {fmt_d(d['observed'])} | "
                 f"{fmt_d(d['model_minus_mean_shift'])} | {fmt_d(d['model_minus_meanrev'])} |")
    L.append("")
    mm, mp, mr = m["model"], m["mean_shift"], m["meanrev"]
    L.append("| 指标 | CellGemma | mean-shift | meanrev |")
    L.append("|---|---:|---:|---:|")
    L.append(f"| Pearson r（10 程序，vs 观测） | {fmt(mm['pearson'])} | {fmt(mp['pearson'])} | "
             f"{fmt(mr['pearson'])} |")
    L.append(f"| 符号一致率 | {fmt(mm['sign_acc'])} | {fmt(mp['sign_acc'])} | {fmt(mr['sign_acc'])} |")
    L.append(f"| MAE（Δ 单位） | {fmt(mm['mae'])} | {fmt(mp['mae'])} | {fmt(mr['mae'])} |")
    L.append("")
    if l3["increment_vs_baseline"]:
        parts = []
        for base, d in l3["increment_vs_baseline"].items():
            s = f"{base}: Δr={d['delta_r']:+.3f}"
            if d.get("delta_sign_acc") is not None:
                s += f"、Δ符号率={d['delta_sign_acc']:+.3f}"
            parts.append(s)
        L.append(f"增量：{'；'.join(parts)}。n=10 个程序，任何单个 r 的置信区间都很宽，"
                 "这里的差值只作方向参考，**不作为「模型赢了基线」的证据**。\n")

    # ---- limits
    L.append("## 5. 限制与声明\n")
    for x in p["limitations"]:
        L.append(f"- {x}")
    L.append("")
    L.append(f"> {p['disclaimer']}\n")
    if p["warnings"]:
        L.append("## 6. warnings\n")
        for w in p["warnings"]:
            L.append(f"- {w}")
        L.append("")
    return "\n".join(L)


def _dir_cn(d: str) -> str:
    return {"up": "↑ 上调", "down": "↓ 下调", "uncertain": "不确定", "flat": "无方向"}.get(d, d)


def _sign_cn(v) -> str:
    if v is None:
        return "n/a"
    return "✓" if v else "✗"


if __name__ == "__main__":
    raise SystemExit(main())
