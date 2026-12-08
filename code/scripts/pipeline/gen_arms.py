"""E-77 · 三臂反事实生成：化疗 / 化疗+PD-1 / PD-1 单药。

对 15 个留出条件（P12/P13/P16 × 5 种细胞类型）各生成 3 条基因列表：
  arm1 chemotherapy  : 铂类细胞毒化疗
  arm2 chemo_pd1     : 化疗 + 替雷利珠单抗（抗 PD-1）
  arm3 pd1           : 替雷利珠单抗单药

Source 用该条件的 pre 伪 bulk（组内 micro pseudobulk 均值）；
先验 x_base = max(0, pre + Δ̄_celltype)，Δ̄_celltype 由**训练病人**同细胞类型
的平均扰动效应给出（regime=cellline，k_source=1000）。

固定 T=0.7、seed=0、max_new_tokens=2048、batch=2，每个条件一条样本。
输出：projects/zuominglei/runs/gen_arms/<arm>/gen_<pid>__<ct>_s0.txt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cellgemma_qa.prompt import build_drug_text, build_prompt  # noqa: E402

HOLD = ("P12", "P13", "P16")
CELLTYPES = ("Bcell", "Epithelial", "Myeloid", "Stromal", "Tcell")

ARMS: dict[str, dict[str, str]] = {
    "chemotherapy": {
        "name": "chemotherapy",
        "description": "platinum-based cytotoxic chemotherapy",
    },
    "chemo_pd1": {
        "name": "chemotherapy + tislelizumab",
        "description": (
            "platinum-based chemotherapy plus anti-PD-1 monoclonal antibody"
        ),
    },
    "pd1": {
        "name": "tislelizumab",
        "description": "anti-PD-1 monoclonal antibody checkpoint inhibitor",
    },
}

DEFAULT_NPZ = "/work/datasets/atlas-zuominglei/pairs/micro_pairs.npz"
DEFAULT_OUT = "/work/projects/zuominglei/runs/gen_arms"
DEFAULT_MODEL = "/work/model/weights"


def arm_text(arm: str, pid: str, ct: str) -> str:
    """按 Table M.1 字段顺序组装扰动块；抗体无 SMILES，沿用既往脚本的 None。"""
    spec = ARMS[arm]
    return build_drug_text(
        spec["name"],
        None,
        "clinical standard dose",
        description=spec["description"],
        cell_name=f"patient-derived {ct} cells (treatment-naive NSCLC, {pid})",
    )


def load_groups(npz: str):
    z = np.load(npz, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    pid = np.array([str(p) for p in z["pid"]])
    ct = np.array([str(c) for c in z["celltype"]])
    pre = np.asarray(z["pre_pb"], dtype=np.float32).reshape(len(pid), -1)
    pert = np.asarray(z["pert_pb"], dtype=np.float32).reshape(len(pid), -1)
    delta = (pert - pre).astype(np.float32)

    groups: dict[str, list[int]] = {}
    for i, (p, c) in enumerate(zip(pid, ct)):
        if p in HOLD:
            groups.setdefault(f"{p}__{c}", []).append(i)

    # Δ̄_cell：训练病人（非留出）同细胞类型的平均扰动效应
    prior: dict[str, np.ndarray] = {}
    for c in CELLTYPES:
        m = (ct == c) & ~np.isin(pid, HOLD)
        if m.any():
            prior[c] = delta[m].mean(0)
    return genes, pre, groups, prior


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--k-source", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个条件（冒烟）")
    ap.add_argument("--min-bytes", type=int, default=0,
                    help="已存在但小于该字节数的文件视为坏输出（立即 EOS 的空列表），重跑")
    ap.add_argument("--attempt-seeds", default="",
                    help="逗号分隔的 seed 序列；给出多个即进入重采样模式（batch=1）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"未知 arm: {a}")

    genes, pre, groups, prior = load_groups(args.npz)
    conds = sorted(groups)
    if args.limit:
        conds = conds[: args.limit]
    print(f"genes={len(genes)} holdout_conditions={len(conds)} arms={arms}", flush=True)
    print("prior celltypes: " + ", ".join(f"{c}({len(v)})" for c, v in prior.items()),
          flush=True)

    out_root = Path(args.out)
    todo = []
    for arm in arms:
        d = out_root / arm
        d.mkdir(parents=True, exist_ok=True)
        for key in conds:
            f = d / f"gen_{key}_s0.txt"
            if f.exists() and f.stat().st_size >= args.min_bytes:
                continue
            todo.append((arm, key))
    print(f"{len(todo)} generations to run (min_bytes={args.min_bytes})", flush=True)
    if not todo:
        return 0

    # 先组装 prompt，检查长度；GPU 加载前就能发现字段/顺序问题
    built = []
    for arm, key in todo:
        pid, ct = key.split("__")
        idx = groups[key]
        src = pre[idx].mean(0)
        x_base = np.clip(src + prior[ct], 0, None)
        p = build_prompt(arm_text(arm, pid, ct), genes, src,
                         prior_expr=x_base, regime="cellline",
                         k_source=args.k_source)
        built.append((arm, key, p))
    lens = [len(p) for _, _, p in built]
    print(f"prompt chars: min={min(lens)} max={max(lens)}", flush=True)
    if args.dry_run:
        for arm, key, p in built[:2]:
            print("=" * 30, arm, key, "=" * 30)
            print(p[:1200])
        return 0

    from scripts.infer import generate_batch, load_model  # noqa: PLC0415

    t0 = time.time()
    tok, model = load_model(args.model, "auto")
    print(f"[model] loaded in {time.time() - t0:.1f}s", flush=True)
    (out_root / "prompts").mkdir(exist_ok=True)
    for arm, key, p in built:
        (out_root / "prompts" / f"{arm}__{key}.txt").write_text(p, encoding="utf-8")

    bs = max(1, args.batch)
    attempt_seeds = [int(s) for s in args.attempt_seeds.split(",") if s.strip() != ""]
    if len(attempt_seeds) > 1:
        # 重采样模式：某些条件在 seed=0 下第一两个 token 就 EOS（空列表），
        # 换 seed 逐个试，取第一个 >= min_bytes 的结果；全失败则留最长的一次。
        manifest = (out_root / "_resample_manifest.jsonl").open("a", encoding="utf-8")
        n_done = 0
        for arm, key, p in built:
            target = out_root / arm / f"gen_{key}_s0.txt"
            prev = target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
            best_text, best_seed, accepted = prev, ("prev" if prev else None), False
            if len(prev) >= args.min_bytes:
                accepted = True
            for seed in attempt_seeds:
                if accepted:
                    break
                t1 = time.time()
                text = generate_batch(tok, model, [p], n_samples=1,
                                      max_new_tokens=args.max_new_tokens,
                                      seed=seed, batch_size=1)[0]
                text = text if isinstance(text, str) else "".join(text)
                if len(text) > len(best_text):
                    best_text, best_seed = text, seed
                if len(text) >= args.min_bytes:
                    accepted = True
                    break
                print(f"  retry {arm}/{key} seed={seed} -> {len(text)}B "
                      f"({time.time() - t1:.0f}s)", flush=True)
            (out_root / arm / f"gen_{key}_s0.txt").write_text(best_text, encoding="utf-8")
            rec = {"arm": arm, "cond": key, "seed": best_seed,
                   "bytes": len(best_text), "accepted": accepted}
            manifest.write(json.dumps(rec, ensure_ascii=False) + "\n")
            manifest.flush()
            n_done += 1
            print(f"[{n_done}/{len(built)}] {arm}/{key} seed={best_seed} "
                  f"{len(best_text)}B accepted={accepted}", flush=True)
        manifest.close()
        print(f"done {n_done} files in {(time.time() - t0) / 60:.1f} min", flush=True)
        return 0

    n_done = 0
    for start in range(0, len(built), bs):
        chunk = built[start:start + bs]
        prompts = [p for _, _, p in chunk]
        t1 = time.time()
        gens = generate_batch(tok, model, prompts, n_samples=1,
                              max_new_tokens=args.max_new_tokens,
                              seed=args.seed, batch_size=len(prompts))
        for (arm, key, _), text in zip(chunk, gens):
            (out_root / arm / f"gen_{key}_s0.txt").write_text(
                text if isinstance(text, str) else "".join(text), encoding="utf-8")
        n_done += len(chunk)
        dt = time.time() - t1
        print(f"[{n_done}/{len(built)}] {chunk[-1][1]} batch={dt:.1f}s "
              f"total={(time.time() - t0) / 60:.1f}min", flush=True)
    print(f"done {n_done} files in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
