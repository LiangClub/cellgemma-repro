"""按真实 |delta| 分箱看「文本列表符号」准确率：判定 sign 争议（artefact vs real）在自有数据上成立与否。"""
from __future__ import annotations
import argparse, glob, json, os
import numpy as np

RE = None


def parse_list(text: str) -> list[tuple[int, str]]:
    out = []
    for tok in text.replace("\n", " ").split():
        if len(tok) > 1 and tok[0] in "+-" and tok[1].isalpha():
            out.append((1 if tok[0] == "+" else -1, tok[1:].upper()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    z = np.load(args.pairs, allow_pickle=True)
    genes = np.array([str(g) for g in z["genes"]], dtype=object)
    idx = {g: i for i, g in enumerate(genes)}
    conds = [str(c) for c in z["conds"]]
    pre = z["pre_pb"]; pert = z["pert_pb"]
    if pre.ndim == 3:
        pre = pre[:, 0, :]; pert = pert[:, 0, :]
    true = pert - pre
    bins = [(0, 0.01), (0.01, 0.05), (0.05, 0.1), (0.1, 0.3), (0.3, 1e9)]
    acc = {b: [0, 0] for b in bins}
    acc_all = [0, 0]
    per_cond = []
    for i, c in enumerate(conds):
        files = sorted(glob.glob(os.path.join(args.gen_dir, f"gen_{c}_s*.txt")))
        if not files:
            continue
        signs = {}
        for f in files:
            for s, g in parse_list(open(f, encoding="utf-8", errors="replace").read()):
                signs[g] = s          # 后出现覆盖先出现（与论文一致）
        t = true[i]
        for g, s in signs.items():
            j = idx.get(g)
            if j is None:
                continue
            d = t[j]
            acc_all[0] += int(np.sign(d) == s)
            acc_all[1] += 1
            for b in bins:
                if b[0] <= abs(d) < b[1]:
                    acc[b][0] += int(np.sign(d) == s)
                    acc[b][1] += 1
                    break
        per_cond.append({"cond": c, "n_listed": len(signs), "mean_abs_delta": float(np.mean(np.abs(t)))})
    res = {"n_cond": len(per_cond), "overall": {"ok": acc_all[0], "n": acc_all[1],
                                               "acc": acc_all[0] / max(1, acc_all[1])},
           "by_abs_delta": [{"bin": f"[{b[0]}, {b[1] if b[1] < 1e8 else 'inf'})",
                             "ok": acc[b][0], "n": acc[b][1], "acc": acc[b][0] / acc[b][1] if acc[b][1] else None} for b in bins]}
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, "sign_by_delta.json"), "w"), indent=1)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
