
"""尾部符号翻转审计（复现 subho004/cellgemma-teardown 的发现）：
对每个生成列表，比较「列表里写的符号」与「decoder 解码出的 δ 符号」，
按名次四分位统计不一致率。若尾部（后 25%）显著高于头部 → 该 decoder 在长尾处会把符号翻掉。
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, "/work/code")
from cellgemma_qa.decoder import Decoder
from cellgemma_qa.output_qa import parse_gene_list

OUT = "/work/projects/zuominglei/reports/tail_flip_audit.json"
cases = [
    ("cellline_ho", "data/curated/zuominglei/pairs/gen_cellline_queue", "model/decoders_local/zuominglei/cellline_ho"),
]
z = np.load("data/curated/zuominglei/pairs/cohort_pairs_v2.npz", allow_pickle=True)
genes = [str(g) for g in z["genes"]]
g2i = {g.upper(): i for i, g in enumerate(genes)}
pre = np.asarray(z["pre_pb"], float).reshape(len(z["conds"]), -1)
delta = np.asarray(z["pert_pb"], float).reshape(len(z["conds"]), -1) - pre
conds = [str(c) for c in z["conds"]]

res = {}
for name, gen_dir, dec_dir in cases:
    dec = Decoder.from_dir(dec_dir)
    buckets = {0: [0, 0], 1: [0, 0], 2: [0, 0], 3: [0, 0]}
    for ci, c in enumerate(conds):
        items = []
        for f in sorted(glob.glob(f"{gen_dir}/gen_{c}_s*.txt")):
            items += parse_gene_list(open(f, encoding="utf-8", errors="replace").read())[0]
        if not items:
            continue
        td = delta[ci]
        prior = (delta.sum(0) - td) / max(1, len(delta) - 1)
        xb = np.clip(pre[ci] + prior, 0, None)
        res_dec = dec.reconstruct(items, g2i, xb, 0, rank_scope="sign", sign_clamp=True)
        dv = res_dec["delta"]
        n = len(items)
        for pos, (sgn, g) in enumerate(items):
            gi = g2i.get(g.upper())
            d = float(dv[gi]) if gi is not None else None
            if d is None or abs(d) < 1e-9:
                continue
            q = min(3, int(pos / n * 4))
            buckets[q][1] += 1
            if np.sign(d) != sgn:
                buckets[q][0] += 1
    res[name] = {f"q{q}": {"flip": v[0], "n": v[1], "rate": (v[0] / v[1] if v[1] else None)} for q, v in buckets.items()}
    print(name, json.dumps(res[name], ensure_ascii=False))

json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("wrote", OUT)
