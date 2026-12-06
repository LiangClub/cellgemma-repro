"""Build patient-level label table from the exported Seurat metadata.

The CSV written by write.csv() carries the cell barcode in an unnamed first
column, so parse positionally and drop it.
"""
import csv, gzip
from collections import Counter, defaultdict

src = r"D:\虚拟细胞\_tmp_fig\meta.csv.gz"
out = r"D:\虚拟细胞\repro-repo\data\zuominglei\labels.csv"

with gzip.open(src, "rt", encoding="utf-8-sig", newline="") as f:
    reader = csv.reader(f)
    header = next(reader)
    rows = list(reader)
print("header:", header)
print("cells:", len(rows))

# write.csv() with row names emits a barcode column while the header starts at
# the first metadata field: real columns are header[i] <-> row[i+1].
if len(rows) and len(rows[0]) == len(header) + 1:
    header = header  # keep names, shift values
    rows = [r[1:] for r in rows]
idx = {name: i for i, name in enumerate(header)}
for need in ("P_ID", "PEffect2", "P_num", "Group"):
    assert need in idx, (need, header)

by_patient = defaultdict(lambda: {"n": 0, "effects": Counter(), "pnum": Counter(), "groups": Counter()})
for r in rows:
    pid = r[idx["P_ID"]]
    if not pid:
        continue
    d = by_patient[pid]
    d["n"] += 1
    d["effects"][r[idx["PEffect2"]]] += 1
    d["pnum"][r[idx["P_num"]]] += 1
    d["groups"][r[idx["Group"]]] += 1

with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["patient", "effect", "n_cells", "p_num", "n_pre", "n_post", "n_normal"])
    for pid in sorted(by_patient):
        d = by_patient[pid]
        eff = d["effects"].most_common(1)[0][0] if d["effects"] else ""
        w.writerow([pid, eff, d["n"], d["pnum"].most_common(1)[0][0] if d["pnum"] else "",
                    d["groups"].get("Pre", 0), d["groups"].get("Post", 0), d["groups"].get("Normal", 0)])

print("patients:", len(by_patient))
eff_counts = Counter()
for pid, d in by_patient.items():
    eff_counts[d["effects"].most_common(1)[0][0] if d["effects"] else ""] += 1
print("patient-level effects:", dict(eff_counts))
both = [p for p, d in by_patient.items() if d["groups"].get("Pre", 0) > 0 and d["groups"].get("Post", 0) > 0]
print("patients with both Pre and Post:", len(both))
labelled = [p for p in both if by_patient[p]["effects"].most_common(1)[0][0] in ("MPR", "non-MPR")]
print("paired & labelled:", len(labelled), labelled)
