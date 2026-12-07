
"""GSE207422 scRNA → cell-type/sample 级免疫签名验证（流式，不整表读入）。

- 输入 UMI 矩阵（Gene × cells, dense text gz），按细胞名前缀（Sample）聚合 pseudobulk。
- 只累计签名基因与每个细胞的 UMI 总量（CP10K 归一化用）。
- 输出 sample 级签名 z 分 → 与 bulk 同一四签名复合分 → AUC（MPR vs NMPR）。
"""
import gzip, json, re, numpy as np, pandas as pd
BASE="/work/data/raw/external/GSE207422/sc"
SIGS=json.load(open("/work/code/scripts/pipeline/signatures.json",encoding="utf-8"))
IMMUNE=["ifng_18","cytolytic","exhaustion","t_cell_inflamed"]
want=set()
for k,v in SIGS.items():
    if isinstance(v,list): want |= {g.upper() for g in v}
print("signature genes:", len(want))

meta=pd.read_excel(f"{BASE}/GSE207422_NSCLC_scRNAseq_metadata.xlsx")
meta["sample"]=meta["Sample"].astype(str)
resp={r["sample"]:r["Pathologic Response"] for _,r in meta.iterrows()}
pre={r["sample"]:r["Resource"] for _,r in meta.iterrows()}

fh=gzip.open(f"{BASE}/GSE207422_NSCLC_scRNAseq_UMI_matrix.txt.gz","rt",encoding="utf-8",errors="replace")
hdr=fh.readline().rstrip("\n").split("\t")[1:]
cell2samp=np.array([c.rsplit("_",1)[0] for c in hdr])
samples=sorted(set(cell2samp))
print("cells", len(hdr), "samples", len(samples))
tot=np.zeros(len(hdr))
sig_rows={}
for line in fh:
    parts=line.rstrip("\n").split("\t")
    g=parts[0].upper()
    vals=np.fromstring("\t".join(parts[1:]), sep="\t")
    if vals.size!=len(hdr):
        n=np.zeros(len(hdr)); m=min(vals.size,len(hdr)); n[:m]=vals[:m]
        vals=n
    tot+=vals
    if g in want:
        sig_rows.setdefault(g,np.zeros(len(samples)))
        for i,s in enumerate(samples):
            sig_rows[g][i]+=float(vals[cell2samp==s].sum())
fh.close()
print("genes kept:", len(sig_rows), "UMI/cell median", float(np.median(tot)))

# 每 sample 的总 UMI（用于 CP10K）
samp_tot=np.array([float(tot[cell2samp==s].sum()) for s in samples])
G=np.array([sig_rows.get(g,np.zeros(len(samples))) for g in sorted(sig_rows)])
genes=np.array(sorted(sig_rows))
# CP10K + log1p
X=np.log1p(G/samp_tot[None,:]*1e4)

def z(x):
    m,s=x.mean(),x.std(); return (x-m)/s if s>0 else x*0

acc={k:[] for k in SIGS if isinstance(SIGS[k],list)}
for k,v in SIGS.items():
    if not isinstance(v,list): continue
    idx=[i for i,g in enumerate(genes) if g in {x.upper() for x in v}]
    if len(idx)>=3: acc[k]=X[idx].mean(0)
comp=np.mean([acc[k] for k in IMMUNE if len(acc[k])],0)
zz={k:z(np.asarray(acc[k],float)) for k in acc if len(acc[k])}

lab=[];rows=[]
for i,s in enumerate(samples):
    r=resp.get(s,""); 
    if pre.get(s)=="Pre-treatment biopsy" and r in ("MPR","NMPR"):
        rows.append((s,r,float(comp[i]))); lab.append(1 if r=="MPR" else 0)
y=np.array(lab);sc=np.array([x[2] for x in rows])
def auroc(y,s):
    if y.sum()==0 or (1-y).sum()==0: return float("nan")
    pos,neg=s[y==1],s[y==0]
    return float(((pos[:,None]>neg[None,:]).sum()+0.5*(pos[:,None]==neg[None,:]).sum())/(len(pos)*len(neg)))
print("evaluable pre-treatment samples:", len(rows), "MPR", int(y.sum()))
print("composite AUC:", round(auroc(y,sc),4))
per={k:round(auroc(y,zz[k]),3) for k in sorted(zz)}
print(json.dumps(per,indent=0))
json.dump({"n":len(rows),"mpr":int(y.sum()),"composite_auc":auroc(y,sc),
           "per_signature":per,
           "samples":[{"sample":r[0],"resp":r[1],"comp":r[2]} for r in rows]},
          open("/work/projects/zuominglei/reports/external_gse207422_scrna.json","w"),ensure_ascii=False,indent=2)
