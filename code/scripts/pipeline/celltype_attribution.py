
"""细胞类型归因：Pre 伪 bulk（patient × celltype）上 15 签名 → 每个细胞类型的 AUC。"""
import json, numpy as np, pandas as pd
from scipy.stats import rankdata
PB="/work/data/curated/zuominglei/pseudobulk_celltype"
SIGS=json.load(open("/work/code/scripts/pipeline/signatures.json",encoding="utf-8"))
IMMUNE=["ifng_18","cytolytic","exhaustion","t_cell_inflamed"]

genes=[g.strip().upper() for g in open(f"{PB}/genes.txt",encoding="utf-8")]
from scipy.io import mmread
X=mmread(f"{PB}/pseudobulk_mean.mtx").toarray().astype(float)
if X.shape[1]==len(genes) and X.shape[0]!=len(genes): X=X.T
g=pd.read_csv(f"{PB}/groups.csv"); g.columns=[c.strip().strip('"') for c in g.columns]
lab=pd.read_csv("/work/data/curated/zuominglei/patient_labels.csv"); lab.columns=[c.strip() for c in lab.columns]
m={str(a):(1 if str(b).strip().upper()=="MPR" else 0) for a,b in zip(lab.iloc[:,0],lab.iloc[:,1])}
print("matrix",X.shape,"groups",len(g),"labels",len(m),"MPR",sum(m.values()))

Z=np.log2(X+1.0); mu=Z.mean(1,keepdims=True); sd=Z.std(1,keepdims=True); sd[sd==0]=1; Z=(Z-mu)/sd
gi={x:i for i,x in enumerate(genes)}
S={}
for k,v in SIGS.items():
    if not isinstance(v,list): continue
    idx=[gi[x.upper()] for x in v if x.upper() in gi]
    if len(idx)>=3: S[k]=Z[idx].mean(0)
comp=np.mean([S[k] for k in IMMUNE],0)

def auroc(y,s):
    y=np.asarray(y);s=np.asarray(s)
    if y.sum()==0 or (1-y).sum()==0: return float("nan")
    r=rankdata(s); pos=y==1
    return float((r[pos].sum()-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*(1-pos).sum()))

rows=[]
for i,r in g.iterrows():
    p=str(r["patient"]).strip('"'); ctp=str(r["celltype"]).strip('"'); grp=str(r["group"]).strip('"')
    if grp!="Pre" or p not in m: continue
    rows.append((p,ctp,i))
print("pre evaluable rows:",len(rows))
out={}
ctypes=sorted({r[1] for r in rows})
for ct in ctypes:
    sub=[r for r in rows if r[1]==ct]
    if len({r[0] for r in sub})<6: continue
    y=[m[r[0]] for r in sub]
    out[ct]={"n":len(sub),"mpr":int(sum(y)),
             "composite_auc":round(auroc(y,[comp[i] for _,_,i in sub]),3),
             "ifng":round(auroc(y,[S["ifng_18"][i] for _,_,i in sub]),3),
             "cytolytic":round(auroc(y,[S["cytolytic"][i] for _,_,i in sub]),3)}
print(json.dumps(out,indent=1))
json.dump(out,open("/work/projects/zuominglei/reports/celltype_attribution.json","w"),indent=2)
