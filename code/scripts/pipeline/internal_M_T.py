
"""T 细胞区室固定复合分的置换与 bootstrap（内部主模型候选 M_T）。"""
import json, numpy as np, pandas as pd
from scipy.io import mmread
from scipy.stats import rankdata
PB="/work/data/curated/zuominglei/pseudobulk_celltype"
SIGS=json.load(open("/work/code/scripts/pipeline/signatures.json",encoding="utf-8"))
IMM=["ifng_18","cytolytic","exhaustion","t_cell_inflamed"]
genes=[g.strip().upper() for g in open(f"{PB}/genes.txt",encoding="utf-8")]
X=mmread(f"{PB}/pseudobulk_mean.mtx").toarray().astype(float)
if X.shape[1]==len(genes): X=X.T
g=pd.read_csv(f"{PB}/groups.csv"); g.columns=[c.strip().strip('"') for c in g.columns]
lab=pd.read_csv("/work/data/curated/zuominglei/patient_labels.csv"); lab.columns=[c.strip() for c in lab.columns]
m={str(a):(1 if str(b).strip().upper()=="MPR" else 0) for a,b in zip(lab.iloc[:,0],lab.iloc[:,1])}
Z=np.log2(X+1.0); Z=(Z-Z.mean(1,keepdims=True))/(Z.std(1,keepdims=True)+1e-9)
gi={x:i for i,x in enumerate(genes)}
S={k:Z[[gi[x.upper()] for x in v if x.upper() in gi]].mean(0) for k,v in SIGS.items()
   if isinstance(v,list) and sum(x.upper() in gi for x in v)>=3}
comp=np.mean([S[k] for k in IMM],0)
sel=[(str(r["patient"]).strip('"'), i) for i,r in g.iterrows() if str(r["group"]).strip('"')=="Pre" and str(r["celltype"]).strip('"')=="Tcell" and str(r["patient"]).strip('"') in m]
y=np.array([m[p] for p,_ in sel]); s=np.array([comp[i] for _,i in sel])
def auc(y,s):
    r=rankdata(s);pos=y==1
    return float((r[pos].sum()-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*(1-pos).sum()))
a=auc(y,s); rng=np.random.default_rng(0)
perm=[auc(rng.permutation(y),s) for _ in range(5000)]
p=float((np.array(perm)>=a).mean())
boot=[]
for _ in range(5000):
    b=rng.integers(0,len(y),len(y))
    if y[b].sum() in (0,len(b)): continue
    boot.append(auc(y[b],s[b]))
lo,hi=np.percentile(boot,[2.5,97.5])
out={"n":len(y),"mpr":int(y.sum()),"auc":a,"perm_p":p,"ci95":[float(lo),float(hi)],
     "note":"M_T = 4 immune signatures mean z within T-cell compartment"}
print(json.dumps(out,indent=1))
json.dump(out,open("/work/projects/zuominglei/reports/internal_M_T.json","w"),indent=2)
