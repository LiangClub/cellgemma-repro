
import gzip, json, numpy as np, openpyxl
from scipy.stats import rankdata
BASE="/work/data/raw/external/GSE207422"
SIGS=json.load(open("/work/code/scripts/pipeline/signatures.json",encoding="utf-8"))
IMMUNE=["ifng_18","cytolytic","exhaustion","antigen_presentation","t_cell_inflamed"]

wb=openpyxl.load_workbook(f"{BASE}/GSE207422_NSCLC_bulk_RNAseq_metadata.xlsx",read_only=True,data_only=True)
rows=list(wb.active.iter_rows(values_only=True)); h=list(rows[0])
i_s=h.index("Sample"); i_r=h.index("Pathologic Response"); i_res=h.index("Resource")
lab={r[i_s]: (1 if str(r[i_r]).strip().upper()=="MPR" else 0) for r in rows[1:] if r[i_s]}
res={r[i_s]: r[i_res] for r in rows[1:] if r[i_s]}

with gzip.open(f"{BASE}/GSE207422_NSCLC_bulk_RNAseq_log2TPM.txt.gz","rt",encoding="utf-8",errors="replace") as fh:
    hdr=fh.readline().rstrip("\n").split("\t"); genes=[];mat=[]
    for line in fh:
        p=line.rstrip("\n").split("\t")
        if len(p)<2: continue
        genes.append(p[0].upper()); mat.append([float(v) if v not in ("","NA") else 0.0 for v in p[1:]])
X=np.array(mat,float); samples=hdr[1:]
Z=np.log2(X+1.0); mu=Z.mean(1,keepdims=True); sd=Z.std(1,keepdims=True); sd[sd==0]=1; Z=(Z-mu)/sd
g2i={g:i for i,g in enumerate(genes)}
sc={k: Z[[g2i[g.upper()] for g in v if g.upper() in g2i]].mean(0) for k,v in SIGS.items() if isinstance(v,list) and sum(g.upper() in g2i for g in v)>=3}

def auroc(y,s):
    y=np.asarray(y);s=np.asarray(s);pos,neg=s[y==1],s[y==0]
    if not len(pos) or not len(neg): return 0.5
    r=rankdata(s);return float((r[y==1].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg)))

keep=[i for i,s in enumerate(samples) if s in lab]
y=np.array([lab[samples[i]] for i in keep])
print("samples", len(samples), "labeled", len(keep), "MPR", int(y.sum()))
print("resources", {v: sum(1 for s in samples if res.get(s)==v) for v in set(res.values())})
out={"n":len(keep),"mpr":int(y.sum()),"auc":{}}
for k,v in sc.items():
    out["auc"][k]=auroc(y,v[keep])
print({k: round(float(v),2) for k,v in sorted(out["auc"].items(), key=lambda kv:-kv[1])})

# LOOCV 逻辑回归（5 免疫签名）
F=np.array([[sc[k][i] for k in IMMUNE] for i in keep])
def fit(X,yy,l2=1.0):
    n,d=X.shape;Xb=np.hstack([np.ones((n,1)),X]);w=np.zeros(d+1)
    for _ in range(300):
        p=1/(1+np.exp(-np.clip(Xb@w,-30,30)));gg=Xb.T@(p-yy)/n;gg[1:]+=l2*w[1:]/n
        H=(Xb*(p*(1-p))[:,None]).T@Xb/n+l2*np.eye(d+1)/n;H[0,0]+=1e-9
        st=np.linalg.solve(H+1e-8*np.eye(d+1),gg);w-=st
        if np.abs(st).max()<1e-9: break
    return w
n=len(y);pv=np.zeros(n)
for i in range(n):
    tr=np.ones(n,bool);tr[i]=False
    Xi=F[tr];m0,s0=Xi.mean(0),Xi.std(0);s0[s0==0]=1
    w=fit((Xi-m0)/s0,y[tr].astype(float))
    pv[i]=1/(1+np.exp(-np.clip(np.r_[1,(F[i]-m0)/s0]@w,-30,30)))
print("LOOCV AUC(5 immune)", round(auroc(y,pv),3))
rng=np.random.default_rng(5);bs=[]
for _ in range(3000):
    i=rng.integers(0,n,n)
    if y[i].min()==y[i].max(): continue
    bs.append(auroc(y[i],pv[i]))
print("CI", [round(float(np.quantile(bs,0.025)),3), round(float(np.quantile(bs,0.975)),3)])
json.dump({**out,"loocv":auroc(y,pv),"ci":[float(np.quantile(bs,0.025)),float(np.quantile(bs,0.975))]},
          open("/work/projects/zuominglei/reports/external_gse207422.json","w"),ensure_ascii=False,indent=2)
