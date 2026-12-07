
"""GSE343205 增量分析：临床变量 vs 临床+免疫复合分（DeLong 检验）。

临床变量（元数据可得）：age_group_years, sex, smoking_status, histology,
neoadjuvant_regimen, PGP95_IHC_score(PD-L1 IHC)。
"""
import gzip, json, numpy as np
from scipy.stats import rankdata, norm

BASE="/work/data/raw/external/GSE343205"
SIGS=json.load(open("/work/code/scripts/pipeline/signatures.json",encoding="utf-8"))
IMMUNE=["ifng_18","cytolytic","exhaustion","t_cell_inflamed"]

def rows(p):
    with gzip.open(p,"rt",encoding="utf-8",errors="replace") as fh: return [r.rstrip("\n").split("\t") for r in fh]

def auroc(y,s):
    y=np.asarray(y);s=np.asarray(s);pos,neg=s[y==1],s[y==0]
    if not len(pos) or not len(neg): return 0.5
    r=rankdata(s);return float((r[y==1].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg)))

def delong(y, s1, s2):
    y=np.asarray(y).astype(int); n=len(y)
    def midrank(x):
        r=rankdata(x); return (r - 0.5*(r - rankdata(x, method="min")) ) if False else r
    def compute(y, s):
        pos=np.where(y==1)[0]; neg=np.where(y==0)[0]
        X=s[pos][:,None]; Y=s[neg][None,:]
        psi=(X>Y)+0.5*(X==Y)
        return psi
    psi1=compute(y,s1); psi2=compute(y,s2)
    a1=psi1.mean(1); b1=psi1.mean(0); a2=psi2.mean(1); b2=psi2.mean(0)
    A1=psi1.mean(); A2=psi2.mean()
    S1=np.cov(np.vstack([a1-A1, b1-A1])); S2=np.cov(np.vstack([a2-A2, b2-A2])); S12=np.cov(np.vstack([a1-A1, b1-A1, a2-A2, b2-A2]))
    np_=len(a1); nn=len(b1)
    def var(S): return S[0,0]/np_ + S[1,1]/nn
    v1=var(S1); v2=var(S2); v12=var(S12)
    cov12 = S12[0,2]/np_ + S12[1,3]/nn
    var_diff = v1+v2-2*cov12
    z=(A1-A2)/np.sqrt(max(var_diff,1e-12))
    p=2*(1-norm.cdf(abs(z)))
    return A1,A2,z,p

# 元数据
m=rows(f"{BASE}/GSE343205_TNI_NSCLC_sample_metadata.tsv.gz");h=m[0]
def col(name): return h.index(name)
meta={r[col("library_name")]:r for r in m[1:]}
def get(s,f):
    i=col(f); r=meta.get(s)
    return r[i] if (r is not None and i < len(r)) else ""

# 表达 → 复合分
parts={}
for split,fn in (("train","GSE343205_TNI_NSCLC_Training68_TPM.tsv.gz"),("valid","GSE343205_TNI_NSCLC_Validation61_TPM.tsv.gz")):
    r=rows(f"{BASE}/{fn}");genes=[x[0].upper() for x in r[1:]]
    X=np.array([[float(v) if v not in ("","NA") else 0.0 for v in x[1:]] for x in r[1:]],float)
    Z=np.log2(X+1.0);mu=Z.mean(1,keepdims=True);sd=Z.std(1,keepdims=True);sd[sd==0]=1;Z=(Z-mu)/sd
    g2i={g:i for i,g in enumerate(genes)}
    S={k:Z[[g2i[g.upper()] for g in v if g.upper() in g2i]].mean(0) for k,v in SIGS.items() if isinstance(v,list) and sum(g.upper() in g2i for g in v)>=3}
    comp=np.mean([S[k] for k in IMMUNE],0)
    for i,sname in enumerate(r[0][1:]):
        parts[sname]={"comp":float(comp[i]),"split":split}

# 临床设计矩阵
cats={"sex":["Female","Male"],"smoking_status":[],"histology":[],"neoadjuvant_regimen":[],"age_group_years":[]}
for f in cats:
    cats[f]=sorted({get(s,f) for s in parts if get(s,f)})
def enc(s,f):
    v=get(s,f)
    return [1.0 if v==c else 0.0 for c in cats[f]]
X=[];y=[];names=[];kept=[]
for s,v in parts.items():
    if not get(s,"MPR") in ("0","1"): continue
    row=[]
    for f in ("sex","smoking_status","histology","neoadjuvant_regimen","age_group_years"):
        row+=enc(s,f)
    pd_l1=get(s,"PGP95_IHC_score")
    row.append(float(pd_l1) if pd_l1 not in ("","NA") else 0.0)
    row.append(v["comp"]); row.append(v["split"]=="train")
    X.append(row);y.append(int(get(s,"MPR")));kept.append(s)
    names=[f"{f}:{c}" for f in ("sex","smoking_status","histology","neoadjuvant_regimen","age_group_years") for c in cats[f]]+["PGP95_IHC","composite","is_train"]
X=np.array(X,float);y=np.array(y)
print("n",len(y),"MPR",int(y.sum()),"clinical dims",X.shape[1]-2)
print("cats", {k:v for k,v in cats.items() if len(v)>1})

def lr_fit(X,yy,l2=1.0):
    n,d=X.shape;Xb=np.hstack([np.ones((n,1)),X]);w=np.zeros(d+1)
    for _ in range(500):
        p=1/(1+np.exp(-np.clip(Xb@w,-30,30)));g=Xb.T@(p-yy)/n;g[1:]+=l2*w[1:]/n
        H=(Xb*(p*(1-p))[:,None]).T@Xb/n+l2*np.eye(d+1)/n;H[0,0]+=1e-9
        st=np.linalg.solve(H+1e-8*np.eye(d+1),g);w-=st
        if np.abs(st).max()<1e-9: break
    return w
def lr_pred(w,X): return 1/(1+np.exp(-np.clip(np.hstack([np.ones((len(X),1)),X])@w,-30,30)))

# 交叉验证（病人级 5 折重复 10 次）：clinical vs clinical+composite
rng=np.random.default_rng(0)
res={}
for tag,cols in (("clinical",list(range(len(names)-2))),("clinical+composite",list(range(len(names)-1))),("composite",[len(names)-2])):
    aucs=[];aucs2=[]
    for rep in range(10):
        idx=np.arange(len(y)); rng.shuffle(idx); fold=np.zeros(len(y),int); fold[idx]=np.arange(len(y))%5
        pred=np.zeros(len(y));pred2=np.zeros(len(y))
        for f in range(5):
            tr=fold!=f;te=~tr
            Xi=X[tr][:,cols];m0,s0=Xi.mean(0),Xi.std(0);s0[s0==0]=1
            w=lr_fit((Xi-m0)/s0,y[tr].astype(float),l2=2.0)
            pred[te]=lr_pred(w,(X[te][:,cols]-m0)/s0)
        aucs.append(auroc(y,pred))
    res[tag]={"cv_auc_mean":float(np.mean(aucs)),"cv_auc_sd":float(np.std(aucs))}
    print(tag, "CV AUC %.3f ± %.3f"%(np.mean(aucs),np.std(aucs)))

# DeLong：全数据拟合的两个分数（临床 vs 临床+复合）
def fit_score(cols):
    Xi=X[:,cols];m0,s0=Xi.mean(0),Xi.std(0);s0[s0==0]=1
    w=lr_fit((Xi-m0)/s0,y.astype(float),l2=2.0)
    return lr_pred(w,(Xi-m0)/s0)
s_clin=fit_score(list(range(len(names)-2)))
s_both=fit_score(list(range(len(names)-1)))
# 稳健比较：配对 bootstrap（AUC 差 CI）+ 标签置换（p）
rng2=np.random.default_rng(1)
idx=np.arange(len(y)); boot=[]
for _ in range(2000):
    b=rng2.choice(idx,len(y),replace=True)
    if y[b].sum() in (0,len(b)): continue
    boot.append(auroc(y[b],s_both[b])-auroc(y[b],s_clin[b]))
boot=np.array(boot); d_obs=auroc(y,s_both)-auroc(y,s_clin)
lo,hi=np.percentile(boot,[2.5,97.5]); p_boot=2*min((boot<=0).mean(),(boot>=0).mean())
perm=[]
for _ in range(2000):
    yp=rng2.permutation(y)
    perm.append(auroc(yp,s_both)-auroc(yp,s_clin))
p_perm=float((np.array(perm)>=d_obs).mean())
print(f"AUC clin {auroc(y,s_clin):.3f} vs clin+composite {auroc(y,s_both):.3f}; diff {d_obs:+.4f} CI[{lo:+.3f},{hi:+.3f}] p_boot={p_boot:.3f} p_perm={p_perm:.3f}")
res["compare"]={"auc_clin":auroc(y,s_clin),"auc_both":auroc(y,s_both),"diff":float(d_obs),
                "ci":[float(lo),float(hi)],"p_boot":float(p_boot),"p_perm":p_perm}
json.dump(res,open("/work/projects/zuominglei/reports/external_incremental_gse343205.json","w"),ensure_ascii=False,indent=2)
