
"""外部迁移测试：在 GSE343205 训练集拟合 5 个免疫签名 -> MPR，验证集测试；
另把「我们队列 17 人」拟合的签名模型（方向性）映射到外部队列（仅用 z 分数）。"""
import gzip, json, numpy as np
BASE = "/work/data/raw/external/GSE343205"
SIGS = json.load(open("/work/code/scripts/pipeline/signatures.json", encoding="utf-8"))
IMMUNE = ["ifng_18", "cytolytic", "exhaustion", "antigen_presentation", "t_cell_inflamed"]

def rows(p):
    with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
        return [r.rstrip("\n").split("\t") for r in fh]

def auroc(y, s):
    from scipy.stats import rankdata
    y=np.asarray(y); s=np.asarray(s); pos,neg=s[y==1],s[y==0]
    if not len(pos) or not len(neg): return 0.5
    r=rankdata(s); return float((r[y==1].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg)))

def load(path):
    r=rows(path); hdr=r[0]; genes=[x[0].upper() for x in r[1:]]
    X=np.array([[float(v) if v not in ("","NA") else 0.0 for v in x[1:]] for x in r[1:]], float)
    return genes, hdr[1:], X

def scores(genes, X):
    Z=np.log2(X+1.0); mu=Z.mean(1,keepdims=True); sd=Z.std(1,keepdims=True); sd[sd==0]=1; Z=(Z-mu)/sd
    g2i={g:i for i,g in enumerate(genes)}
    return {k: Z[[g2i[g.upper()] for g in v if g.upper() in g2i]].mean(0) for k,v in SIGS.items()
            if sum(g.upper() in g2i for g in v)>=3}

meta=rows(f"{BASE}/GSE343205_TNI_NSCLC_sample_metadata.tsv.gz"); h=meta[0]
lab={r[h.index("library_name")]: int(r[h.index("MPR")]) for r in meta[1:]}

def fit(X,y,l2=1.0):
    n,d=X.shape; Xb=np.hstack([np.ones((n,1)),X]); w=np.zeros(d+1)
    for _ in range(300):
        p=1/(1+np.exp(-np.clip(Xb@w,-30,30))); g=Xb.T@(p-y)/n; g[1:]+=l2*w[1:]/n
        H=(Xb*(p*(1-p))[:,None]).T@Xb/n+l2*np.eye(d+1)/n; H[0,0]+=1e-9
        st=np.linalg.solve(H+1e-8*np.eye(d+1),g); w-=st
        if np.abs(st).max()<1e-9: break
    return w

def pred(w,X): return 1/(1+np.exp(-np.clip(np.hstack([np.ones((len(X),1)),X])@w,-30,30)))

res={}
for split,fn in (("train","GSE343205_TNI_NSCLC_Training68_TPM.tsv.gz"),("valid","GSE343205_TNI_NSCLC_Validation61_TPM.tsv.gz")):
    genes,samples,X=load(f"{BASE}/{fn}"); sc=scores(genes,X)
    keep=[i for i,s in enumerate(samples) if s in lab]; y=np.array([lab[samples[i]] for i in keep])
    F=np.array([[sc[k][i] for k in IMMUNE] for i in keep])
    res[split]={"y":y,"F":F}
    print(split, len(keep), "MPR", int(y.sum()))

mu=res["train"]["F"].mean(0); sd=res["train"]["F"].std(0); sd[sd==0]=1
w=fit((res["train"]["F"]-mu)/sd, res["train"]["y"].astype(float), l2=0.5)
p_tr=pred(w,(res["train"]["F"]-mu)/sd); p_va=pred(w,(res["valid"]["F"]-mu)/sd)
print("train AUC", round(auroc(res["train"]["y"],p_tr),3))
print("valid AUC", round(auroc(res["valid"]["y"],p_va),3), "MPR", int(res["valid"]["y"].sum()))
print("coef", dict(zip(IMMUNE,[round(float(v),3) for v in w[1:]])))
json.dump({"train_auc":auroc(res["train"]["y"],p_tr),"valid_auc":auroc(res["valid"]["y"],p_va),
           "coef":dict(zip(IMMUNE,[float(v) for v in w[1:]])),"n_train":len(res["train"]["y"]),
           "n_valid":len(res["valid"]["y"]),"mpr_valid":int(res["valid"]["y"].sum())},
          open("/work/projects/zuominglei/reports/external_transfer_gse343205.json","w"),ensure_ascii=False,indent=2)
