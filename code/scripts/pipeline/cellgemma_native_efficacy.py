
"""CellGemma-native 疗效分：用模型列表 + 微调 decoder 预测 Post 谱，在预测谱上算 T 细胞 4 签名变化 → AUC。

与 M_T 的区别：M_T 用的是**真实** Pre 签名水平；这里用的是**模型预测的** Post−Pre 签名变化。
"""
import glob, json, os, re, numpy as np, pandas as pd
from scipy.io import mmread
from scipy.stats import rankdata
from cellgemma_qa import decoder as dec
PB="/work/data/curated/zuominglei/pseudobulk_celltype"
SIGS=json.load(open("/work/code/scripts/pipeline/signatures.json",encoding="utf-8"))
IMM=["ifng_18","cytolytic","exhaustion","t_cell_inflamed"]
genes=[g.strip() for g in open(f"{PB}/genes.txt",encoding="utf-8")]; gi={g.upper():i for i,g in enumerate(genes)}
X=mmread(f"{PB}/pseudobulk_mean.mtx").toarray().astype(float)
if X.shape[1]==len(genes): X=X.T
g=pd.read_csv(f"{PB}/groups.csv"); g.columns=[c.strip().strip('"') for c in g.columns]
lab=pd.read_csv("/work/data/curated/zuominglei/patient_labels.csv"); lab.columns=[c.strip() for c in lab.columns]
m={str(a):(1 if str(b).strip().upper()=="MPR" else 0) for a,b in zip(lab.iloc[:,0],lab.iloc[:,1])}
deco=dec.Decoder.from_dir("/work/model/decoders_local/zuominglei/cellline_ho")

gen={}
for f in glob.glob("/work/data/curated/zuominglei/pairs/gen_cellline_queue/gen_*.txt"):
    n=re.sub(r"_s\d+\.txt$","",os.path.basename(f)).split("gen_",1)[1]
    gen.setdefault(n,[]).append(open(f,encoding="utf-8").read())
print("gen conds",len(gen))

def parse_signed(txt):
    toks=txt.replace("\n"," ").split(); out=[]
    for t in toks:
        if t[:1] in "+-" and len(t)>1:
            u=t[1:].upper()
            if u in gi: out.append((1 if t[0]=="+" else -1, gi[u]))
    return out

def sig_mean(v, genes_list):
    idx=[gi[x.upper()] for x in genes_list if x.upper() in gi]
    return float(np.mean(v[idx])) if idx else float("nan")

rows=[]
for i,r in g.iterrows():
    p=str(r["patient"]).strip('"'); ct=str(r["celltype"]).strip('"'); grp=str(r["group"]).strip('"')
    if grp!="Pre" or p not in m or ct!="Tcell": continue
    name=f"{p}__{ct}"
    if name not in gen: continue
    lists=[parse_signed(t) for t in gen[name]]
    if not lists: continue
    items=lists[0]
    delta=deco.reconstruct([(s,genes[gg]) for s,gg in items], gi, x_base=X[:, i], task_index=0, rank_scope="sign")["delta"]
    pred=X[:, i]+delta
    # 预测谱上的 4 签名均值 vs 真实 Pre
    score=np.mean([sig_mean(pred,SIGS[k]) - sig_mean(X[:, i],SIGS[k]) for k in IMM])
    rows.append((p,m[p],float(score)))
print("evaluable",len(rows))
y=np.array([r[1] for r in rows]); s=np.array([r[2] for r in rows])
def auc(y,s):
    if y.sum()==0 or (1-y).sum()==0: return float("nan")
    r=rankdata(s);pos=y==1
    return float((r[pos].sum()-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*(1-pos).sum()))
a=auc(y,s); rng=np.random.default_rng(0)
perm=[auc(rng.permutation(y),s) for _ in range(3000)]
pval=float((np.array(perm)>=a).mean())
boot=[]
for _ in range(3000):
    b=rng.integers(0,len(y),len(y))
    if y[b].sum() in (0,len(b)): continue
    boot.append(auc(y[b],s[b]))
lo,hi=(np.percentile(boot,[2.5,97.5]) if len(boot)>10 else (float("nan"),float("nan")))
out={"n":len(rows),"mpr":int(y.sum()),"auc":a,"perm_p":pval,"ci":[float(lo),float(hi)],
     "note":"CellGemma list + cellline_ho decoder -> predicted post spectrum -> T-cell 4-signature delta"}
print(json.dumps(out,indent=1))
json.dump(out,open("/work/projects/zuominglei/reports/cellgemma_native_efficacy.json","w"),indent=2)
