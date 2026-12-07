
"""亚群（Anno）级 decoder 微调（100 条已生成列表，留出 P05+P06 两个病人）。"""
import glob, json, os, re, numpy as np, torch
z=np.load("/work/data/curated/zuominglei/pairs/anno_pairs.npz",allow_pickle=True)
genes=[str(g) for g in z["genes"]]; gi={g.upper():i for i,g in enumerate(genes)}
conds=[str(c) for c in z["conds"]]; pre=z["pre_pb"][:,0,:]; pert=z["pert_pb"][:,0,:]
files={re.sub(r"_s\d+\.txt$","",os.path.basename(f)).split("gen_",1)[1]:f
       for f in glob.glob("/work/projects/zuominglei/runs/gen_anno/gen_*.txt")}
idx=[i for i,c in enumerate(conds) if c in files]
pat={i:conds[i].split("__")[0] for i in idx}
print("conds",len(idx),"patients",sorted(set(pat.values())))

def parse(path):
    toks=open(path,encoding="utf-8").read().replace("\n"," ").split()
    out=[]
    for t in toks:
        if t[:1] in "+-" and len(t)>1:
            g=t[1:].upper()
            if g in gi: out.append((1 if t[0]=="+" else -1, gi[g]))
    return out

def feats(items, xb, task=7):
    up=[g for s,g in items if s>0]; dn=[g for s,g in items if s<0]; nu,nd=len(up),len(dn)
    rows=[]
    for s,lst in ((1,up),(-1,dn)):
        for j,g in enumerate(lst):
            f=np.zeros(13,np.float32); f[0]=1.0 if s>0 else 0.0; f[1]=j; f[2]=nu; f[3]=nd; f[task]=1.0; f[12]=xb[g]
            rows.append((g,f))
    return rows

X=[];Y=[];G=[];C=[]
for i in idx:
    items=parse(files[conds[i]])
    if len(items)<20: continue
    for g,f in feats(items, pre[i]): X.append(f); Y.append(float(pert[i][g]-pre[i][g])); G.append(g); C.append(i)
X=np.array(X,np.float32);Y=np.array(Y,np.float32);G=np.array(G);C=np.array(C)
print("rows",X.shape,"conds",len(set(C)))

hold={"P05","P06"}; tr=[i for i in idx if pat[i] not in hold]; te=[i for i in idx if pat[i] in hold]
mtr=np.isin(C,tr); mte=np.isin(C,te); print("train",len(tr),"test",len(te))

torch.manual_seed(0)
class Net(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.bn0=torch.nn.BatchNorm1d(13); s.bn=torch.nn.BatchNorm1d(13)
        s.net=torch.nn.Sequential(torch.nn.Linear(13,32),torch.nn.ReLU(),torch.nn.Linear(32,32),torch.nn.ReLU(),
                                  torch.nn.Linear(32,32),torch.nn.ReLU(),torch.nn.Linear(32,1))
    def forward(s,x): return s.net(s.bn(s.bn0(x))).squeeze(-1)
net=Net(); opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
Xt=torch.tensor(X[mtr]); Yt=torch.tensor(Y[mtr]); rng=np.random.default_rng(0); n=len(Xt)
for step in range(1000):
    b=rng.integers(0,n,256); x=Xt[b]; y=Yt[b]
    p=net(x); w=torch.where(torch.abs(p)>torch.abs(y), torch.full_like(p,50.0), torch.ones_like(p))
    loss=(w*(p-y)**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): pred=net(torch.tensor(X[mte])).numpy()

def pearson(a,b):
    if a.std()<1e-9 or b.std()<1e-9: return float("nan")
    return float(np.corrcoef(a,b)[0,1])

rows=[]
for i in te:
    m=C[mte]==i
    if m.sum()<10: continue
    gp=G[mte][m]; pp=pred[m]
    truth=np.zeros(len(genes)); tr_=pert[i]-pre[i]; truth[gp]=tr_[gp]
    pu=np.zeros(len(genes)); pu[gp]=pp
    others=[j for j in tr]; prior=np.mean([pert[j]-pre[j] for j in others],0)
    rows.append({"cond":conds[i],"n":int(m.sum()),
                 "r_model":pearson(pu[gp],tr_[gp]),"r_prior":pearson(prior[gp],tr_[gp]),
                 "r_model_all":pearson(pu,truth),"r_prior_all":pearson(prior,truth)})
import statistics as st
out={"n_conds":len(rows),"train_conds":len(tr),"test_conds":len(te),
     "r_model_listed":st.mean([x["r_model"] for x in rows if x["r_model"]==x["r_model"]]),
     "r_prior_listed":st.mean([x["r_prior"] for x in rows if x["r_prior"]==x["r_prior"]]),
     "rows":rows}
print(json.dumps({k:v for k,v in out.items() if k!="rows"},indent=1))
json.dump(out,open("/work/projects/zuominglei/reports/anno_decoder_eval.json","w"),indent=2)
