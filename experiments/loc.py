import sys
sys.path.insert(0,"..")
import numpy as np, pandas as pd, time, data
from sklearn.ensemble import GradientBoostingClassifier as GB
from src.leaf_shap import LeafShap

def ks(a,b):
    a=np.sort(a); g=np.r_[a,b]; g.sort()
    return np.abs(np.searchsorted(a,g,'right')/len(a)-np.searchsorted(np.sort(b),g,'right')/len(b)).max()
res=[];t0=time.time()
for name in data.DEV+data.HOLD:
    if time.time()-t0>230: break
    frame,t,rule=data.load(name);
    if frame.shape[1]<4: continue
    rng=np.random.default_rng(7)
    i=rng.permutation(len(frame)); a,b=int(.45*len(frame)),int(.70*len(frame)); tr,ref,te=i[:a],i[a:b],i[b:]
    X=data.encode(frame,tr)
    y=(t>np.median(t[tr])).astype(int) if rule=='med' else t
    m=GB(n_estimators=60,max_depth=3,learning_rate=.07,random_state=0).fit(X[tr],y[tr])
    sh=LeafShap(m,X[rng.choice(tr,64,replace=False)]); R=X[ref]; phr=sh(R); I=np.abs(phr).mean(0); se=np.abs(phr).std(0)/np.sqrt(128)+1e-9
    used=np.where(I>.02*I.sum())[0]; sd=R.std(0); mu=R.mean(0)
    for mix in (False,True):
        for q in range(60):
            if mix:  # benign composition shift: upweight top quarter of another feature
                k0=int(rng.integers(X.shape[1])); w=np.ones(len(te)); w[np.argsort(-X[te][:,k0])[:len(te)//4]]=8
                W=X[te][rng.choice(len(te),128,p=w/w.sum())].copy()
            else: W=X[te][rng.integers(len(te),size=128)].copy()
            j=int(rng.choice(used)); kind=['offset','scale','stuck','noise'][q%4]
            if kind=='offset': W[:,j]+=sd[j]*rng.choice([-1,1])
            elif kind=='scale': W[:,j]=mu[j]+3*(W[:,j]-mu[j])
            elif kind=='stuck': W[:,j]=np.quantile(R[:,j],rng.choice([.05,.95]))
            else: W[:,j]+=rng.normal(0,sd[j],128)
            ph=sh(W); d=X.shape[1]
            D=np.array([ks(R[:,k],W[:,k]) for k in range(d)]); Dp=np.array([ks(phr[:,k],ph[:,k]) for k in range(d)])
            z=np.abs(np.abs(ph).mean(0)-I)/se
            S={'SHAP importance (z)':z,'KS features':D,'KS x importance':D*I,'KS of SHAP values':Dp,'KS SHAP x importance':Dp*I}
            for n,s in S.items():
                o=np.argsort(-s,kind='stable'); res.append((name,mix,kind,n,o[0]==j,j in o[:3]))
r=pd.DataFrame(res,columns='ds mix kind method top1 top3'.split())
print('datasets',r.ds.nunique())
print((r.groupby(['mix','method','ds'])[['top1','top3']].mean().groupby(['mix','method']).mean()*100).round(1))
