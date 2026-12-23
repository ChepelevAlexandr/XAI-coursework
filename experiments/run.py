import sys, time, numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingClassifier as GB
from sklearn.linear_model import LogisticRegression
sys.path.insert(0,'..')
import data
from src.alarm import Monitor, probability
from src.leaf_shap import LeafShap
from src.monitor import soft_auc
W=128

def auc_rows(y,p):
    r=pd.DataFrame(p).rank(axis=1).to_numpy(); n1=y.sum(1); n0=y.shape[1]-n1
    with np.errstate(all='ignore'):
        return ((r*y).sum(1)-n1*(n1+1)/2)/(n1*n0)

class Ref:
    def __init__(s,x,phi,p):
        s.x,s.a,s.p=x,np.abs(phi),p
        s.I=s.a.mean(0); s.sd=s.a.std(0)
        s.edges=[np.unique(np.quantile(c,np.linspace(.1,.9,9))) for c in x.T]
        s.bin=np.column_stack([np.searchsorted(e,c,'left') for e,c in zip(s.edges,x.T)])
        s.freq=[np.bincount(s.bin[:,j],minlength=len(e)+1)/len(x) for j,e in enumerate(s.edges)]
        s.sorted=np.sort(x,0)
        m=x.mean(0); sc=x.std(0)+1e-9; s.m,s.sc=m,sc
        s.base=float(soft_auc(p))
    def design(s,x):
        z=np.clip((x-s.m)/s.sc,-5,5); return np.hstack([z,z*z])
    def features(s,x,phi,p,joint=True):
        """One window -> per-window statistics. No labels."""
        a=np.abs(phi); I=a.mean(0); n=len(x); N=len(s.x); eps=1e-12
        se=np.sqrt(s.sd**2*(1/n+1/N))+eps*1+1e-9
        z0=np.abs(I-s.I)/se
        D=np.array([np.abs(np.searchsorted(s.sorted[:,j],s.sorted[:,j],'right')/N
              -np.searchsorted(np.sort(x[:,j]),s.sorted[:,j],'right')/n).max() for j in range(x.shape[1])])
        E=np.empty_like(I); V=np.empty_like(I)
        for j,e in enumerate(s.edges):
            fw=np.bincount(np.searchsorted(e,x[:,j],'left'),minlength=len(e)+1)/n
            w=(fw/np.maximum(s.freq[j],.5/N))[s.bin[:,j]]; w=w/w.sum()
            E[j]=w@s.a[:,j]; v=w@(s.a[:,j]-E[j])**2; V[j]=v*(1/n+(w**2).sum())
        zm=np.abs(I-E)/(np.sqrt(V)+1e-9)
        A=np.vstack([s.design(s.x),s.design(x)]); t=np.r_[np.zeros(N),np.ones(n)]
        c=LogisticRegression(C=.1,max_iter=60,class_weight='balanced').fit(A,t)
        w=np.exp(np.clip(c.decision_function(A[:N]),-6,6)); w/=w.sum()
        Ej=w@s.a; Vj=w@(s.a-Ej)**2*(1/n+(w**2).sum())
        zj=np.abs(I-Ej)/(np.sqrt(Vj)+1e-9)
        sep=c.decision_function(A); r=pd.Series(sep).rank().to_numpy()
        dom=(r[N:].sum()-n*(n+1)/2)/(n*N)
        imp=s.I/(s.I.sum()+eps)
        ps=np.sort(s.p); pk=np.abs(np.searchsorted(ps,ps,'right')/N-np.searchsorted(np.sort(p),ps,'right')/n).max()
        f=dict(H=s.base-float(soft_auc(p)), Dmax=D.max(), Dimp=imp@D, dom=dom, pks=pk,
               conf=np.abs(s.p-.5).mean()-np.abs(p-.5).mean(), rate=abs(p.mean()-s.p.mean()))
        for k,z in [('z0',z0),('zm',zm),('zj',zj)]:
            f[k]=z.max(); f[k+'imp']=imp@z; f[k+'mean']=z.mean()
        for b in (1,2,4): f['zD%d'%b]=(np.log(z0+.1)-b*D).max()
        return f

def run(name, check=False, *, archived=False):
    frame,t,rule=data.load(name); out=[]
    for split in range(3):
        rng=np.random.default_rng([20261223,split,sum(map(ord,name))])
        i=rng.permutation(len(frame)); a,b=int(.45*len(frame)),int(.70*len(frame))
        tr,ref,te=i[:a],i[a:b],i[b:]
        X=data.encode(frame,tr, archived=archived)
        y=(t>np.median(t[tr])).astype(float) if rule=='med' else t
        m=GB(n_estimators=60,max_depth=3,learning_rate=.07,random_state=split).fit(X[tr],y[tr])
        sh=LeafShap(m,X[rng.choice(tr,min(64,len(tr)),replace=False)])
        pr=probability(m.predict_proba(X[ref])[:,1],len(ref)); phr=sh(X[ref])
        mon=Monitor.fit(X[ref],phr,pr,[20261223,split])
        R=Ref(X[ref],phr,pr); refauc=auc_rows(y[ref][None],pr[None])[0]
        xt=X[te]; yt=y[te]; pt=probability(m.predict_proba(xt)[:,1],len(te)); pht=sh(xt)
        lead=int(np.abs(phr).mean(0).argmax())
        wins=[('uniform',k) for k in rng.integers(len(te),size=(100,W))]
        for sc,score in [('domain',xt[:,0]),('leading',xt[:,lead]),('uncertain',-abs(pt-.5))]:
            top=np.argsort(-score,kind='stable')[:len(te)//4]
            for fac in (2,4,8):
                w=np.ones(len(te)); w[top]=fac
                wins+=[(sc,k) for k in rng.choice(len(te),size=(100,W),p=w/w.sum())]
        items=[(sc,xt[k],pht[k],pt[k],yt[k]) for sc,k in wins]
        top3=np.argsort(-R.I)[:3]; sd=X[ref].std(0); mu=X[ref].mean(0)
        for kind in ('offset','scale','stuck','noise'):
            ks=rng.integers(len(te),size=(100,W)); xs=xt[ks].copy()
            for q in range(100):
                j=int(rng.choice(top3))
                if kind=='offset': xs[q,:,j]+=sd[j]*rng.choice([-1,1])
                elif kind=='scale': xs[q,:,j]=mu[j]+3*(xs[q,:,j]-mu[j])
                elif kind=='stuck': xs[q,:,j]=np.quantile(X[ref][:,j],rng.choice([.05,.95]))
                else: xs[q,:,j]+=rng.normal(0,sd[j],W)
            flat=xs.reshape(-1,X.shape[1])
            pc=probability(m.predict_proba(flat)[:,1],len(flat)).reshape(100,W); phc=sh(flat).reshape(100,W,-1)
            items+=[(kind,xs[q],phc[q],pc[q],yt[ks[q]]) for q in range(100)]
        if check:
            # Replay the two original alarms without fitting auxiliary domain classifiers.
            xx,ph,pp,yy = (np.concatenate([it[j] for it in items]) for j in range(1,5))
            bits,_ = mon.evaluate(xx,ph,pp,np.arange(len(xx)).reshape(-1,W))
            drops = refauc-auc_rows(yy.reshape(-1,W),pp.reshape(-1,W))
            out.append(pd.DataFrame(dict(split=split,scen=[it[0] for it in items],
                                         drop=drops,o_fixed=bits[:,0],o_adapt=bits[:,1])))
            continue
        # label-free calibration windows from the reference
        cal=[R.features(X[ref][k],phr[k],pr[k]) for k in rng.integers(len(ref),size=(200,W))]
        cal=pd.DataFrame(cal); q=cal.quantile(.95); qc={('q_'+c):q[c] for c in cal.columns}
        # original algorithm
        xx=np.array([it[1] for it in items]).reshape(-1,X.shape[1])
        ph=np.array([it[2] for it in items]).reshape(-1,X.shape[1]); pp=np.array([it[3] for it in items]).reshape(-1)
        bits,sc_=mon.evaluate(xx,ph,pp,np.arange(len(xx)).reshape(-1,W))
        yy=np.array([it[4] for it in items]); ac=auc_rows(yy,pp.reshape(-1,W))
        for k,it in enumerate(items):
            f=R.features(it[1],it[2],it[3])
            f.update(qc,ds=name,split=split,scen=it[0],drop=refauc-ac[k],refauc=refauc,
                     o_fixed=bits[k,0],o_adapt=bits[k,1],s_fixed=sc_['fixed'][k],s_adapt=sc_['adaptive'][k])
            out.append(f)
    if check:
        return pd.concat(out,ignore_index=True)
    pd.DataFrame(out).to_csv('out/%s.csv.gz'%name,index=False)

if __name__ == '__main__':
    import os
    os.makedirs('out',exist_ok=True)
    for n in sys.argv[1:]:
        if not os.path.exists('out/%s.csv.gz'%n):
            run(n)
