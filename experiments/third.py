import os,sys,time,numpy as np,pandas as pd
from sklearn.ensemble import GradientBoostingClassifier as GB
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
sys.path.insert(0,'..')
import data
from src.alarm import Monitor, probability
from src.leaf_shap import LeafShap
from src.monitor import soft_auc
from run import auc_rows
F=['abs_change','signed','ks_max','ks_imp','dom','maha','signed_lead']
def run(name):
    frame,t,rule=data.load(name); out=[]
    for split in range(2):
        rng=np.random.default_rng([11,split,sum(map(ord,name))])
        i=rng.permutation(len(frame)); a,b=int(.45*len(frame)),int(.70*len(frame)); tr,ref,te=i[:a],i[a:b],i[b:]
        X=data.encode(frame,tr)
        y=(t>np.median(t[tr])).astype(float) if rule=='med' else t
        m=GB(n_estimators=60,max_depth=3,learning_rate=.07,random_state=split).fit(X[tr],y[tr])
        sh=LeafShap(m,X[rng.choice(tr,min(64,len(tr)),replace=False)])
        P0=sh(X[ref]); G=sh(X[te]); pr=probability(m.predict_proba(X[ref])[:,1],len(ref)); pt=probability(m.predict_proba(X[te])[:,1],len(te))
        mon=Monitor.fit(X[ref],P0,pr,[11,split]); ra=auc_rows(y[ref][None],pr[None])[0]; base=float(soft_auc(pr))
        I=np.abs(P0).mean(0); sd=P0.std(0)+1e-9; mu=P0.mean(0); ab=np.abs(P0).std(0)+1e-9; imp=I/I.sum(); N=len(P0)
        inv=np.linalg.pinv(np.cov(P0,rowvar=False).reshape(len(I),len(I))+1e-6*np.eye(len(I)))
        S=np.sort(P0,0); Z=np.clip((P0-mu)/sd,-6,6); lead=int(I.argmax())
        def feats(P):
            n=len(P); d=np.abs(P).mean(0)-I
            ks=np.array([np.abs(np.searchsorted(S[:,j],S[:,j],'right')/N-np.searchsorted(np.sort(P[:,j]),S[:,j],'right')/n).max() for j in range(len(I))])
            A=np.vstack([Z,np.clip((P-mu)/sd,-6,6)]); lab=np.r_[np.zeros(N),np.ones(n)]
            c=LogisticRegression(C=.1,max_iter=60,class_weight='balanced').fit(A,lab)
            r=rankdata(c.decision_function(A)); dom=(r[N:].sum()-n*(n+1)/2)/(n*N); dm=P.mean(0)-mu
            return [np.log((np.abs(d)/(ab*np.sqrt(1/n+1/N))).max()+.1), -d.sum()/I.sum(), ks.max(), imp@ks, dom,
                    np.log(float(dm@inv@dm)+1e-6), -d[lead]/(I[lead]+1e-9)]
        # label-free normalisation from reference windows
        cal=np.array([feats(P0[k]) for k in rng.integers(N,size=(100,128))])
        med=np.median(cal,0); sc=np.quantile(cal,.95,0)-med+1e-9
        lead_x=X[te][:,lead]; wins=[k for k in rng.integers(len(te),size=(50,128))]
        for s in (X[te][:,0],lead_x,-abs(pt-.5)):
            for f in (2,4,8):
                w=np.ones(len(te)); w[np.argsort(-s,kind='stable')[:len(te)//4]]=f
                wins+=list(rng.choice(len(te),size=(50,128),p=w/w.sum()))
        K=np.array(wins); flat=K.reshape(-1)
        bits,_=mon.evaluate(X[te][flat],G[flat],pt[flat],np.arange(len(flat)).reshape(-1,128))
        ac=auc_rows(y[te][K],pt[K])
        for q,k in enumerate(K):
            v=(np.array(feats(G[k]))-med)/sc
            out.append(dict(zip(F,v),**{"r_"+f:x for f,x in zip(F,feats(G[k]))},ds=name,split=split,drop=ra-ac[q],fixed=bits[q,0],adaptive=bits[q,1],cbpe=int(base-float(soft_auc(pt[k]))>=.015)))
    pd.DataFrame(out).to_csv('third/%s.csv.gz'%name,index=False)
if __name__ == '__main__':
    import os
    os.makedirs('third',exist_ok=True)
    for n in sys.argv[1:]:
        if not os.path.exists('third/%s.csv.gz'%n):
            run(n)
