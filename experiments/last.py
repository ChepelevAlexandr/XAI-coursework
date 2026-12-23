import os,sys,time,numpy as np,pandas as pd
from sklearn.ensemble import GradientBoostingClassifier as GB
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
sys.path.insert(0,'..')
import data
from src.leaf_shap import LeafShap
from src.monitor import soft_auc
from run import auc_rows
TR=['abalone','winewhite','adult','HI','MedExp']
TE=['phoneme','mammography','banana','VietNamI','DoctorContacts','Workinghours','Benefits','Computers','diamonds','Wages',
    'flchain','rwm5yr','VerbAgg','BudgetFood','Snmesp','DoctorAUS','rwm1984']
def run(name):
    frame,t,rule=data.load(name); out=[]
    for split in range(2):
        rng=np.random.default_rng([5,split,sum(map(ord,name))])
        i=rng.permutation(len(frame)); a,b=int(.45*len(frame)),int(.70*len(frame)); tr,ref,te=i[:a],i[a:b],i[b:]
        X=data.encode(frame,tr)
        y=(t>np.median(t[tr])).astype(float) if rule=='med' else t
        m=GB(n_estimators=60,max_depth=3,learning_rate=.07,random_state=split).fit(X[tr],y[tr])
        sh=LeafShap(m,X[rng.choice(tr,64,replace=False)])
        F=sh(X[ref]); G=sh(X[te]); pr=m.predict_proba(X[ref])[:,1]; pt=m.predict_proba(X[te])[:,1]
        ra=auc_rows(y[ref][None],pr[None])[0]; base=float(soft_auc(pr))
        I=np.abs(F).mean(0); se=np.abs(F).std(0)+1e-9; sd=F.std(0)+1e-9; mu=F.mean(0); imp=I/I.sum()
        inv=np.linalg.pinv(np.cov(F,rowvar=False).reshape(len(I),len(I))+1e-6*np.eye(len(I)))
        S=np.sort(F,0); Z=(F-mu)/sd
        lead=int(I.argmax())
        groups=[None]+[(s,f) for s in (X[te][:,0],X[te][:,lead],-abs(pt-.5)) for f in (2,4,8)]
        for W in (128,512,1024):
            for g in groups:
                p=None
                if g:
                    w=np.ones(len(te)); w[np.argsort(-g[0],kind='stable')[:len(te)//4]]=g[1]; p=w/w.sum()
                for k in rng.choice(len(te),size=(25,W),p=p):
                    P=G[k]; d=np.abs(P).mean(0)-I; n=W
                    ks=np.array([np.abs(np.searchsorted(S[:,j],S[:,j],'right')/len(F)-np.searchsorted(np.sort(P[:,j]),S[:,j],'right')/n).max() for j in range(len(I))])
                    Zw=np.clip((P-mu)/sd,-6,6); A=np.vstack([np.clip(Z,-6,6),Zw]); lab=np.r_[np.zeros(len(F)),np.ones(n)]
                    c=LogisticRegression(C=.1,max_iter=60,class_weight='balanced').fit(A,lab)
                    r=rankdata(c.decision_function(A)); dom=(r[len(F):].sum()-n*(n+1)/2)/(n*len(F))
                    dm=P.mean(0)-mu; se_=se*np.sqrt(1/n+1/len(F))
                    out.append(dict(ds=name,split=split,W=W,drop=ra-auc_rows(y[te][k][None],pt[k][None])[0],
                        abs_change=(np.abs(d)/se_).max(), signed=-d.sum()/I.sum(), ks_max=ks.max(), ks_imp=imp@ks,
                        dom=dom, maha=float(dm@inv@dm), signed_lead=-d[lead]/(I[lead]+1e-9), cbpe=base-float(soft_auc(pt[k]))))
    pd.DataFrame(out).to_csv('last/%s.csv.gz'%name,index=False)
if __name__ == '__main__':
    os.makedirs('last',exist_ok=True)
    for n in sys.argv[1:] or TR+TE:
        if not os.path.exists('last/%s.csv.gz'%n):
            run(n)
