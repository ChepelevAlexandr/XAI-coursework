import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score as A
from sklearn.ensemble import HistGradientBoostingClassifier as HG
from sklearn.linear_model import LogisticRegression as LR
from last import TR,TE
F=['abs_change','signed','ks_max','ks_imp','dom','maha','signed_lead']
d=pd.concat([pd.read_csv('last/%s.csv.gz'%n) for n in TR+TE]).dropna().reset_index(drop=True); d['y']=(d['drop']>=.03).astype(int)
d['abs_change']=np.log(d.abs_change+.1); d['maha']=np.log(d.maha+1e-6)
for W,g in d.groupby('W'):
    tr=g[g.ds.isin(TR)]; te=g[g.ds.isin(TE)].copy()
    te['hg']=HG(max_depth=3,max_iter=150,learning_rate=.05,min_samples_leaf=100,random_state=0).fit(tr[F],tr.y).predict_proba(te[F])[:,1]
    mu,sg=tr[F].mean(),tr[F].std()+1e-9
    te['lr']=LR(C=.3,max_iter=3000).fit(((tr[F]-mu)/sg).clip(-6,6),tr.y).predict_proba(((te[F]-mu)/sg).clip(-6,6))[:,1]
    ok=[n for n,x in te.groupby('ds') if x.y.sum()>=10 and (1-x.y).sum()>=10]
    print('W',W,'datasets',len(ok),'deg share %.1f'%(100*te.y.mean()))
    for c in F+['lr','hg','cbpe']:
        v=np.array([A(te[te.ds==n].y,te[te.ds==n][c]) for n in ok]); r=np.random.default_rng(0)
        q=np.quantile(v[r.integers(len(v),size=(10000,len(v)))].mean(1),[.025,.975])
        print(f'  {c:12s} {v.mean():.3f} [{q[0]:.3f}; {q[1]:.3f}] min {v.min():.2f} max {v.max():.2f}')
