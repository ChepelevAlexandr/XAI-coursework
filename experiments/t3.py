import json,numpy as np
from third_an import *
T_=open('third_test.txt').read().split(); d=load(T_); dv=load(data.DEV); R=['r_'+f for f in F]
m=model('lr').fit(dv[R],dv.y); d['shap']=(m.predict_proba(d[R])[:,1]>json.load(open('third_frozen.json'))['thr']).astype(int); d['s']=m.predict_proba(d[R])[:,1]
big=[n for n in T_ if len(data.load(n)[0])>=3300]
for label,sets in [('all',T_),('large',big)]:
    e=d[d.ds.isin(sets)]; T=table(e,['fixed','shap','adaptive','cbpe'])
    print('==',label,len(T),'AUC shap %.3f'%np.nanmean([A(g.y,g.s) for _,g in e.groupby('ds') if g.y.nunique()>1]))
    for k in ['fixed','shap','adaptive','cbpe']: print(' ',k,[round(float(T[k,c].mean()),1) for c in ('fpr','tpr','ba')])
    rng=np.random.default_rng(20261223)
    for c in ('fpr','tpr','ba'):
        v=(T['shap',c]-T['fixed',c]).dropna().to_numpy(); b=v[rng.integers(len(v),size=(10000,len(v)))].mean(1)
        print('  shap-fixed',c,np.round([v.mean(),*np.quantile(b,[.025,.975])],2))
