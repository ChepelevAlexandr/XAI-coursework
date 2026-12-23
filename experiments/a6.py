import numpy as np, pandas as pd, data
from an import load
M={'fixed':lambda d:d.o_fixed==1,'v3':lambda d:(d.zD1-d.q_zD1)+1000*d.H>8,'cbpe15':lambda d:d.H>=.015,'cbpe8':lambda d:d.H>=.008}
rng=np.random.default_rng(20261223)
def ci(v):
    v=v.dropna().to_numpy(); b=v[rng.integers(len(v),size=(10000,len(v)))].mean(1)
    return f'{v.mean():+.2f} [{np.quantile(b,.025):+.2f}; {np.quantile(b,.975):+.2f}]'
d=load(data.FRESH2)
for blk in ('comp','corr'):
    T={}
    for n,g in d[d.block==blk].groupby('ds'):
        r={}
        for m,f in M.items():
            a=f(g).astype(float); fpr=100*a[g.y==0].mean(); tpr=100*a[g.y==1].mean()
            r[m,'fpr'],r[m,'tpr'],r[m,'ba']=fpr,tpr,(tpr+100-fpr)/2
        T[n]=r
    T=pd.DataFrame(T).T
    print('==',blk,len(T))
    for m in M: print(' ',m,{k:round(float(T[m,k].mean()),1) for k in ('fpr','tpr','ba')})
    for o in ('fixed','cbpe8'):
        print('  v3 -',o,{k:ci(T['v3',k]-T[o,k]) for k in ('fpr','tpr','ba')},'ba wins',int((T['v3','ba']>T[o,'ba']).sum()))
