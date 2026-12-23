import json, numpy as np, pandas as pd, data
from an import load
M={'fixed':lambda d:d.o_fixed==1,'old':lambda d:d.o_adapt==1,'v2':lambda d:(d.zD1-d.q_zD1)+1000*d.H>13.803,'cbpe':lambda d:d.H>=.015}
rng=np.random.default_rng(20261223)
def ci(v):
    v=v.dropna().to_numpy(); b=v[rng.integers(len(v),size=(10000,len(v)))].mean(1)
    return f'{v.mean():+.2f} [{np.quantile(b,.025):+.2f}; {np.quantile(b,.975):+.2f}]'
R={}
for nm,names in [('fresh',data.FRESH),('hold26',data.HOLD)]:
    d=load(names)
    for blk in ('comp','corr'):
        T={}
        for n,g in d[d.block==blk].groupby('ds'):
            r={}
            for m,f in M.items():
                a=f(g).astype(float); fpr=100*a[g.y==0].mean(); tpr=100*a[g.y==1].mean()
                r[m,'fpr'],r[m,'tpr'],r[m,'ba']=fpr,tpr,(tpr+100-fpr)/2
                r[m,'prec']=100*g.y[a==1].mean()
            T[n]=r
        T=pd.DataFrame(T).T
        print('==',nm,blk,len(T))
        for m in M: print(f'  {m:6s}',{k:round(float(T[m,k].mean()),1) for k in ('fpr','tpr','ba','prec')})
        for o in ('fixed','old','cbpe'):
            print('  v2 -',o,{k:ci(T['v2',k]-T[o,k]) for k in ('fpr','tpr','ba')},'ba wins',int((T['v2','ba']>T[o,'ba']).sum()))
