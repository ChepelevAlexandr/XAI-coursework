import json,numpy as np
from third_an import *
d=load(data.DEV); R=['r_'+f for f in F]
s=np.zeros(len(d))
for n in data.DEV:
    te=(d.ds==n).to_numpy(); s[te]=model('lr').fit(d[~te][R],d[~te].y).predict_proba(d[te][R])[:,1]
best=None
for q in np.linspace(.1,.9,161):
    t=float(np.quantile(s,q)); d['x']=(s>t).astype(int); T=table(d,['x','fixed'])
    f,tp,ba=[float(T['x',c].mean()) for c in ('fpr','tpr','ba')]; ff,ft=[float(T['fixed',c].mean()) for c in ('fpr','tpr')]
    if tp>=ft+5 and (best is None or ba>best[0]): best=(ba,t,f,tp,ff,ft)
print(np.round(best,4)); json.dump({'thr':best[1]},open('third_frozen.json','w'))
