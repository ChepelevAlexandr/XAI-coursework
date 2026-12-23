import numpy as np, pandas as pd, data
from an import load
d=load(data.DEV+data.HOLD+data.FRESH); c=d[d.block=='comp'].copy()
def per(a):
    g=pd.DataFrame(dict(ds=c.ds,y=c.y,a=a.astype(float))).groupby(['ds','y']).a.mean().unstack()*100
    return g
F=per(c.o_fixed==1); s=(c.zD1-c.q_zD1)+1000*c.H
for t in [13.8,12,10,9,8,7,6,4,2,0]:
    V=per(s>t); dt=(V[1]-F[1]).dropna(); df=(V[0]-F[0]).dropna()
    r=np.random.default_rng(0); q=lambda v:np.quantile(v.values[r.integers(len(v),size=(5000,len(v)))].mean(1),[.025,.975]).round(1)
    print(t,'fpr',round(V[0].mean(),1),'tpr',round(V[1].mean(),1),'dFPR',round(df.mean(),1),q(df),'dTPR',round(dt.mean(),1),q(dt))
