import json, numpy as np, pandas as pd, data
from an import load
def rates(d,alarm):
    t=pd.DataFrame(dict(ds=d.ds,y=d.y,a=alarm.astype(float)))
    g=t.groupby(['ds','y']).a.mean().unstack()
    return 100*g[0].mean(),100*g[1].mean(),100*((g[1]+1-g[0])/2).mean()
d=load(data.DEV); c=d[d.block=='comp']
f=rates(c,c.o_fixed); print('fixed',np.round(f,1),'orig',np.round(rates(c,c.o_adapt),1),'cbpe',np.round(rates(c,c.H>=.015),1))
best={}
for b in (0,1,2,4):
    base=np.log(c.z0+.1) if b==0 else c['zD%d'%b]
    base=base-(np.log(c.q_z0+.1) if b==0 else c['q_zD%d'%b])
    for g in (0,10,20,40,80,160,320,1000):
        s=base+g*c.H
        for t in np.quantile(s,np.linspace(.05,.95,91)):
            r=rates(c,s>t)
            if r[1]>=f[1]+3 and r[2]>best.get(b,(0,))[0]: best[b]=(r[2],g,float(t),r)
for b,v in best.items(): print('beta',b,'gamma',v[1],'thr',round(v[2],3),np.round(v[3],1))
