import sys,glob,numpy as np,pandas as pd,data
from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression as LR
from sklearn.ensemble import HistGradientBoostingClassifier as HG
def load(names):
    d=pd.concat([pd.read_csv('out/%s.csv.gz'%n) for n in names]).dropna(subset=['drop']).reset_index(drop=True)
    d['y']=(d['drop']>=.03).astype(int)
    d['block']=np.where(d.scen.isin(['offset','scale','stuck','noise']),'corr','comp')
    return d
F=['H','Dmax','Dimp','dom','pks','conf','rate','z0','z0imp','z0mean','zm','zmimp','zmmean','zj','zjimp','zjmean','zD1','zD2','zD4','s_fixed','s_adapt']
def rel(d):
    X={}
    for c in F:
        q=d['q_'+c] if 'q_'+c in d else None
        v=d[c]
        if c.startswith('z') and not c.startswith('zD'): X[c]=np.log((v+.1)/(q+.1))
        elif c.startswith('s_'): X[c]=np.log(v+.05)
        elif q is not None: X[c]=v-q
        else: X[c]=v
    return pd.DataFrame(X,index=d.index)
def ev(d,score,label):
    res={}
    for blk in ('all','comp','corr'):
        x=d if blk=='all' else d[d.block==blk]
        au=[];tp=[]
        for n,g in x.groupby('ds'):
            if g.y.sum()<20 or (1-g.y).sum()<20: continue
            v=score.loc[g.index]; au.append(A(g.y,v))
            t=np.quantile(v[g.y==0],.8); tp.append((v[g.y==1]>t).mean())
        res[blk]=(round(float(np.mean(au)),3),round(float(np.mean(tp)),3),len(au))
    print(f'{label:14s}',res)
