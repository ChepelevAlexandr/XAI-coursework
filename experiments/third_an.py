import sys,json,numpy as np,pandas as pd,data
from sklearn.linear_model import LogisticRegression as LR
from sklearn.ensemble import HistGradientBoostingClassifier as HG
from sklearn.metrics import roc_auc_score as A
from third import F
def load(names):
    d=pd.concat([pd.read_csv('third/%s.csv.gz'%n) for n in names]).dropna(subset=['drop']).reset_index(drop=True)
    d['y']=(d['drop']>=.03).astype(int); d[F]=d[F].clip(-10,30); return d
def model(k):
    return LR(C=.3,max_iter=3000) if k=='lr' else HG(max_depth=3,max_iter=100,learning_rate=.05,min_samples_leaf=200,random_state=0)
def table(d,cols):
    T={}
    for n,g in d.groupby('ds'):
        r={}
        for m in cols:
            f=100*g[g.y==0][m].mean(); t=100*g[g.y==1][m].mean(); r[m,'fpr'],r[m,'tpr'],r[m,'ba']=f,t,(t+100-f)/2
        T[n]=r
    return pd.DataFrame(T).T
if __name__=='__main__':
    d=load(data.DEV)
    for k in ('lr','hg'):
        s=np.zeros(len(d))
        for n in data.DEV:
            te=(d.ds==n).to_numpy(); s[te]=model(k).fit(d[~te][F],d[~te].y).predict_proba(d[te][F])[:,1]
        d[k]=s
        print(k,'AUC %.3f'%np.mean([A(g.y,g[k]) for _,g in d.groupby('ds')]))
        for q in (.3,.4,.45,.5,.55,.6,.65,.7):
            t=np.quantile(s,q); d['x']=(s>t).astype(int); T=table(d,['x','fixed'])
            print('  thr %.4f'%t,{m:[round(float(T[m,c].mean()),1) for c in ('fpr','tpr','ba')] for m in ('x','fixed')})
