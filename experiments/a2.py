import json
from an import *
d=load(data.HOLD); X=rel(d); dv=load(data.DEV); Xv=rel(dv)
d['soft']=(d.H>=.015).astype(int); d['cal']=(d.z0>d.q_z0).astype(int)
ms=['o_fixed','o_adapt','cal','soft']
for cols_name,cols in [('lrA',['H','z0','z0imp','zj','zjimp','zm','Dmax','Dimp']),('lrB',['H','z0','z0imp','z0mean','zj','zjimp','zjmean','zm','zmimp','zmmean','zD2','Dmax','Dimp'])]:
    mu=Xv[cols].mean(); sg=Xv[cols].std()+1e-9
    m=LR(C=.3,max_iter=3000).fit(((Xv[cols]-mu)/sg).clip(-6,6),dv.y)
    d[cols_name]=m.predict_proba(((X[cols]-mu)/sg).clip(-6,6))[:,1]
d['sH']=X.H; d['sz0']=X.z0; d['sad']=X.s_adapt; d['sfx']=X.s_fixed; d['szj']=X.zj
rng=np.random.default_rng(20261223)
def ci(v):
    v=np.asarray(v.dropna()); b=v[rng.integers(len(v),size=(10000,len(v)))].mean(1)
    return [round(float(v.mean()),4),round(float(np.quantile(b,.025)),4),round(float(np.quantile(b,.975)),4),len(v)]
R={}
for blk in ('comp','corr'):
    T={}
    for n,g in d[d.block==blk].groupby('ds'):
        r={}
        for m in ms:
            f=g[g.y==0][m].mean(); t=g[g.y==1][m].mean()
            r[m+'_fpr'],r[m+'_tpr'],r[m+'_ba']=100*f,100*t,50*(t+1-f)
        for s in ['sfx','sad','sz0','szj','sH','lrA','lrB']:
            r[s+'_auc']=A(g.y,g[s]) if g.y.sum()>=20 and (1-g.y).sum()>=20 else np.nan
        r['deg']=g.y.mean()*100
        T[n]=r
    T=pd.DataFrame(T).T; T.to_csv('hold_%s.csv'%blk)
    print(blk,'deg',round(T.deg.mean(),1))
    for m in ms: print(' ',m,[round(float(T[m+'_'+k].mean()),2) for k in ('fpr','tpr','ba')])
    print(' auc',{s:round(float(T[s+'_auc'].mean()),3) for s in ['sfx','sad','sz0','szj','sH','lrA','lrB']})
    R[blk]={'deg':T.deg.mean(),'rates':{m:[float(T[m+'_'+k].mean()) for k in ('fpr','tpr','ba')] for m in ms},
      'auc':{s:float(T[s+'_auc'].mean()) for s in ['sfx','sad','sz0','szj','sH','lrA','lrB']},
      'ci':{n:ci(T[a]-T[b]) for n,a,b in [('a-f_fpr','o_adapt_fpr','o_fixed_fpr'),('a-f_tpr','o_adapt_tpr','o_fixed_tpr'),('a-f_ba','o_adapt_ba','o_fixed_ba'),
        ('a-s_ba','o_adapt_ba','soft_ba'),('a-c_fpr','o_adapt_fpr','cal_fpr'),('a-c_tpr','o_adapt_tpr','cal_tpr'),('a-c_ba','o_adapt_ba','cal_ba'),('a-c_auc','sad_auc','sz0_auc'),('lrA-H_auc','lrA_auc','sH_auc'),('lrB-H_auc','lrB_auc','sH_auc'),('a-H_auc','sad_auc','sH_auc')]}}
    R[blk]['wins']={'a_fpr_lt_f':int((T.o_adapt_fpr<T.o_fixed_fpr).sum()),'a_ba_gt_f':int((T.o_adapt_ba>T.o_fixed_ba).sum()),'n':len(T)}
    for k,v in R[blk]['ci'].items(): print('  ',k,v)
    print('  ',R[blk]['wins'])
for n in data.HOLD:
    g=d[d.ds==n]
json.dump(R,open('hold.json','w'),indent=1)
