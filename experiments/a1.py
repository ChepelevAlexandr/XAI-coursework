from an import *
d=load(data.DEV); X=rel(d)
print({n:round(g.y.mean(),2) for n,g in d.groupby('ds')}, d.groupby('scen').y.mean().round(2).to_dict())
for c in ['s_fixed','s_adapt','H','z0','zm','zj','zD1','zD2','zD4','Dmax','Dimp','dom','pks','conf','z0imp','zjimp','zmimp','zmmean','z0mean']:
    ev(d,X[c],c)
# leave-one-dataset-out
sets={'H+Dmax':['H','Dmax'],'H+z0':['H','z0','z0imp'],'H+zj':['H','zj','zjimp'],'H+z0+zj+D':['H','z0','z0imp','zj','zjimp','zm','Dmax','Dimp'],
 'all':F,'noH':[c for c in F if c not in('H','conf','s_adapt')],'H+conf+pks+rate':['H','conf','pks','rate'],'SHAP+H':['H','z0','z0imp','z0mean','zj','zjimp','zjmean','zm','zmimp','zmmean','zD2','Dmax','Dimp']}
for nm,cols in sets.items():
    for kind in ('lr','hg'):
        s=pd.Series(0.,index=d.index)
        for n in data.DEV:
            tr=d.ds!=n
            m=LR(C=.3,max_iter=3000) if kind=='lr' else HG(max_depth=3,max_iter=150,learning_rate=.05,min_samples_leaf=200)
            Z=X[cols]; mu=Z[tr].mean(); sg=Z[tr].std()+1e-9; Z=((Z-mu)/sg).clip(-6,6)
            m.fit(Z[tr],d.y[tr]); s[~tr]=m.predict_proba(Z[~tr])[:,1]
        ev(d,s,kind+' '+nm)
