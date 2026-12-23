from third_an import *
d=load(data.DEV); R=['r_'+f for f in F]
large=['abalone','winewhite','adult','HI','MedExp']
for name,cols,sets in [('norm all',F,data.DEV),('raw all',R,data.DEV),('both all',F+R,data.DEV),('raw large',R,large),('norm large',F,large)]:
    e=d[d.ds.isin(sets)].reset_index(drop=True)
    for k in ('lr','hg'):
        s=np.zeros(len(e))
        for n in sets:
            te=(e.ds==n).to_numpy(); s[te]=model(k).fit(e[~te][cols],e[~te].y).predict_proba(e[te][cols])[:,1]
        e['s']=s; au=np.mean([A(g.y,g.s) for _,g in e.groupby('ds')])
        # threshold: highest BA among those with recall >= fixed
        best=(0,)
        for q in np.linspace(.1,.9,81):
            e['x']=(s>np.quantile(s,q)).astype(int); T=table(e,['x','fixed'])
            r={m:[float(T[m,c].mean()) for c in ('fpr','tpr','ba')] for m in ('x','fixed')}
            if r['x'][1]>=r['fixed'][1] and r['x'][2]>best[0]: best=(r['x'][2],np.round(r['x'],1),np.round(r['fixed'],1))
        print(f'{name:11s} {k} AUC {au:.3f} at recall>=fixed: x {best[1] if best[0] else None} fixed {best[2] if best[0] else None}')
