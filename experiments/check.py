"""Verify reported metrics from archived windows without downloading the raw datasets."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import data
from an import load
import third_an


def check(label, actual, expected, decimals=2):
    values = np.asarray(actual, dtype=float)
    np.testing.assert_allclose(values, expected, atol=.5*10**(-decimals), rtol=0, err_msg=label)
    print(label, values.round(decimals).tolist())


def rates(d, alarms):
    # First pool the splits of each source, then weight sources equally.
    g = d.assign(alarm=alarms).groupby(['ds','y']).alarm.mean().unstack()*100
    return pd.DataFrame(dict(fpr=g[0], recall=g[1], ba=(100+g[1]-g[0])/2))


def composition(names):
    d = load(names)
    if set(d.ds) != set(names):
        raise ValueError('Missing source')
    return d[d.block=='comp']


def main():
    names = data.DEV+data.HOLD+data.FRESH+data.FRESH2
    if len(set(names)) != len(names) or len(names) != 80:
        raise ValueError('Dataset lists overlap or are incomplete')
    for name in names:
        saved = pd.read_csv(f'out/{name}.csv.gz',usecols=['ds','split','scen','o_fixed','o_adapt'])
        if (set(saved.ds)!={name} or saved.groupby('split').size().to_dict()!={0:1400,1:1400,2:1400}
                or not saved[['o_fixed','o_adapt']].isin([0,1]).all().all()):
            raise ValueError(name)
    d = composition(data.HOLD)
    fixed = rates(d,d.o_fixed)
    adaptive = rates(d,d.o_adapt)
    check('HOLD fixed',fixed.mean(),[55.09,65.42,55.17])
    check('HOLD adaptive',adaptive.mean(),[34.59,64.83,65.12])
    check('HOLD predictions',rates(d,d.H>=.015).mean(),[26.39,66.04,69.82])
    strict = pd.read_csv('training_only.csv',index_col=0)
    for name,expected in [('o_fixed',fixed),('o_adapt',adaptive)]:
        pd.testing.assert_frame_equal(strict.filter(like=name+'_').sort_index(),
                                      expected.add_prefix(name+'_').sort_index(),atol=1e-10,rtol=0)
    if not (adaptive.fpr < fixed.fpr).all():
        raise ValueError('FPR did not decrease on every HOLD dataset')
    rng = np.random.default_rng(20261223)
    for col, expected in zip(fixed, [[-24.20,-16.74],[-5.76,4.42],[7.62,12.41]]):
        delta = (adaptive[col]-fixed[col]).to_numpy()
        boot = rng.choice(delta,(10000,len(delta))).mean(1)
        check('95% '+col,np.quantile(boot,[.025,.975]),expected)
    for names, threshold, expected in [(data.FRESH,13.803,[32.4,55.6,61.6]),(data.FRESH2,8,[40.5,78.3,68.9])]:
        d = composition(names)
        check('theta '+str(threshold),rates(d,d.zD1-d.q_zD1+1000*d.H>threshold).mean(),expected,1)
    test = Path('third_test.txt').read_text().split()
    if len(set(test))!=53 or set(test).intersection(data.DEV):
        raise ValueError('Invalid SHAP evaluation split')
    dv,dt = third_an.load(data.DEV),third_an.load(test)
    cols = ['r_'+f for f in third_an.F]
    score = third_an.model('lr').fit(dv[cols],dv.y).predict_proba(dt[cols])[:,1]
    threshold = json.loads(Path('third_frozen.json').read_text())['thr']
    check('SHAP only',rates(dt,score>threshold).mean(),[50.2,70.6,60.1],1)
    auc = [roc_auc_score(g.y,g.score) for _,g in dt.assign(score=score).groupby('ds') if g.y.nunique()==2]
    check('SHAP ROC-AUC',np.mean(auc),.66)
    w = pd.read_csv('../results/alarm/windows.csv.gz',dtype={'alarm':str})
    w = w[(w.scenario=='time')&(w.model=='tree')].dropna(subset=['drop'])
    for idx,fp in [(0,72),(1,40),(7,22)]:
        a = w.alarm.str[idx]=='1'
        y = w['drop']>=.03
        check('time: FP, negatives, TP, positives',[(a&~y).sum(),(~y).sum(),(a&y).sum(),y.sum()],[fp,72,18,18],0)


if __name__=='__main__':
    main()
