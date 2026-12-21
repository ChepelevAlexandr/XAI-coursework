"""Audit the recorded evidence and reconstruct descriptive, equal-FPR ROC comparisons."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import tempfile
from scripts.alarm_stats import rates,counts
import numpy as np
from sklearn.metrics import roc_curve,roc_auc_score
from scripts.alarm_run import write_json,write_csv
from scripts.alarm_stats import serialize,samples
from src.alarm_data import MAIN,TIME,sha
from src.alarm import SCENARIOS,METHODS,WIDTH

SCORES = ('fixed','adaptive','ks_only','direction','soft','x_only')


def require(ok,where):
    if not ok:
        raise ValueError(where)


def review(root):
    meta = json.loads((root/'models.json').read_text())
    proof = {int(r['uid']):r for r in csv.DictReader((root/'reproduction.csv').open())}
    require(set(map(int,meta))==proof.keys()==set(MAIN+TIME),'sources')
    grouped = defaultdict(list)
    with gzip.open(root/'windows.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            grouped[int(r['uid'])].append(r)
    require(grouped.keys()==proof.keys(),'coverage')
    blocks = defaultdict(list)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'file'
        for uid,records in sorted(grouped.items()):
            info = meta[str(uid)]
            c = proof[uid]
            require(info['uid']==uid and tuple(info['methods'])==METHODS,uid)
            write_json(path,info)
            require(sha(path.read_bytes())==c['meta']==c['replay_meta'],uid)
            write_csv(path,records)
            require(sha(path.read_bytes())==c['windows']==c['replay_windows'],uid)
            require(len(records)==int(c['count']),uid)
            stored = root/'signals'/f'{uid}-signals.csv.gz'
            require(sha(stored.read_bytes())==c['signals']==c['replay_signals']==info['signals_sha'],uid)
            models = info['models']
            require(len(models)==(2 if uid in TIME else 6),uid)
            for i in range(0,len(models),2):
                a,b = models[i:i+2]
                for k in ('split','split_sha','train_sha','window_sha','leading','train','ref','test'):
                    require(a[k]==b[k],(uid,k))
                for m in (a,b):
                    require(m['max_error']<=1e-8 and min(m['thresholds'])>0 and
                            len(m['thresholds'])==m['p'],uid)
            if uid in TIME:
                require(len(records)==2*(models[0]['test']//WIDTH),uid)
            regular = {}
            with gzip.open(stored,'rt') as stream:
                for r,s in zip(records,csv.DictReader(stream),strict=True):
                    require(all(s[k]==r[k] for k in ('uid','split','model','scenario','rep','alarm')),uid)
                    key = r['model'],int(r['split']),int(r['rep'])
                    v = np.array([float(s[k]) for k in SCORES])
                    require(np.isfinite(v).all(),uid)
                    for i,k in enumerate(SCORES[:5]):
                        bound = .015 if k=='soft' else 1.
                        if abs(v[i]-bound)>1e-10:
                            require(int(s['alarm'][METHODS.index(k)])==int(v[i]>bound),(uid,k))
                    good = bool(r['auc'] and r['ref_auc'])
                    require(good==bool(r['drop']),uid)
                    if good:
                        observed,ref = float(r['auc']),float(r['ref_auc'])
                        require(0<=observed<=1 and 0<=ref<=1 and ref-observed==float(r['drop']),uid)
                        if r['scenario'] in SCENARIOS:
                            blocks[uid,key[0],key[1]].append([int(float(r['drop'])>=.03),int(r['alarm'][0]),int(r['alarm'][1]),*v])
                    if r['scenario']=='uniform':
                        regular[key] = r,s
                    if r['scenario']=='invert':
                        baseline,p = regular[key]
                        require(all(p[k]==s[k] for k in s if k!='scenario'),uid)
                        if good:
                            require(abs(float(baseline['auc'])+observed-1)<1e-12,uid)
    print(sum(map(len,grouped.values())),'records,',sum(len(m['models']) for m in meta.values()),
          'models, maximum SHAP residual',max(d['max_error'] for m in meta.values() for d in m['models']))
    return blocks


def scorecard(root,blocks):
    models = json.loads((root/'models.json').read_text())
    for u in MAIN:
        data = np.vstack([blocks[u,'tree',i] for i in range(3)])
        y,old,new = data[:,:3].T
        table = counts(y,np.column_stack([old,new]),.5)
        metrics = rates(table)
        entry = dict(uid=u,name=models[str(u)]['name'],windows=len(data),events=int(y.sum()),
                     false_fixed=int(table[0,3]),false_adaptive=int(table[1,3]),
                     missed_fixed=int(table[0,5]),missed_adaptive=int(table[1,5]))
        for metric,pair in zip(('FPR','recall','BA'),metrics.T):
            for method,m in zip(('fixed','adaptive'),pair):
                entry[metric+'_'+method] = round(float(m)*100,4) if np.isfinite(m) else ''
            entry[metric+'_delta_pp'] = round(float(pair[1]-pair[0])*100,4) if np.isfinite(pair).all() else ''
        yield entry


def ranking(blocks):
    # This is an evaluation on the ROC curve, never a deployable threshold.
    values = defaultdict(list)
    for (u,m,i),rows in sorted(blocks.items()):
        y,fixed,_,*scores = np.array(rows).T
        if len(set(y))!=2:
            continue
        target = fixed[y==0].mean()
        for method,s in zip(SCORES,scores):
            fp,tp,_ = roc_curve(y,s,drop_intermediate=False)
            values[u,m,method].append([roc_auc_score(y,s),*np.interp([.10,.20,target],fp,tp),target])
    fields = ['auroc','tpr10','tpr20','tpr_fixed_fpr','fixed_fpr']
    detail,summary = [],[]
    for model in ('tree','logit'):
        all_scores = {}
        for method in SCORES:
            rows = []
            for u in MAIN:
                data = values[u,model,method]
                if not data:
                    continue
                avg = np.mean(data,axis=0)
                rows.append(avg)
                detail.append(dict(model=model,method=method,uid=u,splits=len(data),**dict(zip(fields,avg))))
            all_scores[method] = np.array(rows)
        for method,mat in all_scores.items():
            row = dict(model=model,method=method,datasets=len(mat),**dict(zip(fields,mat.mean(0))))
            for k,delta in zip(fields[:4],(mat-all_scores['fixed']).T):
                lo,hi = np.quantile(delta[samples(len(delta))].mean(1),[.025,.975])
                row['delta_'+k] = delta.mean()
                row[k+'_lo'],row[k+'_hi'] = lo,hi
            summary.append(row)
    return dict(ranking=summary,ranking_by_dataset=detail)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results/alarm'))
    parser.add_argument('--build',action='store_true')
    args = parser.parse_args()
    blocks = review(args.root)
    tables = ranking(blocks)
    tables['scorecard'] = list(scorecard(args.root,blocks))
    for name,rows in tables.items():
        path = args.root/(name+'.csv')
        data = serialize(rows)
        if args.build:
            path.write_bytes(data)
        require(data==path.read_bytes(),path)
        print(path,len(rows))
