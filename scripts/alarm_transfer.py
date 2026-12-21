"""Проверка порогов на восьми наборах с окнами по 512 объектов."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from time import sleep
import numpy as np
from src.alarm import multiplier
from src.data import audit,study
from src import external_data
from src.measure import FeatureCache
from src.monitor import window_ids, Rule, soft_auc, quantile, SCENARIOS
from src.transfer_data import sha
from scripts.alarm_run import write_csv, auc
from scripts.alarm_stats import rates,counts,serialize

METHODS = ('fixed','adaptive','direction','ks_only','soft','ks10','ks25')
OLD = (2,222,372,468,94,159,327,350)


def bundle(uid):
    for attempt in range(4):
        try:
            if uid in external_data.SOURCES:
                return external_data.prepare(uid)
            cache = audit.DATA/'raw'
            cache.mkdir(parents=True,exist_ok=True)
            audit.audit(next(s for s in audit.SOURCES if s.uci_id==uid),cache)
            return study.prepare(uid)
        except OSError:
            if attempt==3:
                raise
            sleep(5*(attempt+1))


def infer(cache,pools,n):
    sf,df = cache.measure('calibration-fit',pools['calibration-fit'])
    sc,dc = cache.measure('calibration-cutoff',pools['calibration-cutoff'])
    s,d = cache.measure('test',pools['test'][:n])
    f = Rule.fit(sf,df,0)
    q = quantile(f.scores(sc,dc),.05)
    t = f.a+q*np.maximum(f.mad,1e-12)
    d0,d95 = np.quantile(df,[.5,.95],axis=0)
    z = np.clip((d-d0)/(d95-d0+.03),0,1)
    drift = .5*(z+z.max(1,keepdims=True))
    h = soft_auc(cache.proba['reference'])-soft_auc(cache.proba['test'][pools['test'][:n]])
    mult = multiplier(h)[:,None]

    def alarm(k):
        return (s>t*(1+k)).any(1)
    flags = [alarm(0),alarm(mult*drift),alarm(mult),alarm(.8*drift),h>=.015,
             alarm(.1*drift),alarm(.25*drift)]
    if not np.array_equal(flags[0],f.scores(s,d)>q):
        raise ArithmeticError('threshold identity')
    return np.column_stack(flags).astype(int)


def generate(uid,out):
    phase = 'external' if uid in external_data.SOURCES else 'main'
    cfg = json.loads(Path('configs/'+('external' if phase=='external' else 'study')+'.json').read_text())
    b = bundle(uid)
    rows = []
    predictions = {}
    for model in cfg['models']:
        cache = FeatureCache(b,model,cfg['seed'],exact_tree=phase=='external')
        if model=='tree':
            pools,_ = window_ids(uid,b,cache,cfg)
        n = len(SCENARIOS)*cfg['n']
        flags = infer(cache,pools,n)
        predictions[model] = (cache.proba['reference'], cache.proba['test'][pools['test'][:n]])
        for i,bits in enumerate(flags):
            rows.append(dict(uid=uid,phase=phase,model=model,block=i//len(SCENARIOS),
                             scenario=SCENARIOS[i%len(SCENARIOS)],alarm=''.join(map(str,bits))))
    path = out/f'{uid}.csv.gz'
    out.mkdir(exist_ok=True,parents=True)
    write_csv(path,rows)
    print(uid,sha(path.read_bytes()))

    # Сверяем качество только после записи всех решений по набору.
    yr, yt = (external_data if phase == 'external' else study).reveal(uid)
    expected = reference()
    for model, (pr, pt) in predictions.items():
        ref = auc(yr[None], pr[None])[0]
        scores = auc(yt[pools['test'][:n]], pt)
        for i, value in enumerate(scores):
            block, j = divmod(i, len(SCENARIOS))
            row = expected[uid, model, block, SCENARIOS[j]]
            if ref != float(row['auc_ref']) or value != float(row['auc']):
                raise ValueError(f'ROC-AUC mismatch {uid} {model} {i}')


def reference():
    with gzip.open('results/alarm/reference.csv.gz', 'rt') as stream:
        return {(int(r['uid']), r['model'], int(r['block']), r['scenario']): r
                for r in csv.DictReader(stream)}


def summarize(out):
    ref = reference()
    tables = {}
    for uid in OLD:
        with gzip.open(out/f'{uid}.csv.gz','rt') as stream:
            data = list(csv.DictReader(stream))
        for model in ('tree','linear'):
            drops,bits,scenarios = [],[],[]
            for r in data:
                if r['model']!=model:
                    continue
                key = uid,model,int(r['block']),r['scenario']
                old = ref.pop(key)
                if old['fixed']!=r['alarm'][0] or old['soft']!=r['alarm'][4] or int(r['uid'])!=uid:
                    raise ValueError(f'control mismatch {key}')
                drops.append(float(old['auc_ref'])-float(old['auc']))
                bits.append(list(map(int,r['alarm'])))
                scenarios.append(r['scenario'])
            if len(bits)!=1400:
                raise ValueError(uid)
            for view in ('all','no_uncertain'):
                keep = np.array([view=='all' or not s.startswith('uncertain') for s in scenarios])
                tables[view,model,uid] = counts(np.array(drops)[keep],np.array(bits)[keep],.03)
    if ref:
        raise ValueError('missing rows')
    rows = []
    from scripts.alarm_stats import report
    for view in ('all','no_uncertain'):
        for model in ('tree','linear'):
            for group,ids in [('all',OLD),('main',OLD[:4]),('external',OLD[4:])]+[(str(u),[u]) for u in OLD]:
                table = np.stack([tables[view,model,u] for u in ids])
                for i,method in enumerate(METHODS):
                    rows.append(dict(view=view,group=group,model=model,method=method,
                                     **report(table[:,i],rates(table[:,i]))))
    return serialize(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('uids',nargs='*',type=int)
    parser.add_argument('--out',type=Path,default=Path('runs/alarm-old'))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    for uid in args.uids:
        generate(uid,args.out)
    if not args.uids:
        data = summarize(args.out)
        path = args.out/'transfer.csv'
        if args.check:
            if path.read_bytes()!=data:
                raise ValueError('transfer table differs')
        else:
            path.write_bytes(data)
        print('22 400 paired decisions checked against original fixed and soft controls')
