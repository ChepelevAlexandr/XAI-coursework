"""Exploratory controls. Generate decisions without opening the historical or test labels."""
import argparse
import csv
import gzip
from pathlib import Path
import numpy as np
from scripts.alarm_run import write_csv, fit_model, plan
from scripts.alarm_stats import rates,counts,serialize,compare,report
from src.alarm_data import SEED, MAIN, read, split_ids, sha
from src.alarm import SCENARIOS, Monitor, change, multiplier, WIDTH
from src.monitor import Rule, quantile

COLUMNS = ('fixed','adaptive','ks10','ks25','max10','max25','constant10','constant25',
           'resampled_fixed','resampled_adaptive')
PAIRS = (('adaptive','fixed'),('ks10','fixed'),('ks25','fixed'),
         ('ks10','max10'),('ks25','max25'),('ks10','constant10'),('ks25','constant25'),
         ('resampled_adaptive','resampled_fixed'),('adaptive','resampled_fixed'))
ROOT = Path('results/alarm')


def resampled_thresholds(phi,seed):
    # Explicitly simulate sampling error of both means. Two independent draws from history.
    rng = np.random.default_rng(seed)
    mean = []
    phi = np.abs(phi)
    for n in (WIDTH,len(phi)):
        # Equal to sampling with replacement, but no large 3D tensor.
        counts = rng.multinomial(n,np.full(len(phi),1./len(phi)),size=699)
        mean.append((counts@phi)/n)
    s = abs(mean[0]-mean[1])
    fixed = Rule.fit(s[:300],np.zeros_like(s[:300]),0)
    q = quantile(fixed.scores(s[300:],np.zeros_like(s[300:])),.05)
    return fixed.a+q*np.maximum(fixed.mad,1e-12)


def generate(uid,out):
    x,labels,boundary = read(uid)
    rows = []
    for split in range(3):
        seed = [SEED,uid,split]
        train,r,t = split_ids(uid,x,boundary,split)
        ref,test = x[r],x[t]
        y = labels(train,train)
        for kind in ('tree','logit'):
            explain = fit_model(kind,x[train],y,int(np.random.SeedSequence(seed).generate_state(1)[0]))
            pr,phi,_ = explain(ref)
            monitor = Monitor.fit(ref,phi,pr,seed+[1])
            pt,v,_ = explain(test)
            if kind=='tree':
                ids,keys = plan(test,pt,int(abs(phi).mean(0).argmax()),seed+[2],False)
            bits,scores = monitor.evaluate(test,v,pt,ids)
            s,d = change(ref,phi,test,v,ids)
            z = np.clip((d-monitor.d0)/monitor.spread,0,1)
            maximum = z.max(1,keepdims=True)
            local = (z+maximum)*.5
            alt = resampled_thresholds(phi,seed+[808])
            t = monitor.thresholds
            scale = 1+multiplier(scores['soft'])[:,None]*local
            limits = (t,t*scale,t*(1+.1*local),t*(1+.25*local),t*(1+.1*maximum),t*(1+.25*maximum),
                      t*1.1,t*1.25,alt,alt*scale)
            flags = np.stack([(s>k).any(1) for k in limits],axis=1).astype(int)
            if not np.array_equal(flags[:,:2],bits[:,:2]):
                raise ArithmeticError('threshold identity')
            for i,(scenario,rep) in enumerate(keys):
                rows.append(dict(uid=uid,model=kind,split=split,scenario=scenario,rep=rep,
                                 alarm=''.join(map(str,flags[i])),control=''.join(map(str,bits[i]))))
    out.mkdir(exist_ok=True,parents=True)
    file = out/f'{uid}.csv.gz'
    write_csv(file,rows)
    print(uid,sha(file.read_bytes()),flush=True)


def summarize(out):
    # Only here, after the additional decisions have been frozen, use recorded outcomes.
    lookup = {}
    with gzip.open(ROOT/'windows.csv.gz','rt') as stream:
        for r in csv.DictReader(stream):
            if r['scenario'] in SCENARIOS:
                lookup[tuple(r[k] for k in ('uid','model','split','scenario','rep'))] = r
    tables = {}
    for u in MAIN:
        with gzip.open(out/f'{u}.csv.gz','rt') as stream:
            rows = list(csv.DictReader(stream))
        for kind in ('tree','logit'):
            block = []
            for r in rows:
                if r['model']!=kind:
                    continue
                old = lookup.pop(tuple(r[k] for k in ('uid','model','split','scenario','rep')))
                if (old['alarm']!=r['control'] or old['alarm'][:2]!=r['alarm'][:2] or int(r['uid'])!=u):
                    raise ValueError(f'not a replay of {u}')
                block.append((float(old['drop'] or 'nan'),list(map(int,r['alarm'])),
                              not r['scenario'].startswith('uncertain')))
            if len(block)!=3000:
                raise ValueError('incomplete')
            y,a,b = map(np.array,zip(*block))
            tables[kind,u,'all'] = counts(y,a,.03)
            tables[kind,u,'no_uncertain'] = counts(y[b],a[b],.03)
    if lookup:
        raise ValueError('unpaired controls')
    summary,paired = [],[]
    for kind in ('tree','logit'):
        for view in ('all','no_uncertain','min100'):
            table = np.stack([tables[kind,u,'all' if view=='min100' else view] for u in MAIN])
            if view=='min100':
                n,_,tp,fp,tn,fn = table[:,0].T
                table = table[((tp+fn)>=100)&((tn+fp)>=100)]
            values = rates(table)
            for i,name in enumerate(COLUMNS):
                summary.append(dict(view=view,model=kind,method=name,
                                    **report(table[:,i],values[:,i])))
            for a,b in PAIRS:
                paired.append(dict(view=view,model=kind,a=a,b=b,
                              **compare(values[:,COLUMNS.index(a)],values[:,COLUMNS.index(b)])))
    return dict(controls=summary,contrasts=paired)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('uids',nargs='*',type=int)
    parser.add_argument('--out',type=Path,default=Path('runs/controls'))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    for uid in args.uids:
        generate(uid,args.out)
    if not args.uids:
        for k,rows in summarize(args.out).items():
            data = serialize(rows)
            path = args.out/(k+'.csv')
            if args.check:
                if data!=path.read_bytes():
                    raise ValueError('control results differ')
            else:
                path.write_bytes(data)
        print('120 000 sets of 12 original decisions matched')
