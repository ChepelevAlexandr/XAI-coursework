"""Recompute the results from scored windows.

Pool counts over splits and repetitions before computing each source's rates.
Sources get equal weight. The bootstrap resamples paired source differences,
not windows. The only confirmation is tree / main / 0.03 / adaptive vs fixed.
"""
import argparse
import csv
from functools import lru_cache
import gzip
from io import StringIO
from pathlib import Path

import numpy as np


MAIN = {1, 107, 110, 146, 149, 267, 545, 850, 165, 291, 294, 186, 602, 464, 148,
        285, 176, 242, 10003, 10004}
FRESH = {148, 186, 464, 602}
TIME = {275, 357, 864}
MODELS = ('tree', 'logit')
THRESHOLDS = (.02, .03, .04)
RATES = ('fpr', 'recall', 'ba', 'accuracy', 'precision')
COUNTS = ('n', 'na', 'tp', 'fp', 'tn', 'fn')
SEED = 20261223


def counts(drop, alarm, threshold):
    """Integer columns in COUNTS order for one cell and all rules."""
    good = np.isfinite(drop)
    pos = good & (drop >= threshold)
    neg = good & ~pos
    tp = alarm[pos].sum(axis=0, dtype=np.int64)
    fp = alarm[neg].sum(axis=0, dtype=np.int64)
    return np.column_stack((np.full_like(tp, good.sum()), np.full_like(tp, (~good).sum()),
                            tp, fp, neg.sum()-fp, pos.sum()-tp))


def read_cells(path, methods, scenarios):
    """Verify coverage and retain sufficient statistics per source, split, model and scenario."""
    if len(set(methods)) != len(methods) or not {'adaptive','fixed'} <= set(methods):
        raise ValueError('invalid methods')
    if set(scenarios) != {'uniform', *(f'{s}{k}' for s in ('domain','leading','uncertain')
                                      for k in (2,4,8))} or len(scenarios) != 10:
        raise ValueError('unexpected scenario list')
    draws = (*scenarios, 'sensor', 'invert')
    blocks = {(u,m,i,s):{} for u in MAIN for m in MODELS for i in range(3) for s in draws}
    blocks.update({(u,m,0,'time'):{} for u in TIME for m in MODELS})
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        for line, r in enumerate(csv.DictReader(stream), 2):
            key = int(r['uid']), r['model'], int(r['split']), r['scenario']
            rep = int(r['rep'])
            if key not in blocks or rep < 0 or rep in blocks[key]:
                raise ValueError(f'line {line}: duplicate or unknown window {key}, {rep}')
            if r['drop'] == '':
                drop = np.nan
            else:
                drop = float(r['drop'])
                if not -1 <= drop <= 1:
                    raise ValueError(f'line {line}: drop outside [-1,1]')
            flags = r['alarm']
            if len(flags) != len(methods) or not set(flags) <= {'0','1'}:
                raise ValueError(f'line {line}: invalid alarm bits')
            blocks[key][rep] = (drop, flags)

    cells = {}
    for key, block in blocks.items():
        uid, model, split, scenario = key
        n = len(block) if uid in TIME else 100
        if not n or block.keys() != set(range(n)) or n != len(blocks[uid,'tree',split,scenario]):
            raise ValueError(f'incomplete or unpaired block {key}')
        if scenario == 'invert':
            source = blocks[uid,model,split,'uniform']
            if any(block[i][1] != source[i][1] for i in block):
                raise ValueError(f'alarms changed on label inversion {key}')
        drop = np.array([block[i][0] for i in range(n)])
        bits = ''.join(block[i][1] for i in range(n)).encode('ascii')
        alarm = (np.frombuffer(bits, np.uint8) - 48).reshape(n, len(methods))
        cells[key] = np.stack([counts(drop, alarm, threshold) for threshold in THRESHOLDS])
    return cells


def rates(table):
    """Last axis = COUNTS. A blank rate is neither zero nor evidence of equality."""
    n, _, tp, fp, tn, fn = np.moveaxis(table, -1, 0)
    def ratio(a, b):
        return np.divide(a, b, where=b>0, out=np.full(a.shape, np.nan))
    fpr = ratio(fp, fp+tn)
    # Recall and BA comparisons are restricted to sources with both classes.
    recall = np.where(fp+tn > 0, ratio(tp, tp+fn), np.nan)
    return np.stack((fpr, recall, (1-fpr+recall)/2, ratio(tp+tn,n), ratio(tp,tp+fp)), axis=-1)


def report(table, values):
    out = dict(datasets=len(table), **dict(zip(COUNTS, table.sum(axis=0).tolist())))
    for name, column in zip(RATES, values.T):
        valid = column[np.isfinite(column)]
        out[name] = valid.mean() if len(valid) else ''
        out['n_'+name] = len(valid)
    return out


@lru_cache(maxsize=24)
def samples(n):
    return np.random.default_rng(SEED).integers(n, size=(10000,n))


def compare(left, right, primary=False):
    """Each rate uses only pairs on which both methods define that rate."""
    result = {}
    for name, delta in zip(RATES, (left-right).T):
        v = delta[np.isfinite(delta)]
        lo, hi = np.quantile(v[samples(len(v))].mean(axis=1), [.025,.975]) if len(v) else ('','')
        result.update({'n_'+name:len(v), 'delta_'+name:v.mean() if len(v) else '',
                       name+'_lo':lo, name+'_hi':hi})
    result.update(hypothesis='', goal='')
    if primary:
        supported = (result['n_ba'] >= 10 and result['fpr_hi'] < 0 and result['recall_lo'] >= -.05)
        result['hypothesis'] = int(supported)
        result['goal'] = int(supported and result['ba_lo'] > 0)
    return result


def groups(scenarios):
    all_splits = range(3)
    yield 'main', MAIN, all_splits, scenarios, THRESHOLDS
    yield 'real', MAIN-{107,242}, all_splits, scenarios, THRESHOLDS
    yield 'fresh', FRESH, all_splits, scenarios, THRESHOLDS
    yield 'time', TIME, [0], ['time'], THRESHOLDS
    yield 'no_uncertain', MAIN, all_splits, [s for s in scenarios if not s.startswith('uncertain')], THRESHOLDS
    for s in (*scenarios,'sensor','invert'):
        yield s, MAIN, all_splits, [s], THRESHOLDS if s in ('uniform','sensor','invert') else (.03,)
    for split in all_splits:
        yield f'split{split}', MAIN, [split], scenarios, (.03,)


def summarize(cells, methods, scenarios):
    summary, by_dataset, paired, leave_one_out = [], [], [], []
    a, f = methods.index('adaptive'), methods.index('fixed')
    for group, members, splits, shifts, thresholds in groups(scenarios):
        ids = sorted(members)
        for model in MODELS:
            blocks = np.stack([np.sum([cells[uid,model,i,s] for i in splits for s in shifts], axis=0)
                               for uid in ids])
            for threshold in thresholds:
                prefix = dict(group=group, model=model, threshold=threshold)
                table = blocks[:,THRESHOLDS.index(threshold)]
                values = rates(table)
                for j, method in enumerate(methods):
                    base = dict(**prefix, method=method)
                    summary.append(dict(**base, **report(table[:,j], values[:,j])))
                    if group in ('main','time') or (threshold == .03 and
                            (group in ('sensor','invert','uniform') or group.startswith('split'))):
                        for i, uid in enumerate(ids):
                            by_dataset.append(dict(**base, uid=uid,
                                **report(table[i:i+1,j],values[i:i+1,j])))
                    if j == a or (group != 'main' and j != f):
                        continue
                    primary = group == 'main' and model == 'tree' and threshold == .03 and j == f
                    paired.append(dict(**prefix, a='adaptive', b=method,
                                       **compare(values[:,a],values[:,j],primary)))
                if group == 'main' and threshold == .03:
                    for uid in ids:
                        keep = np.asarray(ids) != uid
                        leave_one_out.append(dict(**prefix, uid=uid, a='adaptive', b='fixed',
                                                  **compare(values[keep,a],values[keep,f])))
    return dict(summary=summary, by_dataset=by_dataset, paired=paired, leave_one_out=leave_one_out)


def serialize(rows):
    out = StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, '.12g') if isinstance(v, (float,np.floating)) else v
                         for k,v in row.items()})
    return out.getvalue().encode('utf-8')


def main():
    from src.alarm import METHODS, SCENARIOS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=Path('results/alarm'))
    parser.add_argument('--check', action='store_true', help='compare without writing')
    args = parser.parse_args()
    cells = read_cells(args.root/'windows.csv.gz', METHODS, SCENARIOS)
    for name, rows in summarize(cells, METHODS, SCENARIOS).items():
        path = args.root/(name+'.csv')
        data = serialize(rows)
        if args.check:
            if data != path.read_bytes():
                raise ValueError(f'statistics differ for {path}')
        else:
            path.write_bytes(data)
        print(path, len(rows))


if __name__ == '__main__':
    main()
