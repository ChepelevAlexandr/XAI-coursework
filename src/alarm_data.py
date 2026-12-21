"""Deterministic disjoint splits. Only training targets are passed to signal generation."""
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import numpy as np
from sklearn import datasets
from time import sleep
from src.data import audit
from src import bench_extra,center_extra,transfer_data
from src.alarm_extra import SPECS,decode
from src.transfer_data import read_member,sha

SEED = 20261223
MAIN = (1,107,110,146,148,149,165,176,186,242,267,285,291,294,464,545,602,850,10003,10004)
TIME = (275,357,864)
CONFIG = {int(k):v for k,v in json.loads(Path('configs/datasets.json').read_text()).items()}


def download(url):
    for attempt in range(4):
        try:
            return audit.download(url)
        except OSError:
            if attempt==3:
                raise
            sleep(4*(attempt+1))


def archive(uid):
    if uid>=10000:
        return None
    item = CONFIG[uid]
    cache = Path('data/raw')/('alarm-'+str(uid)+'.zip')
    raw = cache.read_bytes() if cache.exists() else download(item['url'])
    if sha(raw)!=item['archive_sha256']:
        raise ValueError(f'UCI {uid} archive hash mismatch')
    if not cache.exists():
        cache.parent.mkdir(parents=True,exist_ok=True)
        cache.write_bytes(raw)
    return raw


def timeline(uid,raw):
    def read(name):
        reader = csv.reader(io.StringIO(read_member(raw,name).decode('utf-8-sig')))
        header = next(reader)
        rows = []
        for r in reader:
            if not r:
                continue
            if uid==275:
                stamp = datetime.fromisoformat(r[1]).replace(hour=int(r[5]))
                features = [float(r[j]) for j in (2,*range(4,14))]
            elif uid==357:
                stamp = datetime.fromisoformat(r[-7])
                features = list(map(float,r[-6:-1]))
            else:
                stamp = datetime.strptime(r[0].strip()+' '+r[1].strip(),'%Y/%m/%d %H:%M:%S')
                fields = dict(zip(header[2:-1],map(float,r[2:-1]),strict=True))
                features = [np.mean([fields[f'S{j}_{k}'] for j in range(1,5)])
                            for k in ('Temp','Light','Sound')]
                features += [fields[k] for k in ('S5_CO2','S6_PIR','S7_PIR')]
            rows.append((stamp,features,r[-1]))
        return sorted(rows,key=lambda a:a[0])
    if uid==357:
        train = read('datatraining.txt')
        boundary = len(train)
        rows = train+read('datatest2.txt')
    else:
        rows = read('hour.csv' if uid==275 else 'occupancy_estimation.csv')
        boundary = sum(t.year==2011 for t,_,_ in rows) if uid==275 else len(rows)//2
    if not rows[boundary-1][0]<rows[boundary][0]:
        raise ValueError('chronology')
    return [r[1] for r in rows], [r[2] for r in rows], boundary


def read(uid):
    raw = archive(uid)
    boundary = None
    if uid in SPECS:
        x,_ = decode(uid,raw)
        def labels(train,ids):
            return decode(uid,raw,train,ids)[1]
    elif uid in TIME:
        x,tokens,boundary = timeline(uid,raw)
        def labels(train,ids):
            cut = np.median([float(tokens[i]) for i in train]) if uid==275 else 0
            return np.array([float(tokens[i])>cut for i in ids],int)
    elif uid in (10003,10004):
        data = (datasets.load_breast_cancer if uid==10003 else datasets.load_digits)()
        x = data.data
        def labels(train,ids):
            return (data.target[ids]==0 if uid==10003 else data.target[ids]>=5).astype(int)
    elif uid in transfer_data.SOURCES:
        records,_ = transfer_data.parse(uid,raw)
        x = [r[0] for r in records]
        pos,choices = transfer_data.SOURCES[uid][-2:]
        def labels(train,ids):
            y = [records[i][1].strip(b' "\'').decode() for i in ids]
            if not set(y)<=set(choices):
                raise ValueError('class')
            return np.asarray([s==pos for s in y],int)
    elif uid in bench_extra.EXTRA:
        spec = bench_extra._SPECS[uid]
        records = []
        for name in spec[3]:
            payload = read_member(raw,name)
            if name.endswith('.Z'):
                payload = bench_extra._uncompress(payload)
            records.extend(bench_extra._records(uid,payload))
        if len(records)!=spec[4]:
            raise ValueError('rows')
        x = [r[0] for r in records]
        def labels(train,ids):
            y = [records[i][1].strip() for i in ids]
            return np.asarray([int(s)>=10 if uid==1 else s==spec[-1].encode() for s in y],int)
    else:
        spec = center_extra._SPECS[uid]
        records = list(center_extra._records(uid,read_member(raw,spec[3])))
        if len(records)!=spec[4]:
            raise ValueError('rows')
        x = [r[0] for r in records]
        def labels(train,ids):
            cut = np.median([float(records[i][1]) for i in train])
            return np.asarray([float(records[i][1])>cut for i in ids],int)
    x = np.ascontiguousarray(x,dtype=np.float32)
    if x.ndim!=2 or x.shape[1]!=CONFIG[uid]['p'] or not np.isfinite(x).all():
        raise ValueError('schema')
    return x,labels,boundary


def split_ids(uid,x,boundary,split):
    if uid in TIME:
        if split!=0:
            raise ValueError('one chronological split')
        train,ref,test = np.split(np.arange(len(x)),[2*boundary//3,boundary])
    else:
        _,first = np.unique(x,axis=0,return_index=True)
        order = np.random.default_rng([SEED,uid,split,0]).permutation(first)
        n = len(order)
        train,ref,test = np.split(order,[45*n//100,45*n//100+25*n//100])
    if min(map(len,(train,ref,test)))<64 or len(np.unique(np.r_[train,ref,test]))!=sum(map(len,(train,ref,test))):
        raise ValueError('split')
    return train,ref,test
