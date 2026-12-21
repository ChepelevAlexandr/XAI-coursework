"""Проверка совпадения файлов при повторных запусках."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path
from zipfile import ZipFile
from src.alarm_data import MAIN,TIME,sha
from scripts.alarm_run import write_json


def files(parts):
    out = {}
    for part in parts:
        if part.is_dir():
            items = [(p.name,p.read_bytes()) for p in part.iterdir() if p.is_file()]
        else:
            with ZipFile(part) as z:
                items = [(n,z.read(n)) for n in z.namelist()]
        for n,b in items:
            if n in out:
                raise ValueError(f'duplicate {n}')
            out[n] = b
    ids = {int(n[:-5]) for n in out if n.endswith('.json')}
    expected = {f'{u}{s}' for u in ids for s in ('.json','-signals.csv.gz','-windows.csv.gz')}
    if not ids or not ids<=set(MAIN+TIME) or expected!=out.keys():
        raise ValueError('unexpected or missing files')
    return ids,out


def pack(root,first,replay):
    ids,a = files(first)
    others,b = files(replay)
    if ids!=others or ids!=set(MAIN+TIME):
        raise ValueError('incomplete coverage')
    root.mkdir(exist_ok=True,parents=True)
    (root/'signals').mkdir(exist_ok=True)
    rows,proof,meta = [],[],{}
    for uid in sorted(ids):
        c = dict(uid=uid)
        for tag,suffix in [('signals','-signals.csv.gz'),('windows','-windows.csv.gz'),('meta','.json')]:
            key = f'{uid}{suffix}'
            left,right = a[key],b[key]
            if left!=right:
                raise ValueError(f'not identical {key}')
            c[tag] = sha(left)
            c['replay_'+tag] = sha(right)
            if tag=='signals':
                (root/'signals'/key).write_bytes(left)
            if tag=='meta':
                meta[uid] = json.loads(left)
            if tag=='windows':
                raw = gzip.decompress(left)
                header,body = raw.split(b'\n',1)
                if not rows:
                    rows.append(header+b'\n')
                if rows[0]!=header+b'\n':
                    raise ValueError('header')
                rows.append(body)
                c['count'] = body.count(b'\n')
        proof.append(c)
    with (root/'windows.csv.gz').open('wb') as out, gzip.GzipFile(filename='',fileobj=out,mode='wb',mtime=0) as g:
        g.writelines(rows)
    write_json(root/'models.json',meta)
    with (root/'reproduction.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=proof[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(proof)
    print('Identical on both runs:',len(meta),'sources,',sum(r['count'] for r in proof),'windows')


def verify(root,folder):
    canonical = {int(r['uid']):r for r in csv.DictReader((root/'reproduction.csv').open())}
    ids,a = files([folder])
    for uid in sorted(ids):
        for tag,suffix in [('signals','-signals.csv.gz'),('windows','-windows.csv.gz'),('meta','.json')]:
            f = f'{uid}{suffix}'
            if sha(a[f])!=canonical[uid][tag]:
                raise ValueError(f'file differs {f}')
    print('Reproduced exactly',sorted(ids))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('results/alarm'))
    p.add_argument('--first',type=Path,nargs='+')
    p.add_argument('--replay',type=Path,nargs='+')
    p.add_argument('--verify',type=Path,help='directory of newly computed public results')
    args = p.parse_args()
    if args.verify:
        verify(args.root,args.verify)
    elif args.first and args.replay:
        pack(args.root,args.first,args.replay)
    else:
        p.error('supply --verify or --first and --replay')
