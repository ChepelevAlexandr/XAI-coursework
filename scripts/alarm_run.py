"""Расчёт сигналов и проверка по меткам выполняются раздельно."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.alarm import Monitor, METHODS, SCENARIOS, WIDTH
from src.alarm_data import SEED, MAIN, TIME, CONFIG, read, split_ids, sha
from src.leaf_shap import LeafShap


def write_csv(path, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    with path.open('wb') as out, gzip.GzipFile(filename='',fileobj=out,mode='wb',mtime=0) as f:
        f.write(stream.getvalue().encode())


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n')


def fit_model(kind,x,y,seed):
    bg = x[np.random.default_rng(seed).choice(len(x),64,replace=False)]
    if kind=='tree':
        model = GradientBoostingClassifier(n_estimators=60,max_depth=3,learning_rate=.07,
                                            random_state=seed).fit(x,y)
        shap = LeafShap(model,bg)
        base = shap.base
        def encode(z):
            return z
    else:
        scaler = StandardScaler().fit(x.astype(float))
        def encode(z):
            return scaler.transform(z.astype(float))
        model = LogisticRegression(C=1.,max_iter=3000,tol=1e-8,random_state=seed).fit(encode(x),y)
        if model.n_iter_.max()>=3000:
            raise ArithmeticError('logistic convergence')
        mu = encode(bg).mean(0)
        base = float(model.decision_function(mu[None])[0])
        def shap(z):
            return (z-mu)*model.coef_[0]

    def explain(z):
        design = encode(z)
        phi = shap(design)
        err = float(abs(phi.sum(1)+base-model.decision_function(design)).max())
        if not err<=1e-8:
            raise ArithmeticError('SHAP additivity')
        return model.predict_proba(design)[:,1],phi,err
    return explain


def plan(x,p,leading,seed,temporal):
    if temporal:
        m = len(x)//WIDTH
        return np.arange(m*WIDTH).reshape(m,WIDTH),[('time',i) for i in range(m)]
    rng = np.random.default_rng(seed)
    windows = [rng.integers(len(x),size=(100,WIDTH))]
    for score in (x[:,0],x[:,leading],-abs(p-.5)):
        top = np.argsort(-score,kind='stable')[:len(x)//4]
        for factor in (2,4,8):
            w = np.ones(len(x))
            w[top] = factor
            windows.append(rng.choice(len(x),size=(100,WIDTH),p=w/w.sum()))
    return np.vstack(windows),[(k,i) for k in SCENARIOS for i in range(100)]


def signals(uid,split,train,y,ref,test,private):
    """The signal-generation boundary only accepts training y."""
    seed = [SEED,uid,split]
    rows,details = [],[]
    preds = {}
    for kind in ('tree','logit'):
        explain = fit_model(kind,train,y,int(np.random.SeedSequence(seed).generate_state(1)[0]))
        pr,phi,err = explain(ref)
        monitor = Monitor.fit(ref,phi,pr,seed+[1])
        pt,q,err2 = explain(test)
        if kind=='tree':
            leading = int(abs(phi).mean(0).argmax())
            ids,labels = plan(test,pt,leading,seed+[2],uid in TIME)
        bits,scores = monitor.evaluate(test,q,pt,ids)
        index = ids
        windows = labels.copy()
        probs = pt[ids]
        if uid not in TIME:
            sensor = test.copy()
            sensor[:,leading] = np.random.default_rng(seed+[3]).permutation(test[:,leading])
            ps,qs,err3 = explain(sensor)
            alt,extra = monitor.evaluate(sensor,qs,ps,ids[:100])
            err = max(err,err3)
            bits = np.vstack([bits,alt,bits[:100]])
            scores = {k:np.r_[v,extra[k],v[:100]] for k,v in scores.items()}
            index = np.vstack([ids,ids[:100],ids[:100]])
            probs = np.vstack([probs,ps[ids[:100]],probs[:100]])
            windows.extend((s,i) for s in ('sensor','invert') for i in range(100))
        preds[kind] = probs
        preds[kind+'_ref'] = pr
        for i,(scenario,rep) in enumerate(windows):
            rows.append(dict(uid=uid,split=split,model=kind,scenario=scenario,rep=rep,
                             alarm=''.join(map(str,bits[i])),
                             **{k:format(v[i],'.12g') for k,v in scores.items()}))
        details.append(dict(split=split,model=kind,train=len(train),ref=len(ref),test=len(test),
                            leading=leading,p=train.shape[1],max_error=max(err,err2),
                            soft_ref=monitor.base,thresholds=monitor.thresholds.tolist(),
                            d0=monitor.d0.tolist(),spread=monitor.spread.tolist(),
                            window_sha=sha(index.tobytes()),probability_sha=sha(probs.round(10).tobytes()),
                            reference_sha=sha(pr.round(10).tobytes())))
    np.savez(private,index=index,**preds)
    return rows,details


def auc(y,p):
    """Per-window observed AUROC, half-credit ties, missing if only one class."""
    if y.shape!=p.shape or not np.isin(y,[0,1]).all() or not np.isfinite(p).all():
        raise ValueError('invalid observations')
    ranks = rankdata(p,method='average',axis=1)
    n = y.sum(axis=1)
    den = n*(y.shape[1]-n)
    value = np.divide((ranks*y).sum(1)-n*(n+1)/2,den,out=np.full(len(n),np.nan),where=den>0)
    for i in np.flatnonzero(den)[:3]:
        if abs(roc_auc_score(y[i],p[i])-value[i])>1e-12:
            raise ArithmeticError('AUC')
    return value


def stage(uid,out,mode):
    x,labels,boundary = read(uid)
    public = out/'public'
    private = out/'private'
    public.mkdir(exist_ok=True,parents=True)
    private.mkdir(exist_ok=True,parents=True)
    name = public/f'{uid}-signals.csv.gz'
    log = public/f'{uid}.json'
    if mode=='signals':
        info = dict(uid=uid,name=CONFIG[uid]['name'],x_sha=sha(x.tobytes()),models=[],methods=METHODS)
        rows = []
    else:
        info = json.loads(log.read_text())
        if (info['x_sha']!=sha(x.tobytes()) or info['signals_sha']!=sha(name.read_bytes())
                or info['methods']!=list(METHODS)):
            raise ValueError('signals changed before scoring')
        with gzip.open(name,'rt') as f:
            frozen = list(csv.DictReader(f))
        rows = []
    for split in range(1 if uid in TIME else 3):
        train,ref,test = split_ids(uid,x,boundary,split)
        path = private/f'{uid}-{split}.npz'
        digest = sha(b''.join(t.tobytes() for t in (train,ref,test)))
        if mode=='signals':
            y = labels(train,train)
            if set(y)!={0,1}:
                raise ValueError('train classes')
            block,models = signals(uid,split,x[train],y,x[ref],x[test],path)
            rows.extend(block)
            info['models'].extend(dict(**m,split_sha=digest,train_sha=sha(y.tobytes())) for m in models)
        else:
            yr,yt = labels(train,ref),labels(train,test)
            with np.load(path,allow_pickle=False) as cache:
                ids = cache['index']
                for kind in ('tree','logit'):
                    meta, = [m for m in info['models'] if m['split']==split and m['model']==kind]
                    pr,p = cache[kind+'_ref'],cache[kind]
                    if (meta['split_sha']!=digest or meta['window_sha']!=sha(ids.tobytes()) or
                            meta['reference_sha']!=sha(pr.round(10).tobytes()) or
                            meta['probability_sha']!=sha(p.round(10).tobytes())):
                        raise ValueError('private state differs')
                    block = [r for r in frozen if r['model']==kind and int(r['split'])==split]
                    yw = yt[ids].copy()
                    flip = np.array([r['scenario']=='invert' for r in block])
                    yw[flip] = 1-yw[flip]
                    base = auc(yr[None],pr[None])[0]
                    actual = auc(yw,p)
                    for r,a in zip(block,actual,strict=True):
                        def num(v):
                            return repr(float(v)) if np.isfinite(v) else ''
                        rows.append(dict(**{k:r[k] for k in ('uid','split','model','scenario','rep','alarm')},
                                         ref_auc=num(base),auc=num(a),drop=num(base-a)))
        print(uid,mode,split,'OK',flush=True)
    if mode=='signals':
        write_csv(name,rows)
        info['signals_sha'] = sha(name.read_bytes())
        write_json(log,info)
        print('FROZEN',uid,info['signals_sha'],sha(log.read_bytes()),flush=True)
    else:
        write_csv(public/f'{uid}-windows.csv.gz',rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('signals','evaluate'))
    parser.add_argument('uids',nargs='+',type=int)
    parser.add_argument('--out',type=Path,default=Path('runs/alarm'))
    args = parser.parse_args()
    for uid in args.uids:
        if uid not in MAIN+TIME:
            raise ValueError(uid)
        stage(uid,args.out,args.mode)
