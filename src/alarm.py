"""Frozen decisions from SHAP, drift and predicted probabilities. No target parameter."""
from dataclasses import dataclass
import numpy as np

from src.measure import _KS
from src.monitor import Rule, quantile, soft_auc


METHODS = ('fixed','adaptive','ks_only','direction','full','partial','hybrid',
           'soft','x_only','strict','global','confidence')
SCENARIOS = ('uniform',)+tuple(k+str(w) for k in ('domain','leading','uncertain') for w in (2,4,8))
WIDTH = 128


def change(ref_x, ref_phi, x, phi, index):
    if (index.ndim!=2 or index.shape[1]!=WIDTH or index.dtype.kind not in 'iu' or
            index.min()<0 or index.max()>=len(x) or x.shape!=phi.shape or ref_phi.shape!=ref_x.shape or
            x.shape[1]!=ref_x.shape[1] or not all(np.isfinite(v).all() for v in (ref_x,ref_phi,x,phi))):
        raise ValueError('invalid inputs or window')
    means = np.abs(ref_phi).mean(0)
    s = np.empty((len(index),len(means)))
    a = np.abs(phi)
    for i in range(0,len(index),100):
        s[i:i+100] = abs(a[index[i:i+100]].mean(1)-means)
    d = np.column_stack([_KS(col,ref).distance(index) for col,ref in zip(x.T,ref_x.T)])
    return s,np.clip(d,0.,1.)


def probability(p,n):
    p = np.asarray(p,float)
    if p.shape!=(n,) or not np.isfinite(p).all() or p.min()<0 or p.max()>1:
        raise ValueError('one probability per observation required')
    return np.clip(p,1e-12,1-1e-12)


def multiplier(h):
    return 1.5*np.clip((.008-h)/.015,0,1)-.45*np.clip((h-.025)/.025,0,1)


@dataclass
class Monitor:
    ref: np.ndarray
    phi: np.ndarray
    base: float
    confidence: float
    thresholds: np.ndarray
    d0: np.ndarray
    spread: np.ndarray
    rules: dict
    levels: dict

    @classmethod
    def fit(cls,ref,phi,p,seed):
        p = probability(p,len(ref))
        ref = np.array(ref,copy=True)
        phi = np.array(phi,copy=True)
        ids = np.random.default_rng(seed).integers(len(ref),size=(699,WIDTH))
        s,d = change(ref,phi,ref,phi,ids)
        index = slice(0,300)
        cut = slice(300,None)
        rules = {k:Rule.fit(s[index],d[index],strength)
                 for k,strength in [('fixed',0),('full',1),('partial',.5)]}
        scores = {k:v.scores(s[cut],d[cut]) for k,v in rules.items()}
        confidence = abs(p-.5).mean()
        scores.update(x_only=d[cut].max(1),global_score=s[cut].max(1),
                      confidence=abs(abs(p[ids[cut]]-.5).mean(1)-confidence))
        levels = {k:quantile(v,.05) for k,v in scores.items()}
        levels['strict'] = quantile(scores['fixed'],.01)
        fixed = rules['fixed']
        t = fixed.a+levels['fixed']*np.maximum(fixed.mad,1e-12)
        d0,d95 = np.quantile(d[index],[.5,.95],axis=0)
        if not (np.isfinite(t).all() and t.min()>0):
            raise ArithmeticError('degenerate calibration')
        return cls(ref,phi,float(soft_auc(p)),float(confidence),t,d0,d95-d0+.03,rules,levels)

    def evaluate(self,x,phi,p,index):
        p = probability(p,len(x))
        s,d = change(self.ref,self.phi,x,phi,index)
        h = self.base-soft_auc(p[index])
        z = np.clip((d-self.d0)/self.spread,0,1)
        intensity = .5*(z+z.max(1,keepdims=True))
        factor = multiplier(h)[:,None]
        ratios = s/self.thresholds
        scores = dict(fixed=ratios.max(1),
                      adaptive=(ratios/(1+intensity*factor)).max(1),
                      ks_only=(ratios/(1+.8*intensity)).max(1),
                      direction=(ratios/(1+factor)).max(1))
        alarms = {k:v>1. for k,v in scores.items()}
        for name in ('full','partial'):
            alarms[name] = self.rules[name].scores(s,d)>self.levels[name]
        alarms['soft'] = h>=.015
        alarms['hybrid'] = alarms['fixed'] & (alarms['full'] | alarms['soft'])
        alarms['strict'] = self.rules['fixed'].scores(s,d)>self.levels['strict']
        alarms['global'] = s.max(1)>self.levels['global_score']
        alarms['x_only'] = d.max(1)>self.levels['x_only']
        alarms['confidence'] = abs(abs(p[index]-.5).mean(1)-self.confidence)>self.levels['confidence']
        scores.update(soft=h,x_only=d.max(1))
        matrix = np.column_stack([alarms[k] for k in METHODS]).astype(np.int8)
        return matrix,scores

    def predict(self,x,phi,p):
        """One ordered 128-row window, same model and SHAP background as at fit."""
        if len(x)!=WIDTH:
            raise ValueError('expected 128 observations')
        bits,scores = self.evaluate(x,phi,p,np.arange(WIDTH)[None,:])
        return dict(alarm=bool(bits[0,1]),fixed=bool(bits[0,0]),
                    score=float(scores['adaptive'][0]),soft_drop=float(scores['soft'][0]))
