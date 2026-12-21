"""Window generation, SHAP shift rules and controls. No reference/test y."""
from dataclasses import dataclass
import numpy as np


SCENARIOS = ("uniform", "domain2", "domain4", "domain8", "uncertain2", "uncertain4", "uncertain8")


def window_ids(uid, bundle, tree, cfg):
    """Same physical windows for every method and model. Independent streams per block."""
    size, seed = cfg["window"], cfg.get("sampling_seed", cfg["seed"])
    test = np.asarray(bundle.X["test"], dtype=object)
    train = np.asarray(bundle.X["train"], dtype=object)
    if cfg["phase"] == "external":
        from src.external_data import domain_mask
        domain = domain_mask(uid, bundle)
    else:
        col = bundle.columns.index({2:"hours-per-week", 222:"contact", 372:"Profile_stdev",
                                      468:"Weekend"}[uid])
        if uid == 2:
            domain = test[:, col].astype(float) < 35
        elif uid == 222:
            domain = test[:, col] == "cellular"
        elif uid == 372:
            domain = test[:, col].astype(float) > np.quantile(train[:, col].astype(float), .75)
        else:
            domain = np.char.upper(test[:, col].astype(str)) == "TRUE"
    limit = np.quantile(abs(tree.proba["train"] - .5), .25)
    unsure = abs(tree.proba["test"] - .5) <= limit
    masks = (domain, unsure)
    weights = [np.ones(len(test))] + [
        np.where(mask, factor, 1.) for mask in masks for factor in cfg["weights"]]
    dist = [a / a.sum() for a in weights]
    draws = []
    for i in range(cfg["n"]):
        rng = np.random.default_rng([seed, uid, 31, i])
        draws.extend(rng.choice(len(test), size, replace=True, p=p) for p in dist)
    ids = np.asarray(draws, dtype=np.int32)
    fractions = {name: mask[ids].mean(axis=1).reshape(-1, 7).mean(axis=0).tolist()
                 for name, mask in zip(("domain", "uncertain"), masks)}
    if uid == 222:  # Chronological trace excluded from the simulated blocks.
        chronological = np.arange(len(test) // size * size, dtype=np.int32).reshape(-1, size)
        ids = np.concatenate((ids, chronological))
    pools = {"test": ids}
    for stream, part in enumerate(("fit", "cutoff")):
        name = "calibration-" + part
        rng = np.random.default_rng([seed, uid, 21, stream])
        pools[name] = rng.integers(len(bundle.X[name]), size=(cfg[part], size), dtype=np.int32)
    return pools, fractions


def soft_auc(p):
    """AUC of the expected positive/negative score masses. Pair ties receive 1/2."""
    ordered = np.sort(p, axis=-1)
    n = ordered.shape[-1]
    mass = ordered.sum(axis=-1)
    den = 2 * mass * (n - mass)
    if np.any(den <= 0):
        raise ArithmeticError("degenerate soft labels")
    return .5 + (ordered * (2*np.arange(n)+1-n)).sum(axis=-1) / den


def quantile(scores, alpha):
    k = int(np.ceil((len(scores)+1)*(1-alpha)))
    if k > len(scores) or not np.isfinite(scores).all():
        raise ValueError("invalid calibration")
    return float(np.sort(scores)[k-1])


@dataclass
class Rule:
    a: np.ndarray
    b: np.ndarray
    mad: np.ndarray

    @classmethod
    def fit(cls, s, d, strength):
        dc = d - d.mean(axis=0)
        var = (dc**2).sum(axis=0)
        cov = (dc * (s - s.mean(axis=0))).sum(axis=0)
        b = strength * np.maximum(0, np.divide(cov, var, out=np.zeros_like(var),
                                                where=np.ptp(d, axis=0) > 0))
        a = (s - b*d).mean(axis=0)
        r = s - a - b*d
        return cls(a, b, np.median(abs(r - np.median(r, axis=0)), axis=0))

    def scores(self, s, d, floor=0):
        return ((s - self.a - self.b*d) / np.maximum(self.mad, max(floor, 1e-12))).max(axis=1)
