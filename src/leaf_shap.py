"""Exact interventional Shapley values for shallow binary sklearn GBC on finite inputs."""
from math import comb

import numpy as np


def _leaves(tree, node=0, path=()):
    left, right = tree.children_left[node], tree.children_right[node]
    if left == right:
        yield path, tree.value[node, 0, 0]
        return
    j, t = int(tree.feature[node]), float(tree.threshold[node])
    yield from _leaves(tree, left, path + ((j, t, True),))
    yield from _leaves(tree, right, path + ((j, t, False),))


def _codes(x, path, cols):
    # Bit j says all conditions for this feature on this path are met.
    code = np.full(len(x), (1 << len(cols)) - 1, dtype=np.int32)
    for col, threshold, go_left in path:
        passed = (x[:, col].astype(np.float64) <= threshold) == go_left
        code[~passed] &= ~(1 << cols.index(col))
    return code


class LeafShap:
    """Precompute each leaf's Shapley game over only its distinct path features."""

    def __init__(self, model, background):
        bg = np.asarray(background, dtype=np.float32)
        if (model.estimators_.shape[1] != 1 or model.init is not None
                or not len(bg) or not np.isfinite(bg).all()):
            raise ValueError("expected binary default init and finite background")
        self.base = float(model.decision_function(bg).mean())
        self.terms = []
        for estimator in model.estimators_[:, 0]:
            for path, leaf in _leaves(estimator.tree_):
                cols = sorted({t[0] for t in path})
                k = len(cols)
                if not k:
                    continue
                if k > 8:
                    raise ValueError("only shallow trees supported")
                full = (1 << k) - 1
                codes = _codes(bg, path, cols)
                patterns = np.arange(full + 1)
                # Game value for foreground pattern r and coalition s. All missing
                # coordinates come from the SAME background row.
                v = np.empty((full+1, full+1))
                for s in patterns:
                    missing = full ^ s
                    v[:, s] = ((patterns & s) == s) * np.mean((codes & missing) == missing)
                table = np.zeros((full+1, k))
                for i in range(k):
                    bit = 1 << i
                    for s in range(full+1):
                        if not s & bit:
                            table[:, i] += (v[:, s | bit] - v[:, s]) / (k * comb(k-1, s.bit_count()))
                self.terms.append((path, cols, table * (model.learning_rate * leaf)))

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError("expected finite inputs")
        result = np.zeros(x.shape)
        for path, cols, table in self.terms:
            result[:, cols] += table[_codes(x, path, cols)]
        return result
