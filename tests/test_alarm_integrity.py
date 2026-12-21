"""Проверка объяснений и независимости решений от контрольных ответов."""
from contextlib import redirect_stdout
import csv
import gzip
import io
from itertools import permutations
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from threadpoolctl import threadpool_limits

from scripts import alarm_run as run
from src.alarm import Monitor, change
from src.leaf_shap import LeafShap


class Buffer(io.BytesIO):
    """Keep content after a context manager closes its handle."""
    def close(self):
        pass


class MemoryPath:
    def __init__(self):
        self.items = {}

    def __truediv__(self, name):
        return self.items.setdefault(name, Buffer() if name.endswith('.npz') else MemoryPath())

    def mkdir(self, **kwargs):
        pass

    def open(self, mode):
        if mode != 'wb':
            raise ValueError(mode)
        self.stream = Buffer()
        return self.stream

    def write_text(self, text):
        self.stream = Buffer(text.encode())

    def read_bytes(self):
        return self.stream.getvalue()

    def read_text(self):
        return self.read_bytes().decode()

    def read_csv(self, mode='rt'):
        if mode != 'rt':
            raise ValueError(mode)
        return io.StringIO(gzip.decompress(self.read_bytes()).decode())


def toy():
    rng = np.random.default_rng(20261223)
    x = rng.normal(size=(320, 5)).astype(np.float32)
    y = (np.sin(x[:, 0]) + x[:, 2]*x[:, 1] - abs(x[:, 3]) + x[:, 4] > 0).astype(int)
    return x, y


def expected_auc(p):
    # Independent pairwise, weighted concordance. Half-credit ties include self pairs.
    p = np.clip(p, 1e-12, 1-1e-12)
    mass = p[:, None] * (1-p)
    concordance = (p[:, None] > p) + 0.5*(p[:, None] == p)
    return np.sum(mass*concordance)/mass.sum()


class AlarmIntegrity(unittest.TestCase):
    def replay(self, flip):
        x, y = toy()
        files = MemoryPath()
        phase = 'signals'
        calls = []

        def labels(train, ids):
            calls.append(phase)
            if phase == 'signals':
                np.testing.assert_array_equal(train, ids)
                return y[ids]
            self.assertEqual(len(np.intersect1d(train, ids)), 0)
            return 1-y[ids] if flip else y[ids]

        with (patch.object(run, 'read', return_value=(x, labels, None)),
              patch.object(run.gzip, 'open', new=MemoryPath.read_csv),
              redirect_stdout(io.StringIO()), threadpool_limits(limits=1)):
            run.stage(10003, files, phase)
            frozen = (files/'public'/'10003-signals.csv.gz').read_bytes()
            phase = 'evaluate'
            for i in range(3):
                (files/'private'/f'10003-{i}.npz').seek(0)
            run.stage(10003, files, phase)
        self.assertEqual(calls, ['signals']*3 + ['evaluate']*6)
        self.assertEqual(frozen, (files/'public'/'10003-signals.csv.gz').read_bytes())
        return frozen, list(csv.DictReader((files/'public'/'10003-windows.csv.gz').read_csv()))

    def test_only_train_labels_until_signals_are_frozen(self):
        original, a = self.replay(False)
        inverted, b = self.replay(True)
        self.assertEqual(original, inverted)
        self.assertEqual(len(a), 7200)
        self.assertEqual([u['alarm'] for u in a], [v['alarm'] for v in b])
        # Both history and test targets were inverted; the signs of all drops must flip.
        for key, total in [('ref_auc', 1.), ('auc', 1.), ('drop', 0.)]:
            actual = [float(u[key])+float(v[key]) for u, v in zip(a, b, strict=True)]
            np.testing.assert_allclose(actual, total, atol=1e-14, rtol=0)

    def test_observed_auc_by_pair_counts(self):
        rng = np.random.default_rng(77)
        p = rng.integers(10, size=(100, 128))/10
        y = rng.integers(2, size=p.shape)
        y[0], y[1] = 0, 1
        values = run.auc(y, p)
        self.assertTrue(np.isnan(values[:2]).all())
        for pred, truth, value in zip(p[2:], y[2:], values[2:]):
            positive, negative = pred[truth == 1, None], pred[truth == 0]
            direct = ((positive > negative) + 0.5*(positive == negative)).mean()
            self.assertAlmostEqual(value, direct, delta=1e-14)

    def test_ks_direction_and_decisions(self):
        rng = np.random.default_rng(42)
        ref, x = [rng.integers(10, size=(n, 4)) for n in (150, 144)]
        bg, phi = [rng.normal(size=z.shape) for z in (ref, x)]
        bg[:, 0] = phi[:, 0] = 0
        pr, p = [rng.integers(11, size=len(z))/10 for z in (ref, x)]
        m = Monitor.fit(ref, bg, pr, 13)
        ids = rng.integers(len(x), size=(20, 128))
        s, d = change(ref, bg, x, phi, ids)
        bits, scores = m.evaluate(x, phi, p, ids)
        for i, win in enumerate(ids):
            # Supremum between the empirical CDFs on the complete discrete support.
            ks = np.max([abs((x[win] <= t).mean(0)-(ref <= t).mean(0))
                         for t in range(10)], axis=0)
            raw = abs(abs(phi[win]).mean(0)-abs(bg).mean(0))
            np.testing.assert_allclose(s[i], raw, atol=1e-14, rtol=0)
            np.testing.assert_allclose(d[i], ks, atol=1e-14, rtol=0)
            h = expected_auc(pr)-expected_auc(p[win])
            self.assertAlmostEqual(scores['soft'][i], h, delta=1e-14)
            z = np.clip((ks-m.d0)/m.spread, 0, 1)
            factor = 1.5*np.clip((.008-h)/.015, 0, 1)-.45*np.clip((h-.025)/.025, 0, 1)
            threshold = m.thresholds*(1+.5*(z+max(z))*factor)
            self.assertEqual(bits[i, 0], np.any(raw > m.thresholds))
            self.assertEqual(bits[i, 1], np.any(raw > threshold))
            one = m.predict(x[win], phi[win], p[win])
            self.assertEqual(bits[i, 1], one['alarm'])

    def test_tree_shap_from_every_feature_order(self):
        x, y = toy()
        tree = GradientBoostingClassifier(n_estimators=60, max_depth=3, learning_rate=.07,
                                          random_state=20261223).fit(x, y)
        bg, z = x[:64], x[-7:]
        p = x.shape[1]
        direct = np.zeros((len(z), p))
        table = {}
        for mask in range(1 << p):
            take = ((mask >> np.arange(p)) & 1).astype(bool)
            hybrids = np.where(take, z[:, None], bg[None])
            table[mask] = tree.decision_function(hybrids.reshape(-1, p)).reshape(len(z), -1).mean(1)
        for count, order in enumerate(permutations(range(p)), 1):
            mask = 0
            for j in order:
                direct[:, j] += table[mask + (1 << j)] - table[mask]
                mask += 1 << j
        np.testing.assert_allclose(LeafShap(tree, bg)(z), direct/count, atol=1e-12, rtol=0)
