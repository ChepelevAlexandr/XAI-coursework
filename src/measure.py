"""Замороженная модель, вклады исходных признаков и оконные сигналы без новых меток."""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.split import MISSING, POOLS

WINDOW, BACKGROUND = 512, 64


def _prepare(bundle):
    """Преобразования обучаются на train. Для D оставляем исходную точность чисел."""
    p = len(bundle.columns)
    categorical = list(bundle.categorical)
    numeric = [j for j in range(p) if j not in categorical]
    if not p or sorted(numeric + categorical) != list(range(p)):
        raise ValueError("invalid feature schema")
    raw, blocks = {}, {}
    for pool in POOLS:
        a = np.array(bundle.X[pool], dtype=object, copy=True)
        if a.ndim != 2 or not len(a) or a.shape[1] != p:
            raise ValueError("invalid pool dimensions")
        raw[pool], blocks[pool] = a, []
        for j in categorical:
            # В штатном Bundle строки уже нормализованы загрузчиком.
            a[:, j] = [MISSING if v is None or v != v or v == "" else str(v) for v in a[:, j]]

    groups = list(numeric)
    if numeric:
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        for pool, a in raw.items():
            nums = a[:, numeric]
            nums[nums == MISSING] = np.nan
            nums = nums.astype(float)
            if pool == "train":
                imputer.fit(nums)
            values = imputer.transform(nums)
            a[:, numeric] = values
            blocks[pool].append(values)
    if categorical:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder.fit(raw["train"][:, categorical])
        for j, levels in zip(categorical, encoder.categories_, strict=True):
            groups.extend([j] * len(levels))
        for pool, a in raw.items():
            blocks[pool].append(encoder.transform(a[:, categorical]))
    return raw, {k: np.column_stack(v) for k, v in blocks.items()}, groups


class _KS:
    """Левые и правые ранги считаются по эталону один раз до генерации окон."""

    def __init__(self, x, ref):
        r = np.sort(ref.astype(float))
        values = x.astype(float)
        self.n = len(r)
        self.left = np.searchsorted(r, values, side="left").astype(np.int32)
        self.right = np.searchsorted(r, values, side="right").astype(np.int32)

    def distance(self, idx):
        # Оба ранга монотонны по x. При повторах максимумы достигаются
        # до первого и после последнего элемента каждой группы совпадений.
        i = np.arange(idx.shape[1]) / idx.shape[1]
        minus = np.sort(self.left[idx], axis=1) / self.n - i
        plus = (i + 1 / idx.shape[1]) - np.sort(self.right[idx], axis=1) / self.n
        return np.maximum(minus.max(axis=1), plus.max(axis=1))


class _TV:
    def __init__(self, x, ref):
        levels, counts = np.unique(ref, return_counts=True)
        code = {value: k for k, value in enumerate(levels)}
        # У всех новых уровней масса в R равна нулю. Их вклад в L1 аддитивен.
        self.ids = np.array([code.get(v, len(code)) for v in x], dtype=np.int64)
        self.freq = np.append(counts / len(ref), 0.0)

    def distance(self, idx):
        n, width = idx.shape
        k = len(self.freq)
        ids = self.ids[idx] + k * np.arange(n)[:, None]
        hist = np.bincount(ids.ravel(), minlength=n * k).reshape(n, k)
        return 0.5 * np.abs(hist / width - self.freq).sum(axis=1)


def _group(phi, groups, p):
    if phi.ndim != 2 or phi.shape[1] != len(groups):
        raise ValueError("invalid attribution shape")
    signed = np.zeros((len(phi), p))
    for k, j in enumerate(groups):
        signed[:, j] += phi[:, k]
    return signed


class FeatureCache:
    """Только локальные массивы по строкам. Для публикации предназначены агрегаты meta."""

    def __init__(self, bundle, kind, seed, *, exact_tree=False):
        discrepancy = library_error = 0.0
        if kind not in ("tree", "linear"):
            raise ValueError("invalid model")
        raw, design, groups = _prepare(bundle)
        p = len(bundle.columns)
        y = np.asarray(bundle.y_train)
        if y.shape != (len(design["train"]),) or set(y) != {0, 1}:
            raise ValueError("invalid binary training labels")
        bg = np.random.default_rng(seed).choice(len(y), min(BACKGROUND, len(y)), replace=False)
        if kind == "tree":
            from shap import TreeExplainer

            design = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in design.items()}
            model = GradientBoostingClassifier(
                n_estimators=60, max_depth=3, learning_rate=0.07, random_state=seed
            ).fit(design["train"], y)
            explainer = TreeExplainer(model, data=design["train"][bg],
                                      feature_perturbation="interventional", model_output="raw")
            base = float(np.asarray(explainer.expected_value).item())

            if exact_tree:
                from src.leaf_shap import LeafShap
                exact = LeafShap(model, design["train"][bg])
                library_base, base = base, exact.base

                def explain(x):
                    nonlocal discrepancy, library_error
                    values = exact(x)
                    # Library output is diagnostic only. The exact values are checked below.
                    alt = np.asarray(explainer.shap_values(x, check_additivity=False))
                    discrepancy = max(discrepancy, float(np.max(np.abs(values - alt))))
                    library_error = max(library_error, float(np.max(np.abs(
                        library_base + alt.sum(axis=1) - model.decision_function(x)))))
                    return values
            else:
                def explain(x):
                    return np.asarray(explainer.shap_values(x, check_additivity=True))
        else:
            scaler = StandardScaler().fit(design["train"])
            design = {k: scaler.transform(v) for k, v in design.items()}
            model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000,
                                       tol=1e-8, random_state=seed).fit(design["train"], y)
            mu = design["train"][bg].mean(axis=0)
            base = float(model.decision_function(mu[None, :])[0])

            def explain(x):
                return model.coef_[0] * (x - mu)

        self.abs_phi, self.proba, self._dist = {}, {}, {}
        max_error = 0.0
        for pool, data in design.items():
            self.proba[pool] = model.predict_proba(data)[:, 1]
            if not np.isfinite(self.proba[pool]).all():
                raise ArithmeticError("nonfinite predictions")
            values = np.empty((len(data), p))
            for start in range(0, len(data), 2048):
                rows = slice(start, start + 2048)
                x = data[rows]
                signed = _group(explain(x), groups, p)
                err = float(np.abs(base + signed.sum(axis=1) - model.decision_function(x)).max())
                if not np.isfinite(err) or err > 1e-5:
                    raise ArithmeticError("SHAP additivity")
                max_error = max(max_error, err)
                values[rows] = np.abs(signed)
            self.abs_phi[pool] = values
            self._dist[pool] = [
                (_TV if j in bundle.categorical else _KS)(raw[pool][:, j], raw["reference"][:, j])
                for j in range(p)
            ]
        self.importance = self.abs_phi["reference"].mean(axis=0)
        self.meta = {"kind": kind, "seed": int(seed), "background": len(bg),
                     "features": p, "encoded_features": len(groups),
                     "max_abs_error": max_error}
        if kind == "tree" and exact_tree:
            self.meta.update(engine="leaf_shap", library_max_abs_error=library_error,
                             library_max_abs_phi_difference=discrepancy)
            print("SHAP cross-check", self.meta, flush=True)

    def measure(self, pool, indices):
        """Строка indices задаёт одно полное окно, нумерация внутри pool с нуля."""
        idx = np.asarray(indices)
        if (pool not in self.abs_phi or idx.ndim != 2 or not len(idx)
                or idx.shape[1] != WINDOW or idx.dtype.kind not in "iu"
                or idx.min() < 0 or idx.max() >= len(self.abs_phi[pool])):
            raise ValueError("invalid window indices")
        s = np.empty((len(idx), len(self.importance)))
        d = np.empty_like(s)
        for start in range(0, len(idx), 128):
            rows = slice(start, start + 128)
            sub = idx[rows]
            s[rows] = np.abs(self.abs_phi[pool][sub].mean(axis=1) - self.importance)
            for j, distance in enumerate(self._dist[pool]):
                d[rows, j] = distance.distance(sub)
        if not np.isfinite(s).all() or not np.isfinite(d).all():
            raise ArithmeticError("nonfinite signals")
        return s, np.clip(d, 0, 1)
