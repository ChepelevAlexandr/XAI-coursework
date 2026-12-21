"""Deterministic UCI splits. Public reports contain aggregates only."""

import csv
import hashlib
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from . import audit

SEED = 20261219
POOLS = ("train", "reference", "calibration-fit", "calibration-cutoff", "test")
MISSING = "__MISSING__"

# Entries are zero-based source positions and names of observable inputs only.
# Adult drops the survey weight, duplicate education and contemporaneous income fields.
# Bank assumes the channel, schedule and current call number are known before dialing.
# Exclude duration and macro indicators lacking verified publication times.
# Shoppers uses only context at entry. Codes such as OS are nominal categories.
# HTRU2 metadata disagrees on the order of skewness and kurtosis.
SCHEMA = {
    2: ((0, 1, 4, 5, 6, 7, 8, 9, 12, 13),
        "age workclass education-num marital-status occupation relationship race sex hours-per-week native-country",
        (0, 2, 8)),
    222: ((*range(10), 11, 12, 13, 14),
          "age job marital education default housing loan contact month day_of_week campaign pdays previous poutcome",
          (0, 10, 12)),  # pdays is categorical, preserving the special code 999.
    372: (tuple(range(8)),
          "Profile_mean Profile_stdev Profile_stat_3 Profile_stat_4 DM_mean DM_stdev DM_stat_7 DM_stat_8",
          tuple(range(8))),
    468: (tuple(range(9, 17)),
          "SpecialDay Month OperatingSystems Browser Region TrafficType VisitorType Weekend",
          (0,)),
}
LABELS = {2: ("<=50K", ">50K"), 222: ("no", "yes"), 372: ("0", "1"), 468: ("FALSE", "TRUE")}


@dataclass
class Bundle:
    X: dict[str, list[list[float | str]]]
    y_train: list[int]
    columns: tuple[str, ...]
    categorical: tuple[int, ...]
    report: dict


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _verify(payload, path, expected):
    actual = audit.fingerprint(path, payload)
    if any(expected.get(k) != v for k, v in actual.items()):
        raise audit.AuditError("source fingerprint mismatch")


def _verified_tables(source, data):
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    record, = (r for r in manifest["sources"] if r["uci_id"] == source.uci_id)
    with (data / "raw" / source.filename).open("rb") as stream:
        raw = audit.bounded_read(stream)
    _verify(raw, source.filename, record["archive"])
    if source.nested:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            raw = audit.member(archive, source.nested)
        _verify(raw, source.nested, record["nested"])
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        tables = [audit.member(archive, t.path) for t in source.tables]
    for spec, raw, expected in zip(source.tables, tables, record["tables"], strict=True):
        _verify(raw, spec.path, expected)
    return tables


def _records(spec, payload):
    stream = io.StringIO(payload.decode("utf-8-sig"), newline="")
    if spec.path == "adult.test" and stream.readline().strip() != "|1x3 Cross validator":
        raise audit.AuditError("incorrect Adult test preamble")
    parser = csv.reader(stream, delimiter=spec.delimiter, strict=True)
    if spec.header and next(parser, None) != spec.header:
        raise audit.AuditError("incorrect header")
    count = 0
    for row in parser:
        if row:
            if len(row) != spec.columns:
                raise audit.AuditError("incorrect row width")
            count += 1
            yield row
    if count != spec.rows:
        raise audit.AuditError("incorrect table size")


def _feature_row(row, positions, numeric):
    result = []
    for j, i in enumerate(positions):
        value = row[i].strip()
        if j in numeric:
            try:
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError
            except ValueError:
                raise audit.AuditError("missing or invalid numeric feature") from None
        elif value.lower() in ("", "?", "unknown"):
            value = MISSING
        result.append(value)
    return tuple(result)


def _grouped(uid, features, ids, percentages):
    """Shuffle whole X groups by stable hash. Target cumulative row counts."""
    groups = defaultdict(list)
    for i in ids:
        groups[features[i]].append(i)
    order = sorted(groups, key=lambda x: _digest((SEED, uid, x)))
    if len(order) < len(percentages):
        raise audit.AuditError("insufficient distinct groups")
    ends = [0]
    for x in order:
        ends.append(ends[-1] + len(groups[x]))
    out, start = [], 0
    for j, percent in enumerate(percentages):
        last = len(order) - (len(percentages) - j - 1)
        end = min(range(start + 1, last + 1), key=lambda k: abs(100 * ends[k] - percent * len(ids)))
        out.append(sorted(i for x in order[start:end] for i in groups[x]))
        start = end
    return out


def _partition(uid, features, first_size):
    n = len(features)
    removed = [0] * len(POOLS)
    if uid == 2:
        test = list(range(first_size, n))
        held = {features[i] for i in test}
        available = [i for i in range(first_size) if features[i] not in held]
        removed_before_split = first_size - len(available)
        parts = _grouped(uid, features, available, (55, 70, 85, 100)) + [test]
    else:
        removed_before_split = 0
        if uid == 222:
            # Preserve time boundaries. Retain all repeats within the latest block only.
            cuts = [p * n // 100 for p in (0, 40, 52, 64, 76, 100)]
            parts = [list(range(a, b)) for a, b in zip(cuts, cuts[1:])]
            later = set()
            for j in reversed(range(len(parts))):
                kept = [i for i in parts[j] if features[i] not in later]
                removed[j] = len(parts[j]) - len(kept)
                parts[j] = kept
                later.update(features[i] for i in kept)
        else:
            parts = _grouped(uid, features, range(n), (40, 52, 64, 76, 100))
    seen = set()
    for part in parts:
        keys = {features[i] for i in part}
        if not part or seen.intersection(keys):
            raise audit.AuditError("empty pool or feature overlap")
        seen.update(keys)
    ids = [i for part in parts for i in part]
    if len(ids) != len(set(ids)) or len(ids) + sum(removed) + removed_before_split != n:
        raise audit.AuditError("row accounting mismatch")
    return dict(zip(POOLS, parts, strict=True)), removed, removed_before_split


def load_split(uci_id: int, data: Path = audit.DATA) -> Bundle:
    source, = (s for s in audit.SOURCES if s.uci_id == uci_id)
    tables = _verified_tables(source, data)
    positions, names, numeric = SCHEMA[uci_id]
    columns = tuple(names.split())
    categorical = tuple(j for j in range(len(columns)) if j not in numeric)
    features = [_feature_row(row, positions, numeric)
                for spec, raw in zip(source.tables, tables, strict=True)
                for row in _records(spec, raw)]
    pools, removed, pre = _partition(uci_id, features, source.tables[0].rows)

    # A second pass reads the last field only for training IDs. Adult.test is never revisited.
    train = set(pools["train"])
    labels, targets = [], defaultdict(set)
    for i, row in enumerate(_records(source.tables[0], tables[0])):
        if i in train:
            value = row[-1].strip()
            if value not in LABELS[uci_id]:
                raise audit.AuditError("unexpected training label")
            label = LABELS[uci_id].index(value)
            labels.append(label)
            targets[features[i]].add(label)
    if len(labels) != len(train) or pools["train"] != sorted(train):
        raise audit.AuditError("training label alignment error")

    report = {
        "uci_id": uci_id, "split_sha256": _digest((uci_id, SEED, columns, pools)),
        "removed_before_split": pre, "columns": columns, "categorical": categorical,
        "train": {"negative": labels.count(0), "positive": labels.count(1),
                  "conflicting_x": sum(len(values) > 1 for values in targets.values())},
        "pools": {},
    }
    X = {}
    for j, (name, ids) in enumerate(pools.items()):
        X[name] = [list(features[i]) for i in ids]
        missing = Counter(columns[k] for i in ids for k in categorical if features[i][k] == MISSING)
        report["pools"][name] = {
            "rows": len(ids), "unique_x": len({features[i] for i in ids}),
            "removed": removed[j], "missing": dict(sorted(missing.items())),
        }
    return Bundle(X, labels, columns, categorical, report)
