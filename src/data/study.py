"""Данные исследования. Оценщик вызывает reveal только после сохранения сигналов."""

import json

import numpy as np

from . import audit, split


def _check_primary(uid, sha):
    # The published study pins the original row order. Tiny local fixtures have no report.
    path = audit.DATA / "split-report.json"
    if path.exists():
        records = json.loads(path.read_text(encoding="utf-8"))["sources"]
        expected, = (r["split_sha256"] for r in records if r["uci_id"] == uid)
        if expected != sha:
            raise audit.AuditError("primary split hash changed")


def _layout(uid):
    """Reconstruct original row IDs from X only, never by joining on X or y."""
    source, = (s for s in audit.SOURCES if s.uci_id == uid)
    tables = split._verified_tables(source, audit.DATA)
    positions, names, numeric = split.SCHEMA[uid]
    columns = tuple(names.split())
    features = [split._feature_row(row, positions, numeric)
                for spec, raw in zip(source.tables, tables, strict=True)
                for row in split._records(spec, raw)]
    pools, removed, _ = split._partition(uid, features, source.tables[0].rows)
    primary = split._digest((uid, split.SEED, columns, pools))
    _check_primary(uid, primary)
    return source, tables, features, pools, removed, primary


def _labels(source, tables, features, ids):
    """Read only explicitly selected responses. Restore caller order, including ties in X."""
    uid = source.uci_id
    positions, _, numeric = split.SCHEMA[uid]
    wanted = set(ids)
    if len(wanted) != len(ids):
        raise audit.AuditError("duplicate requested row")
    values, start = {}, 0
    for spec, payload in zip(source.tables, tables, strict=True):
        if not wanted:
            break
        for i, row in enumerate(split._records(spec, payload), start):
            if i not in wanted:
                continue
            if split._feature_row(row, positions, numeric) != features[i]:
                raise audit.AuditError("label alignment mismatch")
            answer = row[-1].strip()
            if spec.path == "adult.test":
                answer = answer.removesuffix(".")
            if answer not in split.LABELS[uid]:
                raise audit.AuditError("invalid requested response")
            values[i] = split.LABELS[uid].index(answer)
            wanted.remove(i)
        start += spec.rows
    if wanted:
        raise audit.AuditError("missing requested row")
    return [values[i] for i in ids]


def prepare(uid: int) -> split.Bundle:
    bundle = split.load_split(uid, audit.DATA)
    _check_primary(uid, bundle.report["split_sha256"])
    return bundle


def reveal(uid: int) -> tuple[np.ndarray, np.ndarray]:
    """Evaluator only. Return reference and test labels in precisely the order of prepare."""
    source, tables, features, pools, _, _ = _layout(uid)
    ids = pools["reference"] + pools["test"]
    y = np.asarray(_labels(source, tables, features, ids), dtype=np.int64)
    boundary = len(pools["reference"])
    return y[:boundary].copy(), y[boundary:].copy()
