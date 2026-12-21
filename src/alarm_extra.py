"""Разбор дополнительных наборов UCI. Метки читаются по заданным индексам."""
import io
import zipfile

import numpy as np

from src.bench_extra import _uncompress
from src.transfer_data import read_member


# Name, UCI archive slug, DOI suffix, member, rows, features, event.
# UCI 464 uses this spelling in its download URL.
SPECS = {
    148: ('Statlog Shuttle', 'statlog+shuttle', 'C5WS31', 'shuttle.trn.Z',
          43500, 9, 'class 1 (Rad Flow)'),
    186: ('Wine Quality White', 'wine+quality', 'C56S3T', 'winequality-white.csv',
          4898, 11, 'quality >= 6'),
    464: ('Superconductivity', 'superconductivty+data', 'C53P47', 'train.csv',
          21263, 81, 'critical temperature > train median'),
    602: ('Dry Bean', 'dry+bean+dataset', 'C50S4B', 'Dry_Bean_Dataset.arff',
          13611, 16, 'DERMASON'),
}


def _superconductors(raw):
    # This one member is 22.8 MB, above the 16 MiB default in src.data.audit.
    limit = 32 * 1024**2
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entry, = [e for e in archive.infolist()
                  if e.orig_filename.split('/')[-1] == SPECS[464][3]]
        if (entry.file_size > limit or entry.flag_bits & 1 or
                entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
            raise ValueError('unsupported superconductivity archive')
        with archive.open(entry) as f:
            data = f.read(limit+1)
        if not 0 < len(data) <= limit:
            raise ValueError('bad superconductivity member size')
        return data


def _records(uid, raw):
    member = SPECS[uid][3]
    payload = _superconductors(raw) if uid == 464 else read_member(raw, member)
    if uid == 148:
        # UNIX compress stream. Do not mix in the separate shuttle.tst file.
        payload = _uncompress(payload)
    lines = (line.strip() for line in io.BytesIO(payload) if line.strip())
    sep = {148: None, 186: b';', 464: b',', 602: b','}[uid]
    if uid in (186, 464):
        header = next(lines, b'').replace(b'"', b'').split(sep)
        target = b'quality' if uid == 186 else b'critical_temp'
        if len(header) != SPECS[uid][5]+1 or header[-1] != target:
            raise ValueError(f'UCI {uid} invalid header')
    if uid == 602:
        for line in lines:
            if line.lower() == b'@data':
                break
        else:
            raise ValueError('missing ARFF data section')
    for line in lines:
        if uid == 602 and line.startswith(b'%'):
            continue
        yield line.split(sep)


def _indices(ids, n):
    ids = np.asarray(ids)
    if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in 'ui' or
            ids.min() < 0 or ids.max() >= n):
        raise ValueError('invalid label indices')
    return ids


def decode(uid, raw, train=None, ids=None):
    """Return all features and labels for ids, defaulting to train. No train means no labels."""
    n, p = SPECS[uid][4:6]
    x = np.empty((n,p), dtype=np.float64)
    tokens = []
    for row in _records(uid,raw):
        if len(row) != p+1 or len(tokens) >= n:
            raise ValueError(f'UCI {uid} unexpected data dimensions')
        x[len(tokens)] = row[:-1]
        tokens.append(row[-1])
    if len(tokens) != n or not np.isfinite(x).all():
        raise ValueError(f'UCI {uid} unexpected rows or missing features')
    if train is None:
        return x, None
    train = _indices(train,n)
    ids = train if ids is None else _indices(ids,n)
    labels = [tokens[i].strip().strip(b"'\"") for i in ids]
    if uid == 464:
        baseline = np.array([tokens[i] for i in train], dtype=float)
        response = np.array(labels, dtype=float)
        if not np.isfinite(baseline).all() or not np.isfinite(response).all():
            raise ValueError('missing critical temperature')
        y = response > np.median(baseline)
    elif uid == 186:
        rating = np.array(labels, dtype=int)
        if np.any((rating < 0) | (rating > 10)):
            raise ValueError('invalid wine rating')
        y = rating >= 6
    else:
        classes = (b'1 2 3 4 5 6 7' if uid == 148 else
                   b'DERMASON BARBUNYA BOMBAY CALI HOROZ SEKER SIRA').split()
        if not set(labels) <= set(classes):
            raise ValueError(f'UCI {uid} unexpected class')
        y = np.array(labels) == classes[0]
    return x, y.astype(int)
