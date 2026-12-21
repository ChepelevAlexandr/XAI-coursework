"""Чтение текстовых таблиц UCI с разными разделителями."""
from subprocess import PIPE, Popen
from tempfile import TemporaryFile

from src.data import audit

_SPECS = {
    1: ('Abalone', 'abalone', 'C55C7W', ('abalone.data',), 4177, 7, 'Rings >= 10'),
    107: ('Waveform v1', 'waveform+database+generator+version+1', 'C5CS3C',
          ('waveform.data.Z',), 5000, 21, '0'),
    110: ('Yeast', 'yeast', 'C5KG68', ('yeast.data',), 1484, 8, 'CYT'),
    146: ('Landsat Satellite', 'statlog+landsat+satellite', 'C55887',
          ('sat.trn',), 4435, 36, '1'),
    149: ('Vehicle Silhouettes', 'statlog+vehicle+silhouettes', 'C5HG6N',
          tuple(f'xa{letter}.dat' for letter in 'abcdefghi'), 846, 18, 'bus'),
}
EXTRA = {uid: spec[0] for uid, spec in _SPECS.items()}


def _uncompress(data):
    """GNU gzip on Linux accepts the legacy UNIX compress .Z files from UCI."""
    with TemporaryFile() as src:
        src.write(data)
        src.seek(0)
        with Popen(['gzip', '-cd'], stdin=src, stdout=PIPE) as proc:
            try:
                result = audit.bounded_read(proc.stdout)
            finally:
                proc.stdout.close()
            if proc.wait(timeout=30):
                raise ValueError('bad UCI .Z member')
    return result


def _records(uid, payload):
    for line in payload.splitlines():
        if not line.strip():
            continue
        row = line.split() if uid in (110, 146, 149) else line.strip().split(b',')
        # В Abalone пропускаем пол, в Yeast идентификатор белка.
        skip = int(uid in (1, 110))
        yield row[skip:-1], row[-1]
