"""Проверка архивов и чтение признаков для задач классификации."""
import hashlib
import io
import zipfile

from src.data import audit

SOURCES = {
    176: ('blood+transfusion+service+center','C5GS39',748,4,'1',('0','1')),
    267: ('banknote+authentication','C55P57',1372,4,'1',('0','1')),
    285: ('wilt','C5KS4M',4839,5,'w',('n','w')),
    545: ('rice+cammeo+and+osmancik','C5MW4Z',3810,7,'Cammeo',('Cammeo','Osmancik')),
    850: ('raisin','C5660T',900,7,'Kecimen',('Kecimen','Besni')),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_member(raw, suffix):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = [p for p in archive.namelist() if not p.startswith('__MACOSX/')
                   and p.lower().split('/')[-1].endswith(suffix.lower())]
        if len(entries) == 1:
            return audit.member(archive,entries[0])
        inner = [p for p in archive.namelist() if p.lower().endswith('.zip')]
        if len(inner)==1 and not entries:
            with zipfile.ZipFile(io.BytesIO(audit.member(archive,inner[0]))) as nested:
                path, = [p for p in nested.namelist() if p.lower().endswith(suffix.lower())]
                return audit.member(nested,path)
        raise ValueError(f'expected one {suffix} member')


def parse(uid, raw):
    def records(suffix):
        payload = read_member(raw,suffix)
        lines = [l.strip() for l in payload.splitlines() if l.strip()]
        if suffix == '.arff':
            start, = [i for i,l in enumerate(lines) if l.lower()==b'@data']
            lines = [s for s in lines[start+1:] if not s.startswith(b'%')]
        elif uid in (176,285):
            lines = lines[1:]
        data = []
        for line in lines:
            fields = line.split(b',')
            code = fields.pop(0 if uid == 285 else -1)
            data.append((tuple(map(float,fields)),code))
        return data
    if uid == 285:
        train = records('training.csv')
        return train + records('testing.csv'),len(train)
    suffix = {176:'transfusion.data', 267:'data_banknote_authentication.txt',
              545:'.arff', 850:'.arff'}[uid]
    return records(suffix), None
