"""External replication. Preparation reads only X and training labels."""

import csv
import io
import json
import zipfile

import numpy as np

from .data import audit, split

# filename, member, number of rows, DOI suffix, codes for 0 and 1
SOURCES = {
    350: ("default+of+credit+card+clients.zip", "default of credit card clients.xls",
          30000, "C55S3H", ("0", "1")),
    159: ("magic+gamma+telescope.zip", "magic04.data", 19020, "C52C8B", ("h", "g")),
    94: ("spambase.zip", "spambase.data", 4601, "C53G6X", ("0", "1")),
    327: ("phishing+websites.zip", "Training Dataset.arff", 11055, "C51W2X", ("1", "-1")),
}
_WORDS = ("make address all 3d our over remove internet order mail receive will people report "
          "addresses free business email you credit your font 000 money hp hpl george 650 lab "
          "labs telnet 857 data 415 85 technology 1999 parts pm direct cs meeting original project "
          "re edu table conference").split()
FIELDS = {
    350: ("LIMIT_BAL SEX EDUCATION MARRIAGE AGE PAY_0 PAY_2 PAY_3 PAY_4 PAY_5 PAY_6".split()
          + [f"{base}{j}" for base in ("BILL_AMT", "PAY_AMT") for j in range(1, 7)]),
    159: "fLength fWidth fSize fConc fConc1 fAsym fM3Long fM3Trans fAlpha fDist".split(),
    94: (["word_freq_" + w for w in _WORDS] + ["char_freq_" + c for c in ";([!$#"]
         + ["capital_run_length_" + c for c in ("average", "longest", "total")]),
    327: ("having_IP_Address URL_Length Shortining_Service having_At_Symbol double_slash_redirecting "
          "Prefix_Suffix having_Sub_Domain SSLfinal_State Domain_registeration_length Favicon port "
          "HTTPS_token Request_URL URL_of_Anchor Links_in_tags SFH Submitting_to_email Abnormal_URL "
          "Redirect on_mouseover RightClick popUpWidnow Iframe age_of_domain DNSRecord web_traffic "
          "Page_Rank Google_Index Links_pointing_to_page Statistical_report").split(),
}
EXCLUDED = {94: {"word_freq_george", "word_freq_650"}, 327: {"Statistical_report"}}
CREDIT_CAT = {"SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"}


def _get(uid):
    filename, member, n, doi, _ = SOURCES[uid]
    url = f"{audit.BASE}/{uid}/{filename}"
    manifest = audit.DATA / "external-manifest.json"
    pin = None
    if manifest.exists():
        records = json.loads(manifest.read_text(encoding="utf-8"))["sources"]
        pin, = (r for r in records if r["uci_id"] == uid)
    cache = audit.DATA / "raw" / filename
    if cache.exists():
        with cache.open("rb") as stream:
            raw = audit.bounded_read(stream)
    else:
        raw = audit.download(url)
    if pin:
        split._verify(raw, filename, pin["archive"])
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        payload = audit.member(archive, member)
    if pin:
        split._verify(payload, member, pin["tables"][0])
    report = {
        "uci_id": uid, "doi": "10.24432/" + doi, "license": "CC-BY-4.0", "url": url,
        "archive": audit.fingerprint(filename, raw),
        "tables": [{**audit.fingerprint(member, payload), "rows": n,
                    "columns": len(FIELDS[uid]) + 1 + int(uid == 350)}],
    }
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        audit.atomic_write(cache, raw)
    return payload, report, pin


def _credit(payload, wanted):
    import xlrd

    with xlrd.open_workbook(file_contents=payload, logfile=io.StringIO()) as book:
        sheet = book.sheet_by_index(0)
        header = [str(c).strip().lower() for c in sheet.row_values(1)]
        expected = ["id", *[s.lower() for s in FIELDS[350]], "default payment next month"]
        if header != expected or sheet.ncols != 25 or sheet.nrows != SOURCES[350][2] + 2:
            raise audit.AuditError("unexpected credit schema")
        seen = set()
        for i in range(sheet.nrows - 2):
            key = sheet.cell_value(i+2, 0)
            if not key or key in seen:
                raise audit.AuditError("non-unique credit ID")
            seen.add(key)
            y = sheet.cell_value(i+2, 24) if i in wanted else None
            yield sheet.row_values(i+2, 1, 24), y


def _rows(uid, payload, wanted):
    if uid == 350:
        yield from _credit(payload, wanted)
        return
    stream = io.StringIO(payload.decode("utf-8-sig"), newline="")
    if uid == 327:
        names = []
        for line in stream:
            if line.strip().lower().startswith("@attribute "):
                names.append(line.split()[1].strip("'\""))
            if line.strip().lower() == "@data":
                break
        if names != FIELDS[uid] + ["Result"]:
            raise audit.AuditError("unexpected ARFF header")
    i = 0
    for row in csv.reader(stream, skipinitialspace=True, strict=True):
        if not row or (uid == 327 and row[0].startswith("%")):
            continue
        if len(row) != len(FIELDS[uid]) + 1:
            raise audit.AuditError("incorrect external table width")
        yield row[:-1], row[-1] if i in wanted else None
        i += 1


def _layout(uid, dev):
    payload, report, pin = _get(uid)
    keep = [i for i, name in enumerate(FIELDS[uid]) if name not in EXCLUDED.get(uid, ())]
    columns = tuple(FIELDS[uid][j] for j in keep)
    cat = tuple(j for j, col in enumerate(columns)
                if uid == 327 or (uid == 350 and col in CREDIT_CAT))
    features = []
    for row, _ in _rows(uid, payload, set()):
        nums = np.asarray(row, dtype=float)
        if not np.isfinite(nums).all() or (uid == 327 and not set(nums) <= {-1, 0, 1}):
            raise audit.AuditError("invalid feature")
        if any(not nums[keep[j]].is_integer() for j in cat):
            raise audit.AuditError("non-integral category")
        features.append(tuple(str(int(nums[k])) if j in cat else float(nums[k])
                              for j, k in enumerate(keep)))
    if len(features) != SOURCES[uid][2]:
        raise audit.AuditError("incorrect external row count")
    pools, _, _ = split._partition(uid, features, len(features))
    primary = split._digest((uid, split.SEED, columns, pools))
    if pin and pin.get("split_sha256", primary) != primary:
        raise audit.AuditError("external split changed")
    if dev:
        parts = split._grouped(uid, features, pools["train"], (40, 52, 64, 76, 100))
        pools = dict(zip(split.POOLS, parts, strict=True))
    report.update(columns=columns, categorical=cat,
                  split_sha256=split._digest((uid, split.SEED, columns, pools)),
                  pools={name: {"rows": len(ids), "unique_x": len({features[i] for i in ids})}
                         for name, ids in pools.items()})
    return payload, features, pools, report


def _labels(uid, payload, ids):
    codes = SOURCES[uid][-1]
    selected = set(ids)
    labels = {}
    for i, (_, y) in enumerate(_rows(uid, payload, selected)):
        if i not in selected:
            continue
        if uid == 350:
            if y not in (0, 1):
                raise audit.AuditError("invalid credit response")
            y = str(int(y))
        if str(y).strip() not in codes:
            raise audit.AuditError("invalid selected response")
        labels[i] = codes.index(str(y).strip())
    if len(labels) != len(ids):
        raise audit.AuditError("external row alignment error")
    return [labels[i] for i in ids]


def prepare(uid, dev=False):
    payload, features, pools, report = _layout(uid, dev)
    y = _labels(uid, payload, pools["train"])
    report["train"] = {"negative": y.count(0), "positive": y.count(1)}
    x = {name: [list(features[i]) for i in ids] for name, ids in pools.items()}
    return split.Bundle(x, y, report["columns"], report["categorical"], report)


def reveal(uid, dev=False):
    """Only for the evaluator after all prediction and alarm artifacts are sealed."""
    payload, _, pools, _ = _layout(uid, dev)
    ids = pools["reference"] + pools["test"]
    y = np.asarray(_labels(uid, payload, ids), dtype=np.int64)
    k = len(pools["reference"])
    return y[:k].copy(), y[k:].copy()


def domain_mask(uid, bundle):
    column = {350: "LIMIT_BAL", 159: "fSize", 94: "capital_run_length_total", 327: "age_of_domain"}[uid]
    j = bundle.columns.index(column)
    test = np.asarray([row[j] for row in bundle.X["test"]], dtype=float)
    if uid == 327:
        return test == -1
    train = np.asarray([row[j] for row in bundle.X["train"]], dtype=float)
    return test > np.quantile(train, .75) if uid == 94 else test < np.quantile(train, .25)
