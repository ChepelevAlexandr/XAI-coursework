"""Audit four UCI archives without extracting rows or computing label statistics."""

import csv
import hashlib
import io
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request, urlopen

DATA = Path(__file__).resolve().parents[2] / "data"
BASE = "https://archive.ics.uci.edu/static/public"
MAX_BYTES = 16 * 1024 * 1024
BANK_HEADER = (
    "age job marital education default housing loan contact month day_of_week "
    "duration campaign pdays previous poutcome emp.var.rate cons.price.idx "
    "cons.conf.idx euribor3m nr.employed y"
).split()
SHOP_HEADER = (
    "Administrative Administrative_Duration Informational Informational_Duration "
    "ProductRelated ProductRelated_Duration BounceRates ExitRates PageValues "
    "SpecialDay Month OperatingSystems Browser Region TrafficType VisitorType Weekend Revenue"
).split()


@dataclass(frozen=True)
class Table:
    path: str
    rows: int
    columns: int  # Includes the response column.
    header: list[str] | None = None
    delimiter: str = ","


@dataclass(frozen=True)
class Source:
    uci_id: int
    doi: str
    filename: str
    tables: tuple[Table, ...]
    nested: str | None = None

    @property
    def url(self):
        return f"{BASE}/{self.uci_id}/{self.filename}"


SOURCES = (
    Source(2, "10.24432/C5XW20", "adult.zip", (
        Table("adult.data", 32561, 15), Table("adult.test", 16281, 15),
    )),
    Source(222, "10.24432/C5K306", "bank+marketing.zip", (
        Table("bank-additional/bank-additional-full.csv", 41188, 21, BANK_HEADER, ";"),
    ), "bank-additional.zip"),
    Source(372, "10.24432/C5DK6R", "htru2.zip", (Table("HTRU_2.csv", 17898, 9),)),
    Source(468, "10.24432/C5F88Q", "online+shoppers+purchasing+intention+dataset.zip", (
        Table("online_shoppers_intention.csv", 12330, 18, SHOP_HEADER),
    )),
)


class AuditError(ValueError):
    """Only predefined diagnostics are suitable for public logs."""


def bounded_read(stream):
    data = stream.read(MAX_BYTES + 1)
    if not 0 < len(data) <= MAX_BYTES:
        raise AuditError("invalid file size")
    return data


def download(url):
    request = Request(url, headers={"User-Agent": "XAI-coursework/UCI-audit"})
    with urlopen(request, timeout=60) as response:
        if response.status != 200 or response.geturl() != url:
            raise AuditError("unexpected HTTP status or redirect")
        return bounded_read(response)


def member(archive, path):
    # Only the constant paths from SOURCES are ever opened, always in memory.
    matches = [z for z in archive.infolist() if z.orig_filename == path]
    if len(matches) != 1:
        raise AuditError(f"{path}: missing or duplicate ZIP entry")
    info = matches[0]
    if (info.file_size > MAX_BYTES or info.flag_bits & 1
            or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
        raise AuditError(f"{path}: unsupported ZIP entry")
    with archive.open(info) as reader:
        return bounded_read(reader)


def fingerprint(path, payload):
    return {"path": path, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def check_table(spec, payload):
    text = io.StringIO(payload.decode("utf-8-sig"), newline="")
    if spec.path == "adult.test" and text.readline().strip() != "|1x3 Cross validator":
        raise AuditError("adult.test: invalid preamble")
    parser = csv.reader(text, delimiter=spec.delimiter, strict=True)
    if spec.header is not None and next(parser, None) != spec.header:
        raise AuditError(f"{spec.path}: incorrect column names or order")
    count = 0
    for row in parser:
        if not row:
            continue
        if len(row) != spec.columns:
            raise AuditError(f"{spec.path}: expected {spec.columns} columns")
        count += 1
    if count != spec.rows:
        raise AuditError(f"{spec.path}: expected {spec.rows} records, got {count}")
    return {**fingerprint(spec.path, payload), "rows": count, "columns": spec.columns}


def inspect(source, raw):
    record = {
        "uci_id": source.uci_id, "doi": source.doi, "license": "CC-BY-4.0",
        "url": source.url, "archive": fingerprint(source.filename, raw),
    }
    if source.nested:
        with zipfile.ZipFile(io.BytesIO(raw)) as outer:
            raw = member(outer, source.nested)
        record["nested"] = fingerprint(source.nested, raw)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        record["tables"] = [check_table(t, member(archive, t.path)) for t in source.tables]
    return record


def atomic_write(path, payload):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_bytes(payload)
        staged.replace(path)


def audit(source, cache):
    path = cache / source.filename
    cached = path.is_file()
    if cached:
        with path.open("rb") as stream:
            raw = bounded_read(stream)
    else:
        raw = download(source.url)
    received = None if cached else datetime.now(UTC).isoformat()
    result = inspect(source, raw)
    if not cached:
        atomic_write(path, raw)
    return {**result, "cached": cached, "downloaded_at_utc": received}
