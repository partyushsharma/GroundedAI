"""Build the searchable view without modifying the original snapshots."""
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def pdf_files(folder):
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() == ".pdf":
            with path.open("rb") as stream:
                if stream.read(5) == b"%PDF-":
                    yield path


DATE = r"(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}"


def headers(rows):
    first_pages = defaultdict(list)
    for row in rows:
        if row["meta"]["page_number"] == 0:
            first_pages[row["meta"]["pdf_name"]].append(row["text"])
    for name, parts in first_pages.items():
        text = " ".join(" ".join(parts).split())
        match = re.search(r"(RBI/(?:[\w-]+/)?\d{4}-\d+/\d+)\b.{0,120}?(" + DATE + ")", text, re.I)
        if not match:
            continue
        updates = re.findall(r"updated as on (" + DATE + ")", text, re.I)
        issued = datetime.strptime(match[2], "%B %d, %Y").date()
        version = max([issued] + [datetime.strptime(d, "%B %d, %Y").date() for d in updates])
        yield name, dict(circular_number=match[1], issue_date=issued.isoformat(), version_date=version.isoformat())


def load_corpus(data):
    sources = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
               for f in pdf_files(data / "raw")}
    rows = []
    for idx, line in enumerate((data / "processed/chunks_dedup.jsonl").read_text().splitlines()):
        row = json.loads(line)
        if row["meta"]["pdf_name"] not in sources or not row["text"].strip():
            continue
        if re.search(r"please enable javascript|your support id is|testing whether you are a human visitor",
                     row["text"], re.I):
            continue
        rows.append({**row, "id": idx})
    missing = sources.keys() - {r["meta"]["pdf_name"] for r in rows}
    if missing:
        raise ValueError(f"No extracted passages for {sorted(missing)}. Reprocess the PDFs first.")
    if not rows:
        raise ValueError("No passages with valid source PDFs")
    metadata = dict(headers(rows))
    overrides = data / "source_metadata.json"
    manual = json.loads(overrides.read_text()) if overrides.exists() else {}
    for row in rows:
        meta = row["meta"]
        name = meta["pdf_name"]
        for key, value in metadata.get(name, {}).items():
            if not meta.get(key):
                meta[key] = value
        for key, value in manual.get(name, {}).items():
            if key not in {"issue_date", "version_date", "withdrawn_on", "is_superseded", "superseded_by",
                           "tenant_id", "acl", "circular_number"}:
                raise ValueError(f"Unknown metadata key {key}")
            meta[key] = value
    return rows, sources


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def check_corpus(data, search):
    rows, sources = load_corpus(data)
    indexed = [{k: v for k, v in row.items() if k != "search_text"} for row in search.rows]
    if rows != indexed or sources != search.manifest["sources"]:
        raise ValueError("Sources or passages changed. Rebuild the index.")
