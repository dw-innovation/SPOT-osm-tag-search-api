"""The tag bundle sheet as the index file the search is filled from (TS3, INF15, INF34, TS7).

    python -m app.search_engine.bundle_sheet            # write datasets/imr-tag-search-indices.jsonl
    python -m app.search_engine.bundle_sheet --check    # exit 1 when that file drifts from the sheet
    python -m app.search_engine.bundle_sheet --sheet <other.csv|.xlsx> --out <file.jsonl>

The sheet (`datasets/SPOT_OSM-tag-bundles.csv`) has one row per bundle: `index` (the bundle id,
a UUID), `descriptors` ("pub|bar|tavern"), `area/point`, `core/prop` and `tags`
("amenity=bar, amenity=pub"; `AND` joins tags that must all hold, `|` gives alternatives,
`=`, `>` or `~` is the operator). The index file has one row per descriptor:

    {"cluster_id": <bundle id>, "key": <descriptor>, "imr": <the tags as filters>, "descriptors": [...]}

so a search hit names its bundle by the sheet's own id (the file committed before had other
ids, and fewer bundles than the sheet). The conversion is the one of the data generation's
`tags_to_imr.py`, which wrote the index the live search holds. Only the standard library is
needed for a .csv (UTF-8, else cp1252; `,` or `;`); an .xlsx needs `openpyxl`.

The sheet is checked first: a row without descriptors is skipped and counted; a row without
an id, an id used twice, a descriptor in two bundles, or a bundle without tags is an error.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHEET = ROOT / "datasets" / "SPOT_OSM-tag-bundles.csv"
INDEX_FILE = ROOT / "datasets" / "imr-tag-search-indices.jsonl"
COLUMNS = ("index", "descriptors", "area/point", "core/prop", "tags")
SEPARATORS = ("=", ">", "~")  # the first one found in a tag is its operator


@dataclass(frozen=True)
class Bundle:
    id: str
    descriptors: tuple[str, ...]  # lower case, stripped, each once, in the sheet's order
    tags: str
    row: int                      # line in the sheet (1 = the header)


@dataclass
class Report:
    bundles: list[Bundle] = field(default_factory=list)
    skipped_rows: list[int] = field(default_factory=list)  # rows without descriptors
    errors: list[str] = field(default_factory=list)


def _cell(value) -> str:
    return "" if value is None else str(value)


def read_rows(path: str | Path) -> list[dict]:
    """The sheet's rows as dicts of text (a missing cell is "")."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook
        sheet = load_workbook(path, read_only=True, data_only=True).worksheets[0]
        rows = sheet.iter_rows(values_only=True)
        header = [_cell(name).strip() for name in next(rows)]
        return [{name: _cell(value) for name, value in zip(header, values)} for values in rows]
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    first = text.splitlines()[0] if text else ""
    delimiter = ";" if first.count(";") > first.count(",") else ","
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    return [{(name or "").strip(): _cell(value) for name, value in row.items()} for row in reader]


def split_descriptors(value: str) -> tuple[str, ...]:
    out: list[str] = []
    for part in value.split("|"):
        part = part.strip().lower()
        if part and part not in out:
            out.append(part)
    return tuple(out)


def read_bundles(rows: list[dict]) -> Report:
    report = Report()
    ids: dict[str, int] = {}
    owner: dict[str, int] = {}
    for number, row in enumerate(rows, start=2):
        descriptors = split_descriptors(row.get("descriptors", ""))
        if not descriptors:
            report.skipped_rows.append(number)
            continue
        bundle_id = row.get("index", "").strip()
        tags = row.get("tags", "").strip()
        if not bundle_id:
            report.errors.append(f"row {number}: no bundle id ('index')")
        elif bundle_id in ids:
            report.errors.append(f"row {number}: bundle id {bundle_id} is used in row {ids[bundle_id]} too")
        else:
            ids[bundle_id] = number
        if not tags:
            report.errors.append(f"row {number}: bundle {bundle_id or '?'} has no tags")
        for descriptor in descriptors:
            if descriptor in owner:
                report.errors.append(
                    f"row {number}: descriptor '{descriptor}' is in the bundle of row {owner[descriptor]} too")
            else:
                owner[descriptor] = number
        report.bundles.append(Bundle(id=bundle_id, descriptors=descriptors, tags=tags, row=number))
    return report


def _tag_filters(tags: list[str]):
    for tag in tags:
        if not tag:
            continue
        if "AND" in tag:
            yield {"and": [f for part in tag.split("AND") for f in _tag_filters([part.strip()])]}
            continue
        operator = next((o for o in SEPARATORS if o in tag), "=")
        key, value = tag.split(operator)
        keys = [k.strip(' "[]') for k in key.split("|")]
        values = [v.strip(' "[]') for v in value.split("|")]
        for k, v in product(keys, values):
            yield {"key": k, "operator": operator, "value": v}


def tags_to_imr(tags: str) -> list:
    """The bundle's tags as filters, as `tags_to_imr.transform_tags_to_imr` writes them."""
    parts = [t.strip() for t in tags.split(",")] if "," in tags else [tags]
    conditions = list(_tag_filters(parts))
    if not conditions:
        return [conditions]
    first = conditions[0]
    if "key" in first or len(conditions) > 1:
        return [{"or": conditions}]
    return [first]


def index_rows(bundles: list[Bundle]) -> list[dict]:
    rows = []
    for bundle in bundles:
        imr = tags_to_imr(bundle.tags)
        for descriptor in bundle.descriptors:
            rows.append({"cluster_id": bundle.id, "key": descriptor, "imr": imr,
                         "descriptors": list(bundle.descriptors)})
    return rows


def index_text(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def convert(sheet: str | Path) -> tuple[Report, str]:
    """The sheet's check and, when it has no errors, the index file's text."""
    report = read_bundles(read_rows(sheet))
    text = "" if report.errors else index_text(index_rows(report.bundles))
    return report, text


def drift(expected: str, actual: str) -> str:
    """What differs between two index files, by descriptor: a short summary."""
    def by_key(text):
        return {row["key"]: row for row in map(json.loads, filter(None, text.splitlines()))}
    want, have = by_key(expected), by_key(actual)
    missing = sorted(set(want) - set(have))
    extra = sorted(set(have) - set(want))
    changed = sorted(k for k in set(want) & set(have) if want[k] != have[k])
    parts = [f"{len(want)} rows from the sheet, {len(have)} in the file",
             f"{len(missing)} descriptors missing from the file", f"{len(extra)} not in the sheet",
             f"{len(changed)} with other ids, filters or descriptors"]
    sample = (missing[:3] and f"missing e.g. {missing[:3]}") or (extra[:3] and f"extra e.g. {extra[:3]}") \
        or (changed[:3] and f"changed e.g. {changed[:3]}") or "same rows, other order"
    return "; ".join(parts) + f" ({sample})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sheet", default=str(SHEET))
    parser.add_argument("--out", default=str(INDEX_FILE))
    parser.add_argument("--check", action="store_true",
                        help="write nothing; exit 1 when the index file differs from the sheet")
    args = parser.parse_args(argv)

    report, text = convert(args.sheet)
    for error in report.errors:
        print(f"error: {error}", file=sys.stderr)
    if report.errors:
        print(f"{args.sheet}: {len(report.errors)} errors, nothing written", file=sys.stderr)
        return 1
    rows = text.count("\n")
    skipped = f", {len(report.skipped_rows)} rows without descriptors skipped" if report.skipped_rows else ""
    out = Path(args.out)
    if args.check:
        current = out.read_text(encoding="utf-8") if out.exists() else ""
        if current != text:
            print(f"{out} drifts from {args.sheet}: {drift(text, current)}. "
                  f"Regenerate it: python -m app.search_engine.bundle_sheet", file=sys.stderr)
            return 1
        print(f"{out} matches {args.sheet}: {len(report.bundles)} bundles, {rows} rows{skipped}")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"{rows} rows ({len(report.bundles)} bundles{skipped}) written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
