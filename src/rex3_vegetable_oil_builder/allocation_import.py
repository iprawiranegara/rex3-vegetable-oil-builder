"""Fail-closed conversion of FAOSTAT rows to allocation rows.

The importer accepts user-acquired CSV rows, not bundled data.  It has one
purpose: select the declared 2022 FAOSTAT scope and convert it into the
normalized rows that ``prepare_weights`` accepts. Every source code must
resolve through the published maps; no allocation share is inferred from a
different country, product, or source.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .allocation_records import PUBLIC_OIL_TYPES, PUBLIC_PARENT_SECTORS
from .errors import AllocationError
from .release_maps import validate_release_map_bindings


_YEAR = "2022"
_PRODUCTION_ELEMENT = "Production"
_TRADE_ELEMENT = "Export Quantity"
_TONNE_UNIT = "t"
_INTEGER_TEXT = re.compile(r"^[0-9]+$")
_DECIMAL_TEXT = re.compile(r"^(?:0|[0-9]+(?:\.[0-9]+)?)$")

_PRODUCTION_HEADER_ALIASES: dict[str, tuple[str, ...]] = {
    "area_code": ("Area Code",),
    "item_code": ("Item Code",),
    "element": ("Element",),
    "year": ("Year",),
    "unit": ("Unit",),
    "value": ("Value",),
    "flag": ("Flag",),
}
_TRADE_HEADER_ALIASES: dict[str, tuple[str, ...]] = {
    "reporter_code": ("Reporter Country Code", "Reporter Code"),
    "partner_code": ("Partner Country Code", "Partner Code"),
    "item_code": ("Item Code",),
    "element": ("Element",),
    "year": ("Year",),
    "unit": ("Unit",),
    "value": ("Value",),
    "flag": ("Flag",),
}
_PRODUCTION_OPTIONAL_HEADERS = frozenset(
    {
        "Area Code (M49)",
        "Area",
        "Item Code (CPC)",
        "Item",
        "Element Code",
        "Year Code",
        "Note",
        "Flag Description",
    }
)
_TRADE_OPTIONAL_HEADERS = frozenset(
    {
        "Reporter Country Code (M49)",
        "Reporter Countries",
        "Reporter Country",
        "Partner Country Code (M49)",
        "Partner Countries",
        "Partner Country",
        "Item Code (CPC)",
        "Item",
        "Element Code",
        "Year Code",
        "Flag Description",
    }
)
_IMPORT_RECEIPT_SCHEMA = "allocation-import-receipt-1"
_SOURCE_IDENTITY_FIELDS = frozenset({"source_id", "file_name", "sha256"})
_TRADE_OUTPUT_FIELDS = (
    "exporter",
    "importer",
    "parent_sector",
    "oil_type",
    "value",
)
_PRODUCTION_OUTPUT_FIELDS = ("country", "parent_sector", "oil_type", "value")


@dataclass(frozen=True)
class ImportedAllocationRows:
    """Normalized allocation rows and portable import observations."""

    trade_rows: tuple[dict[str, str], ...]
    production_rows: tuple[dict[str, str], ...]
    audit: Mapping[str, Any]


@dataclass(frozen=True)
class AllocationImportArtifacts:
    """Local artifact names created by :func:`write_imported_allocation`."""

    trade_path: Path
    production_path: Path
    receipt_path: Path


def _text(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise AllocationError(f"source {field} must be a nonblank string")
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise AllocationError(f"source {field} contains control characters")
    return value


def _code(value: Any, *, field: str) -> str:
    text = _text(value, field=field)
    if not _INTEGER_TEXT.fullmatch(text):
        raise AllocationError(f"source {field} must be a non-negative integer code")
    return str(int(text))


def _decimal(value: Any, *, field: str) -> Decimal:
    text = _text(value, field=field)
    if not _DECIMAL_TEXT.fullmatch(text):
        raise AllocationError(f"source {field} must be a finite non-negative decimal")
    try:
        result = Decimal(text)
    except InvalidOperation as exc:
        raise AllocationError(
            f"source {field} must be a finite non-negative decimal"
        ) from exc
    if not result.is_finite() or result < 0:
        raise AllocationError(f"source {field} must be a finite non-negative decimal")
    return result


def _decimal_text(value: Decimal) -> str:
    if value == 0:
        return "0"
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _safe_file_name(value: Any, *, field: str) -> str:
    name = _text(value, field=field)
    if name in {".", ".."} or name.startswith(".") or "/" in name or "\\" in name:
        raise AllocationError(f"{field} must be a portable file name")
    return name


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise AllocationError("cannot read declared allocation source") from exc
    return digest.hexdigest()


def source_file_identity(
    path: str | Path,
    *,
    source_id: str,
) -> dict[str, str]:
    """Return portable identity metadata for one user-acquired source file."""

    try:
        source_path = Path(path)
    except (TypeError, ValueError) as exc:
        raise AllocationError("allocation source path is invalid") from exc
    if not source_path.is_file():
        raise AllocationError("declared allocation source does not exist")
    checked_source_id = _text(source_id, field="source ID")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", checked_source_id):
        raise AllocationError("source ID is not a portable identifier")
    return {
        "source_id": checked_source_id,
        "file_name": _safe_file_name(source_path.name, field="source file name"),
        "sha256": _sha256_file(source_path),
    }


def iter_allocation_source_rows(path: str | Path) -> Iterator[dict[str, str]]:
    """Stream a UTF-8 CSV source without accepting ambiguous headers."""

    try:
        source_path = Path(path)
    except (TypeError, ValueError) as exc:
        raise AllocationError("allocation source path is invalid") from exc
    try:
        with source_path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise AllocationError("allocation source is missing a header")
            headers = list(reader.fieldnames)
            if any(not isinstance(header, str) or not header for header in headers):
                raise AllocationError("allocation source has an invalid header")
            if len(headers) != len(set(headers)):
                raise AllocationError("allocation source has duplicate headers")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise AllocationError("allocation source row does not match its header")
                yield dict(row)
    except AllocationError:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        raise AllocationError("cannot read allocation source") from exc


def read_allocation_source_rows(path: str | Path) -> tuple[dict[str, str], ...]:
    """Read a small UTF-8 CSV extract into memory for programmatic callers."""

    return tuple(iter_allocation_source_rows(path))


def _source_identities(value: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    if not isinstance(value, Mapping) or set(value) != {"production", "trade"}:
        raise AllocationError("source identities must declare production and trade")
    normalized: dict[str, dict[str, str]] = {}
    for source_kind in ("production", "trade"):
        identity = value[source_kind]
        if not isinstance(identity, Mapping) or set(identity) != _SOURCE_IDENTITY_FIELDS:
            raise AllocationError("source identity fields are incomplete or unsupported")
        source_id = _text(identity["source_id"], field="source ID")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", source_id):
            raise AllocationError("source ID is not a portable identifier")
        file_name = _safe_file_name(identity["file_name"], field="source file name")
        digest = _text(identity["sha256"], field="source SHA-256").lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise AllocationError("source SHA-256 is malformed")
        normalized[source_kind] = {
            "source_id": source_id,
            "file_name": file_name,
            "sha256": digest,
        }
    return normalized


def _audit_value(audit: Mapping[str, Any], field: str) -> Any:
    if field not in audit:
        raise AllocationError(f"allocation import audit is missing {field}")
    return audit[field]


def _receipt_from_result(
    result: ImportedAllocationRows,
    *,
    source_identities: Mapping[str, Any],
    map_bindings: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(result, ImportedAllocationRows):
        raise AllocationError("allocation import result is invalid")
    audit = result.audit
    if not isinstance(audit, Mapping) or audit.get("schema") != "allocation-import-audit-1":
        raise AllocationError("allocation import audit is invalid")
    if _audit_value(audit, "year") != int(_YEAR):
        raise AllocationError("allocation import audit year is invalid")
    countries = _audit_value(audit, "countries")
    if (
        not isinstance(countries, list)
        or not countries
        or len(set(countries)) != len(countries)
        or any(not isinstance(country, str) or not country or country != country.strip() for country in countries)
    ):
        raise AllocationError("allocation import audit countries are invalid")
    row_fields = {
        "production_source_rows",
        "trade_source_rows",
        "production_rows",
        "trade_rows",
        "generated_zero_rows",
    }
    rows: dict[str, int] = {}
    for field in row_fields:
        value = _audit_value(audit, field)
        if type(value) is not int or value < 0:
            raise AllocationError("allocation import audit row counts are invalid")
        rows[field] = value
    flags: dict[str, dict[str, int]] = {}
    for source_kind, audit_field in (
        ("production", "production_flags"),
        ("trade", "trade_flags"),
    ):
        observed = _audit_value(audit, audit_field)
        if not isinstance(observed, Mapping):
            raise AllocationError("allocation import audit flags are invalid")
        normalized_flags: dict[str, int] = {}
        for flag, count in observed.items():
            flag_text = _text(flag, field="source flag")
            if type(count) is not int or count < 1:
                raise AllocationError("allocation import audit flags are invalid")
            normalized_flags[flag_text] = count
        flags[source_kind] = dict(sorted(normalized_flags.items()))
    bindings = validate_release_map_bindings(map_bindings)
    return {
        "receipt_schema": _IMPORT_RECEIPT_SCHEMA,
        "sources": _source_identities(source_identities),
        "maps": {"release_map_bindings": bindings},
        "selection": {
            "year": int(_YEAR),
            "production": {"element": _PRODUCTION_ELEMENT, "unit": _TONNE_UNIT},
            "trade": {"element": _TRADE_ELEMENT, "unit": _TONNE_UNIT},
            "countries": countries,
        },
        "rows": {
            "production_source_rows": rows["production_source_rows"],
            "trade_source_rows": rows["trade_source_rows"],
            "production_allocation_rows": rows["production_rows"],
            "trade_allocation_rows": rows["trade_rows"],
            "generated_zero_rows": rows["generated_zero_rows"],
        },
        "flags": flags,
        "artifacts": {
            "production_allocation": "production-allocation.csv",
            "trade_allocation": "trade-allocation.csv",
        },
    }


def _write_rows(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, str]]) -> None:
    try:
        with path.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fields), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                if not isinstance(row, Mapping) or set(row) != set(fields):
                    raise AllocationError("normalized allocation rows are invalid")
                writer.writerow({field: row[field] for field in fields})
    except AllocationError:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        raise AllocationError("cannot write normalized allocation rows") from exc


def write_imported_allocation(
    output_dir: str | Path,
    result: ImportedAllocationRows,
    source_identities: Mapping[str, Any],
    map_bindings: Mapping[str, Any],
) -> AllocationImportArtifacts:
    """Write normalized CSV rows and a portable allocation-import receipt.

    The receipt contains basenames and fingerprints only; it never serializes
    the local source or output directory.
    """

    receipt = _receipt_from_result(
        result,
        source_identities=source_identities,
        map_bindings=map_bindings,
    )
    try:
        directory = Path(output_dir)
    except (TypeError, ValueError) as exc:
        raise AllocationError("allocation output directory is invalid") from exc
    if directory.exists() and not directory.is_dir():
        raise AllocationError("allocation output destination is not a directory")
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise AllocationError("cannot create allocation output directory") from exc
    trade_path = directory / "trade-allocation.csv"
    production_path = directory / "production-allocation.csv"
    receipt_path = directory / "allocation-import-receipt.json"
    if any(path.exists() for path in (trade_path, production_path, receipt_path)):
        raise AllocationError("allocation import output already exists")
    _write_rows(trade_path, _TRADE_OUTPUT_FIELDS, result.trade_rows)
    try:
        _write_rows(production_path, _PRODUCTION_OUTPUT_FIELDS, result.production_rows)
        with receipt_path.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, sort_keys=True, indent=2)
            handle.write("\n")
    except AllocationError:
        raise
    except (OSError, TypeError, ValueError) as exc:
        raise AllocationError("cannot write allocation import receipt") from exc
    return AllocationImportArtifacts(
        trade_path=trade_path,
        production_path=production_path,
        receipt_path=receipt_path,
    )


def _selection_order(
    country_entries: Sequence[Mapping[str, Any]],
    countries: Sequence[str] | None,
) -> tuple[tuple[str, ...], dict[str, str]]:
    if isinstance(country_entries, (str, bytes)) or not isinstance(
        country_entries, Sequence
    ):
        raise AllocationError("country entries must be an ordered sequence")
    entries_by_name: dict[str, Mapping[str, Any]] = {}
    source_code_to_country: dict[str, str] = {}
    map_order: list[str] = []
    for position, entry in enumerate(country_entries):
        if not isinstance(entry, Mapping):
            raise AllocationError(f"country entry {position} must be a mapping")
        try:
            name = _text(entry["rex3_country_name"], field="country name")
            status = _text(entry["resolution_status"], field="country status")
        except KeyError as exc:
            raise AllocationError("country entry is missing a required field") from exc
        if name in entries_by_name:
            raise AllocationError("country entries contain duplicate REX3 names")
        if status not in {"mapped", "unavailable"}:
            raise AllocationError("country entry has an unsupported resolution status")
        if status == "mapped":
            try:
                raw_code = entry["faostat_area_code"]
            except KeyError as exc:
                raise AllocationError("mapped country entry is missing FAOSTAT area code") from exc
            if isinstance(raw_code, bool) or not isinstance(raw_code, int) or raw_code < 1:
                raise AllocationError("mapped country entry has an invalid FAOSTAT area code")
            source_code = str(raw_code)
            if source_code in source_code_to_country:
                raise AllocationError("country entries contain duplicate FAOSTAT area codes")
            source_code_to_country[source_code] = name
        entries_by_name[name] = entry
        map_order.append(name)

    if not map_order:
        raise AllocationError("country entries must not be empty")
    if countries is None:
        selected = tuple(map_order)
    else:
        if isinstance(countries, (str, bytes)) or not isinstance(countries, Sequence):
            raise AllocationError("countries must be an ordered sequence")
        selected = tuple(_text(country, field="selected country") for country in countries)
        if not selected or len(set(selected)) != len(selected):
            raise AllocationError("countries must contain unique nonblank identifiers")
    if any(country not in entries_by_name for country in selected):
        raise AllocationError("selected country is not declared by the country concordance")
    selected_mapped = {
        country
        for country in selected
        if entries_by_name[country]["resolution_status"] == "mapped"
    }
    selected_source_codes = {
        source_code: country
        for source_code, country in source_code_to_country.items()
        if country in selected_mapped
    }
    return selected, selected_source_codes


def _item_index(
    item_entries: Sequence[Mapping[str, Any]],
    *,
    namespace: str,
) -> tuple[dict[str, tuple[str, Decimal]], frozenset[str]]:
    if isinstance(item_entries, (str, bytes)) or not isinstance(item_entries, Sequence):
        raise AllocationError("item entries must be an ordered sequence")
    included: dict[str, tuple[str, Decimal]] = {}
    excluded: set[str] = set()
    for position, entry in enumerate(item_entries):
        if not isinstance(entry, Mapping):
            raise AllocationError(f"item entry {position} must be a mapping")
        if entry.get("source_namespace") != namespace:
            continue
        try:
            item_id = _code(entry["source_item_id"], field="item-map item code")
            status = _text(entry["status"], field="item-map status")
            code_system = _text(
                entry["source_code_system"], field="item-map code system"
            )
        except KeyError as exc:
            raise AllocationError("item entry is missing a required field") from exc
        if code_system != "FAOSTAT item code":
            raise AllocationError("item map must use FAOSTAT item codes")
        if status == "excluded":
            if item_id in included or item_id in excluded:
                raise AllocationError("item entries contain duplicate source item codes")
            excluded.add(item_id)
            continue
        if status != "included":
            raise AllocationError("item entry has an unsupported status")
        try:
            oil_type = _text(entry["oil_type"], field="item-map oil type")
            factor = _decimal(
                str(entry["allocation_factor"]), field="item-map allocation factor"
            )
        except KeyError as exc:
            raise AllocationError("included item entry is missing a required field") from exc
        if oil_type not in PUBLIC_OIL_TYPES:
            raise AllocationError("item entry has an unsupported oil type")
        if item_id in included or item_id in excluded:
            raise AllocationError("item entries contain duplicate source item codes")
        included[item_id] = (oil_type, factor)
    if not included:
        raise AllocationError(f"item map has no included entries for {namespace}")
    return included, frozenset(excluded)


def _canonical_row(
    row: Mapping[str, Any],
    *,
    kind: str,
    aliases: Mapping[str, tuple[str, ...]],
    optional_headers: frozenset[str],
) -> dict[str, str]:
    if not isinstance(row, Mapping):
        raise AllocationError(f"{kind} source row must be a mapping")
    if any(not isinstance(header, str) for header in row):
        raise AllocationError(f"{kind} source header must be text")
    allowed = optional_headers | {
        alias for alternatives in aliases.values() for alias in alternatives
    }
    unknown = set(row) - allowed
    if unknown:
        raise AllocationError(f"{kind} source has an unsupported header")
    canonical: dict[str, str] = {}
    for field, alternatives in aliases.items():
        present = [header for header in alternatives if header in row]
        if field == "flag" and not present:
            canonical[field] = ""
            continue
        if len(present) != 1:
            raise AllocationError(f"{kind} source header for {field} is missing or ambiguous")
        value = row[present[0]]
        if field == "flag" and (
            value is None or (isinstance(value, str) and not value.strip())
        ):
            canonical[field] = ""
            continue
        if field == "value":
            if not isinstance(value, str):
                raise AllocationError(f"{kind} source value must be text")
            canonical[field] = value
            continue
        canonical[field] = _text(value, field=f"{kind} {field}")
    return canonical


def _assert_source_contract(
    row: Mapping[str, str],
    *,
    kind: str,
    element: str,
) -> None:
    if row["element"] != element:
        raise AllocationError(f"{kind} source has an unsupported element")
    if row["year"] != _YEAR:
        raise AllocationError(f"{kind} source must use year {_YEAR}")
    if row["unit"] != _TONNE_UNIT:
        raise AllocationError(f"{kind} source must use unit {_TONNE_UNIT}")


def _is_selected_contract(row: Mapping[str, str], *, element: str) -> bool:
    """Return whether a raw row has the one declared allocation meaning."""

    return (
        row["element"] == element
        and row["year"] == _YEAR
        and row["unit"] == _TONNE_UNIT
    )


def _source_item(
    item_code: str,
    *,
    included: Mapping[str, tuple[str, Decimal]],
    excluded: frozenset[str],
    kind: str,
) -> tuple[str, Decimal]:
    if item_code in excluded:
        raise AllocationError(f"{kind} source uses an explicitly excluded item code")
    try:
        return included[item_code]
    except KeyError as exc:
        raise AllocationError(f"{kind} source item code is not declared") from exc


def _mapped_country(
    code: str,
    *,
    source_codes: Mapping[str, str],
    kind: str,
    field: str,
) -> str:
    try:
        return source_codes[code]
    except KeyError as exc:
        raise AllocationError(f"{kind} source {field} code is not declared") from exc


def _output_rows(
    *,
    countries: Sequence[str],
    source_codes: Mapping[str, str],
    production: Mapping[tuple[str, str], Decimal],
    trade: Mapping[tuple[str, str, str], Decimal],
) -> tuple[tuple[dict[str, str], ...], tuple[dict[str, str], ...]]:
    mapped_countries = tuple(country for country in countries if country in set(source_codes.values()))
    production_rows: list[dict[str, str]] = []
    for country in mapped_countries:
        total = sum(
            (production.get((country, oil), Decimal(0)) for oil in PUBLIC_OIL_TYPES),
            Decimal(0),
        )
        if total <= 0:
            raise AllocationError("production source coverage must have a positive total")
        for parent_sector in PUBLIC_PARENT_SECTORS:
            for oil_type in PUBLIC_OIL_TYPES:
                production_rows.append(
                    {
                        "country": country,
                        "parent_sector": parent_sector,
                        "oil_type": oil_type,
                        "value": _decimal_text(
                            production.get((country, oil_type), Decimal(0))
                        ),
                    }
                )

    trade_rows: list[dict[str, str]] = []
    for exporter in mapped_countries:
        for importer in mapped_countries:
            if exporter == importer:
                continue
            total = sum(
                (
                    trade.get((exporter, importer, oil), Decimal(0))
                    for oil in PUBLIC_OIL_TYPES
                ),
                Decimal(0),
            )
            if total <= 0:
                raise AllocationError("trade source coverage must have a positive total")
            for parent_sector in PUBLIC_PARENT_SECTORS:
                for oil_type in PUBLIC_OIL_TYPES:
                    trade_rows.append(
                        {
                            "exporter": exporter,
                            "importer": importer,
                            "parent_sector": parent_sector,
                            "oil_type": oil_type,
                            "value": _decimal_text(
                                trade.get((exporter, importer, oil_type), Decimal(0))
                            ),
                        }
                    )
    return tuple(trade_rows), tuple(production_rows)


def import_allocation_rows(
    trade_rows: Iterable[Mapping[str, Any]],
    production_rows: Iterable[Mapping[str, Any]],
    country_entries: Sequence[Mapping[str, Any]],
    item_entries: Sequence[Mapping[str, Any]],
    *,
    countries: Sequence[str] | None = None,
) -> ImportedAllocationRows:
    """Return normalized rows from a declared 2022 FAOSTAT source extract.

    Crop-production observations define domestic five-oil shares, and detailed
    trade observations define bilateral five-oil shares.  Each source share is
    written for both published target parent sectors; this is the public
    domestic/bilateral allocation policy declared by the release scope.
    """

    selected_countries, source_codes = _selection_order(country_entries, countries)
    production_items, _production_excluded = _item_index(
        item_entries, namespace="faostat-production"
    )
    trade_items, _trade_excluded = _item_index(item_entries, namespace="faostat-trade")

    try:
        production_iterator = iter(production_rows)
        trade_iterator = iter(trade_rows)
    except TypeError as exc:
        raise AllocationError("source rows must be iterable") from exc

    production_values: dict[tuple[str, str], Decimal] = {}
    production_items_seen: dict[str, set[str]] = {}
    production_seen_keys: set[tuple[str, str]] = set()
    production_flags: Counter[str] = Counter()
    for raw_row in production_iterator:
        row = _canonical_row(
            raw_row,
            kind="production",
            aliases=_PRODUCTION_HEADER_ALIASES,
            optional_headers=_PRODUCTION_OPTIONAL_HEADERS,
        )
        area_code = _code(row["area_code"], field="production area code")
        item_code = _code(row["item_code"], field="production item code")
        country = source_codes.get(area_code)
        if country is None or item_code not in production_items:
            continue
        if not _is_selected_contract(row, element=_PRODUCTION_ELEMENT):
            continue
        oil_type, factor = production_items[item_code]
        source_key = (country, item_code)
        if source_key in production_seen_keys:
            raise AllocationError("production source contains a duplicate selected observation")
        production_seen_keys.add(source_key)
        production_items_seen.setdefault(country, set()).add(item_code)
        production_values[(country, oil_type)] = production_values.get(
            (country, oil_type), Decimal(0)
        ) + (_decimal(row["value"], field="production value") * factor)
        if row["flag"]:
            production_flags[row["flag"]] += 1

    trade_values: dict[tuple[str, str, str], Decimal] = {}
    trade_items_seen: dict[tuple[str, str], set[str]] = {}
    trade_seen_keys: set[tuple[str, str, str]] = set()
    trade_flags: Counter[str] = Counter()
    for raw_row in trade_iterator:
        row = _canonical_row(
            raw_row,
            kind="trade",
            aliases=_TRADE_HEADER_ALIASES,
            optional_headers=_TRADE_OPTIONAL_HEADERS,
        )
        reporter_code = _code(row["reporter_code"], field="trade reporter code")
        partner_code = _code(row["partner_code"], field="trade partner code")
        item_code = _code(row["item_code"], field="trade item code")
        exporter = source_codes.get(reporter_code)
        importer = source_codes.get(partner_code)
        if exporter is None or importer is None or item_code not in trade_items:
            continue
        if not _is_selected_contract(row, element=_TRADE_ELEMENT):
            continue
        if exporter == importer:
            raise AllocationError("trade source must not contain a diagonal observation")
        oil_type, factor = trade_items[item_code]
        source_key = (exporter, importer, item_code)
        if source_key in trade_seen_keys:
            raise AllocationError("trade source contains a duplicate selected observation")
        trade_seen_keys.add(source_key)
        trade_items_seen.setdefault((exporter, importer), set()).add(item_code)
        trade_values[(exporter, importer, oil_type)] = trade_values.get(
            (exporter, importer, oil_type), Decimal(0)
        ) + (_decimal(row["value"], field="trade value") * factor)
        if row["flag"]:
            trade_flags[row["flag"]] += 1

    mapped_countries = tuple(
        country for country in selected_countries if country in set(source_codes.values())
    )
    generated_zero_rows = 0
    for country in mapped_countries:
        generated_zero_rows += len(set(production_items) - production_items_seen.get(country, set()))
    for exporter in mapped_countries:
        for importer in mapped_countries:
            if exporter != importer:
                generated_zero_rows += len(
                    set(trade_items)
                    - trade_items_seen.get((exporter, importer), set())
                )

    normalized_trade, normalized_production = _output_rows(
        countries=selected_countries,
        source_codes=source_codes,
        production=production_values,
        trade=trade_values,
    )
    audit: dict[str, Any] = {
        "schema": "allocation-import-audit-1",
        "year": int(_YEAR),
        "countries": list(selected_countries),
        "production_source_rows": len(production_seen_keys),
        "trade_source_rows": len(trade_seen_keys),
        "production_rows": len(normalized_production),
        "trade_rows": len(normalized_trade),
        "generated_zero_rows": generated_zero_rows,
        "production_flags": dict(sorted(production_flags.items())),
        "trade_flags": dict(sorted(trade_flags.items())),
    }
    return ImportedAllocationRows(
        trade_rows=normalized_trade,
        production_rows=normalized_production,
        audit=audit,
    )


__all__ = [
    "AllocationImportArtifacts",
    "ImportedAllocationRows",
    "import_allocation_rows",
    "iter_allocation_source_rows",
    "read_allocation_source_rows",
    "source_file_identity",
    "write_imported_allocation",
]
