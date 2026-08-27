"""Preparation of normalized CSV-like allocation records."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
import re
from typing import Any

import numpy as np

from .errors import AllocationError, SourceInputError
from .source_metadata import _reject_local_or_path_like
from .transform import PUBLIC_OIL_TYPES
from .weights import VegetableOilWeights, validate_weights


# These are the public scope identifiers.  They are kept separate from the
# implementation field names ``oilseed`` and ``vegetable_oil`` used by
# VegetableOilWeights.
PUBLIC_PARENT_SECTORS: tuple[str, ...] = (
    "cultivation-oil-seeds",
    "processing-vegetable-oils-fats",
)
PUBLIC_PARENT_LABELS: dict[str, str] = {
    "cultivation-oil-seeds": "Cultivation of oil seeds",
    "processing-vegetable-oils-fats": "Processing vegetable oils and fats",
}

_TRADE_FIELDS = frozenset(
    {"exporter", "importer", "parent_sector", "oil_type", "value"}
)
_PRODUCTION_FIELDS = frozenset({"country", "parent_sector", "oil_type", "value"})
_OIL_INDEX = {oil_type: index for index, oil_type in enumerate(PUBLIC_OIL_TYPES)}
_PARENT_INDEX = {
    parent_sector: index for index, parent_sector in enumerate(PUBLIC_PARENT_SECTORS)
}
_CANONICAL_NUMERIC = re.compile(
    r"^(?:0|\+?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)$"
)
UNAVAILABLE_COUNTRY_NAMES: tuple[str, ...] = ("Former USSR", "Netherlands Antilles")
_UNAVAILABLE_COUNTRY_NAMES = frozenset(UNAVAILABLE_COUNTRY_NAMES)


def _country_tuple(countries: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(countries, tuple):
        raise AllocationError("countries must be a non-empty tuple of identifiers")
    result = countries
    if not result:
        raise AllocationError("countries must not be empty")
    if any(
        not isinstance(country, str)
        or not country.strip()
        or country != country.strip()
        for country in result
    ):
        raise AllocationError("countries must contain nonblank string identifiers")
    if len(set(result)) != len(result):
        raise AllocationError("countries must not contain duplicate identifiers")
    return result


def _row_text(row: Mapping[str, Any], field: str, *, row_kind: str) -> str:
    value = row[field]
    if not isinstance(value, str) or not value.strip():
        raise AllocationError(f"{row_kind} {field} must be a nonblank string")
    return value.strip()


def validate_source_country_identifier(value: str, *, field: str = "country") -> str:
    """Reject a declared unavailable country at a source/allocation boundary."""

    if not isinstance(value, str) or not value.strip():
        raise AllocationError(f"{field} must be a nonblank country identifier")
    value = value.strip()
    if value in _UNAVAILABLE_COUNTRY_NAMES:
        raise AllocationError(f"{field} uses unavailable country identifier: {value}")
    return value


def _row_value(value: Any, *, row_kind: str) -> float:
    if not isinstance(value, str):
        raise AllocationError(f"{row_kind} value must be a finite non-negative number")
    if not _CANONICAL_NUMERIC.fullmatch(value):
        raise AllocationError(f"{row_kind} value must be a finite non-negative number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise AllocationError(
            f"{row_kind} value must be a finite non-negative number"
        ) from exc
    if not math.isfinite(number) or number < 0:
        raise AllocationError(f"{row_kind} value must be a finite non-negative number")
    return number


def _check_row_fields(row: Mapping[str, Any], expected: frozenset[str], *, row_kind: str) -> None:
    if not isinstance(row, Mapping):
        raise AllocationError(f"{row_kind} row must be a mapping")
    keys = set(row)
    missing = expected - keys
    if missing:
        name = sorted(missing)[0]
        raise AllocationError(f"{row_kind} row is missing field: {name}")
    unknown = keys - expected
    if unknown:
        name = sorted(unknown)[0]
        raise AllocationError(f"{row_kind} row has unsupported field: {name}")


def _validate_parent_and_oil(parent_sector: str, oil_type: str, *, row_kind: str) -> str:
    if parent_sector not in _PARENT_INDEX:
        raise AllocationError(f"{row_kind} row has unknown parent sector: {parent_sector}")
    if oil_type not in _OIL_INDEX:
        raise AllocationError(f"{row_kind} row has unknown oil type: {oil_type}")
    return parent_sector


def _normalize(values: np.ndarray, *, context: str) -> np.ndarray:
    total = float(values.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise AllocationError(f"{context} must have a positive total")
    return values / total


def prepare_weights(
    trade_rows: Iterable[Mapping[str, str]],
    production_rows: Iterable[Mapping[str, str]],
    *,
    countries: tuple[str, ...],
) -> VegetableOilWeights:
    """Build validated domestic and bilateral five-oil share arrays.

    Trade rows cover every ordered off-diagonal mapped-country pair, parent
    sector, and public oil type. Production rows cover every mapped country,
    parent sector, and public oil type. Declared unavailable country positions
    receive zero allocation shares. Missing mapped-country rows are errors; no
    default or uniform share is introduced for an uncovered key.
    """

    country_order = _country_tuple(countries)
    country_index = {country: index for index, country in enumerate(country_order)}
    mapped_country_order = tuple(
        country
        for country in country_order
        if country not in _UNAVAILABLE_COUNTRY_NAMES
    )
    unavailable_country_positions = frozenset(
        country_index[country]
        for country in country_order
        if country in _UNAVAILABLE_COUNTRY_NAMES
    )

    try:
        trade_iterator = iter(trade_rows)
        production_iterator = iter(production_rows)
    except TypeError as exc:
        raise AllocationError("allocation rows must be iterable") from exc

    trade_values: dict[tuple[str, str, str, str], float] = {}
    for raw_row in trade_iterator:
        _check_row_fields(raw_row, _TRADE_FIELDS, row_kind="trade")
        exporter = _row_text(raw_row, "exporter", row_kind="trade")
        importer = _row_text(raw_row, "importer", row_kind="trade")
        validate_source_country_identifier(exporter, field="trade exporter")
        validate_source_country_identifier(importer, field="trade importer")
        parent_sector = _row_text(raw_row, "parent_sector", row_kind="trade")
        oil_type = _row_text(raw_row, "oil_type", row_kind="trade")
        parent_sector = _validate_parent_and_oil(
            parent_sector, oil_type, row_kind="trade"
        )
        value = _row_value(raw_row["value"], row_kind="trade")
        if exporter not in country_index or importer not in country_index:
            raise AllocationError("trade row contains a country outside the declared country tuple")
        key = (exporter, importer, parent_sector, oil_type)
        if key in trade_values:
            raise AllocationError(f"duplicate trade allocation row: {key}")
        if exporter == importer and value > 0.0:
            raise AllocationError("trade diagonal rows must have zero value")
        trade_values[key] = value

    production_values: dict[tuple[str, str, str], float] = {}
    for raw_row in production_iterator:
        _check_row_fields(raw_row, _PRODUCTION_FIELDS, row_kind="production")
        country = _row_text(raw_row, "country", row_kind="production")
        validate_source_country_identifier(country, field="production country")
        parent_sector = _row_text(raw_row, "parent_sector", row_kind="production")
        oil_type = _row_text(raw_row, "oil_type", row_kind="production")
        parent_sector = _validate_parent_and_oil(
            parent_sector, oil_type, row_kind="production"
        )
        value = _row_value(raw_row["value"], row_kind="production")
        if country not in country_index:
            raise AllocationError(
                "production row contains a country outside the declared country tuple"
            )
        key = (country, parent_sector, oil_type)
        if key in production_values:
            raise AllocationError(f"duplicate production allocation row: {key}")
        production_values[key] = value

    expected_production = {
        (country, parent_sector, oil_type)
        for country in mapped_country_order
        for parent_sector in PUBLIC_PARENT_SECTORS
        for oil_type in PUBLIC_OIL_TYPES
    }
    missing_production = expected_production - set(production_values)
    if missing_production:
        raise AllocationError(
            "production coverage is incomplete; missing "
            f"{len(missing_production)} required row(s)"
        )

    expected_trade = {
        (exporter, importer, parent_sector, oil_type)
        for exporter in mapped_country_order
        for importer in mapped_country_order
        if exporter != importer
        for parent_sector in PUBLIC_PARENT_SECTORS
        for oil_type in PUBLIC_OIL_TYPES
    }
    observed_trade = {
        key for key, value in trade_values.items() if key[0] != key[1]
    }
    missing_trade = expected_trade - observed_trade
    if missing_trade:
        raise AllocationError(
            "trade coverage is incomplete; missing "
            f"{len(missing_trade)} required row(s)"
        )

    country_count = len(country_order)
    domestic_oilseed = np.zeros((country_count, len(PUBLIC_OIL_TYPES)), dtype=float)
    domestic_vegetable_oil = np.zeros_like(domestic_oilseed)
    bilateral_oilseed = np.zeros(
        (country_count, country_count, len(PUBLIC_OIL_TYPES)), dtype=float
    )
    bilateral_vegetable_oil = np.zeros_like(bilateral_oilseed)

    for country in mapped_country_order:
        country_position = country_index[country]
        for parent_sector, target in (
            ("cultivation-oil-seeds", domestic_oilseed),
            ("processing-vegetable-oils-fats", domestic_vegetable_oil),
        ):
            values = np.array(
                [production_values[(country, parent_sector, oil)] for oil in PUBLIC_OIL_TYPES],
                dtype=float,
            )
            target[country_position, :] = _normalize(
                values,
                context=f"production shares for {country}/{parent_sector}",
            )

    for exporter in mapped_country_order:
        for importer in mapped_country_order:
            if exporter == importer:
                continue
            exporter_position = country_index[exporter]
            importer_position = country_index[importer]
            for parent_sector, target in (
                ("cultivation-oil-seeds", bilateral_oilseed),
                ("processing-vegetable-oils-fats", bilateral_vegetable_oil),
            ):
                values = np.array(
                    [
                        trade_values[(exporter, importer, parent_sector, oil)]
                        for oil in PUBLIC_OIL_TYPES
                    ],
                    dtype=float,
                )
                target[exporter_position, importer_position, :] = _normalize(
                    values,
                    context=f"trade shares for {exporter}/{importer}/{parent_sector}",
                )

    weights = VegetableOilWeights(
        bilateral_oilseed=bilateral_oilseed,
        domestic_oilseed=domestic_oilseed,
        bilateral_vegetable_oil=bilateral_vegetable_oil,
        domestic_vegetable_oil=domestic_vegetable_oil,
    )
    validate_weights(
        weights,
        unavailable_country_indices=unavailable_country_positions,
    )
    return weights


_COUNTRY_REQUIRED_FIELDS = (
    "rex3_country_index",
    "rex3_country_name",
    "faostat_country_name",
    "faostat_area_code",
    "m49_code",
    "resolution_status",
    "resolution_note",
)
_COUNTRY_NULLABLE_FIELDS = {
    "faostat_country_name",
    "faostat_area_code",
    "m49_code",
    "resolution_note",
}
_COUNTRY_UNIQUE_FIELDS = {
    "rex3_country_index",
    "rex3_country_name",
    "faostat_area_code",
    "m49_code",
}
_COUNTRY_VALIDATION_FIELDS = {
    "row_count",
    "rex3_country_index_unique",
    "rex3_country_name_unique",
    "faostat_area_code_unique_non_null",
    "m49_code_unique_non_null",
    "resolution_status_consistent",
    "fail_closed_on_null_identifiers",
    "fully_mapped_row_count",
}
_ITEM_REQUIRED_FIELDS = {
    "source_namespace",
    "source_item_id",
    "source_code_system",
    "parent_sector",
    "parent_sector_label",
    "oil_type",
    "allocation_factor",
    "status",
}
_EXPECTED_EXCLUDED_ITEMS = {
    ("faostat-trade", "1276"),
    ("faostat-trade", "1277"),
}
_COUNTRY_ALLOWED_TOP_LEVEL_FIELDS = {
    "$schema",
    "map_version",
    "map_status",
    "coverage_status",
    "required_fields",
    "nullable_fields",
    "unique_fields",
    "entry_schema",
    "expected_row_count",
    "published_row_count",
    "fully_mapped_row_count",
    "unresolved_row_count",
    "faostat_name_count",
    "faostat_area_code_count",
    "m49_code_count",
    "entries",
    "validation",
    "coverage_gap",
}
_COUNTRY_ENTRY_SCHEMA_FIELDS = {"type", "additionalProperties", "required", "properties"}
_COUNTRY_ENTRY_SCHEMA_PROPERTY_FIELDS = {
    "type",
    "minimum",
    "minLength",
    "pattern",
    "enum",
}
_EXPECTED_COUNTRY_ENTRY_PROPERTIES = {
    "rex3_country_index": {"type": "integer", "minimum": 1},
    "rex3_country_name": {"type": "string", "minLength": 1},
    "faostat_country_name": {"type": ["string", "null"]},
    "faostat_area_code": {"type": ["integer", "null"], "minimum": 1},
    "m49_code": {"type": ["string", "null"], "pattern": "^[0-9]{3}$"},
    "resolution_status": {
        "type": "string",
        "enum": ["mapped", "unavailable"],
    },
    "resolution_note": {"type": ["string", "null"]},
}
_ITEM_ALLOWED_TOP_LEVEL_FIELDS = {
    "$schema",
    "map_version",
    "map_status",
    "coverage_status",
    "required_fields_for_included",
    "unique_fields",
    "expected_entry_count",
    "included_entry_count",
    "excluded_entry_count",
    "entry_validation",
    "allowed_parent_sectors",
    "allowed_oil_types",
    "entries",
    "notes",
}
_ITEM_ENTRY_VALIDATION_FIELDS = {
    "included_required_fields",
    "included_status",
    "excluded_status",
    "duplicate_rule",
    "category_rule",
    "coverage_rule",
}
_ITEM_INCLUDED_FIELDS = _ITEM_REQUIRED_FIELDS
_ITEM_EXCLUDED_FIELDS = _ITEM_REQUIRED_FIELDS | {"exclusion_reason"}
_EXPECTED_INCLUDED_ITEMS: dict[tuple[str, str], tuple[str, str, str, str, float]] = {
    ("faostat-production", "254"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "palm", 1.0),
    ("faostat-production", "236"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "soybean", 1.0),
    ("faostat-production", "267"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "sunflower", 1.0),
    ("faostat-production", "270"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "rapeseed", 1.0),
    ("faostat-production", "242"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "other", 1.0),
    ("faostat-production", "249"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "other", 1.0),
    ("faostat-production", "260"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "other", 1.0),
    ("faostat-production", "265"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "other", 1.0),
    ("faostat-production", "280"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "other", 1.0),
    ("faostat-production", "289"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "other", 1.0),
    ("faostat-production", "292"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "other", 1.0),
    ("faostat-production", "296"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "other", 1.0),
    ("faostat-production", "299"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "other", 1.0),
    ("faostat-production", "333"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "other", 1.0),
    ("faostat-production", "336"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "other", 1.0),
    ("faostat-production", "339"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "other", 1.0),
    ("faostat-production", "328"): ("FAOSTAT item code", "cultivation-oil-seeds", "Cultivation of oil seeds", "other", 0.63),
    ("faostat-trade", "257"): ("FAOSTAT item code", "processing-vegetable-oils-fats", "Processing vegetable oils and fats", "palm", 1.0),
    ("faostat-trade", "258"): ("FAOSTAT item code", "processing-vegetable-oils-fats", "Processing vegetable oils and fats", "palm", 1.0),
    ("faostat-trade", "237"): ("FAOSTAT item code", "processing-vegetable-oils-fats", "Processing vegetable oils and fats", "soybean", 1.0),
    ("faostat-trade", "238"): ("FAOSTAT item code", "processing-vegetable-oils-fats", "Processing vegetable oils and fats", "soybean", 1.0),
    ("faostat-trade", "268"): ("FAOSTAT item code", "processing-vegetable-oils-fats", "Processing vegetable oils and fats", "sunflower", 1.0),
    ("faostat-trade", "271"): ("FAOSTAT item code", "processing-vegetable-oils-fats", "Processing vegetable oils and fats", "rapeseed", 1.0),
    ("faostat-trade", "244"): ("FAOSTAT item code", "processing-vegetable-oils-fats", "Processing vegetable oils and fats", "other", 1.0),
    ("faostat-trade", "261"): ("FAOSTAT item code", "processing-vegetable-oils-fats", "Processing vegetable oils and fats", "other", 1.0),
    ("faostat-trade", "340"): ("FAOSTAT item code", "processing-vegetable-oils-fats", "Processing vegetable oils and fats", "other", 1.0),
    ("faostat-trade", "334"): ("FAOSTAT item code", "processing-vegetable-oils-fats", "Processing vegetable oils and fats", "other", 1.0),
    ("faostat-trade", "266"): ("FAOSTAT item code", "processing-vegetable-oils-fats", "Processing vegetable oils and fats", "other", 1.0),
    ("faostat-trade", "290"): ("FAOSTAT item code", "processing-vegetable-oils-fats", "Processing vegetable oils and fats", "other", 1.0),
    ("faostat-trade", "245"): ("FAOSTAT item code", "processing-vegetable-oils-fats", "Processing vegetable oils and fats", "other", 1.0),
    ("faostat-trade", "341"): ("FAOSTAT item code", "processing-vegetable-oils-fats", "Processing vegetable oils and fats", "other", 1.0),
}
_EXPECTED_EXCLUDED_ROWS: dict[tuple[str, str], tuple[str, str]] = {
    key: ("FAOSTAT item code", "No declared public oil type in this scope.")
    for key in _EXPECTED_EXCLUDED_ITEMS
}
_EXPECTED_UNAVAILABLE_COUNTRY_INDICES = {77, 103}


def _mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AllocationError(f"{name} must be a mapping")
    return value


def _nonblank_map_text(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise AllocationError(f"map field {field} must be a nonblank string")
    try:
        _reject_local_or_path_like(value, field=field)
    except SourceInputError as exc:
        raise AllocationError(f"map field {field} must be public and path-free") from exc
    return value


def _map_integer(value: Any, *, field: str, minimum: int = 0) -> int:
    if type(value) is not int:
        raise AllocationError(f"map field {field} must be an integer")
    result = int(value)
    if result < minimum:
        raise AllocationError(f"map field {field} is below its minimum")
    return result


def _map_sequence(value: Any, *, field: str) -> list[Any] | tuple[Any, ...]:
    if not isinstance(value, (list, tuple)):
        raise AllocationError(f"map field {field} must be a sequence")
    return value


def validate_country_concordance(country_map: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate the public country-concordance declaration and entries."""

    payload = _mapping(country_map, name="country concordance")
    if set(payload) != _COUNTRY_ALLOWED_TOP_LEVEL_FIELDS:
        raise AllocationError("country concordance contains unsupported fields")
    _nonblank_map_text(payload["$schema"], field="$schema")
    _nonblank_map_text(payload["map_version"], field="map_version")
    if payload.get("map_status") != "published-country-concordance":
        raise AllocationError("country concordance has an unsupported map status")
    if payload.get("coverage_status") != "incomplete-identifiers-declared":
        raise AllocationError("country concordance has an unsupported coverage status")
    required_fields = _map_sequence(payload.get("required_fields"), field="required_fields")
    if tuple(required_fields) != _COUNTRY_REQUIRED_FIELDS:
        raise AllocationError("country concordance required fields are inconsistent")
    nullable_fields = _map_sequence(payload.get("nullable_fields"), field="nullable_fields")
    if set(nullable_fields) != _COUNTRY_NULLABLE_FIELDS:
        raise AllocationError("country concordance nullable fields are inconsistent")
    unique_fields = _map_sequence(payload.get("unique_fields"), field="unique_fields")
    if set(unique_fields) != _COUNTRY_UNIQUE_FIELDS:
        raise AllocationError("country concordance unique fields are inconsistent")
    entry_schema = _mapping(payload.get("entry_schema"), name="country entry schema")
    if set(entry_schema) != _COUNTRY_ENTRY_SCHEMA_FIELDS:
        raise AllocationError("country entry schema contains unsupported fields")
    if entry_schema.get("type") != "object" or entry_schema.get("additionalProperties") is not False:
        raise AllocationError("country entry schema must be a closed object")
    entry_required = _map_sequence(
        entry_schema.get("required"), field="entry_schema.required"
    )
    if tuple(entry_required) != _COUNTRY_REQUIRED_FIELDS:
        raise AllocationError("country entry schema required fields are inconsistent")
    properties = _mapping(entry_schema.get("properties"), name="country entry properties")
    if set(properties) != set(_COUNTRY_REQUIRED_FIELDS):
        raise AllocationError("country entry properties are inconsistent")
    if dict(properties) != _EXPECTED_COUNTRY_ENTRY_PROPERTIES:
        raise AllocationError("country entry property schema is inconsistent")
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise AllocationError("country concordance entries must be a list")
    expected_count = _map_integer(
        payload.get("expected_row_count"), field="expected_row_count", minimum=1
    )
    published_count = _map_integer(
        payload.get("published_row_count"), field="published_row_count", minimum=0
    )
    fully_mapped_count = _map_integer(
        payload.get("fully_mapped_row_count"), field="fully_mapped_row_count", minimum=0
    )
    unresolved_count = _map_integer(
        payload.get("unresolved_row_count"), field="unresolved_row_count", minimum=0
    )
    faostat_name_count = _map_integer(
        payload.get("faostat_name_count"), field="faostat_name_count", minimum=0
    )
    faostat_area_count = _map_integer(
        payload.get("faostat_area_code_count"), field="faostat_area_code_count", minimum=0
    )
    m49_count = _map_integer(
        payload.get("m49_code_count"), field="m49_code_count", minimum=0
    )
    if expected_count != 189 or len(entries) != expected_count:
        raise AllocationError("country concordance row-count declaration is inconsistent")
    if published_count != len(entries):
        raise AllocationError("country concordance published-row count is inconsistent")
    _nonblank_map_text(payload["coverage_gap"], field="coverage_gap")

    seen: dict[str, set[Any]] = {field: set() for field in _COUNTRY_UNIQUE_FIELDS}
    computed_counts = {
        "faostat_country_name": 0,
        "faostat_area_code": 0,
        "m49_code": 0,
        "fully_mapped": 0,
        "unavailable": 0,
    }
    status_consistent = True
    for position, entry_value in enumerate(entries):
        entry = _mapping(entry_value, name=f"country entry {position}")
        if set(entry) != set(_COUNTRY_REQUIRED_FIELDS):
            raise AllocationError(f"country entry {position} fields are inconsistent")
        index = _map_integer(
            entry["rex3_country_index"],
            field=f"entries[{position}].rex3_country_index",
            minimum=1,
        )
        name = _nonblank_map_text(
            entry["rex3_country_name"],
            field=f"entries[{position}].rex3_country_name",
        )
        faostat_name = entry["faostat_country_name"]
        area_code = entry["faostat_area_code"]
        m49_code = entry["m49_code"]
        if faostat_name is not None:
            _nonblank_map_text(
                faostat_name,
                field=f"entries[{position}].faostat_country_name",
            )
            computed_counts["faostat_country_name"] += 1
        if area_code is not None:
            _map_integer(
                area_code,
                field=f"entries[{position}].faostat_area_code",
                minimum=1,
            )
            computed_counts["faostat_area_code"] += 1
        if (faostat_name is None) != (area_code is None):
            raise AllocationError(
                f"country entry {position} has inconsistent FAOSTAT null fields"
            )
        if m49_code is not None:
            code = _nonblank_map_text(
                m49_code,
                field=f"entries[{position}].m49_code",
            )
            if not re.fullmatch(r"[0-9]{3}", code):
                raise AllocationError(f"country entry {position} has malformed M49 code")
            computed_counts["m49_code"] += 1
        status = _nonblank_map_text(
            entry["resolution_status"],
            field=f"entries[{position}].resolution_status",
        )
        note = entry["resolution_note"]
        if note is not None:
            _nonblank_map_text(note, field=f"entries[{position}].resolution_note")
        all_external = faostat_name is not None and area_code is not None and m49_code is not None
        if status == "mapped":
            if not all_external or note is not None:
                status_consistent = False
        elif status == "unavailable":
            if all_external or note is None:
                status_consistent = False
            computed_counts["unavailable"] += 1
        else:
            status_consistent = False
        if all_external and status == "mapped":
            computed_counts["fully_mapped"] += 1
        for field, value in (
            ("rex3_country_index", index),
            ("rex3_country_name", name),
            ("faostat_area_code", area_code),
            ("m49_code", m49_code),
        ):
            if value is not None:
                if value in seen[field]:
                    raise AllocationError(f"duplicate country identifier in {field}")
                seen[field].add(value)
    if not status_consistent:
        raise AllocationError("country resolution statuses do not match nullable identifiers")
    if seen["rex3_country_index"] != set(range(1, expected_count + 1)):
        raise AllocationError("country indices must cover exactly 1 through 189")
    unavailable_indices = {
        entry["rex3_country_index"]
        for entry in entries
        if entry["resolution_status"] == "unavailable"
    }
    if unavailable_indices != _EXPECTED_UNAVAILABLE_COUNTRY_INDICES:
        raise AllocationError("country unavailable rows are inconsistent with the published concordance")

    if faostat_name_count != computed_counts["faostat_country_name"]:
        raise AllocationError("country FAOSTAT-name coverage count is inconsistent")
    if faostat_area_count != computed_counts["faostat_area_code"]:
        raise AllocationError("country FAOSTAT-area coverage count is inconsistent")
    if m49_count != computed_counts["m49_code"]:
        raise AllocationError("country M49 coverage count is inconsistent")
    if fully_mapped_count != computed_counts["fully_mapped"]:
        raise AllocationError("country fully-mapped count is inconsistent")
    if unresolved_count != computed_counts["unavailable"]:
        raise AllocationError("country unresolved count is inconsistent")

    validation = _mapping(payload.get("validation"), name="country validation")
    if set(validation) != _COUNTRY_VALIDATION_FIELDS:
        raise AllocationError("country validation declaration is inconsistent")
    expected_validation = {
        "row_count": len(entries) == expected_count,
        "rex3_country_index_unique": len(seen["rex3_country_index"]) == len(entries),
        "rex3_country_name_unique": len(seen["rex3_country_name"]) == len(entries),
        "faostat_area_code_unique_non_null": len(seen["faostat_area_code"]) == computed_counts["faostat_area_code"],
        "m49_code_unique_non_null": len(seen["m49_code"]) == computed_counts["m49_code"],
        "resolution_status_consistent": status_consistent,
        "fail_closed_on_null_identifiers": True,
        "fully_mapped_row_count": computed_counts["fully_mapped"],
    }
    if dict(validation) != expected_validation:
        raise AllocationError("country validation evidence is inconsistent")
    return country_map


def validate_item_map(item_map: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate the public item map, including explicit exclusions."""

    payload = _mapping(item_map, name="item map")
    if set(payload) != _ITEM_ALLOWED_TOP_LEVEL_FIELDS:
        raise AllocationError("item map contains unsupported fields")
    _nonblank_map_text(payload["$schema"], field="$schema")
    _nonblank_map_text(payload["map_version"], field="map_version")
    if payload.get("map_status") != "published-item-map":
        raise AllocationError("item map has an unsupported map status")
    if payload.get("coverage_status") != "declared-scope-only":
        raise AllocationError("item map has an unsupported coverage status")
    required_fields = _map_sequence(
        payload.get("required_fields_for_included"),
        field="required_fields_for_included",
    )
    required = set(required_fields)
    if required != {
        "source_namespace",
        "source_item_id",
        "parent_sector",
        "parent_sector_label",
        "oil_type",
    }:
        raise AllocationError("item map required fields are inconsistent")
    unique_fields = _map_sequence(payload.get("unique_fields"), field="unique_fields")
    if set(unique_fields) != {"source_namespace", "source_item_id"}:
        raise AllocationError("item map unique fields are inconsistent")
    expected_parents = [
        {"id": parent, "label": PUBLIC_PARENT_LABELS[parent]}
        for parent in PUBLIC_PARENT_SECTORS
    ]
    allowed_parents = _map_sequence(
        payload.get("allowed_parent_sectors"), field="allowed_parent_sectors"
    )
    if allowed_parents != expected_parents:
        raise AllocationError("item map parent declaration is inconsistent")
    allowed_oils = _map_sequence(payload.get("allowed_oil_types"), field="allowed_oil_types")
    if tuple(allowed_oils) != tuple(PUBLIC_OIL_TYPES):
        raise AllocationError("item map oil declaration is inconsistent")
    entry_validation = _mapping(payload.get("entry_validation"), name="item validation")
    if set(entry_validation) != _ITEM_ENTRY_VALIDATION_FIELDS:
        raise AllocationError("item validation declaration contains unsupported fields")
    included_required = entry_validation.get("included_required_fields")
    if not isinstance(included_required, list) or set(included_required) != _ITEM_REQUIRED_FIELDS:
        raise AllocationError("item included-required declaration is inconsistent")
    _nonblank_map_text(entry_validation["included_status"], field="included_status")
    _nonblank_map_text(entry_validation["excluded_status"], field="excluded_status")
    for field in ("duplicate_rule", "category_rule", "coverage_rule"):
        _nonblank_map_text(entry_validation[field], field=f"entry_validation.{field}")
    if entry_validation.get("included_status") != "included" or entry_validation.get("excluded_status") != "excluded":
        raise AllocationError("item map status declaration is inconsistent")
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise AllocationError("item map entries must be a list")
    expected_entry_count = _map_integer(
        payload.get("expected_entry_count"), field="expected_entry_count", minimum=1
    )
    included_entry_count = _map_integer(
        payload.get("included_entry_count"), field="included_entry_count", minimum=0
    )
    excluded_entry_count = _map_integer(
        payload.get("excluded_entry_count"), field="excluded_entry_count", minimum=0
    )
    if expected_entry_count != len(entries):
        raise AllocationError("item map entry count is inconsistent")
    included = [entry for entry in entries if isinstance(entry, Mapping) and entry.get("status") == "included"]
    excluded = [entry for entry in entries if isinstance(entry, Mapping) and entry.get("status") == "excluded"]
    if included_entry_count != len(included):
        raise AllocationError("item map included count is inconsistent")
    if excluded_entry_count != len(excluded):
        raise AllocationError("item map excluded count is inconsistent")
    if expected_entry_count != 33:
        raise AllocationError("item map expected entry count is inconsistent")
    if included_entry_count != 31 or excluded_entry_count != 2:
        raise AllocationError("item map included/excluded counts are inconsistent")
    notes = payload.get("notes")
    if not isinstance(notes, list) or any(
        not isinstance(note, str) for note in notes
    ):
        raise AllocationError("item map notes must be public text")
    for position, note in enumerate(notes):
        _nonblank_map_text(note, field=f"notes[{position}]")
    seen: set[tuple[str, str]] = set()
    included_identifiers: set[tuple[str, str]] = set()
    for position, entry_value in enumerate(entries):
        entry = _mapping(entry_value, name=f"item entry {position}")
        status = entry.get("status")
        expected_fields = _ITEM_EXCLUDED_FIELDS if status == "excluded" else _ITEM_INCLUDED_FIELDS
        if set(entry) != expected_fields:
            raise AllocationError(f"item entry {position} fields are inconsistent")
        namespace = _nonblank_map_text(
            entry["source_namespace"], field=f"entries[{position}].source_namespace"
        )
        item_id = _nonblank_map_text(
            entry["source_item_id"], field=f"entries[{position}].source_item_id"
        )
        identifier = (namespace, item_id)
        if identifier in seen:
            raise AllocationError("item map contains duplicate source identifiers")
        seen.add(identifier)
        status = entry["status"]
        if status == "included":
            identifier = (namespace, item_id)
            expected = _EXPECTED_INCLUDED_ITEMS.get(identifier)
            if expected is None:
                raise AllocationError("item map has an ungrounded included item")
            code_system = _nonblank_map_text(
                entry["source_code_system"], field=f"entries[{position}].source_code_system"
            )
            if code_system != expected[0]:
                raise AllocationError("item map source code system is inconsistent")
            parent = entry["parent_sector"]
            label = entry["parent_sector_label"]
            if parent != expected[1] or label != expected[2]:
                raise AllocationError("item map has an unknown parent sector")
            if entry["oil_type"] != expected[3]:
                raise AllocationError("item map has an unknown oil type")
            factor = entry["allocation_factor"]
            if type(factor) not in {int, float}:
                raise AllocationError("item map allocation factor must be numeric")
            if not math.isfinite(float(factor)) or float(factor) < 0:
                raise AllocationError("item map allocation factor must be finite and non-negative")
            if float(factor) != expected[4]:
                raise AllocationError("item map allocation factor is inconsistent")
            included_identifiers.add(identifier)
        elif status == "excluded":
            expected_excluded = _EXPECTED_EXCLUDED_ROWS.get(identifier)
            if expected_excluded is None:
                raise AllocationError("item map has an unexpected excluded item")
            if entry["source_code_system"] != expected_excluded[0]:
                raise AllocationError("excluded item source code system is inconsistent")
            if any(entry[field] is not None for field in ("parent_sector", "parent_sector_label", "oil_type", "allocation_factor")):
                raise AllocationError("excluded item has included-only fields")
            reason = _nonblank_map_text(
                entry["exclusion_reason"],
                field=f"entries[{position}].exclusion_reason",
            )
            if reason != expected_excluded[1]:
                raise AllocationError("excluded item reason is inconsistent")
        else:
            raise AllocationError("item map has an unsupported entry status")
    if included_identifiers != set(_EXPECTED_INCLUDED_ITEMS):
        raise AllocationError("item map declared inclusion set is incomplete")
    if {(
        entry["source_namespace"],
        entry["source_item_id"],
    ) for entry in excluded} != _EXPECTED_EXCLUDED_ITEMS:
        raise AllocationError("item map explicit exclusions are incomplete")
    return item_map


def validate_release_maps(
    country_map: Mapping[str, Any], item_map: Mapping[str, Any]
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Validate both release maps and return the original mappings."""

    validate_country_concordance(country_map)
    validate_item_map(item_map)
    return country_map, item_map


validate_country_map = validate_country_concordance


__all__ = [
    "PUBLIC_OIL_TYPES",
    "PUBLIC_PARENT_LABELS",
    "PUBLIC_PARENT_SECTORS",
    "prepare_weights",
    "UNAVAILABLE_COUNTRY_NAMES",
    "validate_source_country_identifier",
    "validate_country_concordance",
    "validate_country_map",
    "validate_item_map",
    "validate_release_maps",
]
