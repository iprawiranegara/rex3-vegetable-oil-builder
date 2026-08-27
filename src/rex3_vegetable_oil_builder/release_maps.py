"""Load, validate, and bind the public release maps.

The release maps are small public JSON declarations.  This module is the
single builder-side boundary for them: only the three canonical basenames are
read, validators own their public contracts, and the returned binding contains
digests and declarations but never a machine-local path.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
import hashlib
from importlib import resources
import json
import re
from pathlib import Path
from typing import Any

from .allocation_records import (
    PUBLIC_OIL_TYPES,
    PUBLIC_PARENT_LABELS,
    PUBLIC_PARENT_SECTORS,
    validate_country_concordance,
    validate_item_map,
)
from .errors import AllocationError


BINDING_SCHEMA_VERSION = "release-map-bindings-1"
CANONICAL_RELEASE_MAP_FILENAMES: tuple[str, ...] = (
    "country-concordance.json",
    "item-map.json",
    "vegetable-oil-scope.json",
)
EXPECTED_UNAVAILABLE_COUNTRY_INDICES: tuple[int, ...] = (77, 103)
EXPECTED_UNAVAILABLE_COUNTRY_NAMES: tuple[str, ...] = ("Former USSR", "Netherlands Antilles")

_EXPECTED_SCOPE_TEXT = {
    "scope_status": "published scope; source coverage is required before a production build",
    "coverage_policy": "Fail closed when any declared country, parent sector, or public oil type is missing.",
    "domestic_policy": "Production records define domestic five-oil shares for both published target parent sectors.",
    "bilateral_policy": "Off-diagonal trade records define exporter-to-importer five-oil shares for both published target parent sectors; bilateral diagonal shares are zero.",
    "fallback_policy": "No uniform or implicit fallback share is allowed by this source contract.",
}
_EXPECTED_SCOPE_SOURCE_NORMALIZATIONS = {
    "production": {
        "source": "FAOSTAT Crops and livestock products",
        "fields": ["area_code", "fao_item_code", "production_tonnes"],
        "conversion": "Map source item codes to a declared parent-sector ID and public oil type before producing normalized rows.",
    },
    "faostat_trade": {
        "source": "FAOSTAT Detailed Trade Matrix",
        "fields": ["reporter_code", "partner_code", "fao_item_code", "element_code", "unit", "value", "flag"],
        "conversion": "Keep source element, unit, value, and flag checks separate from normalized allocation rows.",
    },
}
_EXPECTED_SCOPE_MAP_REQUIREMENTS = {
    "country_concordance": "Every selected country needs a unique REX3 identifier and a unique identifier for each selected source namespace.",
    "item_map": "Every included source item needs one declared parent sector and one public oil type.",
    "status": "Published map files carry schema and coverage fields. The builder requires publisher identifiers before a production build.",
}

_SCOPE_FIELDS = {
    "release_version",
    "scope_status",
    "parent_sectors",
    "parent_sector_ids",
    "oil_types",
    "allocation_rows",
    "source_normalizations",
    "coverage_policy",
    "domestic_policy",
    "bilateral_policy",
    "fallback_policy",
    "map_requirements",
}
_SCOPE_PARENT_FIELDS = {"id", "label", "child_oil_order"}
_SCOPE_ALLOCATION_FIELDS = {"trade", "production"}
_SCOPE_SOURCE_FIELDS = {"production", "faostat_trade"}
_SCOPE_SOURCE_ENTRY_FIELDS = {"source", "fields", "conversion"}
_HOST_LIKE_TEXT = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*\.[A-Za-z]{2,63}$"
)


def _error(message: str) -> AllocationError:
    return AllocationError(message)


def _text(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise _error(f"scope field {field} must be a nonblank string")
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise _error(f"scope field {field} contains control characters")
    if (
        "/" in value
        or "\\" in value
        or ".." in value
        or "@" in value
        or value.startswith((".", "~"))
        or _HOST_LIKE_TEXT.fullmatch(value)
    ):
        raise _error(f"scope field {field} must be public path-free text")
    return value


def _exact_sequence(value: Any, expected: Sequence[Any], *, field: str) -> None:
    if not isinstance(value, list) or value != list(expected):
        raise _error(f"scope field {field} is inconsistent")


def _scope_mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise _error(f"scope field {field} must be an object")
    return value


def validate_vegetable_oil_scope(scope: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate the strict public vegetable-oil scope declaration."""

    payload = _scope_mapping(scope, field="vegetable-oil-scope")
    if set(payload) != _SCOPE_FIELDS:
        raise _error("vegetable-oil-scope contains unsupported or missing fields")
    release_version = _text(payload["release_version"], field="release_version")
    if release_version != "0.1.0":
        raise _error("vegetable-oil-scope release_version is unsupported")
    for field, expected in _EXPECTED_SCOPE_TEXT.items():
        if payload[field] != expected:
            raise _error(f"vegetable-oil-scope {field} does not match the published contract")
    parent_sectors = payload["parent_sectors"]
    if not isinstance(parent_sectors, list) or len(parent_sectors) != len(PUBLIC_PARENT_SECTORS):
        raise _error("vegetable-oil-scope parent_sectors are inconsistent")
    expected_parents = [
        {
            "id": parent,
            "label": PUBLIC_PARENT_LABELS[parent],
            "child_oil_order": list(PUBLIC_OIL_TYPES),
        }
        for parent in PUBLIC_PARENT_SECTORS
    ]
    for position, item in enumerate(parent_sectors):
        entry = _scope_mapping(item, field=f"parent_sectors[{position}]")
        if set(entry) != _SCOPE_PARENT_FIELDS or dict(entry) != expected_parents[position]:
            raise _error("vegetable-oil-scope parent sector order or labels are inconsistent")
    _exact_sequence(payload["parent_sector_ids"], PUBLIC_PARENT_SECTORS, field="parent_sector_ids")
    _exact_sequence(payload["oil_types"], PUBLIC_OIL_TYPES, field="oil_types")

    allocation_rows = _scope_mapping(payload["allocation_rows"], field="allocation_rows")
    if set(allocation_rows) != _SCOPE_ALLOCATION_FIELDS:
        raise _error("vegetable-oil-scope allocation rows are inconsistent")
    _exact_sequence(allocation_rows["trade"], ("exporter", "importer", "parent_sector", "oil_type", "value"), field="allocation_rows.trade")
    _exact_sequence(allocation_rows["production"], ("country", "parent_sector", "oil_type", "value"), field="allocation_rows.production")

    source_normalizations = _scope_mapping(payload["source_normalizations"], field="source_normalizations")
    if set(source_normalizations) != _SCOPE_SOURCE_FIELDS:
        raise _error("vegetable-oil-scope source normalizations are inconsistent")
    for source_name, source_value in source_normalizations.items():
        source_entry = _scope_mapping(source_value, field=f"source_normalizations.{source_name}")
        expected = _EXPECTED_SCOPE_SOURCE_NORMALIZATIONS[source_name]
        expected_keys = set(expected)
        if set(source_entry) != expected_keys:
            raise _error(f"vegetable-oil-scope source normalization {source_name} is inconsistent")
        if dict(source_entry) != expected:
            raise _error(f"vegetable-oil-scope source normalization {source_name} does not match the published contract")
    map_requirements = _scope_mapping(payload["map_requirements"], field="map_requirements")
    if set(map_requirements) != {"country_concordance", "item_map", "status"}:
        raise _error("vegetable-oil-scope map requirements are inconsistent")
    if dict(map_requirements) != _EXPECTED_SCOPE_MAP_REQUIREMENTS:
        raise _error("vegetable-oil-scope map requirements do not match the published contract")
    return scope


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def country_order_sha256(country_order: Sequence[str]) -> str:
    """Return an order-sensitive digest for the public REX3 country order."""

    if isinstance(country_order, (str, bytes)) or not isinstance(country_order, Sequence):
        raise _error("country_order must be an ordered sequence")
    order = list(country_order)
    if not order or any(not isinstance(country, str) or not country.strip() or country != country.strip() for country in order):
        raise _error("country_order must contain nonblank public identifiers")
    if len(set(order)) != len(order):
        raise _error("country_order must not contain duplicate identifiers")
    encoded = json.dumps(order, sort_keys=False, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return _sha256_bytes(encoded)


def _validate_binding_shape(value: Mapping[str, Any]) -> dict[str, Any]:
    payload = _scope_mapping(value, field="release_map_bindings")
    expected_fields = {"schema", "release_version", "country_order_sha256", "country_unavailable_indices", "artifacts", "validation"}
    if set(payload) != expected_fields:
        raise _error("release_map_bindings fields are incomplete or unsupported")
    if payload["schema"] != BINDING_SCHEMA_VERSION:
        raise _error("release_map_bindings schema is unsupported")
    release_version = _text(payload["release_version"], field="release_map_bindings.release_version")
    order_digest = payload["country_order_sha256"]
    if not isinstance(order_digest, str) or len(order_digest) != 64:
        raise _error("release_map_bindings country-order digest is malformed")
    try:
        int(order_digest, 16)
    except ValueError as exc:
        raise _error("release_map_bindings country-order digest is malformed") from exc
    unavailable = payload["country_unavailable_indices"]
    if unavailable != list(EXPECTED_UNAVAILABLE_COUNTRY_INDICES):
        raise _error("release_map_bindings unavailable-country declaration is inconsistent")
    artifacts = _scope_mapping(payload["artifacts"], field="release_map_bindings.artifacts")
    if set(artifacts) != set(CANONICAL_RELEASE_MAP_FILENAMES):
        raise _error("release_map_bindings artifacts are incomplete or unsupported")
    checked_artifacts: dict[str, dict[str, Any]] = {}
    validators = {
        "country-concordance.json": "validate_country_concordance",
        "item-map.json": "validate_item_map",
        "vegetable-oil-scope.json": "validate_vegetable_oil_scope",
    }
    for filename in CANONICAL_RELEASE_MAP_FILENAMES:
        artifact = _scope_mapping(artifacts[filename], field=f"release_map_bindings.artifacts.{filename}")
        if set(artifact) != {"sha256", "version", "status", "coverage", "validation"}:
            raise _error(f"release_map_bindings artifact {filename} is malformed")
        digest = artifact["sha256"]
        if not isinstance(digest, str) or len(digest) != 64:
            raise _error(f"release_map_bindings artifact {filename} digest is malformed")
        try:
            int(digest, 16)
        except ValueError as exc:
            raise _error(f"release_map_bindings artifact {filename} digest is malformed") from exc
        version = _text(artifact["version"], field=f"release_map_bindings.artifacts.{filename}.version")
        if version != release_version:
            raise _error(f"release_map_bindings artifact {filename} version differs from release")
        _text(artifact["status"], field=f"release_map_bindings.artifacts.{filename}.status")
        _text(artifact["coverage"], field=f"release_map_bindings.artifacts.{filename}.coverage")
        validation = _scope_mapping(artifact["validation"], field=f"release_map_bindings.artifacts.{filename}.validation")
        if set(validation) != {"status", "validator"} or validation["status"] != "passed" or validation["validator"] != validators[filename]:
            raise _error(f"release_map_bindings artifact {filename} validation evidence is invalid")
        checked_artifacts[filename] = {
            "sha256": digest.lower(),
            "version": version,
            "status": artifact["status"],
            "coverage": artifact["coverage"],
            "validation": {"status": "passed", "validator": validators[filename]},
        }
    validation = _scope_mapping(payload["validation"], field="release_map_bindings.validation")
    if set(validation) != {"status", "evidence"} or validation["status"] != "passed":
        raise _error("release_map_bindings validation evidence is invalid")
    evidence = _text(validation["evidence"], field="release_map_bindings.validation.evidence")
    return {
        "schema": BINDING_SCHEMA_VERSION,
        "release_version": release_version,
        "country_order_sha256": order_digest.lower(),
        "country_unavailable_indices": list(EXPECTED_UNAVAILABLE_COUNTRY_INDICES),
        "artifacts": checked_artifacts,
        "validation": {"status": "passed", "evidence": evidence},
    }


def validate_release_map_bindings(value: Mapping[str, Any], *, release_version: str | None = None, country_order: Sequence[str] | None = None) -> Mapping[str, Any]:
    """Validate a normalized map-binding value without reading any file."""

    normalized = _validate_binding_shape(value)
    if release_version is not None and normalized["release_version"] != release_version:
        raise _error("release_map_bindings release version does not match the build")
    if country_order is not None and normalized["country_order_sha256"] != country_order_sha256(country_order):
        raise _error("release_map_bindings country order does not match the build")
    return normalized


@contextmanager
def packaged_release_map_dir() -> Iterator[Path]:
    """Yield the canonical release maps packaged with this distribution."""

    try:
        resource = resources.files("rex3_vegetable_oil_builder").joinpath("release")
        with resources.as_file(resource) as directory:
            if not directory.is_dir():
                raise _error("packaged release maps are unavailable")
            yield directory
    except (FileNotFoundError, ModuleNotFoundError, OSError) as exc:
        raise _error("packaged release maps are unavailable") from exc


def load_release_map_bindings(
    release_dir: str | Path | None,
    *,
    release_version: str,
    country_order: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read and validate canonical maps from an override or this package."""

    if release_dir is None:
        with packaged_release_map_dir() as packaged_directory:
            return _load_release_map_bindings(
                packaged_directory,
                release_version=release_version,
                country_order=country_order,
            )
    return _load_release_map_bindings(
        release_dir,
        release_version=release_version,
        country_order=country_order,
    )


def _load_release_map_bindings(
    release_dir: str | Path,
    *,
    release_version: str,
    country_order: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read and validate only the canonical release maps from ``release_dir``."""

    try:
        directory = Path(release_dir)
    except (TypeError, ValueError) as exc:
        raise _error("release_dir is invalid") from exc
    if not directory.is_dir():
        raise _error("release_dir must be an existing directory")
    if not isinstance(release_version, str) or not release_version.strip() or release_version != release_version.strip():
        raise _error("release version is invalid")

    documents: dict[str, Mapping[str, Any]] = {}
    digests: dict[str, str] = {}
    for filename in CANONICAL_RELEASE_MAP_FILENAMES:
        path = directory / filename
        if not path.is_file():
            raise _error(f"release map is missing: {filename}")
        try:
            raw = path.read_bytes()
            document = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError) as exc:
            raise _error(f"release map is not valid JSON: {filename}") from exc
        if not isinstance(document, Mapping):
            raise _error(f"release map must be a JSON object: {filename}")
        documents[filename] = document
        digests[filename] = _sha256_bytes(raw)

    try:
        validate_country_concordance(documents["country-concordance.json"])
        validate_item_map(documents["item-map.json"])
        validate_vegetable_oil_scope(documents["vegetable-oil-scope.json"])
    except Exception as exc:
        if isinstance(exc, AllocationError):
            raise
        raise _error("release map validation failed") from exc

    country_map = documents["country-concordance.json"]
    item_map = documents["item-map.json"]
    scope = documents["vegetable-oil-scope.json"]
    map_version = country_map["map_version"]
    if map_version != release_version or item_map["map_version"] != release_version or scope["release_version"] != release_version:
        raise _error("release map versions do not match the requested release")
    map_country_order = tuple(entry["rex3_country_name"] for entry in country_map["entries"])
    selected_order = map_country_order if country_order is None else tuple(country_order)
    if selected_order != map_country_order:
        raise _error("country_order does not match the public country concordance order")
    unavailable = {
        entry["rex3_country_index"]
        for entry in country_map["entries"]
        if entry["resolution_status"] == "unavailable"
    }
    if unavailable != set(EXPECTED_UNAVAILABLE_COUNTRY_INDICES):
        raise _error("country concordance unavailable coverage is not the declared gap")
    unavailable_names = tuple(
        entry["rex3_country_name"]
        for entry in country_map["entries"]
        if entry["resolution_status"] == "unavailable"
    )
    if unavailable_names != EXPECTED_UNAVAILABLE_COUNTRY_NAMES:
        raise _error("country concordance unavailable identifiers are not the declared gap")

    binding = {
        "schema": BINDING_SCHEMA_VERSION,
        "release_version": release_version,
        "country_order_sha256": country_order_sha256(selected_order),
        "country_unavailable_indices": list(EXPECTED_UNAVAILABLE_COUNTRY_INDICES),
        "artifacts": {
            "country-concordance.json": {
                "sha256": digests["country-concordance.json"],
                "version": country_map["map_version"],
                "status": country_map["map_status"],
                "coverage": country_map["coverage_status"],
                "validation": {"status": "passed", "validator": "validate_country_concordance"},
            },
            "item-map.json": {
                "sha256": digests["item-map.json"],
                "version": item_map["map_version"],
                "status": item_map["map_status"],
                "coverage": item_map["coverage_status"],
                "validation": {"status": "passed", "validator": "validate_item_map"},
            },
            "vegetable-oil-scope.json": {
                "sha256": digests["vegetable-oil-scope.json"],
                "version": scope["release_version"],
                "status": scope["scope_status"],
                "coverage": scope["coverage_policy"],
                "validation": {"status": "passed", "validator": "validate_vegetable_oil_scope"},
            },
        },
        "validation": {"status": "passed", "evidence": "all required release maps validated"},
    }
    return _validate_binding_shape(binding)


def release_map_bindings_match(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Return whether two normalized bindings are exactly equivalent."""

    try:
        return _validate_binding_shape(left) == _validate_binding_shape(right)
    except Exception:
        return False


__all__ = [
    "BINDING_SCHEMA_VERSION",
    "CANONICAL_RELEASE_MAP_FILENAMES",
    "EXPECTED_UNAVAILABLE_COUNTRY_INDICES",
    "EXPECTED_UNAVAILABLE_COUNTRY_NAMES",
    "country_order_sha256",
    "load_release_map_bindings",
    "packaged_release_map_dir",
    "release_map_bindings_match",
    "validate_release_map_bindings",
    "validate_vegetable_oil_scope",
]
