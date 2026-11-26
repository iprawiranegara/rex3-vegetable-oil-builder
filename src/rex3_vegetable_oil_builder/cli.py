"""The public ``rex3-vegetable-oil`` command."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterable, Mapping, Sequence
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import h5py
import numpy as np

from .allocation_records import UNAVAILABLE_COUNTRY_NAMES, prepare_weights
from .allocation_import import (
    import_allocation_rows,
    iter_allocation_source_rows,
    source_file_identity,
    write_imported_allocation,
)
from .base_h5 import inspect_base_h5, read_base_h5, write_base_h5
from .base_build import (
    PRODUCTION_BASE_DIMENSION,
    PRODUCTION_COUNTRY_COUNT,
    PRODUCTION_FINAL_DEMAND_COUNT,
    PRODUCTION_PARENT_SECTOR_COUNT,
    PRODUCTION_STRESSOR_COUNT,
    _validate_production_axes,
    build_base_from_config,
)
from .errors import BuilderError
from .inversion import managed_cupy_inverse_provider, numpy_inverse_provider
from .layout import ExpansionLayout
from .receipt import (
    AllocationBundle,
    CheckResult,
    derive_output_identity,
    finalize_output_identity,
    read_allocation_bundle,
    read_rebuild_receipt,
    sanitize_receipt_text,
    validate_receipt_source_identity,
    validate_rebuild_receipt,
    write_allocation_bundle,
    write_rebuild_receipt,
)
from .release_maps import (
    load_release_map_bindings,
    packaged_release_map_dir,
    release_map_bindings_match,
)
from .schema import AxisSpec, BaseMatrices, REQUIRED_GROUPS
from .source_metadata import (
    PublicSourceRecord,
    SourceIdentity,
    source_identity_to_dict,
    validate_source_identity,
)
from .streamed_base_build import (
    build_streamed_base_from_config,
    staged_options_from_config,
)
from .streamed_transform import (
    StreamedTransformOptions,
    transform_vegetable_oil_streamed,
)
from .streamed_validation import (
    StreamedValidationOptions,
    validate_streamed_build,
)
from .transform import transform_vegetable_oil
from .validation import ValidationCheck, ValidationReport, validate_transform


DEFAULT_RELEASE_VERSION = "0.1.0"
DEFAULT_YEAR = 2022
PRODUCTION_EXPANDED_SECTOR_COUNT = 171
PRODUCTION_DIMENSION = PRODUCTION_COUNTRY_COUNT * PRODUCTION_EXPANDED_SECTOR_COUNT
_BUILD_CONFIG_FIELDS = frozenset(
    {
        "profile",
        "release_version",
        "year",
        "backend",
        "output_floor",
        "tolerance",
        "base_h5",
        "bundle",
        "output_dir",
        "layout",
        "final_demand_country",
        "source_identities",
        "country_order",
        "staged_hdf5",
    }
)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("allocation CSV is missing a header")
        return [dict(row) for row in reader]


def _parse_countries(value: str | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    countries = tuple(part.strip() for part in value.split(","))
    if not countries or any(not country for country in countries):
        raise ValueError("countries must be a comma-separated ordered list")
    if len(set(countries)) != len(countries):
        raise ValueError("countries must not contain duplicates")
    return countries


def _safe_json_load(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read configuration JSON: {path.name}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("configuration JSON must be an object")
    return value


def _coerce_identity(value: Mapping[str, Any]) -> SourceIdentity:
    payload = dict(value)
    required_source = {
        "source_id",
        "publisher",
        "acquisition_url",
        "expected_format",
        "attribution",
        "reuse_condition",
    }
    required_identity = required_source | {"version", "retrieved_at", "sha256"}
    if set(payload) != required_identity:
        raise ValueError("source identity must use exactly the flattened public fields")
    source_payload = {key: payload[key] for key in required_source}
    identity = SourceIdentity(
        source=PublicSourceRecord(**source_payload),
        version=payload["version"],
        retrieved_at=payload["retrieved_at"],
        sha256=payload["sha256"],
    )
    return validate_receipt_source_identity(identity)


def _source_identities(config: Mapping[str, Any]) -> tuple[SourceIdentity, ...]:
    aliases = {key for key in ("source_records", "sources") if key in config}
    if aliases:
        raise ValueError("source identities must use the canonical source_identities field")
    if "source_identities" not in config:
        raise ValueError("configuration must declare source_identities")
    values = config["source_identities"]
    if not isinstance(values, list):
        raise ValueError("source_identities must be an array")
    identities = tuple(_coerce_identity(value) for value in values)
    if len({identity.source.source_id for identity in identities}) != len(identities):
        raise ValueError("source_identities must have unique source IDs")
    return identities


def _layout(config: Mapping[str, Any]) -> ExpansionLayout:
    value = config.get("layout", config.get("expansion_layout"))
    if not isinstance(value, Mapping):
        raise ValueError("configuration must declare an expansion layout")
    required = {
        "country_count",
        "parent_sector_count",
        "expanded_sector_count",
        "parent_index",
        "oilseed_child_start",
        "vegetable_oil_child_start",
    }
    if set(value) != required:
        raise ValueError("layout declaration is incomplete or contains unsupported fields")
    return ExpansionLayout(**dict(value))


def _config_fingerprint(
    config: Mapping[str, Any],
    *,
    layout: ExpansionLayout,
    identities: Sequence[SourceIdentity],
    bundle_fingerprint: str,
    bundle_countries: Sequence[str],
    base_hdf5_sha256: str,
    base_release_version: str,
    release_map_bindings: Mapping[str, Any] | None = None,
) -> str:
    """Hash only the path-free, reproducibility-relevant configuration."""

    subset = {
        "release_version": str(config.get("release_version", DEFAULT_RELEASE_VERSION)),
        "year": int(config.get("year", DEFAULT_YEAR)),
        "backend": config.get("backend"),
        "output_floor": float(config.get("output_floor", 1e-3)),
        "tolerance": float(config.get("tolerance", 1e-7)),
        "profile": config.get("profile"),
        "final_demand_country": list(config.get("final_demand_country", [])),
        "layout": {
            "country_count": layout.country_count,
            "parent_sector_count": layout.parent_sector_count,
            "expanded_sector_count": layout.expanded_sector_count,
            "parent_index": list(layout.parent_index),
            "oilseed_child_start": layout.oilseed_child_start,
            "vegetable_oil_child_start": layout.vegetable_oil_child_start,
        },
        "source_identities": [source_identity_to_dict(identity) for identity in identities],
        "allocation_bundle": {
            "fingerprint": bundle_fingerprint,
            "countries": list(bundle_countries),
        },
        "base_hdf5_sha256": base_hdf5_sha256,
        "base_release_version": base_release_version,
    }
    if release_map_bindings is not None:
        subset["release_map_bindings"] = release_map_bindings
    return hashlib.sha256(
        json.dumps(subset, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _fixture_arrays(
    *,
    layout: ExpansionLayout,
    final_demand_count: int,
    stressor_count: int,
    countries: Sequence[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, AxisSpec]]:
    """Build a transform-consistent synthetic base for explicit test fixtures."""

    dimension = layout.old_dimension
    country_labels = tuple(countries) if countries is not None else tuple(
        f"country{country}" for country in range(layout.country_count)
    )
    if len(country_labels) != layout.country_count:
        raise ValueError("fixture country labels do not match layout")
    labels = tuple(
        f"{country}::sector{sector}"
        for country in country_labels
        for sector in range(layout.parent_sector_count)
    )
    final_labels = tuple(f"{country_labels[index % layout.country_count]}::final-demand-{index // layout.country_count}" for index in range(final_demand_count))
    stressor_labels = tuple(f"indicator-{index}" for index in range(stressor_count))
    axes = {
        "sector_country": AxisSpec("sector_country", labels),
        "final_demand": AxisSpec("final_demand", final_labels),
        "stressor": AxisSpec("stressor", stressor_labels),
        "x_columns": AxisSpec("x_columns", ("Total Output",)),
    }
    z = np.zeros((dimension, dimension), dtype=float)
    for index in range(dimension):
        z[index, index] = 0.04
        if index + 1 < dimension:
            z[index, index + 1] = 0.005
    y = np.full((dimension, final_demand_count), 0.5, dtype=float)
    x = (z.sum(axis=1) + y.sum(axis=1))[:, None]
    a = z / x.reshape(1, -1)
    b = z / x.reshape(-1, 1)
    l = np.linalg.inv(np.eye(dimension) - a)
    g = np.linalg.inv(np.eye(dimension) - b)
    f = np.full((stressor_count, dimension), 1.0, dtype=float)
    s = f / x.reshape(1, -1)
    q = np.full((stressor_count, dimension), 1.5, dtype=float)
    arrays = {"Z": z, "Y": y, "x": x, "A": a, "B": b, "L": l, "G": g, "F": f, "S": s, "Q": q}
    return arrays, axes


def _ensure_fixture_base(
    path: Path,
    *,
    layout: ExpansionLayout,
    final_demand_count: int,
    source_fingerprints: Mapping[str, str],
    release_version: str,
    year: int,
    countries: Sequence[str],
) -> None:
    arrays, axes = _fixture_arrays(layout=layout, final_demand_count=final_demand_count, stressor_count=1, countries=countries)
    write_base_h5(
        path,
        arrays=arrays,
        axes=axes,
        release_version=release_version,
        source_fingerprints=source_fingerprints,
        year=year,
    )
    with h5py.File(path, "r+") as handle:
        handle.attrs["profile"] = "test-fixture"


def _country_candidates(label: Any) -> tuple[str, ...]:
    """Extract possible country tokens from public axis label forms."""

    if isinstance(label, str) and "::" in label:
        return (label.split("::", 1)[0],)
    if isinstance(label, (tuple, list)) and len(label) == 2 and all(
        isinstance(item, str) for item in label
    ):
        return (label[0],)
    return ()


def _country_order_from_axis(
    axis: AxisSpec,
    *,
    country_count: int,
    parent_sector_count: int,
    configured: Sequence[str] | None = None,
) -> tuple[str, ...]:
    labels = tuple(axis.labels)
    expected_length = country_count * parent_sector_count
    if len(labels) != expected_length:
        raise ValueError("base sector-country axis length does not match layout")
    extracted: list[str] = []
    for start in range(0, expected_length, parent_sector_count):
        block = labels[start : start + parent_sector_count]
        candidates = tuple(_country_candidates(label) for label in block)
        if any(not values for values in candidates):
            extracted = []
            break
        block_candidates = set(candidates[0])
        for values in candidates[1:]:
            block_candidates.intersection_update(values)
        if len(block_candidates) != 1:
            extracted = []
            break
        extracted.append(next(iter(block_candidates)))
    if not extracted:
        raise ValueError("base sector-country axis does not expose a portable country order")
    if len(extracted) != country_count or len(set(extracted)) != country_count:
        raise ValueError("base sector-country axis has an invalid country order")
    result = tuple(extracted)
    if configured is not None and result != tuple(configured):
        raise ValueError("configured country_order does not match base HDF5 sector-country axis")
    return result


def _validation_report_payload(report: ValidationReport) -> dict[str, object]:
    checks = [_receipt_check(check).to_dict() for check in report.checks.values()]
    optional = [item for item in checks if item["required"] is False]
    required = [item for item in checks if item["required"] is True]
    return {
        "schema": "vegetable-oil-validation-report-1",
        "required_passed": bool(report.required_passed),
        "checks": required,
        "optional_checks": optional,
    }


def _diagnostic_text(value: Any, *, fallback: str) -> str:
    return sanitize_receipt_text(value, fallback=fallback)


def _receipt_check(check: ValidationCheck | CheckResult) -> CheckResult:
    if isinstance(check, CheckResult):
        return check
    return CheckResult(
        name=check.name,
        passed=check.passed,
        required=check.required,
        status=check.status,
        reason=_diagnostic_text(check.message or check.evidence, fallback="validation outcome"),
        message=_diagnostic_text(check.message, fallback="validation not run" if check.status == "not_run" else ""),
        evidence=_diagnostic_text(check.evidence, fallback="validation evidence"),
        observed=check.observed,
        expected=check.expected,
        tolerance=check.tolerance,
    )


def _write_portable_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _base_root_identity(path: Path) -> tuple[int, str, str]:
    """Read and validate the base HDF5 year/release/profile binding before transform."""

    try:
        with h5py.File(path, "r") as handle:
            raw_year = handle.attrs.get("year")
            if isinstance(raw_year, np.generic):
                raw_year = raw_year.item()
            if isinstance(raw_year, bool) or not isinstance(raw_year, int):
                raise ValueError("base HDF5 year is invalid")
            raw_release = handle.attrs.get("release_version")
            release = sanitize_receipt_text(raw_release, fallback="invalid-base-release")
            if not isinstance(raw_release, str):
                decoded_release = raw_release.decode("utf-8") if isinstance(raw_release, bytes) else raw_release
                if decoded_release != release:
                    raise ValueError("base HDF5 release identity is invalid")
            elif release != raw_release:
                raise ValueError("base HDF5 release identity is invalid")
            if not release:
                raise ValueError("base HDF5 release identity is missing")
            raw_profile = handle.attrs.get("profile")
            if isinstance(raw_profile, np.generic):
                raw_profile = raw_profile.item()
            if isinstance(raw_profile, bytes):
                raw_profile = raw_profile.decode("utf-8")
            if raw_profile not in {"production", "test-fixture"}:
                raise ValueError("base HDF5 profile is missing or invalid")
            return int(raw_year), release, raw_profile
    except (OSError, UnicodeError, TypeError, ValueError) as exc:
        raise ValueError("base HDF5 year/release identity is invalid") from exc


def _release_map_checks(
    release_map_bindings: Mapping[str, Any] | None,
) -> dict[str, ValidationCheck]:
    """Return the required portable checks for a bound production map set."""

    if release_map_bindings is None:
        return {}
    return {
        "release-map-country": ValidationCheck(
            name="release-map-country",
            passed=True,
            observed=release_map_bindings["artifacts"]["country-concordance.json"]["sha256"],
            expected="validated",
            message="country concordance validated",
            evidence="canonical country concordance validated",
        ),
        "release-map-item": ValidationCheck(
            name="release-map-item",
            passed=True,
            observed=release_map_bindings["artifacts"]["item-map.json"]["sha256"],
            expected="validated",
            message="item map validated",
            evidence="canonical item map validated",
        ),
        "release-map-scope": ValidationCheck(
            name="release-map-scope",
            passed=True,
            observed=release_map_bindings["artifacts"]["vegetable-oil-scope.json"]["sha256"],
            expected="validated",
            message="vegetable-oil scope validated",
            evidence="canonical vegetable-oil scope validated",
        ),
        "release-map-country-order": ValidationCheck(
            name="release-map-country-order",
            passed=True,
            observed=release_map_bindings["country_order_sha256"],
            expected="validated",
            message="country order matches concordance",
            evidence="country-order digest matches the canonical concordance order",
        ),
    }


def _base_source_fingerprints(path: Path) -> dict[str, str]:
    try:
        with h5py.File(path, "r") as handle:
            raw_sources = handle.attrs.get("source_fingerprints", "{}")
            if isinstance(raw_sources, bytes):
                raw_sources = raw_sources.decode("utf-8")
            sources = json.loads(str(raw_sources))
        if not isinstance(sources, dict):
            raise ValueError("base HDF5 source fingerprints are invalid")
        return {str(key): str(value).lower() for key, value in sources.items()}
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("base HDF5 source fingerprints are invalid") from exc


def _streamed_receipt_options(
    receipt: Mapping[str, Any],
    *,
    release_dir: Path | None,
) -> StreamedValidationOptions:
    """Reconstruct independent streamed-validation settings from its receipt."""

    all_checks = tuple(receipt.get("checks", ())) + tuple(receipt.get("optional_checks", ()))

    def check(name: str) -> Mapping[str, Any]:
        for value in all_checks:
            if isinstance(value, Mapping) and value.get("name") == name:
                return value
        raise ValueError(f"streamed rebuild receipt is missing {name} evidence")

    output_floor = check("streamed-output-floor").get("observed")
    tolerance = check("x_identity").get("tolerance")
    if (
        isinstance(output_floor, bool)
        or not isinstance(output_floor, (int, float))
        or not np.isfinite(output_floor)
        or output_floor <= 0
    ):
        raise ValueError("streamed rebuild receipt has an invalid output-floor setting")
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("streamed rebuild receipt has an invalid tolerance setting")
    return StreamedValidationOptions(
        output_floor=float(output_floor),
        tolerance=float(tolerance),
        release_dir=release_dir,
    )


def _build_streamed(
    config_path: Path,
    config: Mapping[str, Any],
    release_dir: Path | None,
) -> int:
    """Run the public disk-backed transform and write only portable outputs."""

    unknown = set(config) - _BUILD_CONFIG_FIELDS
    if unknown:
        raise ValueError(f"configuration contains unsupported fields: {sorted(unknown)}")
    profile = config.get("profile")
    if profile not in {"production", "test-fixture"}:
        raise ValueError("profile must be 'production' or explicit 'test-fixture'")
    raw_release_version = config.get("release_version", DEFAULT_RELEASE_VERSION)
    if not isinstance(raw_release_version, str):
        raise ValueError("release_version must be a public string")
    release_version = sanitize_receipt_text(raw_release_version, fallback="invalid-release-version")
    if release_version != raw_release_version:
        raise ValueError("release_version must be path-free public text")
    release_map_bindings: Mapping[str, Any] | None = None
    if profile == "production":
        release_map_bindings = load_release_map_bindings(
            release_dir,
            release_version=release_version,
        )
    year = config.get("year")
    if type(year) is not int or year != DEFAULT_YEAR:
        raise ValueError("build year must be 2022")
    if config.get("backend") != "hdf5-schur-cupy":
        raise ValueError("disk-backed build requires backend hdf5-schur-cupy")
    if "output_floor" not in config or "tolerance" not in config:
        raise ValueError("configuration must declare output_floor and tolerance")
    output_floor = config["output_floor"]
    tolerance = config["tolerance"]
    if isinstance(output_floor, bool) or not isinstance(output_floor, (int, float)) or not np.isfinite(output_floor) or output_floor <= 0:
        raise ValueError("output_floor must be finite and positive")
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    staged = staged_options_from_config(config, config_path=config_path)
    layout = _layout(config)
    if profile == "production":
        production_base_dimension = PRODUCTION_COUNTRY_COUNT * PRODUCTION_PARENT_SECTOR_COUNT
        if (
            layout.country_count != PRODUCTION_COUNTRY_COUNT
            or layout.parent_sector_count != PRODUCTION_PARENT_SECTOR_COUNT
            or layout.expanded_sector_count != PRODUCTION_EXPANDED_SECTOR_COUNT
            or layout.old_dimension != production_base_dimension
            or layout.new_dimension != PRODUCTION_DIMENSION
        ):
            raise ValueError("production profile requires the published 189x163-to-171 layout (N=32319)")
    identities = _source_identities(config)
    if profile == "production" and not identities:
        raise ValueError("production profile requires configured source identities")
    raw_final_demand_country = config.get("final_demand_country")
    if (
        not isinstance(raw_final_demand_country, list)
        or not raw_final_demand_country
        or any(type(index) is not int for index in raw_final_demand_country)
    ):
        raise ValueError("final_demand_country must be a nonempty JSON array of native integers")
    final_demand_country = tuple(raw_final_demand_country)
    if profile == "production" and len(final_demand_country) != PRODUCTION_FINAL_DEMAND_COUNT:
        raise ValueError("production profile requires 189 final-demand columns")
    if any(index < 0 or index >= layout.country_count for index in final_demand_country):
        raise ValueError("final_demand_country contains an invalid country index")
    if "base_hdf5" in config or "allocation_bundle" in config or "output_directory" in config:
        raise ValueError("configuration must use canonical base_h5, bundle, and output_dir fields")
    try:
        base_path = Path(config.get("base_h5", ""))
        bundle_path = Path(config.get("bundle", ""))
        output_dir = Path(config.get("output_dir", ""))
    except TypeError as exc:
        raise ValueError("base_h5, bundle, and output_dir are required local inputs") from exc
    if not str(config.get("base_h5", "")).strip() or not str(config.get("bundle", "")).strip() or not str(config.get("output_dir", "")).strip():
        raise ValueError("base_h5, bundle, and output_dir are required local inputs")
    source_fingerprints = {identity.source.source_id: identity.sha256.lower() for identity in identities}
    if not bundle_path.is_file():
        raise ValueError("allocation bundle does not exist")
    bundle = read_allocation_bundle(bundle_path)
    if len(bundle.countries) != layout.country_count:
        raise ValueError("allocation bundle country order does not match layout")
    configured_order = config.get("country_order")
    if "countries" in config:
        raise ValueError("configuration must use canonical country_order")
    if configured_order is not None:
        if not isinstance(configured_order, list) or not configured_order or any(
            not isinstance(country, str) or not country.strip() or country != country.strip()
            for country in configured_order
        ):
            raise ValueError("country_order must be an ordered array")
        configured_order = tuple(configured_order)
    if profile == "test-fixture" and not base_path.exists():
        _ensure_fixture_base(
            base_path,
            layout=layout,
            final_demand_count=len(final_demand_country),
            source_fingerprints=source_fingerprints,
            release_version=release_version,
            year=year,
            countries=bundle.countries,
        )
    if not base_path.is_file():
        raise ValueError("base HDF5 does not exist")
    base_year, base_release_version, base_profile = _base_root_identity(base_path)
    if base_year != year:
        raise ValueError("base HDF5 year does not match configuration year")
    if base_profile != profile:
        raise ValueError("base HDF5 profile does not match configuration profile")
    inspection = inspect_base_h5(base_path, rows_per_block=staged.rows_per_block)
    axes = inspection.axes
    if profile == "production":
        _validate_production_axes(
            axes,
            country_count=PRODUCTION_COUNTRY_COUNT,
            parent_sector_count=PRODUCTION_PARENT_SECTOR_COUNT,
            final_demand_count=PRODUCTION_FINAL_DEMAND_COUNT,
        )
    country_order = _country_order_from_axis(
        axes["sector_country"],
        country_count=layout.country_count,
        parent_sector_count=layout.parent_sector_count,
        configured=configured_order,
    )
    if country_order != bundle.countries:
        raise ValueError("allocation bundle country order does not match base HDF5 sector-country axis")
    if profile == "production":
        ordered_bindings = load_release_map_bindings(
            release_dir,
            release_version=release_version,
            country_order=country_order,
        )
        if not release_map_bindings_match(release_map_bindings, ordered_bindings):
            raise ValueError("release map country order binding is inconsistent")
        release_map_bindings = ordered_bindings
    unavailable_country_indices = (
        tuple(int(index) - 1 for index in release_map_bindings["country_unavailable_indices"])
        if release_map_bindings is not None
        else tuple(
            index
            for index, country in enumerate(bundle.countries)
            if country in UNAVAILABLE_COUNTRY_NAMES
        )
    )
    if _base_source_fingerprints(base_path) != source_fingerprints:
        raise ValueError("configured source identities do not match base HDF5 fingerprints")
    if tuple(inspection.shapes["Z"]) != (layout.old_dimension, layout.old_dimension):
        raise ValueError("base HDF5 dimensions do not match declared expansion layout")
    if len(axes["final_demand"].labels) != len(final_demand_country):
        raise ValueError("final_demand_country length does not match base HDF5")
    if tuple(inspection.shapes["Y"]) != (layout.old_dimension, len(final_demand_country)):
        raise ValueError("base HDF5 final-demand dimensions do not match declaration")
    stressor_count = len(axes["stressor"].labels)
    expected_stressor = PRODUCTION_STRESSOR_COUNT if profile == "production" else stressor_count
    if profile == "production" and stressor_count != PRODUCTION_STRESSOR_COUNT:
        raise ValueError("production profile requires 24 stressor rows")
    expected_stressor_shape = (expected_stressor, layout.old_dimension)
    if any(tuple(inspection.shapes[name]) != expected_stressor_shape for name in ("F", "S", "Q")):
        raise ValueError("base HDF5 stressor dimensions do not match declaration")
    if profile == "production" and tuple(inspection.shapes["Y"]) != (PRODUCTION_BASE_DIMENSION, PRODUCTION_FINAL_DEMAND_COUNT):
        raise ValueError("production profile final-demand shape is not (30807, 189) before vegetable-oil expansion")

    output_dir.mkdir(parents=True, exist_ok=True)
    h5_output = output_dir / "vegetable-oil.h5"
    receipt_path = output_dir / "vegetable-oil-rebuild-receipt.json"
    axis_path = output_dir / "axis-manifest.json"
    source_path = output_dir / "source-manifest.json"
    validation_path = output_dir / "validation-report.json"
    targets = (h5_output, receipt_path, axis_path, source_path, validation_path)
    if any(path.exists() for path in targets):
        raise ValueError("disk-backed build output files already exist")
    validation_options = StreamedValidationOptions(
        rows_per_block=staged.rows_per_block,
        inverse_residual_sample_count=staged.inverse_residual_sample_count,
        tolerance=float(tolerance),
        output_floor=float(output_floor),
        base_path=base_path,
        layout=layout,
        release_dir=release_dir,
    )
    try:
        streamed = transform_vegetable_oil_streamed(
            base_path,
            h5_output,
            layout,
            bundle.weights,
            StreamedTransformOptions(
                inverse=staged.inverse,
                final_demand_country=final_demand_country,
                rows_per_block=staged.rows_per_block,
                inverse_residual_sample_count=staged.inverse_residual_sample_count,
                output_floor=float(output_floor),
                tolerance=float(tolerance),
                profile=profile,
                release_version=release_version,
                source_fingerprints=source_fingerprints,
                release_map_bindings=release_map_bindings,
                unavailable_country_indices=unavailable_country_indices,
                year=year,
            ),
        )
        preliminary = validate_streamed_build(h5_output, options=validation_options)
        if not preliminary.required_passed:
            raise ValueError("required disk-backed transform validation checks did not pass")
        checks = dict(preliminary.checks)
        checks.pop("receipt_binding", None)
        checks["streamed-output-floor"] = ValidationCheck(
            name="streamed-output-floor",
            passed=True,
            observed=float(output_floor),
            expected=float(output_floor),
            message="streamed normalization output floor is recorded",
            evidence="independent streamed validator uses the recorded output floor",
            tolerance=0.0,
        )
        checks.update(_release_map_checks(release_map_bindings))
        receipt_payload = write_rebuild_receipt(
            receipt_path,
            release_version=release_version,
            command_name="build",
            configuration_fingerprint=_config_fingerprint(
                config,
                layout=layout,
                identities=identities,
                bundle_fingerprint=bundle.to_dict()["fingerprint"],
                bundle_countries=bundle.countries,
                base_hdf5_sha256=_sha256_file(base_path),
                base_release_version=base_release_version,
                release_map_bindings=release_map_bindings,
            ),
            source_records=identities,
            output=streamed.output_identity,
            checks=tuple(_receipt_check(check) for check in checks.values() if check.required),
            optional_checks=tuple(_receipt_check(check) for check in checks.values() if not check.required),
            backend_identity="hdf5-schur-cupy",
            profile=profile,
            software_identity="rex3-vegetable-oil-builder-0.1.0",
            fallbacks=(),
        )
        final_validation = validate_streamed_build(
            h5_output,
            receipt_payload,
            options=validation_options,
        )
        if not final_validation.required_passed:
            raise ValueError("written disk-backed rebuild receipt did not independently validate")
        _write_portable_json(
            axis_path,
            {
                "schema": "vegetable-oil-axis-manifest-1",
                "axis_lengths": streamed.output_identity.axis_lengths,
                "axis_hashes": streamed.output_identity.axis_hashes,
                "total_output_column": streamed.output_identity.total_output_column,
            },
        )
        _write_portable_json(
            source_path,
            {
                "schema": "vegetable-oil-source-manifest-1",
                "sources": [source_identity_to_dict(identity) for identity in identities],
            },
        )
        _write_portable_json(validation_path, _validation_report_payload(final_validation))
    except Exception:
        for path in targets:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return 0


def _build(config_path: Path, release_dir: Path | None = None) -> int:
    config = _safe_json_load(config_path)
    if config.get("backend") == "hdf5-schur-cupy":
        return _build_streamed(config_path, config, release_dir)
    unknown = set(config) - _BUILD_CONFIG_FIELDS
    if unknown:
        raise ValueError(f"configuration contains unsupported fields: {sorted(unknown)}")
    profile = config.get("profile")
    if profile not in {"production", "test-fixture"}:
        raise ValueError("profile must be 'production' or explicit 'test-fixture'")
    raw_release_version = config.get("release_version", DEFAULT_RELEASE_VERSION)
    if not isinstance(raw_release_version, str):
        raise ValueError("release_version must be a public string")
    release_version = sanitize_receipt_text(raw_release_version, fallback="invalid-release-version")
    if release_version != raw_release_version:
        raise ValueError("release_version must be path-free public text")
    release_map_bindings: Mapping[str, Any] | None = None
    if profile == "production":
        # Validate the canonical map bytes before opening or transforming any
        # matrix.  The country-order binding is completed after the base axis
        # is read and checked below.
        release_map_bindings = load_release_map_bindings(
            release_dir,
            release_version=release_version,
        )
    year = config.get("year")
    if type(year) is not int or year != DEFAULT_YEAR:
        raise ValueError("build year must be 2022")
    backend = config.get("backend")
    if backend not in {"numpy", "cupy-managed"}:
        raise ValueError("backend must explicitly be numpy or cupy-managed")
    if "output_floor" not in config or "tolerance" not in config:
        raise ValueError("configuration must declare output_floor and tolerance")
    output_floor = config["output_floor"]
    tolerance = config["tolerance"]
    if isinstance(output_floor, bool) or not isinstance(output_floor, (int, float)) or not np.isfinite(output_floor) or output_floor <= 0:
        raise ValueError("output_floor must be finite and positive")
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    layout = _layout(config)
    if profile == "production":
        production_base_dimension = PRODUCTION_COUNTRY_COUNT * PRODUCTION_PARENT_SECTOR_COUNT
        if (
            layout.country_count != PRODUCTION_COUNTRY_COUNT
            or layout.parent_sector_count != PRODUCTION_PARENT_SECTOR_COUNT
            or layout.expanded_sector_count != PRODUCTION_EXPANDED_SECTOR_COUNT
            or layout.old_dimension != production_base_dimension
            or layout.new_dimension != PRODUCTION_DIMENSION
        ):
            raise ValueError("production profile requires the published 189x163-to-171 layout (N=32319)")
        if layout.new_dimension == 32_319:
            raise ValueError(
                "the published production build requires backend hdf5-schur-cupy"
            )
    identities = _source_identities(config)
    if profile == "production" and not identities:
        raise ValueError("production profile requires configured source identities")
    raw_final_demand_country = config.get("final_demand_country")
    if (
        not isinstance(raw_final_demand_country, list)
        or not raw_final_demand_country
        or any(type(index) is not int for index in raw_final_demand_country)
    ):
        raise ValueError("final_demand_country must be a nonempty JSON array of native integers")
    final_demand_country = np.asarray(raw_final_demand_country, dtype=np.int64)
    if final_demand_country.ndim != 1 or len(final_demand_country) == 0:
        raise ValueError("final_demand_country must be a nonempty vector")
    if profile == "production" and len(final_demand_country) != PRODUCTION_FINAL_DEMAND_COUNT:
        raise ValueError("production profile requires 189 final-demand columns")
    if np.any(final_demand_country < 0) or np.any(final_demand_country >= layout.country_count):
        raise ValueError("final_demand_country contains an invalid country index")
    if "base_hdf5" in config or "allocation_bundle" in config or "output_directory" in config:
        raise ValueError("configuration must use canonical base_h5, bundle, and output_dir fields")
    try:
        base_path = Path(config.get("base_h5", ""))
        bundle_path = Path(config.get("bundle", ""))
        output_dir = Path(config.get("output_dir", ""))
    except TypeError as exc:
        raise ValueError("base_h5, bundle, and output_dir are required local inputs") from exc
    if not str(config.get("base_h5", "")).strip() or not str(config.get("bundle", "")).strip() or not str(config.get("output_dir", "")).strip():
        raise ValueError("base_h5, bundle, and output_dir are required local inputs")
    source_fingerprints = {identity.source.source_id: identity.sha256.lower() for identity in identities}
    if not bundle_path.is_file():
        raise ValueError("allocation bundle does not exist")
    bundle = read_allocation_bundle(bundle_path)
    if len(bundle.countries) != layout.country_count:
        raise ValueError("allocation bundle country order does not match layout")
    configured_order = config.get("country_order")
    if "countries" in config:
        raise ValueError("configuration must use canonical country_order")
    if configured_order is not None:
        if not isinstance(configured_order, list) or not configured_order or any(
            not isinstance(country, str) or not country.strip() or country != country.strip()
            for country in configured_order
        ):
            raise ValueError("country_order must be an ordered array")
        configured_order = tuple(configured_order)
    if profile == "test-fixture" and not base_path.exists():
        _ensure_fixture_base(
            base_path,
            layout=layout,
            final_demand_count=len(final_demand_country),
            source_fingerprints=source_fingerprints,
            release_version=release_version,
            year=year,
            countries=bundle.countries,
        )
    if not base_path.is_file():
        raise ValueError("base HDF5 does not exist")
    base_year, base_release_version, base_profile = _base_root_identity(base_path)
    if base_year != year:
        raise ValueError("base HDF5 year does not match configuration year")
    if base_profile != profile:
        raise ValueError("base HDF5 profile does not match configuration profile")
    matrices, axes = read_base_h5(base_path)
    if profile == "production":
        # Apply the base-build production boundary before country extraction
        # or any transformed labels are generated.  In particular, this
        # rejects structured members that are not exactly (country, sector)
        # and prevents Python-repr labels from reaching the public output.
        _validate_production_axes(
            axes,
            country_count=PRODUCTION_COUNTRY_COUNT,
            parent_sector_count=PRODUCTION_PARENT_SECTOR_COUNT,
            final_demand_count=PRODUCTION_FINAL_DEMAND_COUNT,
        )
    country_order = _country_order_from_axis(
        axes["sector_country"],
        country_count=layout.country_count,
        parent_sector_count=layout.parent_sector_count,
        configured=configured_order,
    )
    if country_order != bundle.countries:
        raise ValueError("allocation bundle country order does not match base HDF5 sector-country axis")
    if profile == "production":
        ordered_bindings = load_release_map_bindings(
            release_dir,
            release_version=release_version,
            country_order=country_order,
        )
        if not release_map_bindings_match(release_map_bindings, ordered_bindings):
            raise ValueError("release map country order binding is inconsistent")
        release_map_bindings = ordered_bindings
    if release_map_bindings is not None:
        # Public country identifiers in the concordance are one-based REX3
        # indices; transform arrays use zero-based country positions.
        unavailable_country_indices = tuple(
            int(index) - 1
            for index in release_map_bindings["country_unavailable_indices"]
        )
    else:
        # Fixture bundles may retain the declared gap labels even without a
        # release directory.  Preserve their explicit zero rows end-to-end.
        unavailable_country_indices = tuple(
            index
            for index, country in enumerate(bundle.countries)
            if country in UNAVAILABLE_COUNTRY_NAMES
        )
    try:
        with h5py.File(base_path, "r") as handle:
            raw_sources = handle.attrs.get("source_fingerprints", "{}")
            if isinstance(raw_sources, bytes):
                raw_sources = raw_sources.decode("utf-8")
            base_sources = json.loads(str(raw_sources))
        if not isinstance(base_sources, dict):
            raise ValueError("base HDF5 source fingerprints are invalid")
        base_sources = {str(key): str(value).lower() for key, value in base_sources.items()}
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("base HDF5 source fingerprints are invalid") from exc
    if base_sources != source_fingerprints:
        raise ValueError("configured source identities do not match base HDF5 fingerprints")
    if matrices.arrays["Z"].shape != (layout.old_dimension, layout.old_dimension):
        raise ValueError("base HDF5 dimensions do not match declared expansion layout")
    if len(axes["final_demand"].labels) != len(final_demand_country):
        raise ValueError("final_demand_country length does not match base HDF5")
    expected_final_shape = (layout.old_dimension, len(final_demand_country))
    if matrices.arrays["Y"].shape != expected_final_shape:
        raise ValueError("base HDF5 final-demand dimensions do not match declaration")
    stressor_count = len(axes["stressor"].labels)
    expected_stressor = PRODUCTION_STRESSOR_COUNT if profile == "production" else stressor_count
    if profile == "production" and stressor_count != PRODUCTION_STRESSOR_COUNT:
        raise ValueError("production profile requires 24 stressor rows")
    expected_stressor_shape = (expected_stressor, layout.old_dimension)
    for name in ("F", "S", "Q"):
        if matrices.arrays[name].shape != expected_stressor_shape:
            raise ValueError(f"base HDF5 {name} dimensions do not match stressor declaration")
    if profile == "production":
        production_base_dimension = PRODUCTION_COUNTRY_COUNT * PRODUCTION_PARENT_SECTOR_COUNT
    else:
        production_base_dimension = layout.old_dimension
    if profile == "production" and matrices.arrays["Y"].shape != (production_base_dimension, PRODUCTION_FINAL_DEMAND_COUNT):
        raise ValueError("production profile final-demand shape is not (30807, 189) before vegetable-oil expansion")
    if profile == "production" and any(
        matrices.arrays[name].shape != (PRODUCTION_STRESSOR_COUNT, production_base_dimension)
        for name in ("F", "S", "Q")
    ):
        raise ValueError("production profile stressor shapes are not (24, 30807) before vegetable-oil expansion")

    provider = numpy_inverse_provider if backend == "numpy" else managed_cupy_inverse_provider
    result = transform_vegetable_oil(
        matrices=matrices,
        axes=axes,
        layout=layout,
        weights=bundle.weights,
        final_demand_country=final_demand_country,
        inverse_provider=provider,
        output_floor=float(output_floor),
        unavailable_country_indices=unavailable_country_indices,
    )
    if result.validation.backend_identity != backend:
        raise ValueError("transform backend identity does not match selected backend")
    validation = validate_transform(
        matrices,
        result.matrices,
        layout,
        inverse_matrices=result.inverses,
        tolerance=float(tolerance),
        output_floor=float(output_floor),
        fallback_outcomes=result.validation.fallback_outcomes,
    )
    if not validation.required_passed:
        raise ValueError("required transform validation checks did not pass")
    if release_map_bindings is not None:
        map_checks = {
            "release-map-country": ValidationCheck(
                name="release-map-country",
                passed=True,
                observed=release_map_bindings["artifacts"]["country-concordance.json"]["sha256"],
                expected="validated",
                message="country concordance validated",
                evidence="canonical country-concordance.json validated",
            ),
            "release-map-item": ValidationCheck(
                name="release-map-item",
                passed=True,
                observed=release_map_bindings["artifacts"]["item-map.json"]["sha256"],
                expected="validated",
                message="item map validated; no per-row item-map application claimed",
                evidence="canonical item-map.json validated",
            ),
            "release-map-scope": ValidationCheck(
                name="release-map-scope",
                passed=True,
                observed=release_map_bindings["artifacts"]["vegetable-oil-scope.json"]["sha256"],
                expected="validated",
                message="vegetable-oil scope validated",
                evidence="canonical vegetable-oil-scope.json validated",
            ),
            "release-map-country-order": ValidationCheck(
                name="release-map-country-order",
                passed=True,
                observed=release_map_bindings["country_order_sha256"],
                expected="validated",
                message="country order matches concordance",
                evidence="country-order digest matches canonical concordance order",
            ),
        }
        combined_checks = dict(validation.checks)
        combined_checks.update(map_checks)
        validation = ValidationReport(
            checks=combined_checks,
            fallbacks=validation.fallbacks,
            errors=validation.errors,
            metrics=validation.metrics,
            inversion_backend=validation.inversion_backend,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    h5_output = output_dir / "vegetable-oil.h5"
    write_base_h5(
        h5_output,
        arrays=result.matrices,
        axes=result.axes,
        release_version=release_version,
        source_fingerprints=source_fingerprints,
        release_map_bindings=release_map_bindings,
        year=year,
    )
    output_identity = finalize_output_identity(
        h5_output,
        source_fingerprints=source_fingerprints,
        backend_identity=backend,
        profile=profile,
    )
    checks = tuple(_receipt_check(check) for check in validation.checks.values() if check.required)
    optional_checks = tuple(_receipt_check(check) for check in validation.checks.values() if not check.required)
    receipt_payload = write_rebuild_receipt(
        output_dir / "vegetable-oil-rebuild-receipt.json",
        release_version=release_version,
        command_name="build",
        configuration_fingerprint=_config_fingerprint(
            config,
            layout=layout,
            identities=identities,
            bundle_fingerprint=bundle.to_dict()["fingerprint"],
            bundle_countries=bundle.countries,
            base_hdf5_sha256=_sha256_file(base_path),
            base_release_version=base_release_version,
            release_map_bindings=release_map_bindings,
        ),
        source_records=identities,
        output=output_identity,
        checks=checks,
        optional_checks=optional_checks,
        backend_identity=backend,
        profile=profile,
        software_identity="rex3-vegetable-oil-builder-0.1.0",
        fallbacks=validation.fallback_outcomes,
    )
    _write_portable_json(
        output_dir / "axis-manifest.json",
        {
            "schema": "vegetable-oil-axis-manifest-1",
            "axis_lengths": output_identity.axis_lengths,
            "axis_hashes": output_identity.axis_hashes,
            "total_output_column": output_identity.total_output_column,
        },
    )
    _write_portable_json(
        output_dir / "source-manifest.json",
        {
            "schema": "vegetable-oil-source-manifest-1",
            "sources": [source_identity_to_dict(identity) for identity in identities],
        },
    )
    _write_portable_json(output_dir / "validation-report.json", _validation_report_payload(validation))
    # Receipt is validated once in-process after all files are written; the
    # independent command repeats the same checks later.
    if not validate_rebuild_receipt(
        h5_output,
        receipt_payload,
        release_dir=release_dir if profile == "production" else None,
    ).accepted:
        raise ValueError("written rebuild receipt did not independently validate")
    return 0


def _prepare_weights_command(args: argparse.Namespace) -> int:
    trade_rows = _read_rows(Path(args.trade))
    production_rows = _read_rows(Path(args.production))
    countries = _parse_countries(args.countries)
    weights = prepare_weights(trade_rows, production_rows, countries=countries)
    write_allocation_bundle(args.output, weights, countries, metadata={"format": "normalized-csv"})
    return 0


def _read_import_map(path: Path, *, filename: str) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read release map: {filename}") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"release map must be an object: {filename}")
    return value


def _load_import_release_maps(
    release_dir: Path | None,
    *,
    countries: Sequence[str] | None,
) -> tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]], Mapping[str, Any]]:
    """Load the exact maps bound to an allocation import."""

    release_map_bindings = load_release_map_bindings(
        release_dir,
        release_version=DEFAULT_RELEASE_VERSION,
        country_order=countries,
    )
    if release_dir is None:
        with packaged_release_map_dir() as directory:
            country_map = _read_import_map(
                directory / "country-concordance.json",
                filename="country-concordance.json",
            )
            item_map = _read_import_map(
                directory / "item-map.json",
                filename="item-map.json",
            )
    else:
        country_map = _read_import_map(
            release_dir / "country-concordance.json",
            filename="country-concordance.json",
        )
        item_map = _read_import_map(
            release_dir / "item-map.json",
            filename="item-map.json",
        )
    country_entries = country_map.get("entries")
    item_entries = item_map.get("entries")
    if not isinstance(country_entries, list) or not isinstance(item_entries, list):
        raise ValueError("release maps have no declared entries")
    return country_entries, item_entries, release_map_bindings


def _read_stable_allocation_source(
    path: Path,
    *,
    source_id: str,
) -> tuple[Iterable[dict[str, str]], Mapping[str, str]]:
    return iter_allocation_source_rows(path), source_file_identity(path, source_id=source_id)


def _verify_stable_allocation_source(
    path: Path,
    *,
    source_id: str,
    before: Mapping[str, str],
) -> Mapping[str, str]:
    after = source_file_identity(path, source_id=source_id)
    if before["sha256"] != after["sha256"]:
        raise ValueError("allocation source changed while it was imported")
    return after


def _import_allocation_command(args: argparse.Namespace) -> int:
    countries = _parse_countries(args.countries)
    release_dir = Path(args.release_dir) if args.release_dir else None
    country_entries, item_entries, map_bindings = _load_import_release_maps(
        release_dir,
        countries=countries,
    )
    trade_rows, trade_identity = _read_stable_allocation_source(
        Path(args.trade_source),
        source_id="faostat-detailed-trade-matrix",
    )
    production_rows, production_identity = _read_stable_allocation_source(
        Path(args.production_source),
        source_id="faostat-crop-production",
    )
    result = import_allocation_rows(
        trade_rows=trade_rows,
        production_rows=production_rows,
        country_entries=country_entries,
        item_entries=item_entries,
        countries=countries,
    )
    trade_identity = _verify_stable_allocation_source(
        Path(args.trade_source),
        source_id="faostat-detailed-trade-matrix",
        before=trade_identity,
    )
    production_identity = _verify_stable_allocation_source(
        Path(args.production_source),
        source_id="faostat-crop-production",
        before=production_identity,
    )
    write_imported_allocation(
        args.output_dir,
        result,
        {"production": production_identity, "trade": trade_identity},
        map_bindings,
    )
    return 0


def _validate_command(args: argparse.Namespace) -> int:
    receipt = read_rebuild_receipt(args.receipt)
    release_dir = Path(args.release_dir) if args.release_dir else None
    result = validate_rebuild_receipt(args.database, receipt, release_dir=release_dir)
    if not result.accepted:
        for error in result.errors:
            print(f"validation failed: {error}", file=sys.stderr)
        return 1
    if receipt["backend_identity"] != "hdf5-schur-cupy":
        return 0
    try:
        streamed = validate_streamed_build(
            args.database,
            receipt,
            options=_streamed_receipt_options(receipt, release_dir=release_dir),
        )
    except Exception as exc:
        print(f"validation failed: {exc}", file=sys.stderr)
        return 1
    if streamed.required_passed:
        return 0
    for check in streamed.checks.values():
        if check.required and not check.passed:
            print(f"validation failed: {check.message}", file=sys.stderr)
    for error in streamed.errors:
        print(f"validation failed: {error}", file=sys.stderr)
    return 1


def _build_base_command(args: argparse.Namespace) -> int:
    """Build the undisintegrated public base HDF5 from raw user inputs."""

    config_path = Path(args.config)
    config = _safe_json_load(config_path)
    if (
        config.get("profile") == "production"
        and config.get("backend") != "hdf5-schur-cupy"
    ):
        raise ValueError("the published production base build requires backend hdf5-schur-cupy")
    builder = (
        build_streamed_base_from_config
        if config.get("backend") == "hdf5-schur-cupy"
        else build_base_from_config
    )
    builder(config_path, Path(args.output), Path(args.receipt))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rex3-vegetable-oil", description="Build and validate a local vegetable-oil-disaggregated REX3 database.")
    subparsers = parser.add_subparsers(dest="command")
    prepare = subparsers.add_parser("prepare-weights", help="prepare a local allocation bundle from normalized CSV files")
    prepare.add_argument("--trade", required=True)
    prepare.add_argument("--production", required=True)
    prepare.add_argument("--countries", required=True)
    prepare.add_argument("--output", required=True)
    allocation_import = subparsers.add_parser(
        "import-allocation",
        help="convert official FAOSTAT bulk CSV sources to normalized allocation CSV files",
    )
    allocation_import.add_argument("--trade-source", required=True)
    allocation_import.add_argument("--production-source", required=True)
    allocation_import.add_argument(
        "--countries",
        required=False,
        help="optional comma-separated country order; omit to use the full published order",
    )
    allocation_import.add_argument("--output-dir", required=True)
    allocation_import.add_argument("--release-dir", required=False)
    build = subparsers.add_parser("build", help="build an HDF5 database and portable receipt")
    build.add_argument("--config", required=True)
    build.add_argument("--release-dir", required=False)
    validate = subparsers.add_parser("validate", help="independently validate an HDF5 database and receipt")
    validate.add_argument("--database", required=True)
    validate.add_argument("--receipt", required=True)
    validate.add_argument("--release-dir", required=False)
    build_base = subparsers.add_parser(
        "build-base",
        help="build an undisintegrated base HDF5 from declared raw REX3 inputs",
    )
    build_base.add_argument("--config", required=True)
    build_base.add_argument("--output", required=True)
    build_base.add_argument("--receipt", required=True)
    revised = subparsers.add_parser(
        "build-revised", help="build or verify the retained-input refining scenario",
    )
    revised.add_argument("--config", required=True)
    revised.add_argument("--stage", choices=("build", "inverses", "validate"), default="build")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code or 0)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == "build-revised":
            from .revised import run
            run(Path(args.config), stage=args.stage)
            return 0
        if args.command == "prepare-weights":
            return _prepare_weights_command(args)
        if args.command == "import-allocation":
            return _import_allocation_command(args)
        if args.command == "build":
            return _build(Path(args.config), Path(args.release_dir) if args.release_dir else None)
        if args.command == "validate":
            return _validate_command(args)
        if args.command == "build-base":
            return _build_base_command(args)
        raise ValueError("unsupported command")
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["main"]
