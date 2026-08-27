"""Disk-backed vegetable-oil expansion for public HDF5 outputs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from numbers import Integral
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .base_h5 import create_streamed_base_h5, inspect_base_h5
from .errors import AllocationError, InversionError, TransformError, ValidationError
from .layout import ExpansionLayout
from .matrix_store import copy_dataset_by_tiles, iter_row_slices
from .receipt import OutputIdentity, derive_output_identity
from .release_maps import release_map_bindings_match
from .schema import AxisSpec, MATRIX_AXIS_ROLES, REQUIRED_GROUPS
from .streamed_inverse import (
    Hdf5SchurOptions,
    ensure_hdf5_schur_scratch,
    estimate_hdf5_schur_scratch_bytes,
    invert_hdf5_schur,
    sample_hdf5_inverse_residuals,
)
from .transform import (
    X_IDENTITY_TOLERANCE,
    _allocate_block,
    _expanded_axis,
    _output_shares,
    _safe_output_denominator,
    _target_name,
    _validate_fallback_bundle,
    _weight_vector,
)
from .weights import VegetableOilWeights, validate_weights


_BACKEND = "hdf5-schur-cupy"


@dataclass(frozen=True)
class StreamedTransformOptions:
    """Explicit runtime settings for a streamed vegetable-oil transform."""

    inverse: Hdf5SchurOptions
    final_demand_country: Sequence[int]
    rows_per_block: int = 256
    inverse_residual_sample_count: int = 16
    output_floor: float = 1e-3
    tolerance: float = 1e-7
    profile: str = "test-fixture"
    release_version: str = "0.1.0"
    source_fingerprints: Mapping[str, str] | None = None
    release_map_bindings: Mapping[str, Any] | None = None
    unavailable_country_indices: Sequence[int] = ()
    allocation_fallback: Mapping[str, Any] | None = None
    year: int = 2022

    def __post_init__(self) -> None:
        if not isinstance(self.inverse, Hdf5SchurOptions):
            raise TransformError("streamed transform inverse options are invalid")
        for field in ("rows_per_block", "inverse_residual_sample_count"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
                raise TransformError(f"{field} must be a positive integer")
            object.__setattr__(self, field, int(value))
        countries = tuple(self.final_demand_country)
        if not countries or any(isinstance(value, bool) or not isinstance(value, Integral) for value in countries):
            raise TransformError("final_demand_country must contain native integer country indices")
        object.__setattr__(self, "final_demand_country", tuple(int(value) for value in countries))
        if not np.isfinite(self.output_floor) or float(self.output_floor) <= 0.0:
            raise TransformError("output_floor must be a finite positive number")
        if not np.isfinite(self.tolerance) or float(self.tolerance) < 0.0:
            raise TransformError("tolerance must be a finite non-negative number")
        if self.profile not in {"production", "test-fixture"}:
            raise TransformError("profile must be 'production' or 'test-fixture'")
        if not isinstance(self.release_version, str) or not self.release_version:
            raise TransformError("release_version must be a nonempty string")
        if type(self.year) is not int or self.year != 2022:
            raise TransformError("streamed transform year must be 2022")


@dataclass(frozen=True)
class StreamedTransformResult:
    """Path-free transform evidence plus the local output location."""

    h5_path: Path
    axes: Mapping[str, AxisSpec]
    output_identity: OutputIdentity
    inverse_residuals: Mapping[str, Mapping[str, float]]
    backend_identity: str = _BACKEND

    def __post_init__(self) -> None:
        object.__setattr__(self, "h5_path", Path(self.h5_path))


def _base_root_metadata(path: Path) -> tuple[int, str, str, dict[str, str], Mapping[str, Any] | None]:
    try:
        with h5py.File(path, "r") as handle:
            year = handle.attrs.get("year")
            if isinstance(year, np.generic):
                year = year.item()
            release = handle.attrs.get("release_version")
            profile = handle.attrs.get("profile")
            if isinstance(release, bytes):
                release = release.decode("utf-8")
            if isinstance(profile, bytes):
                profile = profile.decode("utf-8")
            raw_sources = handle.attrs.get("source_fingerprints", "{}")
            if isinstance(raw_sources, bytes):
                raw_sources = raw_sources.decode("utf-8")
            sources = json.loads(str(raw_sources))
            raw_bindings = handle.attrs.get("release_map_bindings")
            if isinstance(raw_bindings, bytes):
                raw_bindings = raw_bindings.decode("utf-8")
            bindings = json.loads(str(raw_bindings)) if raw_bindings is not None else None
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise TransformError("cannot read base HDF5 metadata") from exc
    if type(year) is not int or year != 2022:
        raise TransformError("base HDF5 year is invalid")
    if not isinstance(release, str) or not release:
        raise TransformError("base HDF5 release version is invalid")
    if profile not in {"production", "test-fixture"}:
        raise TransformError("base HDF5 profile is invalid")
    if not isinstance(sources, dict) or not all(isinstance(key, str) and isinstance(value, str) for key, value in sources.items()):
        raise TransformError("base HDF5 source fingerprints are invalid")
    if bindings is not None and not isinstance(bindings, Mapping):
        raise TransformError("base HDF5 release map bindings are invalid")
    return year, release, profile, {key: value.lower() for key, value in sources.items()}, bindings


def _sample_indices(dimension: int, requested: int) -> tuple[int, ...]:
    count = min(dimension, requested)
    if count == 1:
        return (0,)
    return tuple(sorted({int(round(index * (dimension - 1) / (count - 1))) for index in range(count)}))


def _ensure_production_cuda() -> None:
    try:
        import cupy as cp  # type: ignore[import-not-found]

        if int(cp.cuda.runtime.getDeviceCount()) < 1:
            raise RuntimeError("no CUDA device is visible")
    except Exception as exc:
        raise InversionError(
            "hdf5-schur-cupy requires a usable CUDA device before output creation"
        ) from exc


def _target_parents(layout: ExpansionLayout) -> tuple[int, int]:
    return (
        layout.parent_index[layout.oilseed_child_start],
        layout.parent_index[layout.vegetable_oil_child_start],
    )


def _allocation_vectors(
    exporter: int,
    importer: int,
    *,
    layout: ExpansionLayout,
    weights: VegetableOilWeights,
) -> dict[int, np.ndarray]:
    return {
        parent: _weight_vector(
            parent,
            exporter,
            importer,
            layout=layout,
            weights=weights,
            allow_zero=True,
        )
        for parent in _target_parents(layout)
    }


def _require_positive_vector(
    parent: int,
    vector: np.ndarray,
    source_values: np.ndarray,
    *,
    layout: ExpansionLayout,
) -> None:
    if float(vector.sum()) == 0.0 and np.any(np.asarray(source_values) != 0.0):
        name = _target_name(parent, layout) or "parent"
        raise AllocationError(f"{name} allocation vector has no positive mass")


def _write_country_z_block(
    destination: h5py.Dataset,
    source: h5py.Dataset,
    exporter: int,
    importer: int,
    *,
    layout: ExpansionLayout,
    weights: VegetableOilWeights,
) -> None:
    parent_count = layout.parent_sector_count
    expanded_count = layout.expanded_sector_count
    source_rows = slice(exporter * parent_count, (exporter + 1) * parent_count)
    source_columns = slice(importer * parent_count, (importer + 1) * parent_count)
    source_block = np.asarray(source[source_rows, source_columns], dtype=np.float64)
    target_parents = _target_parents(layout)
    vectors = _allocation_vectors(exporter, importer, layout=layout, weights=weights)
    for parent, vector in vectors.items():
        _require_positive_vector(parent, vector, source_block[parent, :], layout=layout)
        _require_positive_vector(parent, vector, source_block[:, parent], layout=layout)
    ordinary_parents = [parent for parent in range(parent_count) if parent not in target_parents]
    ordinary_children = [layout.child_indices(parent)[0] for parent in ordinary_parents]
    expanded = np.zeros((expanded_count, expanded_count), dtype=np.float64)
    expanded[np.ix_(ordinary_children, ordinary_children)] = source_block[
        np.ix_(ordinary_parents, ordinary_parents)
    ]
    for row_parent in target_parents:
        row_children = list(layout.child_indices(row_parent))
        expanded[np.ix_(row_children, ordinary_children)] = (
            vectors[row_parent][:, None]
            * source_block[row_parent, ordinary_parents][None, :]
        )
    for column_parent in target_parents:
        column_children = list(layout.child_indices(column_parent))
        expanded[np.ix_(ordinary_children, column_children)] = (
            source_block[ordinary_parents, column_parent][:, None]
            * vectors[column_parent][None, :]
        )
    for row_parent in target_parents:
        for column_parent in target_parents:
            expanded[
                np.ix_(
                    list(layout.child_indices(row_parent)),
                    list(layout.child_indices(column_parent)),
                )
            ] = _allocate_block(
                float(source_block[row_parent, column_parent]),
                vectors[row_parent],
                vectors[column_parent],
                use_ipf=True,
            )
    destination[
        slice(exporter * expanded_count, (exporter + 1) * expanded_count),
        slice(importer * expanded_count, (importer + 1) * expanded_count),
    ] = expanded


def _write_z(
    destination: h5py.Dataset,
    source: h5py.Dataset,
    *,
    layout: ExpansionLayout,
    weights: VegetableOilWeights,
) -> None:
    for exporter in range(layout.country_count):
        for importer in range(layout.country_count):
            _write_country_z_block(
                destination,
                source,
                exporter,
                importer,
                layout=layout,
                weights=weights,
            )


def _write_y(
    destination: h5py.Dataset,
    source: h5py.Dataset,
    *,
    layout: ExpansionLayout,
    weights: VegetableOilWeights,
    final_demand_country: tuple[int, ...],
) -> None:
    parent_count = layout.parent_sector_count
    expanded_count = layout.expanded_sector_count
    target_parents = _target_parents(layout)
    ordinary_parents = [parent for parent in range(parent_count) if parent not in target_parents]
    ordinary_children = [layout.child_indices(parent)[0] for parent in ordinary_parents]
    by_importer: dict[int, list[int]] = defaultdict(list)
    for column, importer in enumerate(final_demand_country):
        by_importer[importer].append(column)
    for exporter in range(layout.country_count):
        source_rows = slice(exporter * parent_count, (exporter + 1) * parent_count)
        target_rows = slice(exporter * expanded_count, (exporter + 1) * expanded_count)
        for importer, columns in by_importer.items():
            source_block = np.asarray(source[source_rows, columns], dtype=np.float64)
            vectors = _allocation_vectors(exporter, importer, layout=layout, weights=weights)
            for parent, vector in vectors.items():
                _require_positive_vector(parent, vector, source_block[parent, :], layout=layout)
            expanded = np.zeros((expanded_count, len(columns)), dtype=np.float64)
            expanded[ordinary_children, :] = source_block[ordinary_parents, :]
            for parent in target_parents:
                expanded[list(layout.child_indices(parent)), :] = (
                    vectors[parent][:, None] * source_block[parent, :][None, :]
                )
            destination[target_rows, columns] = expanded


def _verify_source_x(
    z: h5py.Dataset,
    y: h5py.Dataset,
    x: h5py.Dataset,
    *,
    rows_per_block: int,
) -> None:
    maximum = 0.0
    for row_slice in iter_row_slices(z.shape[0], rows_per_block):
        actual = np.asarray(x[row_slice, 0], dtype=np.float64)
        expected = np.asarray(z[row_slice, :], dtype=np.float64).sum(axis=1) + np.asarray(
            y[row_slice, :], dtype=np.float64
        ).sum(axis=1)
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
    if maximum > X_IDENTITY_TOLERANCE:
        raise ValidationError(
            "source x must equal Z.sum(axis=1) + Y.sum(axis=1) within "
            f"tolerance {X_IDENTITY_TOLERANCE:g}; observed maximum error {maximum:g}"
        )


def _write_x(destination: h5py.Dataset, z: h5py.Dataset, y: h5py.Dataset, *, rows_per_block: int) -> None:
    for row_slice in iter_row_slices(destination.shape[0], rows_per_block):
        destination[row_slice, 0] = np.asarray(z[row_slice, :], dtype=np.float64).sum(axis=1) + np.asarray(
            y[row_slice, :], dtype=np.float64
        ).sum(axis=1)


def _write_a(destination: h5py.Dataset, source: h5py.Dataset, denominator: np.ndarray, rows_per_block: int) -> None:
    for row_slice in iter_row_slices(destination.shape[0], rows_per_block):
        destination[row_slice, :] = np.asarray(source[row_slice, :], dtype=np.float64) / denominator.reshape(1, -1)


def _write_b(destination: h5py.Dataset, source: h5py.Dataset, denominator: np.ndarray, rows_per_block: int) -> None:
    for row_slice in iter_row_slices(destination.shape[0], rows_per_block):
        destination[row_slice, :] = np.asarray(source[row_slice, :], dtype=np.float64) / denominator[row_slice].reshape(-1, 1)


def _write_extensions(
    destination: h5py.Dataset,
    source: h5py.Dataset,
    output_shares: np.ndarray,
    inactive_parents: set[tuple[int, int]],
    *,
    layout: ExpansionLayout,
) -> None:
    parent_count = layout.parent_sector_count
    expanded_count = layout.expanded_sector_count
    for country in range(layout.country_count):
        source_block = np.asarray(
            source[:, country * parent_count : (country + 1) * parent_count],
            dtype=np.float64,
        )
        expanded = np.zeros((source.shape[0], expanded_count), dtype=np.float64)
        for parent in range(parent_count):
            children = list(layout.child_indices(parent))
            if (country, parent) in inactive_parents:
                continue
            positions = [country * expanded_count + child for child in children]
            expanded[:, children] = source_block[:, parent, None] * output_shares[positions][None, :]
            expanded[:, children[-1]] = source_block[:, parent] - expanded[:, children[:-1]].sum(axis=1)
        destination[:, country * expanded_count : (country + 1) * expanded_count] = expanded


def _write_s(destination: h5py.Dataset, source: h5py.Dataset, denominator: np.ndarray, rows_per_block: int) -> None:
    for row_slice in iter_row_slices(destination.shape[0], rows_per_block):
        destination[row_slice, :] = np.asarray(source[row_slice, :], dtype=np.float64) / denominator.reshape(1, -1)


def _matrix_shapes(axes: Mapping[str, AxisSpec]) -> dict[str, tuple[int, int]]:
    return {
        name: (
            len(axes[MATRIX_AXIS_ROLES[name][0]].labels),
            len(axes[MATRIX_AXIS_ROLES[name][1]].labels),
        )
        for name in REQUIRED_GROUPS
    }


def transform_vegetable_oil_streamed(
    base_path: str | Path,
    output_path: str | Path,
    layout: ExpansionLayout,
    weights: VegetableOilWeights,
    options: StreamedTransformOptions,
) -> StreamedTransformResult:
    """Expand a validated base HDF5 without loading the expanded matrices in RAM."""

    if not isinstance(layout, ExpansionLayout):
        raise TransformError("layout must be an ExpansionLayout instance")
    if not isinstance(weights, VegetableOilWeights):
        raise AllocationError("weights must be a VegetableOilWeights instance")
    if not isinstance(options, StreamedTransformOptions):
        raise TransformError("streamed transform options are invalid")
    source_path = Path(base_path)
    destination = Path(output_path)
    if not source_path.is_file():
        raise TransformError("base HDF5 does not exist")
    if destination.exists():
        raise TransformError("streamed transform output already exists")
    inspection = inspect_base_h5(source_path)
    base_axes = inspection.axes
    year, release_version, profile, base_fingerprints, base_bindings = _base_root_metadata(source_path)
    if year != options.year or release_version != options.release_version or profile != options.profile:
        raise TransformError("base HDF5 identity does not match streamed transform options")
    source_fingerprints = (
        dict(options.source_fingerprints)
        if options.source_fingerprints is not None
        else base_fingerprints
    )
    if source_fingerprints != base_fingerprints:
        raise TransformError("configured source fingerprints do not match base HDF5")
    release_bindings = (
        options.release_map_bindings
        if options.release_map_bindings is not None
        else base_bindings
    )
    if profile == "production" and release_bindings is None:
        raise TransformError("production base HDF5 is missing release map bindings")
    if profile == "production" and not release_map_bindings_match(
        base_bindings,
        release_bindings,
    ):
        raise TransformError("base HDF5 release map bindings do not match the selected release maps")
    if len(base_axes["sector_country"].labels) != layout.old_dimension:
        raise TransformError("base HDF5 dimensions do not match expansion layout")
    if len(options.final_demand_country) != len(base_axes["final_demand"].labels):
        raise TransformError("final_demand_country length does not match base HDF5")
    if any(index < 0 or index >= layout.country_count for index in options.final_demand_country):
        raise TransformError("final_demand_country contains an index outside the country axis")
    validate_weights(weights, unavailable_country_indices=tuple(options.unavailable_country_indices))
    ensure_hdf5_schur_scratch(
        options.inverse,
        required_bytes=estimate_hdf5_schur_scratch_bytes(layout.new_dimension),
    )
    if profile == "production":
        _ensure_production_cuda()

    result_axes = dict(base_axes)
    result_axes["sector_country"] = _expanded_axis(base_axes["sector_country"], layout)
    output_shares: np.ndarray | None = None
    residuals: dict[str, Mapping[str, float]] = {}
    output_identity: OutputIdentity | None = None
    try:
        with h5py.File(source_path, "r") as source_handle, create_streamed_base_h5(
            destination,
            result_axes,
            release_version=release_version,
            source_fingerprints=source_fingerprints,
            source_receipt={},
            release_map_bindings=release_bindings,
            year=year,
            backend_identity=_BACKEND,
            profile=profile,
            rows_per_block=options.rows_per_block,
        ) as writer:
            base = source_handle["mrio_data"]
            _verify_source_x(
                base["Z/values"],
                base["Y/values"],
                base["x/values"],
                rows_per_block=options.rows_per_block,
            )
            writer.write_matrix(
                "Z",
                lambda target: _write_z(
                    target,
                    base["Z/values"],
                    layout=layout,
                    weights=weights,
                ),
            )
            writer.write_matrix(
                "Y",
                lambda target: _write_y(
                    target,
                    base["Y/values"],
                    layout=layout,
                    weights=weights,
                    final_demand_country=tuple(options.final_demand_country),
                ),
            )
            writer.write_matrix(
                "x",
                lambda target: _write_x(
                    target,
                    target.file["mrio_data/Z/values"],
                    target.file["mrio_data/Y/values"],
                    rows_per_block=options.rows_per_block,
                ),
            )
            expanded_x = np.asarray(writer._handle["mrio_data/x/values"][:, 0], dtype=np.float64)  # noqa: SLF001 - same atomic write transaction
            fallback_bundle = _validate_fallback_bundle(
                options.allocation_fallback,
                layout=layout,
            )
            fallback_records: list[Any] = []
            inactive_parents: set[tuple[int, int]] = set()
            output_shares = _output_shares(
                expanded_x,
                layout=layout,
                fallback_bundle=fallback_bundle,
                fallbacks=fallback_records,
                output_floor=float(options.output_floor),
                inactive_parents=inactive_parents,
            )
            if fallback_records:
                raise ValidationError("streamed production does not serialize allocation fallback outcomes")
            denominator = _safe_output_denominator(expanded_x, float(options.output_floor))
            writer.write_matrix(
                "A",
                lambda target: _write_a(
                    target,
                    target.file["mrio_data/Z/values"],
                    denominator,
                    options.rows_per_block,
                ),
            )
            writer.write_matrix(
                "B",
                lambda target: _write_b(
                    target,
                    target.file["mrio_data/Z/values"],
                    denominator,
                    options.rows_per_block,
                ),
            )
            writer.write_matrix(
                "L",
                lambda target: invert_hdf5_schur(
                    target.file["mrio_data/A/values"], target, options.inverse
                ),
            )
            writer.write_matrix(
                "G",
                lambda target: invert_hdf5_schur(
                    target.file["mrio_data/B/values"], target, options.inverse
                ),
            )
            writer.write_matrix(
                "F",
                lambda target: _write_extensions(
                    target,
                    base["F/values"],
                    output_shares,
                    inactive_parents,
                    layout=layout,
                ),
            )
            writer.write_matrix(
                "S",
                lambda target: _write_s(
                    target,
                    target.file["mrio_data/F/values"],
                    denominator,
                    options.rows_per_block,
                ),
            )
            writer.write_matrix(
                "Q",
                lambda target: _write_extensions(
                    target,
                    base["Q/values"],
                    output_shares,
                    inactive_parents,
                    layout=layout,
                ),
            )
            samples = _sample_indices(layout.new_dimension, options.inverse_residual_sample_count)
            residuals = {
                "L": sample_hdf5_inverse_residuals(
                    writer._handle["mrio_data/A/values"],  # noqa: SLF001
                    writer._handle["mrio_data/L/values"],  # noqa: SLF001
                    samples,
                ),
                "G": sample_hdf5_inverse_residuals(
                    writer._handle["mrio_data/B/values"],  # noqa: SLF001
                    writer._handle["mrio_data/G/values"],  # noqa: SLF001
                    samples,
                ),
            }
            if max(value for item in residuals.values() for value in item.values()) > float(options.tolerance):
                raise InversionError("hdf5-schur-cupy inverse residual sample exceeds tolerance")
        expected_shapes = {name: list(shape) for name, shape in _matrix_shapes(result_axes).items()}
        if inspect_base_h5(destination).shapes != expected_shapes:
            raise TransformError("streamed transform HDF5 shapes are invalid")
        output_identity = derive_output_identity(
            destination,
            source_fingerprints=source_fingerprints,
            backend_identity=_BACKEND,
            profile=profile,
            release_map_bindings=release_bindings,
        )
    except Exception:
        try:
            destination.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    if output_identity is None or output_shares is None:
        raise TransformError("streamed transform did not produce an output identity")
    return StreamedTransformResult(
        h5_path=destination,
        axes=result_axes,
        output_identity=output_identity,
        inverse_residuals=residuals,
    )


__all__ = [
    "StreamedTransformOptions",
    "StreamedTransformResult",
    "transform_vegetable_oil_streamed",
]
