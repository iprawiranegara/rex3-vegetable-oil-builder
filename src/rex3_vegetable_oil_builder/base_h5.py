"""Explicit-array base-H5 serialization for the public builder boundary."""

from __future__ import annotations

import json
from pathlib import Path
from numbers import Integral
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import h5py
import numpy as np

from .errors import BaseH5Error, OutputValidationError, SchemaError, SourceInputError
from .schema import (
    MATRIX_AXIS_ROLES,
    REQUIRED_GROUPS,
    AxisSpec,
    BaseBuildResult,
    BaseMatrices,
    stable_json,
    validate_portable_receipt,
    value_checksum,
)
from .matrix_store import H5MatrixStore, iter_row_slices, streaming_value_checksum
from .source_metadata import validate_runtime_source_id


_BASE_ROOT_ATTRS = frozenset(
    {
        "schema_version",
        "release_version",
        "year",
        "axis_manifest",
        "source_fingerprints",
        "source_receipt",
        "backend_identity",
        "profile",
        "release_map_bindings",
        "base_build_semantic_fingerprint",
    }
)
_BASE_REQUIRED_ROOT_ATTRS = frozenset(
    {"schema_version", "release_version", "axis_manifest", "source_fingerprints", "source_receipt"}
)


def _coerce_axes(axes: Mapping[str, AxisSpec | Any] | None) -> dict[str, AxisSpec]:
    if axes is None:
        raise BaseH5Error("explicit axes are required; they cannot be inferred")
    result: dict[str, AxisSpec] = {}
    for name in {"sector_country", "final_demand", "stressor", "x_columns"}:
        if name not in axes:
            raise BaseH5Error(f"missing required axis: {name}")
        value = axes[name]
        result[name] = value if isinstance(value, AxisSpec) else AxisSpec(name, value)
        if result[name].name != name:
            raise BaseH5Error(
                f"axis name mismatch: key {name!r} has axis {result[name].name!r}"
            )
    if result["x_columns"].labels != ("Total Output",):
        raise BaseH5Error("x_columns axis must be exactly ['Total Output']")
    return result


def _coerce_arrays(
    arrays: Mapping[str, Any] | BaseMatrices | None,
    explicit: Mapping[str, Any],
) -> BaseMatrices:
    if arrays is None:
        values = {name: value for name, value in explicit.items() if value is not None}
    elif isinstance(arrays, BaseMatrices):
        values = dict(arrays.arrays)
        values.update({name: value for name, value in explicit.items() if value is not None})
    else:
        values = dict(arrays)
        values.update({name: value for name, value in explicit.items() if value is not None})
    unknown = set(values) - set(REQUIRED_GROUPS)
    if unknown:
        raise BaseH5Error(f"unknown base matrix group(s): {', '.join(sorted(unknown))}")
    matrices = BaseMatrices(values)
    missing = matrices.missing()
    if missing:
        raise BaseH5Error(f"missing required base matrix group(s): {', '.join(missing)}")
    return matrices


def _normalise_array(name: str, values: np.ndarray, axes: Mapping[str, AxisSpec]) -> np.ndarray:
    array = np.asarray(values)
    if not np.issubdtype(array.dtype, np.number):
        raise BaseH5Error(f"{name} must have a numeric dtype, got {array.dtype}")
    if not np.all(np.isfinite(array)):
        raise BaseH5Error(f"{name} must contain only finite values")
    if name == "x" and array.ndim == 1:
        array = array.reshape((-1, 1))
    if array.ndim != 2:
        raise BaseH5Error(f"{name} must be a 2D array, got {array.ndim}D")
    row_axis, col_axis = MATRIX_AXIS_ROLES[name]
    expected = (len(axes[row_axis].labels), len(axes[col_axis].labels))
    if tuple(array.shape) != expected:
        raise BaseH5Error(f"{name} shape mismatch: expected {expected}, got {array.shape}")
    return array


def _string_dataset(group: h5py.Group, name: str, labels: tuple[Any, ...]) -> None:
    values = np.asarray(
        [stable_json(label) if isinstance(label, (tuple, list, dict)) else str(label) for label in labels],
        dtype=object,
    )
    group.create_dataset(name, data=values, dtype=h5py.string_dtype(encoding="utf-8"))


@dataclass(frozen=True)
class BaseH5Inspection:
    """Path-free structural evidence from a streamed base-HDF5 inspection."""

    shapes: Mapping[str, list[int]]
    dtypes: Mapping[str, str]
    checksums: Mapping[str, str]
    axes: Mapping[str, AxisSpec]


def _streamed_writer_metadata(
    axes: Mapping[str, AxisSpec | Any] | None,
    *,
    release_version: str,
    source_fingerprints: Mapping[str, str] | None,
    source_receipt: Mapping[str, object] | None,
    release_map_bindings: Mapping[str, object] | None,
    base_build_semantic_fingerprint: str | None,
    year: int | None,
    backend_identity: str | None,
    profile: str | None,
) -> tuple[
    dict[str, AxisSpec],
    dict[str, Any],
    dict[str, str],
    dict[str, Any],
    Mapping[str, object] | None,
]:
    if not release_version:
        raise BaseH5Error("release_version must not be empty")
    if year is not None and (
        isinstance(year, (bool, np.bool_))
        or not isinstance(year, Integral)
        or int(year) < 1
    ):
        raise BaseH5Error("year must be a positive integer")
    if backend_identity is not None and backend_identity not in {
        "numpy",
        "cupy-managed",
        "hdf5-schur-cupy",
    }:
        raise BaseH5Error("backend identity is invalid")
    if profile is not None and profile not in {"production", "test-fixture"}:
        raise BaseH5Error("profile is invalid")
    axis_specs = _coerce_axes(axes)
    axis_manifest = {name: axis.manifest() for name, axis in axis_specs.items()}
    fingerprints = dict(source_fingerprints or {})
    try:
        for source_id in fingerprints:
            validate_runtime_source_id(source_id, field="source_fingerprints key")
    except SourceInputError as exc:
        raise BaseH5Error(str(exc)) from exc
    try:
        portable_receipt = validate_portable_receipt(source_receipt)
    except (SchemaError, ValueError) as exc:
        raise BaseH5Error(str(exc)) from exc
    portable_map_bindings: Mapping[str, object] | None = None
    if release_map_bindings is not None:
        try:
            from .release_maps import validate_release_map_bindings

            portable_map_bindings = validate_release_map_bindings(
                release_map_bindings
            )
        except Exception as exc:
            raise BaseH5Error("release map bindings are invalid") from exc
    if base_build_semantic_fingerprint is not None and (
        not isinstance(base_build_semantic_fingerprint, str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", base_build_semantic_fingerprint)
    ):
        raise BaseH5Error("base-build semantic fingerprint must be a SHA-256 digest")
    root_metadata: dict[str, Any] = {
        "schema_version": "base-h5-1",
        "release_version": release_version,
        "axis_manifest": stable_json(axis_manifest),
        "source_fingerprints": stable_json(fingerprints),
        "source_receipt": stable_json(portable_receipt),
    }
    if year is not None:
        root_metadata["year"] = int(year)
    if portable_map_bindings is not None:
        root_metadata["release_map_bindings"] = stable_json(portable_map_bindings)
    if base_build_semantic_fingerprint is not None:
        root_metadata["base_build_semantic_fingerprint"] = (
            base_build_semantic_fingerprint.lower()
        )
    if backend_identity is not None:
        root_metadata["backend_identity"] = backend_identity
    if profile is not None:
        root_metadata["profile"] = profile
    return (
        axis_specs,
        root_metadata,
        fingerprints,
        portable_receipt,
        portable_map_bindings,
    )


class StreamedBaseH5Writer:
    """Write the existing base-HDF5 groups through bounded row slabs."""

    def __init__(
        self,
        output_path: str | Path,
        axes: Mapping[str, AxisSpec | Any],
        *,
        release_version: str = "0.1.0",
        source_fingerprints: Mapping[str, str] | None = None,
        source_receipt: Mapping[str, object] | None = None,
        release_map_bindings: Mapping[str, object] | None = None,
        base_build_semantic_fingerprint: str | None = None,
        year: int | None = None,
        backend_identity: str | None = None,
        profile: str | None = None,
        rows_per_block: int = 1024,
    ) -> None:
        self._rows_per_block = _positive_streamed_block(rows_per_block)
        (
            self.axes,
            root_metadata,
            self.source_fingerprints,
            self.source_receipt,
            self.release_map_bindings,
        ) = _streamed_writer_metadata(
            axes,
            release_version=release_version,
            source_fingerprints=source_fingerprints,
            source_receipt=source_receipt,
            release_map_bindings=release_map_bindings,
            base_build_semantic_fingerprint=base_build_semantic_fingerprint,
            year=year,
            backend_identity=backend_identity,
            profile=profile,
        )
        self.path = Path(output_path)
        if self.path.exists():
            raise BaseH5Error("streamed base-HDF5 output already exists")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._handle = h5py.File(self.path, "x")
            for name, value in root_metadata.items():
                self._handle.attrs[name] = value
            self._data_group = self._handle.create_group("mrio_data")
        except (OSError, TypeError, ValueError) as exc:
            raise BaseH5Error("cannot create streamed base HDF5") from exc
        self._written: set[str] = set()
        self._closed = False

    def __enter__(self) -> "StreamedBaseH5Writer":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            if exc_type is None:
                self.finalize()
        finally:
            self.close()
        return None

    def close(self) -> None:
        if not self._closed:
            self._handle.close()
            self._closed = True

    def _matrix_shape(self, name: str) -> tuple[int, int]:
        row_axis, col_axis = MATRIX_AXIS_ROLES[name]
        return (
            len(self.axes[row_axis].labels),
            len(self.axes[col_axis].labels),
        )

    def write_matrix(
        self,
        name: str,
        tile_writer: Callable[[h5py.Dataset], None],
        *,
        dtype: np.dtype | str = np.float64,
        chunks: tuple[int, int] | None = None,
    ) -> None:
        """Create and finalize one public matrix group from a tile callback."""

        if self._closed:
            raise BaseH5Error("streamed base-HDF5 writer is closed")
        if name not in REQUIRED_GROUPS:
            raise BaseH5Error("streamed base-HDF5 matrix name is invalid")
        if name in self._written:
            raise BaseH5Error("streamed base-HDF5 matrix was already written")
        if not callable(tile_writer):
            raise BaseH5Error("streamed base-HDF5 matrix writer must be callable")
        matrix_dtype = np.dtype(dtype)
        if not np.issubdtype(matrix_dtype, np.number):
            raise BaseH5Error("streamed base-HDF5 matrix dtype must be numeric")
        shape = self._matrix_shape(name)
        if chunks is None:
            chunks = (min(shape[0], min(self._rows_per_block, 256)), min(shape[1], 1024))
        matrix_group = self._data_group.create_group(name)
        try:
            values = matrix_group.create_dataset(
                "values", shape=shape, dtype=matrix_dtype, chunks=chunks
            )
            tile_writer(values)
            values.flush()
        except BaseH5Error:
            raise
        except Exception as exc:
            raise BaseH5Error("streamed base-HDF5 matrix writer failed") from exc
        self._finalize_matrix_group(name, matrix_group, values)
        self._written.add(name)

    def _finalize_matrix_group(
        self, name: str, matrix_group: h5py.Group, values: h5py.Dataset
    ) -> None:
        for row_slice in iter_row_slices(values.shape[0], self._rows_per_block):
            slab = np.asarray(values[row_slice, :])
            if not np.all(np.isfinite(slab)):
                raise BaseH5Error(f"{name} must contain only finite values")
        row_axis_name, col_axis_name = MATRIX_AXIS_ROLES[name]
        matrix_group.attrs["shape"] = np.asarray(values.shape, dtype=np.int64)
        matrix_group.attrs["dtype"] = str(values.dtype)
        matrix_group.attrs["row_axis_name"] = row_axis_name
        matrix_group.attrs["col_axis_name"] = col_axis_name
        matrix_group.attrs["row_axis_hash"] = self.axes[row_axis_name].hash
        matrix_group.attrs["col_axis_hash"] = self.axes[col_axis_name].hash
        matrix_group.attrs["value_checksum"] = streaming_value_checksum(
            values, rows_per_block=self._rows_per_block
        )
        _string_dataset(matrix_group, "row_labels", self.axes[row_axis_name].labels)
        _string_dataset(matrix_group, "col_labels", self.axes[col_axis_name].labels)
        if name == "x":
            _string_dataset(matrix_group, "columns_values", self.axes["x_columns"].labels)

    def finalize(self) -> None:
        if self._closed:
            return
        missing = set(REQUIRED_GROUPS) - self._written
        if missing:
            raise BaseH5Error(
                "streamed base-HDF5 is missing matrix groups: "
                + ", ".join(sorted(missing))
            )
        self._handle.flush()


def _positive_streamed_block(value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or int(value) < 1:
        raise BaseH5Error("streamed rows_per_block must be a positive integer")
    return int(value)


def create_streamed_base_h5(
    output_path: str | Path,
    axes: Mapping[str, AxisSpec | Any],
    **metadata: Any,
) -> StreamedBaseH5Writer:
    """Create a context-managed writer for the public base-HDF5 schema."""

    return StreamedBaseH5Writer(output_path, axes, **metadata)


def _inspect_streamed_matrix_group(
    group: h5py.Group,
    name: str,
    axes: Mapping[str, AxisSpec],
    *,
    verify_values: bool,
    rows_per_block: int,
) -> tuple[list[int], str, str]:
    if not isinstance(group, h5py.Group):
        raise OutputValidationError(f"base HDF5 matrix group {name!r} is invalid")
    expected_datasets = {"values", "row_labels", "col_labels"}
    if name == "x":
        expected_datasets.add("columns_values")
    if set(group.keys()) != expected_datasets:
        raise OutputValidationError(
            f"base HDF5 matrix group {name!r} has wrong datasets"
        )
    row_axis_name, col_axis_name = MATRIX_AXIS_ROLES[name]
    if _decode_h5_text(group.attrs.get("row_axis_name", "")) != row_axis_name:
        raise OutputValidationError(f"base HDF5 {name} row axis is invalid")
    if _decode_h5_text(group.attrs.get("col_axis_name", "")) != col_axis_name:
        raise OutputValidationError(f"base HDF5 {name} column axis is invalid")
    if _decode_h5_text(group.attrs.get("row_axis_hash", "")) != axes[row_axis_name].hash:
        raise OutputValidationError(f"base HDF5 {name} row axis hash is invalid")
    if _decode_h5_text(group.attrs.get("col_axis_hash", "")) != axes[col_axis_name].hash:
        raise OutputValidationError(f"base HDF5 {name} column axis hash is invalid")
    _read_labels(group, "row_labels", axes[row_axis_name], group_name=name, axis_role="row")
    _read_labels(group, "col_labels", axes[col_axis_name], group_name=name, axis_role="column")
    if name == "x":
        _read_labels(group, "columns_values", axes["x_columns"], group_name=name, axis_role="x-column")
    values = group["values"]
    description = H5MatrixStore.describe(values)
    expected_shape = (len(axes[row_axis_name].labels), len(axes[col_axis_name].labels))
    if description.shape != expected_shape:
        raise OutputValidationError(
            f"base HDF5 {name} shape mismatch: expected {expected_shape}, got {description.shape}"
        )
    stored_shape = group.attrs.get("shape")
    if stored_shape is None or tuple(np.asarray(stored_shape, dtype=np.int64).tolist()) != expected_shape:
        raise OutputValidationError(f"base HDF5 {name} shape metadata is invalid")
    if _decode_h5_text(group.attrs.get("dtype", "")) != description.dtype:
        raise OutputValidationError(f"base HDF5 {name} dtype metadata is invalid")
    checksum = _decode_h5_text(group.attrs.get("value_checksum", ""))
    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise OutputValidationError(f"base HDF5 {name} value checksum is invalid")
    if verify_values:
        for row_slice in iter_row_slices(description.shape[0], rows_per_block):
            if not np.all(np.isfinite(np.asarray(values[row_slice, :]))):
                raise OutputValidationError(f"base HDF5 {name} contains non-finite values")
        if streaming_value_checksum(values, rows_per_block=rows_per_block) != checksum:
            raise OutputValidationError(f"base HDF5 {name} value checksum is invalid")
    return list(description.shape), description.dtype, checksum


def inspect_base_h5(
    path: str | Path,
    *,
    verify_values: bool = True,
    rows_per_block: int = 1024,
) -> BaseH5Inspection:
    """Inspect the public HDF5 contract without returning any matrix arrays."""

    block = _positive_streamed_block(rows_per_block)
    source = Path(path)
    try:
        with h5py.File(source, "r") as handle:
            _validate_root_metadata(handle)
            if set(handle.keys()) != {"mrio_data"}:
                raise OutputValidationError("base HDF5 has wrong top-level groups")
            data_group = handle["mrio_data"]
            if not isinstance(data_group, h5py.Group) or set(data_group.keys()) != set(REQUIRED_GROUPS):
                raise OutputValidationError("base HDF5 has wrong matrix groups")
            axes = _read_axis_manifest(handle)
            inspected = {
                name: _inspect_streamed_matrix_group(
                    data_group[name],
                    name,
                    axes,
                    verify_values=verify_values,
                    rows_per_block=block,
                )
                for name in REQUIRED_GROUPS
            }
    except OutputValidationError:
        raise
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise OutputValidationError("cannot inspect a valid base HDF5 output") from exc
    return BaseH5Inspection(
        shapes={name: item[0] for name, item in inspected.items()},
        dtypes={name: item[1] for name, item in inspected.items()},
        checksums={name: item[2] for name, item in inspected.items()},
        axes=axes,
    )


def write_base_h5(
    output_path: str | Path,
    arrays: Mapping[str, Any] | BaseMatrices | None = None,
    axes: Mapping[str, AxisSpec | Any] | None = None,
    *,
    release_version: str = "0.1.0",
    source_fingerprints: Mapping[str, str] | None = None,
    source_receipt: Mapping[str, object] | None = None,
    release_map_bindings: Mapping[str, object] | None = None,
    base_build_semantic_fingerprint: str | None = None,
    year: int | None = None,
    **explicit_arrays: Any,
) -> BaseBuildResult:
    """Write all ten groups from caller-supplied arrays.

    The writer validates shape/axis declarations and serializes values exactly;
    it deliberately performs no matrix construction or inverse calculation.
    """

    path = Path(output_path)
    if not release_version:
        raise BaseH5Error("release_version must not be empty")
    if year is not None and (isinstance(year, (bool, np.bool_)) or not isinstance(year, Integral) or int(year) < 1):
        raise BaseH5Error("year must be a positive integer")
    axis_specs = _coerce_axes(axes)
    matrices = _coerce_arrays(arrays, explicit_arrays)
    normalised = {
        name: _normalise_array(name, matrices.arrays[name], axis_specs)
        for name in REQUIRED_GROUPS
    }

    axis_manifest = {name: axis.manifest() for name, axis in axis_specs.items()}
    fingerprints = dict(source_fingerprints or {})
    try:
        for source_id in fingerprints:
            validate_runtime_source_id(source_id, field="source_fingerprints key")
    except SourceInputError as exc:
        raise BaseH5Error(str(exc)) from exc
    try:
        portable_receipt = validate_portable_receipt(source_receipt)
    except (SchemaError, ValueError) as exc:
        raise BaseH5Error(str(exc)) from exc
    portable_map_bindings: Mapping[str, object] | None = None
    if release_map_bindings is not None:
        try:
            from .release_maps import validate_release_map_bindings

            portable_map_bindings = validate_release_map_bindings(release_map_bindings)
        except Exception as exc:
            raise BaseH5Error("release map bindings are invalid") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with h5py.File(path, "w") as handle:
            handle.attrs["schema_version"] = "base-h5-1"
            handle.attrs["release_version"] = release_version
            if year is not None:
                handle.attrs["year"] = int(year)
            handle.attrs["axis_manifest"] = stable_json(axis_manifest)
            handle.attrs["source_fingerprints"] = stable_json(fingerprints)
            handle.attrs["source_receipt"] = stable_json(portable_receipt)
            if portable_map_bindings is not None:
                handle.attrs["release_map_bindings"] = stable_json(portable_map_bindings)
            if base_build_semantic_fingerprint is not None:
                if not isinstance(base_build_semantic_fingerprint, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", base_build_semantic_fingerprint):
                    raise BaseH5Error("base-build semantic fingerprint must be a SHA-256 digest")
                handle.attrs["base_build_semantic_fingerprint"] = base_build_semantic_fingerprint.lower()
            data_group = handle.create_group("mrio_data")
            for name in REQUIRED_GROUPS:
                array = normalised[name]
                row_axis_name, col_axis_name = MATRIX_AXIS_ROLES[name]
                matrix_group = data_group.create_group(name)
                matrix_group.create_dataset("values", data=array)
                matrix_group.attrs["shape"] = np.asarray(array.shape, dtype=np.int64)
                matrix_group.attrs["dtype"] = str(array.dtype)
                matrix_group.attrs["row_axis_name"] = row_axis_name
                matrix_group.attrs["col_axis_name"] = col_axis_name
                matrix_group.attrs["row_axis_hash"] = axis_specs[row_axis_name].hash
                matrix_group.attrs["col_axis_hash"] = axis_specs[col_axis_name].hash
                matrix_group.attrs["value_checksum"] = value_checksum(array)
                _string_dataset(matrix_group, "row_labels", axis_specs[row_axis_name].labels)
                _string_dataset(matrix_group, "col_labels", axis_specs[col_axis_name].labels)
                if name == "x":
                    _string_dataset(matrix_group, "columns_values", axis_specs["x_columns"].labels)
    except (OSError, TypeError, ValueError) as exc:
        raise BaseH5Error(f"failed to write base HDF5: {path.name}") from exc

    return BaseBuildResult(
        h5_path=path,
        source_fingerprints=fingerprints,
        axis_manifest=axis_manifest,
        source_receipt=portable_receipt,
    )


def build_base_h5(*args: Any, **kwargs: Any) -> BaseBuildResult:
    """Convenience entry point for :func:`write_base_h5`."""

    return write_base_h5(*args, **kwargs)


def _validate_root_metadata(handle: h5py.File) -> None:
    """Validate root metadata before matrix groups are read."""

    attrs = set(handle.attrs.keys())
    unknown = attrs - _BASE_ROOT_ATTRS
    missing = _BASE_REQUIRED_ROOT_ATTRS - attrs
    if unknown:
        raise OutputValidationError(f"base HDF5 root has unknown attributes: {sorted(unknown)}")
    if missing:
        raise OutputValidationError(f"base HDF5 root is missing attributes: {sorted(missing)}")
    if _decode_h5_text(handle.attrs.get("schema_version", "")) != "base-h5-1":
        raise OutputValidationError("base HDF5 schema version is unsupported")
    if not _decode_h5_text(handle.attrs.get("release_version", "")):
        raise OutputValidationError("base HDF5 release version is missing")
    if "year" in attrs:
        raw_year = handle.attrs["year"]
        decoded_year = raw_year.item() if isinstance(raw_year, np.generic) else raw_year
        if isinstance(decoded_year, (bool, np.bool_)) or type(decoded_year) is not int:
            raise OutputValidationError("base HDF5 year metadata is invalid")
    if "backend_identity" in attrs:
        backend = _decode_h5_text(handle.attrs["backend_identity"])
        if backend not in {"numpy", "cupy-managed", "hdf5-schur-cupy"}:
            raise OutputValidationError("base HDF5 backend identity is invalid")
    if "profile" in attrs:
        profile = _decode_h5_text(handle.attrs["profile"])
        if profile not in {"production", "test-fixture"}:
            raise OutputValidationError("base HDF5 profile is invalid")
    if "base_build_semantic_fingerprint" in attrs:
        semantic = _decode_h5_text(handle.attrs["base_build_semantic_fingerprint"])
        if not re.fullmatch(r"[0-9a-fA-F]{64}", semantic):
            raise OutputValidationError("base HDF5 semantic fingerprint is invalid")
    try:
        json.loads(_decode_h5_text(handle.attrs["axis_manifest"]))
        fingerprints = json.loads(_decode_h5_text(handle.attrs["source_fingerprints"]))
        json.loads(_decode_h5_text(handle.attrs["source_receipt"]))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise OutputValidationError("base HDF5 root JSON metadata is invalid") from exc
    if not isinstance(fingerprints, dict):
        raise OutputValidationError("base HDF5 source fingerprints are invalid")
    try:
        for source_id in fingerprints:
            validate_runtime_source_id(source_id, field="source_fingerprints key")
    except SourceInputError as exc:
        raise OutputValidationError(str(exc)) from exc
    if "release_map_bindings" in attrs:
        try:
            from .release_maps import validate_release_map_bindings

            bindings = json.loads(_decode_h5_text(handle.attrs["release_map_bindings"]))
            validate_release_map_bindings(
                bindings,
                release_version=_decode_h5_text(handle.attrs["release_version"]),
            )
        except Exception as exc:
            raise OutputValidationError("base HDF5 release map bindings are invalid") from exc


def read_base_h5_manifest(path: str | Path) -> dict[str, object]:
    """Read only portable schema metadata from a base-H5 output."""

    with h5py.File(path, "r") as handle:
        raw_manifest = handle.attrs.get("axis_manifest", "{}")
        if isinstance(raw_manifest, bytes):
            raw_manifest = raw_manifest.decode("utf-8")
        return {
            "schema_version": str(handle.attrs.get("schema_version", "")),
            "release_version": str(handle.attrs.get("release_version", "")),
            "axis_manifest": json.loads(str(raw_manifest)),
        }


_AXIS_NAMES = frozenset({"sector_country", "final_demand", "stressor", "x_columns"})


def _decode_h5_text(value: Any) -> str:
    """Decode scalar HDF5 text attributes and string dataset values."""

    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    if isinstance(value, np.str_):
        return str(value)
    return str(value)


def _read_axis_manifest(handle: h5py.File) -> dict[str, AxisSpec]:
    raw_manifest = handle.attrs.get("axis_manifest")
    if raw_manifest is None:
        raise OutputValidationError("base HDF5 is missing axis manifest")
    try:
        manifest = json.loads(_decode_h5_text(raw_manifest))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise OutputValidationError("base HDF5 axis manifest is not valid JSON") from exc
    if not isinstance(manifest, dict) or set(manifest) != _AXIS_NAMES:
        raise OutputValidationError(
            "base HDF5 axis manifest must declare exactly the required axes"
        )

    axes: dict[str, AxisSpec] = {}
    for name in sorted(_AXIS_NAMES):
        entry = manifest[name]
        if not isinstance(entry, dict):
            raise OutputValidationError(f"axis manifest entry {name!r} is invalid")
        if entry.get("name") != name:
            raise OutputValidationError(f"axis manifest name mismatch for {name!r}")
        labels = entry.get("labels")
        if not isinstance(labels, list) or not labels:
            raise OutputValidationError(f"axis manifest labels are invalid for {name!r}")
        try:
            axis = AxisSpec(name, labels)
        except (TypeError, ValueError) as exc:
            raise OutputValidationError(f"axis manifest labels are invalid for {name!r}") from exc
        if entry.get("length") != len(axis.labels):
            raise OutputValidationError(f"axis manifest length mismatch for {name!r}")
        if entry.get("hash") != axis.hash:
            raise OutputValidationError(f"axis manifest hash mismatch for {name!r}")
        if len(set(stable_json(label) for label in axis.labels)) != len(axis.labels):
            raise OutputValidationError(f"axis manifest contains duplicate labels for {name!r}")
        axes[name] = axis
    return axes


def _expected_label_text(label: Any) -> str:
    if isinstance(label, (tuple, list, dict)):
        return stable_json(label)
    return str(label)


def _read_labels(
    group: h5py.Group,
    dataset_name: str,
    axis: AxisSpec,
    *,
    group_name: str,
    axis_role: str,
) -> None:
    if dataset_name not in group:
        raise OutputValidationError(
            f"base HDF5 group {group_name!r} is missing {axis_role} labels"
        )
    dataset = group[dataset_name]
    labels = np.asarray(dataset[()])
    if labels.ndim != 1 or len(labels) != len(axis.labels):
        raise OutputValidationError(
            f"base HDF5 group {group_name!r} has invalid {axis_role} label shape"
        )
    for position, (actual, expected) in enumerate(zip(labels.tolist(), axis.labels)):
        actual_text = _decode_h5_text(actual)
        if actual_text != _expected_label_text(expected):
            raise OutputValidationError(
                f"base HDF5 group {group_name!r} has an invalid {axis_role} label "
                f"at position {position}"
            )


def _read_matrix_group(
    group: h5py.Group,
    name: str,
    axes: Mapping[str, AxisSpec],
) -> np.ndarray:
    if not isinstance(group, h5py.Group):
        raise OutputValidationError(f"base HDF5 matrix group {name!r} is invalid")
    expected_datasets = {"values", "row_labels", "col_labels"}
    if name == "x":
        expected_datasets.add("columns_values")
    if set(group.keys()) != expected_datasets:
        raise OutputValidationError(
            f"base HDF5 matrix group {name!r} has wrong datasets"
        )
    row_axis_name, col_axis_name = MATRIX_AXIS_ROLES[name]
    if _decode_h5_text(group.attrs.get("row_axis_name", "")) != row_axis_name:
        raise OutputValidationError(f"base HDF5 {name} row axis is invalid")
    if _decode_h5_text(group.attrs.get("col_axis_name", "")) != col_axis_name:
        raise OutputValidationError(f"base HDF5 {name} column axis is invalid")
    if _decode_h5_text(group.attrs.get("row_axis_hash", "")) != axes[row_axis_name].hash:
        raise OutputValidationError(f"base HDF5 {name} row axis hash is invalid")
    if _decode_h5_text(group.attrs.get("col_axis_hash", "")) != axes[col_axis_name].hash:
        raise OutputValidationError(f"base HDF5 {name} column axis hash is invalid")

    _read_labels(
        group,
        "row_labels",
        axes[row_axis_name],
        group_name=name,
        axis_role="row",
    )
    _read_labels(
        group,
        "col_labels",
        axes[col_axis_name],
        group_name=name,
        axis_role="column",
    )
    if name == "x":
        _read_labels(
            group,
            "columns_values",
            axes["x_columns"],
            group_name=name,
            axis_role="x-column",
        )

    values = np.asarray(group["values"][()])
    if not np.issubdtype(values.dtype, np.number):
        raise OutputValidationError(f"base HDF5 {name} values are not numeric")
    expected_shape = (len(axes[row_axis_name].labels), len(axes[col_axis_name].labels))
    if values.ndim != 2 or tuple(values.shape) != expected_shape:
        raise OutputValidationError(
            f"base HDF5 {name} shape mismatch: expected {expected_shape}, got {values.shape}"
        )
    stored_shape = group.attrs.get("shape")
    if stored_shape is None or tuple(np.asarray(stored_shape, dtype=np.int64).tolist()) != expected_shape:
        raise OutputValidationError(f"base HDF5 {name} shape metadata is invalid")
    if _decode_h5_text(group.attrs.get("dtype", "")) != str(values.dtype):
        raise OutputValidationError(f"base HDF5 {name} dtype metadata is invalid")
    if not np.all(np.isfinite(values)):
        raise OutputValidationError(f"base HDF5 {name} contains non-finite values")
    if _decode_h5_text(group.attrs.get("value_checksum", "")) != value_checksum(values):
        raise OutputValidationError(f"base HDF5 {name} value checksum is invalid")
    return values


def read_base_h5(path: str | Path) -> tuple[BaseMatrices, dict[str, AxisSpec]]:
    """Read and fail-closed validate a public base-HDF5 output.

    The reader verifies groups, axis declarations, labels, dimensions,
    metadata, checksums, and finite numeric values before returning arrays.
    No matrix is inferred or recomputed from another group.
    """

    source = Path(path)
    try:
        with h5py.File(source, "r") as handle:
            _validate_root_metadata(handle)
            if set(handle.keys()) != {"mrio_data"}:
                raise OutputValidationError("base HDF5 has wrong top-level groups")
            data_group = handle["mrio_data"]
            if not isinstance(data_group, h5py.Group):
                raise OutputValidationError("base HDF5 mrio_data group is invalid")
            if set(data_group.keys()) != set(REQUIRED_GROUPS):
                raise OutputValidationError("base HDF5 has wrong matrix groups")
            axes = _read_axis_manifest(handle)
            arrays = {
                name: _read_matrix_group(data_group[name], name, axes)
                for name in REQUIRED_GROUPS
            }

            raw_fingerprints = handle.attrs.get("source_fingerprints", "{}")
            try:
                fingerprints = json.loads(_decode_h5_text(raw_fingerprints))
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise OutputValidationError(
                    "base HDF5 source fingerprints are not valid JSON"
                ) from exc
            if not isinstance(fingerprints, dict):
                raise OutputValidationError("base HDF5 source fingerprints are invalid")

            raw_receipt = handle.attrs.get("source_receipt", "{}")
            try:
                receipt = json.loads(_decode_h5_text(raw_receipt))
                validate_portable_receipt(receipt)
            except (TypeError, ValueError, json.JSONDecodeError, SchemaError) as exc:
                raise OutputValidationError(
                    "base HDF5 source receipt is invalid"
                ) from exc
    except OutputValidationError:
        raise
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise OutputValidationError(
            f"cannot read a valid base HDF5 output: {source.name}"
        ) from exc
    return BaseMatrices(arrays), axes
