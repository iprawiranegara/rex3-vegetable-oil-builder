"""Disk-backed public base-HDF5 construction.

This module is the production alternative to the ndarray-oriented
``build_base_from_config`` function.  It validates raw declarations first,
then reads one raw matrix at a time through row slabs and writes the unchanged
public HDF5 matrix groups directly.  It deliberately keeps the small ndarray
path available for synthetic fixtures and diagnostics.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import os
from numbers import Integral
from pathlib import Path
import tempfile
from typing import Any

import h5py
import numpy as np

from .base_build import (
    BASE_BUILD_PROFILE_VALUES,
    BASE_BUILD_RELEASE_VERSION,
    PRODUCTION_STRESSOR_COUNT,
    _BASE_CONFIG_FIELDS,
    _BASE_OUTPUT_THRESHOLD,
    _MATRIX_KEYS,
    _axis_labels,
    _check,
    _config_object,
    _dimensions,
    _ghg_declaration_with_path,
    _ghg_label_count,
    _identity_from_config,
    _matrix_declarations,
    _native_int,
    _path_from,
    _profile_dimensions,
    _public_text,
    _receipt_payload,
    _resolved_semantic_payload,
    _semantic_fingerprint,
    _shape,
    _source_entries,
    _validate_production_axes,
    write_base_build_receipt,
    validate_base_build_receipt,
)
from .base_h5 import create_streamed_base_h5, inspect_base_h5
from .errors import InversionError, RawInputError
from .matrix_store import copy_dataset_by_tiles, iter_row_slices
from .raw_input import (
    RawInputResult,
    RawMatrixDeclaration,
    _load_variable,
    _normalise_orientation,
)
from .receipt import derive_output_identity
from .schema import AxisSpec, MATRIX_AXIS_ROLES, REQUIRED_GROUPS, stable_json
from .source_register import SourceRegister, validate_source_register
from .streamed_inverse import (
    Hdf5SchurOptions,
    ensure_hdf5_schur_scratch,
    estimate_hdf5_schur_scratch_bytes,
    invert_hdf5_schur,
    sample_hdf5_inverse_residuals,
)


_STAGED_BACKEND = "hdf5-schur-cupy"
_STAGED_CONFIG_FIELDS = frozenset(
    {
        "scratch_directory",
        "rows_per_block",
        "tile_dimension",
        "leaf_dimension",
        "inverse_residual_sample_count",
    }
)


@dataclass(frozen=True)
class StagedBuildOptions:
    """Explicit bounded-memory settings for one disk-backed base build."""

    inverse: Hdf5SchurOptions
    rows_per_block: int
    inverse_residual_sample_count: int


@dataclass(frozen=True)
class StreamedBaseBuildResult:
    """Local paths and portable metadata from a completed streamed build."""

    h5_path: Path
    receipt_path: Path
    receipt: Mapping[str, Any]
    axes: Mapping[str, AxisSpec]
    backend_identity: str = _STAGED_BACKEND

    def __post_init__(self) -> None:
        object.__setattr__(self, "h5_path", Path(self.h5_path))
        object.__setattr__(self, "receipt_path", Path(self.receipt_path))


@dataclass(frozen=True)
class _MatrixSource:
    declaration: RawMatrixDeclaration
    source_shape: tuple[int, int]
    final_shape: tuple[int, int]
    dtype: np.dtype
    orientation: str
    receipt: Mapping[str, object]


def _positive_integer(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
        raise ValueError(f"{field} must be a positive integer")
    return int(value)


def staged_options_from_config(
    config: Mapping[str, Any],
    *,
    config_path: Path | None,
) -> StagedBuildOptions:
    raw = config.get("staged_hdf5")
    if not isinstance(raw, Mapping):
        raise ValueError("hdf5-schur-cupy requires a staged_hdf5 configuration object")
    unknown = set(raw) - _STAGED_CONFIG_FIELDS
    if unknown:
        raise ValueError(f"staged_hdf5 contains unsupported fields: {sorted(unknown)}")
    if "scratch_directory" not in raw:
        raise ValueError("staged_hdf5 must declare scratch_directory")
    scratch = _path_from(raw["scratch_directory"], field="staged_hdf5 scratch_directory", config_path=config_path)
    return StagedBuildOptions(
        inverse=Hdf5SchurOptions(
            scratch_directory=scratch,
            tile_dimension=_positive_integer(raw.get("tile_dimension", 256), field="staged_hdf5 tile_dimension"),
            leaf_dimension=_positive_integer(raw.get("leaf_dimension", 1024), field="staged_hdf5 leaf_dimension"),
        ),
        rows_per_block=_positive_integer(raw.get("rows_per_block", 256), field="staged_hdf5 rows_per_block"),
        inverse_residual_sample_count=_positive_integer(
            raw.get("inverse_residual_sample_count", 16),
            field="staged_hdf5 inverse_residual_sample_count",
        ),
    )


def _canonical_source_variable(variable: str) -> str:
    return {
        "T_REX3": "T",
        "Z_REX3": "Z",
        "Y_REX3": "Y",
        "Q_REX3": "Q",
    }.get(variable, variable)


def _matrix_source_metadata(declaration: RawMatrixDeclaration) -> _MatrixSource:
    """Inspect a declared source without materializing a primary matrix."""

    path = declaration.path
    if not path.is_file():
        raise RawInputError(f"missing raw input: {path.name}")
    orientation = _normalise_orientation(declaration.orientation)
    if h5py.is_hdf5(path):
        try:
            with h5py.File(path, "r") as handle:
                if declaration.variable_name not in handle:
                    raise RawInputError(
                        f"variable {declaration.variable_name!r} not found in {path.name}"
                    )
                source = handle[declaration.variable_name]
                if not isinstance(source, h5py.Dataset):
                    raise RawInputError("raw matrix variable must be an HDF5 dataset")
                source_shape = tuple(int(item) for item in source.shape)
                dtype = np.dtype(source.dtype)
        except RawInputError:
            raise
        except (OSError, TypeError, ValueError) as exc:
            raise RawInputError(f"cannot read variable {declaration.variable_name}: {path.name}") from exc
    else:
        # Non-HDF5 test fixtures are staged below.  Their small source metadata
        # still has to be checked before any public output is created.
        values = np.asarray(_load_variable(path, declaration.variable_name))
        source_shape = tuple(int(item) for item in values.shape)
        dtype = np.dtype(values.dtype)
    if len(source_shape) != 2:
        raise RawInputError(
            f"{declaration.matrix_name} source must be two-dimensional, got {len(source_shape)}D"
        )
    if declaration.source_shape is not None and source_shape != declaration.source_shape:
        raise RawInputError(
            f"source shape mismatch for {declaration.source_id}: "
            f"expected {declaration.source_shape}, got {source_shape}"
        )
    if declaration.dtype is not None and dtype != np.dtype(declaration.dtype):
        raise RawInputError(
            f"source dtype mismatch for {declaration.source_id}: "
            f"expected {np.dtype(declaration.dtype)}, got {dtype}"
        )
    if not np.issubdtype(dtype, np.number):
        raise RawInputError(f"{declaration.matrix_name} source must have a numeric dtype")
    final_shape = source_shape[::-1] if orientation == "transpose" else source_shape
    receipt = {
        "source_id": declaration.source_id,
        "source_variable": _canonical_source_variable(declaration.variable_name),
        "source_file": path.name,
        "source_shape": list(source_shape),
        "final_shape": list(final_shape),
        "dtype": str(dtype),
        "orientation": orientation,
    }
    return _MatrixSource(
        declaration=declaration,
        source_shape=source_shape,
        final_shape=final_shape,
        dtype=dtype,
        orientation=orientation,
        receipt=receipt,
    )


class PrimaryMatrixStage:
    """Short-lived, row-friendly copies of declared primary matrices.

    Some valid HDF5 sources are compressed in column-oriented chunks. The base
    build consumes row slabs, so this cache reads every source chunk once and
    rewrites it to a bounded tile layout before any output calculation. It
    lives only in the user-selected scratch directory and is removed when the
    build transaction ends.
    """

    def __init__(self, options: StagedBuildOptions, *, profile: str = "production") -> None:
        self._options = options
        self._profile = profile
        self._temporary: tempfile.TemporaryDirectory[str] | None = None
        self._paths: dict[tuple[str, str], Path] = {}

    def __enter__(self) -> PrimaryMatrixStage:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def start(self) -> None:
        if self._temporary is None:
            self._temporary = tempfile.TemporaryDirectory(
                prefix="rex3-primary-stage-",
                dir=self._options.inverse.scratch_directory,
            )

    def close(self) -> None:
        temporary = self._temporary
        self._temporary = None
        self._paths.clear()
        if temporary is not None:
            temporary.cleanup()

    @property
    def _directory(self) -> Path:
        if self._temporary is None:
            raise RuntimeError("primary matrix stage has not been started")
        return Path(self._temporary.name)

    @staticmethod
    def _cache_key(metadata: _MatrixSource) -> tuple[str, str]:
        return (str(metadata.declaration.path), metadata.declaration.variable_name)

    @staticmethod
    def _validate_open_source(source: h5py.Dataset, metadata: _MatrixSource) -> None:
        if tuple(int(item) for item in source.shape) != metadata.source_shape:
            raise RawInputError("raw matrix source changed after preflight")
        if np.dtype(source.dtype) != metadata.dtype:
            raise RawInputError("raw matrix source changed after preflight")

    def _write_dataset_stage(
        self,
        source: h5py.Dataset,
        destination: Path,
        metadata: _MatrixSource,
    ) -> None:
        self._validate_open_source(source, metadata)
        rows, columns = metadata.source_shape
        row_chunk = min(rows, self._options.rows_per_block)
        column_chunk = min(columns, self._options.inverse.tile_dimension)
        source_row_span = source.chunks[0] if source.chunks is not None else row_chunk
        with h5py.File(destination, "w") as handle:
            staged = handle.create_dataset(
                "values",
                shape=metadata.source_shape,
                dtype=metadata.dtype,
                chunks=(row_chunk, column_chunk),
            )
            for row_slice in iter_row_slices(rows, source_row_span):
                for column_slice in iter_row_slices(columns, column_chunk):
                    staged[row_slice, column_slice] = source[row_slice, column_slice]

    def _stage_source(self, metadata: _MatrixSource, destination: Path) -> None:
        path = metadata.declaration.path
        if h5py.is_hdf5(path):
            try:
                with h5py.File(path, "r") as handle:
                    if metadata.declaration.variable_name not in handle:
                        raise RawInputError("raw matrix variable disappeared after preflight")
                    source = handle[metadata.declaration.variable_name]
                    if not isinstance(source, h5py.Dataset):
                        raise RawInputError("raw matrix variable must be an HDF5 dataset")
                    self._write_dataset_stage(source, destination, metadata)
            except RawInputError:
                raise
            except (OSError, TypeError, ValueError) as exc:
                raise RawInputError("cannot stage a declared raw matrix source") from exc
            return
        if self._profile == "production":
            raise RawInputError(
                "hdf5-schur-cupy production inputs must be sliceable HDF5-backed sources"
            )
        try:
            values = np.asarray(_load_variable(path, metadata.declaration.variable_name))
            if tuple(int(item) for item in values.shape) != metadata.source_shape or np.dtype(values.dtype) != metadata.dtype:
                raise RawInputError("raw matrix source changed after preflight")
            with h5py.File(destination, "w") as handle:
                staged = handle.create_dataset(
                    "values",
                    shape=metadata.source_shape,
                    dtype=metadata.dtype,
                    chunks=(
                        min(metadata.source_shape[0], self._options.rows_per_block),
                        min(metadata.source_shape[1], self._options.inverse.tile_dimension),
                    ),
                )
                for row_slice in iter_row_slices(metadata.source_shape[0], self._options.rows_per_block):
                    staged[row_slice, :] = values[row_slice, :]
        except RawInputError:
            raise
        except (OSError, TypeError, ValueError) as exc:
            raise RawInputError("cannot stage a declared raw matrix source") from exc

    @contextmanager
    def open(self, metadata: _MatrixSource) -> Iterator[h5py.Dataset]:
        """Yield the one cached, re-chunked copy for a declared source."""

        key = self._cache_key(metadata)
        stage_path = self._paths.get(key)
        if stage_path is None:
            stage_path = self._directory / f"matrix-{len(self._paths):03d}.h5"
            self._stage_source(metadata, stage_path)
            self._paths[key] = stage_path
        try:
            handle = h5py.File(stage_path, "r")
            source = handle["values"]
            if not isinstance(source, h5py.Dataset):
                raise RawInputError("staged raw matrix values are missing")
            self._validate_open_source(source, metadata)
        except RawInputError:
            raise
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise RawInputError("cannot reopen a staged raw matrix source") from exc
        try:
            yield source
        finally:
            handle.close()


@contextmanager
def _open_matrix_source(
    metadata: _MatrixSource,
    *,
    options: StagedBuildOptions,
    profile: str,
    primary_stage: PrimaryMatrixStage | None = None,
) -> Iterator[h5py.Dataset]:
    """Yield a sliceable dataset, staging only non-production fixture inputs."""

    if primary_stage is not None:
        with primary_stage.open(metadata) as source:
            yield source
        return
    path = metadata.declaration.path
    if h5py.is_hdf5(path):
        try:
            with h5py.File(path, "r") as handle:
                dataset = handle[metadata.declaration.variable_name]
                if not isinstance(dataset, h5py.Dataset):
                    raise RawInputError("raw matrix variable must be an HDF5 dataset")
                if tuple(int(item) for item in dataset.shape) != metadata.source_shape or np.dtype(dataset.dtype) != metadata.dtype:
                    raise RawInputError("raw matrix source changed after preflight")
                yield dataset
        except RawInputError:
            raise
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise RawInputError("cannot reopen a declared raw matrix source") from exc
        return
    if profile == "production":
        raise RawInputError(
            "hdf5-schur-cupy production inputs must be sliceable HDF5-backed sources"
        )
    descriptor = None
    stage_path: Path | None = None
    try:
        values = np.asarray(_load_variable(path, metadata.declaration.variable_name))
        if tuple(int(item) for item in values.shape) != metadata.source_shape or np.dtype(values.dtype) != metadata.dtype:
            raise RawInputError("raw matrix source changed after preflight")
        descriptor, temporary = tempfile.mkstemp(
            prefix="rex3-raw-stage-",
            suffix=".h5",
            dir=options.inverse.scratch_directory,
        )
        os.close(descriptor)
        descriptor = None
        stage_path = Path(temporary)
        with h5py.File(stage_path, "w") as handle:
            rows, columns = metadata.source_shape
            staged = handle.create_dataset(
                "values",
                shape=metadata.source_shape,
                dtype=metadata.dtype,
                chunks=(min(rows, options.rows_per_block), min(columns, options.inverse.tile_dimension)),
            )
            for row_slice in iter_row_slices(rows, options.rows_per_block):
                staged[row_slice, :] = values[row_slice, :]
        with h5py.File(stage_path, "r") as handle:
            yield handle["values"]
    except RawInputError:
        raise
    except (OSError, TypeError, ValueError) as exc:
        raise RawInputError("cannot stage a declared raw matrix source") from exc
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        if stage_path is not None:
            try:
                stage_path.unlink(missing_ok=True)
            except OSError:
                pass


def _oriented_rows(
    dataset: h5py.Dataset,
    metadata: _MatrixSource,
    row_slice: slice,
) -> np.ndarray:
    if metadata.orientation == "as_is":
        values = np.asarray(dataset[row_slice, :], dtype=np.float64)
    else:
        values = np.asarray(dataset[:, row_slice], dtype=np.float64).T
    if not np.all(np.isfinite(values)):
        raise RawInputError(f"{metadata.declaration.matrix_name} values must be finite numeric data")
    return values


def _copy_oriented_source(
    metadata: _MatrixSource,
    destination: h5py.Dataset,
    *,
    options: StagedBuildOptions,
    profile: str,
    primary_stage: PrimaryMatrixStage | None = None,
) -> None:
    if tuple(int(item) for item in destination.shape) != metadata.final_shape:
        raise RawInputError("raw source shape does not match its destination matrix")
    with _open_matrix_source(
        metadata,
        options=options,
        profile=profile,
        primary_stage=primary_stage,
    ) as source:
        for row_slice in iter_row_slices(destination.shape[0], options.rows_per_block):
            destination[row_slice, :] = _oriented_rows(source, metadata, row_slice)


def _output_vector(
    z_source: _MatrixSource,
    y_source: _MatrixSource,
    *,
    options: StagedBuildOptions,
    profile: str,
    primary_stage: PrimaryMatrixStage | None = None,
) -> np.ndarray:
    if z_source.final_shape[0] != y_source.final_shape[0]:
        raise RawInputError("Z and Y sources have incompatible output rows")
    output = np.zeros(z_source.final_shape[0], dtype=np.float64)
    with _open_matrix_source(
        z_source,
        options=options,
        profile=profile,
        primary_stage=primary_stage,
    ) as z_values, _open_matrix_source(
        y_source,
        options=options,
        profile=profile,
        primary_stage=primary_stage,
    ) as y_values:
        for row_slice in iter_row_slices(output.shape[0], options.rows_per_block):
            output[row_slice] = (
                _oriented_rows(z_values, z_source, row_slice).sum(axis=1)
                + _oriented_rows(y_values, y_source, row_slice).sum(axis=1)
            )
    if not np.all(np.isfinite(output)):
        raise RawInputError("declared raw matrices produced non-finite total output")
    return output


def _safe_output(output: np.ndarray) -> np.ndarray:
    values = np.asarray(output, dtype=np.float64).reshape(-1)
    return np.where(values >= _BASE_OUTPUT_THRESHOLD, values, np.nan)


def _write_a(destination: h5py.Dataset, source: h5py.Dataset, safe_output: np.ndarray, rows_per_block: int) -> None:
    for row_slice in iter_row_slices(destination.shape[0], rows_per_block):
        values = np.asarray(source[row_slice, :], dtype=np.float64)
        destination[row_slice, :] = np.divide(
            values,
            safe_output.reshape(1, -1),
            out=np.zeros_like(values),
            where=np.isfinite(safe_output).reshape(1, -1),
        )


def _write_b(destination: h5py.Dataset, source: h5py.Dataset, safe_output: np.ndarray, rows_per_block: int) -> None:
    for row_slice in iter_row_slices(destination.shape[0], rows_per_block):
        values = np.asarray(source[row_slice, :], dtype=np.float64)
        denominator = safe_output[row_slice].reshape(-1, 1)
        destination[row_slice, :] = np.divide(
            values,
            denominator,
            out=np.zeros_like(values),
            where=np.isfinite(denominator),
        )


def _write_s(destination: h5py.Dataset, source: h5py.Dataset, safe_output: np.ndarray, rows_per_block: int) -> None:
    for row_slice in iter_row_slices(destination.shape[0], rows_per_block):
        values = np.asarray(source[row_slice, :], dtype=np.float64)
        destination[row_slice, :] = np.divide(
            values,
            safe_output.reshape(1, -1),
            out=np.zeros_like(values),
            where=np.isfinite(safe_output).reshape(1, -1),
        )


def _matrix_shapes(axes: Mapping[str, AxisSpec]) -> dict[str, tuple[int, int]]:
    return {
        name: (
            len(axes[MATRIX_AXIS_ROLES[name][0]].labels),
            len(axes[MATRIX_AXIS_ROLES[name][1]].labels),
        )
        for name in REQUIRED_GROUPS
    }


def _sample_indices(dimension: int, requested: int) -> tuple[int, ...]:
    count = min(dimension, requested)
    if count == 1:
        return (0,)
    return tuple(sorted({int(round(index * (dimension - 1) / (count - 1))) for index in range(count)}))


def _ensure_production_cuda() -> None:
    """Fail before output creation when the declared CuPy backend is unavailable."""

    try:
        import cupy as cp  # type: ignore[import-not-found]

        if int(cp.cuda.runtime.getDeviceCount()) < 1:
            raise RuntimeError("no CUDA device is visible")
    except Exception as exc:
        raise InversionError(
            "hdf5-schur-cupy requires a usable CUDA device before output creation"
        ) from exc


def _production_primary_hdf5_sources(
    profile: str,
    declarations: Sequence[RawMatrixDeclaration],
) -> None:
    """Require sliceable storage only for the production-scale matrices.

    The GHG extension is a small publisher MAT input and is validated by the
    existing declaration reader.  Requiring it to be HDF5 would reject a valid
    source without reducing the memory bound of the large-matrix route.
    """

    if profile != "production":
        return
    if any(not h5py.is_hdf5(declaration.path) for declaration in declarations):
        raise RawInputError(
            "hdf5-schur-cupy production primary matrices must be sliceable HDF5-backed sources"
        )


def build_streamed_base_from_config(
    config_path: str | Path | Mapping[str, Any],
    output_path: str | Path,
    receipt_path: str | Path,
) -> StreamedBaseBuildResult:
    """Build the public base HDF5 through disk-backed tiles and Schur inverses."""

    config = _config_object(config_path)
    config_file = Path(config_path) if not isinstance(config_path, Mapping) else None
    unknown = set(config) - _BASE_CONFIG_FIELDS
    if unknown:
        raise ValueError(f"base-build configuration contains unsupported fields: {sorted(unknown)}")
    year = config.get("year", 2022)
    if type(year) is not int or year != 2022:
        raise ValueError("base build year must be 2022")
    profile = config.get("profile", "test-fixture")
    if profile not in BASE_BUILD_PROFILE_VALUES:
        raise ValueError("base build profile must be 'production' or 'test-fixture'")
    if config.get("backend") != _STAGED_BACKEND:
        raise ValueError("disk-backed base build requires backend hdf5-schur-cupy")
    release_version = _public_text(config.get("release_version", "0.1.0"), field="release_version")
    if release_version != BASE_BUILD_RELEASE_VERSION:
        raise ValueError(f"base-build release_version must be {BASE_BUILD_RELEASE_VERSION}")
    if "tolerance" not in config:
        raise ValueError("base build configuration must declare tolerance")
    tolerance = config["tolerance"]
    if isinstance(tolerance, (bool, np.bool_)) or not isinstance(tolerance, (int, float)) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    options = staged_options_from_config(config, config_path=config_file)
    destination = Path(output_path)
    receipt_destination = Path(receipt_path)
    if destination.exists():
        raise ValueError("streamed base-HDF5 output already exists")

    register, source_details = _source_entries(config, config_path=config_file)
    declarations = _matrix_declarations(config, config_path=config_file, register=register)
    axes = _axis_labels(config, config_path=config_file, register=register, dimensions=_dimensions(config))
    dimensions = {
        "sector_country": len(axes["sector_country"].labels),
        "final_demand": len(axes["final_demand"].labels),
        "stressor": len(axes["stressor"].labels),
    }
    _profile_dimensions(profile, dimensions)
    release_bindings = config.get("release_map_bindings")
    if profile == "production":
        country_order = _validate_production_axes(axes)
        from .release_maps import load_release_map_bindings, validate_release_map_bindings

        try:
            if release_bindings is None:
                release_bindings = load_release_map_bindings(
                    None,
                    release_version=release_version,
                    country_order=country_order,
                )
            elif not isinstance(release_bindings, Mapping):
                raise ValueError("production release_map_bindings must be an object")
            release_bindings = validate_release_map_bindings(
                release_bindings,
                release_version=release_version,
                country_order=country_order,
            )
        except Exception as exc:
            raise ValueError("production release map bindings do not match the extracted country order") from exc
        extension_count = _ghg_label_count(
            config,
            config_path=config_file,
            register=register,
            dimensions=dimensions,
        )
        if dimensions["stressor"] + extension_count != PRODUCTION_STRESSOR_COUNT:
            raise ValueError("production base stressor count plus GHG extension must equal 24")
    elif isinstance(release_bindings, Mapping):
        from .release_maps import validate_release_map_bindings

        release_bindings = validate_release_map_bindings(
            release_bindings,
            release_version=release_version,
        )

    source_fingerprints = validate_source_register(register)
    matrix_sources = {
        declaration.matrix_name: _matrix_source_metadata(declaration)
        for declaration in declarations
    }
    if set(matrix_sources) != set(_MATRIX_KEYS):
        raise RawInputError("streamed base build requires exactly Z, Y, and Q sources")
    expected_shapes = {
        "Z": (dimensions["sector_country"], dimensions["sector_country"]),
        "Y": (dimensions["sector_country"], dimensions["final_demand"]),
        "Q": (dimensions["stressor"], dimensions["sector_country"]),
    }
    for name, source in matrix_sources.items():
        if source.final_shape != expected_shapes[name]:
            raise RawInputError(
                f"{name} dimensions do not match declared axes: expected {expected_shapes[name]}, got {source.final_shape}"
            )
    _production_primary_hdf5_sources(profile, declarations)
    primary_stage_bytes = sum(
        source.source_shape[0] * source.source_shape[1] * source.dtype.itemsize
        for source in matrix_sources.values()
    )
    ensure_hdf5_schur_scratch(
        options.inverse,
        required_bytes=(
            estimate_hdf5_schur_scratch_bytes(dimensions["sector_country"])
            + primary_stage_bytes
        ),
    )
    if profile == "production":
        _ensure_production_cuda()

    primary_stage = PrimaryMatrixStage(options, profile=profile)
    try:
        primary_stage.start()
        total_output = _output_vector(
            matrix_sources["Z"],
            matrix_sources["Y"],
            options=options,
            profile=profile,
            primary_stage=primary_stage,
        )
        extension, extension_labels, extension_manifest = _ghg_declaration_with_path(
            config,
            config_path=config_file,
            register=register,
            dimensions=dimensions,
            x=total_output.reshape(-1, 1),
        )
    except Exception:
        primary_stage.close()
        raise
    try:
        if len(axes["stressor"].labels) != matrix_sources["Q"].final_shape[0]:
            raise RawInputError("base stressor labels do not match Q rows")
        combined_labels = tuple(axes["stressor"].labels) + tuple(extension_labels)
        if len({stable_json(item) for item in combined_labels}) != len(combined_labels):
            raise RawInputError("base and GHG stressor labels must be duplicate-free")
        result_axes = dict(axes)
        result_axes["stressor"] = AxisSpec("stressor", combined_labels)
        raw_receipt = {name: dict(source.receipt) for name, source in matrix_sources.items()}
        raw = RawInputResult(matrices={}, receipt=raw_receipt, source_fingerprints=source_fingerprints)
        numerical_manifest = {"ghg_extension": extension_manifest, "backend": _STAGED_BACKEND}
        semantic_payload = _resolved_semantic_payload(
            raw=raw,
            declarations=declarations,
            source_fingerprints=source_fingerprints,
            numerical_manifest=numerical_manifest,
            source_details=source_details,
        )
        semantic_fingerprint = _semantic_fingerprint(semantic_payload)
        safe_output = _safe_output(total_output)
        samples = _sample_indices(dimensions["sector_country"], options.inverse_residual_sample_count)
    except Exception:
        primary_stage.close()
        raise

    receipt_written: Mapping[str, Any] | None = None
    try:
        with create_streamed_base_h5(
            destination,
            result_axes,
            release_version=release_version,
            source_fingerprints=source_fingerprints,
            source_receipt=raw_receipt,
            release_map_bindings=release_bindings,
            base_build_semantic_fingerprint=semantic_fingerprint,
            year=2022,
            backend_identity=_STAGED_BACKEND,
            profile=profile,
            rows_per_block=options.rows_per_block,
        ) as writer:
            writer.write_matrix(
                "Z",
                lambda target: _copy_oriented_source(
                    matrix_sources["Z"],
                    target,
                    options=options,
                    profile=profile,
                    primary_stage=primary_stage,
                ),
            )
            writer.write_matrix(
                "Y",
                lambda target: _copy_oriented_source(
                    matrix_sources["Y"],
                    target,
                    options=options,
                    profile=profile,
                    primary_stage=primary_stage,
                ),
            )
            writer.write_matrix(
                "x",
                lambda target: _write_total_output(
                    target, total_output, options.rows_per_block
                ),
            )
            writer.write_matrix(
                "A",
                lambda target: _write_a(
                    target,
                    target.file["mrio_data/Z/values"],
                    safe_output,
                    options.rows_per_block,
                ),
            )
            writer.write_matrix(
                "B",
                lambda target: _write_b(
                    target,
                    target.file["mrio_data/Z/values"],
                    safe_output,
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
                "Q",
                lambda target: _write_q(
                    target,
                    matrix_sources["Q"],
                    extension,
                    options=options,
                    profile=profile,
                    primary_stage=primary_stage,
                ),
            )
            writer.write_matrix(
                "F",
                lambda target: copy_dataset_by_tiles(
                    target.file["mrio_data/Q/values"],
                    target,
                    rows_per_block=options.rows_per_block,
                ),
            )
            writer.write_matrix(
                "S",
                lambda target: _write_s(
                    target,
                    target.file["mrio_data/F/values"],
                    safe_output,
                    options.rows_per_block,
                ),
            )
            leontief_residual = sample_hdf5_inverse_residuals(
                writer._handle["mrio_data/A/values"],  # noqa: SLF001 - same writer transaction
                writer._handle["mrio_data/L/values"],  # noqa: SLF001 - same writer transaction
                samples,
            )
            ghosh_residual = sample_hdf5_inverse_residuals(
                writer._handle["mrio_data/B/values"],  # noqa: SLF001 - same writer transaction
                writer._handle["mrio_data/G/values"],  # noqa: SLF001 - same writer transaction
                samples,
            )
            maximum_residual = max(
                leontief_residual["left"],
                leontief_residual["right"],
                ghosh_residual["left"],
                ghosh_residual["right"],
            )
            if maximum_residual > float(tolerance):
                raise InversionError("hdf5-schur-cupy inverse residual sample exceeds tolerance")

        # Rehash sources after the second raw read.  A source mutation leaves
        # no partial public output behind because the enclosing error path
        # removes the newly created destination.
        source_fingerprints = validate_source_register(register)
        inspection = inspect_base_h5(destination)
        output_identity = derive_output_identity(
            destination,
            source_fingerprints=source_fingerprints,
            backend_identity=_STAGED_BACKEND,
            profile=profile,
            release_map_bindings=release_bindings,
        ).to_dict()
        checks = (
            _check("source-fingerprints", "all declared source digests match", observed=len(source_fingerprints), expected=len(register.files)),
            _check("raw-orientation", "all raw matrix orientations were explicit and validated"),
            _check("axis-contract", "ordered axis labels and dimensions are valid"),
            _check(
                "streamed-inverse-residuals",
                "sampled Leontief and Ghosh inverse residuals passed",
                observed={"samples": len(samples), "maximum": maximum_residual},
                expected=float(tolerance),
            ),
            _check("base-hdf5-contract", "all ten base matrix groups were written and inspected"),
            _check("portable-metadata", "receipt and HDF5 metadata contain no local paths"),
        )
        receipt_payload = _receipt_payload(
            config=config,
            identity=_identity_from_config(config),
            source_details=source_details,
            source_fingerprints=source_fingerprints,
            raw=raw,
            declarations=declarations,
            axes=result_axes,
            arrays=_matrix_shapes(result_axes),
            output_identity=output_identity,
            checks=checks,
            numerical_manifest=numerical_manifest,
            backend=_STAGED_BACKEND,
            release_map_bindings=release_bindings,
        )
        receipt_written = write_base_build_receipt(receipt_destination, receipt_payload)
        if not validate_base_build_receipt(destination, receipt_written):
            raise ValueError("written base-build receipt did not independently validate")
        if inspection.shapes != {name: list(shape) for name, shape in _matrix_shapes(result_axes).items()}:
            raise ValueError("streamed base-HDF5 inspection does not match declared shapes")
    except Exception:
        try:
            destination.unlink(missing_ok=True)
        except OSError:
            pass
        if receipt_written is not None:
            try:
                receipt_destination.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    finally:
        primary_stage.close()
    return StreamedBaseBuildResult(
        h5_path=destination,
        receipt_path=receipt_destination,
        receipt=receipt_written if receipt_written is not None else {},
        axes=result_axes,
    )


def _write_total_output(destination: h5py.Dataset, values: np.ndarray, rows_per_block: int) -> None:
    for row_slice in iter_row_slices(destination.shape[0], rows_per_block):
        destination[row_slice, 0] = values[row_slice]


def _write_q(
    destination: h5py.Dataset,
    source: _MatrixSource,
    extension: np.ndarray,
    *,
    options: StagedBuildOptions,
    profile: str,
    primary_stage: PrimaryMatrixStage | None = None,
) -> None:
    base_rows = source.final_shape[0]
    if destination.shape != (base_rows + extension.shape[0], source.final_shape[1]):
        raise RawInputError("combined Q destination shape is invalid")
    with _open_matrix_source(
        source,
        options=options,
        profile=profile,
        primary_stage=primary_stage,
    ) as values:
        for row_slice in iter_row_slices(base_rows, options.rows_per_block):
            destination[row_slice, :] = _oriented_rows(values, source, row_slice)
    for row_slice in iter_row_slices(extension.shape[0], options.rows_per_block):
        destination[
            slice(base_rows + row_slice.start, base_rows + row_slice.stop), :
        ] = extension[row_slice, :]


__all__ = [
    "StagedBuildOptions",
    "StreamedBaseBuildResult",
    "build_streamed_base_from_config",
    "staged_options_from_config",
]
