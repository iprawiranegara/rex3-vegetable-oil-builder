"""Disk-backed Schur-complement inversion for production-sized matrices."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
import os
import shutil
import tempfile
from typing import Iterable, Sequence

import h5py
import numpy as np

from .errors import InversionError
from .matrix_store import iter_matrix_tiles, iter_row_slices


_BACKEND = "hdf5-schur-cupy"


@dataclass(frozen=True)
class Hdf5SchurOptions:
    """Explicit local resources for one disk-backed inverse calculation."""

    scratch_directory: Path
    tile_dimension: int = 256
    leaf_dimension: int = 1024

    def __post_init__(self) -> None:
        object.__setattr__(self, "scratch_directory", Path(self.scratch_directory))
        for field in ("tile_dimension", "leaf_dimension"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
                raise InversionError(f"{field} must be a positive integer")
            object.__setattr__(self, field, int(value))


def estimate_hdf5_schur_scratch_bytes(
    dimension: int,
    *,
    dtype: np.dtype | str = np.float64,
) -> int:
    """Return a conservative scratch-space estimate for one inverse.

    The recursive algorithm can retain several dense block matrices at a time.
    The factor reserves space for the system, inverse, Schur work, temporary
    products, HDF5 allocation overhead, and failed-write headroom.
    """

    if isinstance(dimension, bool) or not isinstance(dimension, Integral) or int(dimension) < 1:
        raise InversionError("inverse dimension must be a positive integer")
    matrix_dtype = np.dtype(dtype)
    if not np.issubdtype(matrix_dtype, np.floating):
        raise InversionError("hdf5-schur-cupy requires a floating-point matrix dtype")
    return int(24 * int(dimension) * int(dimension) * matrix_dtype.itemsize)


def ensure_hdf5_schur_scratch(options: Hdf5SchurOptions, *, required_bytes: int) -> None:
    """Fail before output creation when the declared scratch location is unusable."""

    if not isinstance(options, Hdf5SchurOptions):
        raise InversionError("hdf5-schur-cupy options are invalid")
    if not options.scratch_directory.is_dir():
        raise InversionError("hdf5-schur-cupy scratch directory does not exist")
    if isinstance(required_bytes, bool) or not isinstance(required_bytes, Integral) or int(required_bytes) < 0:
        raise InversionError("hdf5-schur-cupy scratch estimate is invalid")
    try:
        free_bytes = shutil.disk_usage(options.scratch_directory).free
    except OSError as exc:
        raise InversionError("hdf5-schur-cupy scratch capacity cannot be inspected") from exc
    if free_bytes < int(required_bytes):
        raise InversionError("hdf5-schur-cupy scratch directory has insufficient free space")


def _matrix_dataset(value: object, *, field: str) -> h5py.Dataset:
    if not isinstance(value, h5py.Dataset):
        raise InversionError(f"{field} must be an HDF5 dataset")
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise InversionError(f"{field} must be a square two-dimensional matrix")
    if not np.issubdtype(value.dtype, np.floating):
        raise InversionError(f"{field} must have a floating-point dtype")
    if any(int(dimension) < 1 for dimension in value.shape):
        raise InversionError(f"{field} dimensions must be positive")
    return value


def _chunks(shape: Sequence[int], tile_dimension: int) -> tuple[int, int]:
    return (min(int(shape[0]), tile_dimension), min(int(shape[1]), tile_dimension))


def _create_matrix(
    group: h5py.Group,
    name: str,
    shape: Sequence[int],
    dtype: np.dtype,
    options: Hdf5SchurOptions,
) -> h5py.Dataset:
    return group.create_dataset(
        name,
        shape=tuple(int(value) for value in shape),
        dtype=dtype,
        chunks=_chunks(shape, options.tile_dimension),
    )


def _copy_matrix(
    source: h5py.Dataset,
    destination: h5py.Dataset,
    options: Hdf5SchurOptions,
) -> None:
    if source.shape != destination.shape or source.dtype != destination.dtype:
        raise InversionError("hdf5-schur-cupy copy matrices are incompatible")
    for tile in iter_matrix_tiles(source.shape, options.tile_dimension, options.tile_dimension):
        destination[tile.row_slice, tile.column_slice] = source[
            tile.row_slice, tile.column_slice
        ]


def _copy_submatrix(
    source: h5py.Dataset,
    destination: h5py.Dataset,
    *,
    row_start: int,
    column_start: int,
    options: Hdf5SchurOptions,
) -> None:
    expected = (destination.shape[0], destination.shape[1])
    if row_start < 0 or column_start < 0 or row_start + expected[0] > source.shape[0] or column_start + expected[1] > source.shape[1]:
        raise InversionError("hdf5-schur-cupy block bounds are invalid")
    for tile in iter_matrix_tiles(destination.shape, options.tile_dimension, options.tile_dimension):
        source_rows = slice(row_start + tile.row_slice.start, row_start + tile.row_slice.stop)
        source_columns = slice(
            column_start + tile.column_slice.start,
            column_start + tile.column_slice.stop,
        )
        destination[tile.row_slice, tile.column_slice] = source[
            source_rows, source_columns
        ]


def _write_submatrix(
    source: h5py.Dataset,
    destination: h5py.Dataset,
    *,
    row_start: int,
    column_start: int,
    options: Hdf5SchurOptions,
) -> None:
    if row_start < 0 or column_start < 0 or row_start + source.shape[0] > destination.shape[0] or column_start + source.shape[1] > destination.shape[1]:
        raise InversionError("hdf5-schur-cupy output block bounds are invalid")
    for tile in iter_matrix_tiles(source.shape, options.tile_dimension, options.tile_dimension):
        target_rows = slice(row_start + tile.row_slice.start, row_start + tile.row_slice.stop)
        target_columns = slice(
            column_start + tile.column_slice.start,
            column_start + tile.column_slice.stop,
        )
        destination[target_rows, target_columns] = source[
            tile.row_slice, tile.column_slice
        ]


def _matmul(
    left: h5py.Dataset,
    right: h5py.Dataset,
    output: h5py.Dataset,
    options: Hdf5SchurOptions,
) -> None:
    if left.shape[1] != right.shape[0] or output.shape != (left.shape[0], right.shape[1]):
        raise InversionError("hdf5-schur-cupy matrix product shapes are invalid")
    for output_tile in iter_matrix_tiles(
        output.shape, options.tile_dimension, options.tile_dimension
    ):
        output_shape = (
            output_tile.row_slice.stop - output_tile.row_slice.start,
            output_tile.column_slice.stop - output_tile.column_slice.start,
        )
        accumulator = np.zeros(output_shape, dtype=output.dtype)
        for inner_slice in iter_row_slices(left.shape[1], options.tile_dimension):
            accumulator += np.asarray(left[output_tile.row_slice, inner_slice]) @ np.asarray(
                right[inner_slice, output_tile.column_slice]
            )
        output[output_tile.row_slice, output_tile.column_slice] = accumulator


def _subtract(
    left: h5py.Dataset,
    right: h5py.Dataset,
    output: h5py.Dataset,
    options: Hdf5SchurOptions,
) -> None:
    if left.shape != right.shape or left.shape != output.shape:
        raise InversionError("hdf5-schur-cupy subtraction shapes are invalid")
    for tile in iter_matrix_tiles(left.shape, options.tile_dimension, options.tile_dimension):
        output[tile.row_slice, tile.column_slice] = np.asarray(
            left[tile.row_slice, tile.column_slice]
        ) - np.asarray(right[tile.row_slice, tile.column_slice])


def _add(
    left: h5py.Dataset,
    right: h5py.Dataset,
    output: h5py.Dataset,
    options: Hdf5SchurOptions,
) -> None:
    if left.shape != right.shape or left.shape != output.shape:
        raise InversionError("hdf5-schur-cupy addition shapes are invalid")
    for tile in iter_matrix_tiles(left.shape, options.tile_dimension, options.tile_dimension):
        output[tile.row_slice, tile.column_slice] = np.asarray(
            left[tile.row_slice, tile.column_slice]
        ) + np.asarray(right[tile.row_slice, tile.column_slice])


def _negate(source: h5py.Dataset, output: h5py.Dataset, options: Hdf5SchurOptions) -> None:
    if source.shape != output.shape:
        raise InversionError("hdf5-schur-cupy negation shapes are invalid")
    for tile in iter_matrix_tiles(source.shape, options.tile_dimension, options.tile_dimension):
        output[tile.row_slice, tile.column_slice] = -np.asarray(
            source[tile.row_slice, tile.column_slice]
        )


def _cupy_leaf_inverse(system: np.ndarray) -> np.ndarray:
    """Invert one bounded leaf with CuPy; this path has no NumPy fallback."""

    try:
        import cupy as cp  # type: ignore[import-not-found]
    except ImportError as exc:
        raise InversionError(
            "hdf5-schur-cupy requires CuPy; no implicit NumPy fallback was used"
        ) from exc
    values = np.asarray(system, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or not np.all(
        np.isfinite(values)
    ):
        raise InversionError("hdf5-schur-cupy leaf system is invalid")
    managed_pool = None
    previous_allocator = None
    gpu_values = gpu_inverse = None
    try:
        previous_allocator = cp.cuda.get_allocator()
        managed_pool = cp.cuda.MemoryPool(cp.cuda.malloc_managed)
        cp.cuda.set_allocator(managed_pool.malloc)
        gpu_values = cp.asarray(values)
        gpu_inverse = cp.linalg.inv(gpu_values)
        result = np.asarray(cp.asnumpy(gpu_inverse), dtype=np.float64)
        cp.cuda.Stream.null.synchronize()
    except Exception as exc:
        raise InversionError(
            "hdf5-schur-cupy leaf inverse failed; no implicit NumPy fallback was used"
        ) from exc
    finally:
        try:
            del gpu_values, gpu_inverse
            if managed_pool is not None:
                cp.cuda.Stream.null.synchronize()
        except Exception:
            pass
        finally:
            if previous_allocator is not None:
                try:
                    cp.cuda.set_allocator(previous_allocator)
                except Exception:
                    pass
            if managed_pool is not None:
                try:
                    managed_pool.free_all_blocks()
                except Exception:
                    pass
    if result.shape != values.shape or not np.all(np.isfinite(result)):
        raise InversionError("hdf5-schur-cupy leaf inverse is invalid")
    return result


def _inverse_node(
    system: h5py.Dataset,
    work: h5py.Group,
    options: Hdf5SchurOptions,
) -> h5py.Dataset:
    dimension = int(system.shape[0])
    inverse = _create_matrix(work, "inverse", system.shape, system.dtype, options)
    if dimension <= options.leaf_dimension:
        leaf = np.asarray(system[()])
        try:
            inverse[...] = _cupy_leaf_inverse(leaf)
        except InversionError:
            raise
        except Exception as exc:
            raise InversionError("hdf5-schur-cupy leaf inverse failed") from exc
        return inverse

    left_dimension = dimension // 2
    right_dimension = dimension - left_dimension
    blocks = work.create_group("blocks")
    a = _create_matrix(blocks, "a", (left_dimension, left_dimension), system.dtype, options)
    b = _create_matrix(blocks, "b", (left_dimension, right_dimension), system.dtype, options)
    c = _create_matrix(blocks, "c", (right_dimension, left_dimension), system.dtype, options)
    d = _create_matrix(blocks, "d", (right_dimension, right_dimension), system.dtype, options)
    _copy_submatrix(system, a, row_start=0, column_start=0, options=options)
    _copy_submatrix(system, b, row_start=0, column_start=left_dimension, options=options)
    _copy_submatrix(system, c, row_start=left_dimension, column_start=0, options=options)
    _copy_submatrix(
        system,
        d,
        row_start=left_dimension,
        column_start=left_dimension,
        options=options,
    )

    a_work = work.create_group("a_work")
    a_inverse = _inverse_node(a, a_work, options)
    ca = _create_matrix(work, "ca", (right_dimension, left_dimension), system.dtype, options)
    cab = _create_matrix(work, "cab", (right_dimension, right_dimension), system.dtype, options)
    _matmul(c, a_inverse, ca, options)
    _matmul(ca, b, cab, options)
    schur = _create_matrix(work, "schur", d.shape, system.dtype, options)
    _subtract(d, cab, schur, options)
    schur_work = work.create_group("schur_work")
    schur_inverse = _inverse_node(schur, schur_work, options)

    ab = _create_matrix(work, "ab", (left_dimension, right_dimension), system.dtype, options)
    abs_product = _create_matrix(
        work, "abs", (left_dimension, right_dimension), system.dtype, options
    )
    absc = _create_matrix(work, "absc", (left_dimension, left_dimension), system.dtype, options)
    top_left_add = _create_matrix(
        work, "top_left_add", (left_dimension, left_dimension), system.dtype, options
    )
    top_left = _create_matrix(
        work, "top_left", (left_dimension, left_dimension), system.dtype, options
    )
    top_right = _create_matrix(
        work, "top_right", (left_dimension, right_dimension), system.dtype, options
    )
    bottom_left_product = _create_matrix(
        work, "bottom_left_product", (right_dimension, left_dimension), system.dtype, options
    )
    bottom_left = _create_matrix(
        work, "bottom_left", (right_dimension, left_dimension), system.dtype, options
    )
    _matmul(a_inverse, b, ab, options)
    _matmul(ab, schur_inverse, abs_product, options)
    _matmul(abs_product, c, absc, options)
    _matmul(absc, a_inverse, top_left_add, options)
    _add(a_inverse, top_left_add, top_left, options)
    _negate(abs_product, top_right, options)
    _matmul(schur_inverse, ca, bottom_left_product, options)
    _negate(bottom_left_product, bottom_left, options)
    _write_submatrix(top_left, inverse, row_start=0, column_start=0, options=options)
    _write_submatrix(
        top_right,
        inverse,
        row_start=0,
        column_start=left_dimension,
        options=options,
    )
    _write_submatrix(
        bottom_left,
        inverse,
        row_start=left_dimension,
        column_start=0,
        options=options,
    )
    _write_submatrix(
        schur_inverse,
        inverse,
        row_start=left_dimension,
        column_start=left_dimension,
        options=options,
    )
    for name in tuple(work.keys()):
        if name != "inverse":
            del work[name]
    return inverse


def _write_identity_minus(
    coefficients: h5py.Dataset,
    system: h5py.Dataset,
    options: Hdf5SchurOptions,
) -> None:
    for tile in iter_matrix_tiles(
        coefficients.shape, options.tile_dimension, options.tile_dimension
    ):
        values = -np.asarray(coefficients[tile.row_slice, tile.column_slice])
        row_indices = np.arange(tile.row_slice.start, tile.row_slice.stop)
        column_indices = np.arange(tile.column_slice.start, tile.column_slice.stop)
        diagonal_rows, diagonal_columns = np.nonzero(
            row_indices[:, None] == column_indices[None, :]
        )
        values[diagonal_rows, diagonal_columns] += 1.0
        system[tile.row_slice, tile.column_slice] = values


def invert_hdf5_schur(
    coefficients: h5py.Dataset,
    destination: h5py.Dataset,
    options: Hdf5SchurOptions,
) -> None:
    """Write ``(I - coefficients)^{-1}`` by a recursive disk-backed Schur path."""

    source = _matrix_dataset(coefficients, field="hdf5-schur-cupy coefficients")
    output = _matrix_dataset(destination, field="hdf5-schur-cupy destination")
    if source.shape != output.shape:
        raise InversionError("hdf5-schur-cupy output shape does not match coefficients")
    if source.dtype != output.dtype:
        raise InversionError("hdf5-schur-cupy output dtype does not match coefficients")
    if not isinstance(options, Hdf5SchurOptions):
        raise InversionError("hdf5-schur-cupy options are invalid")
    ensure_hdf5_schur_scratch(
        options,
        required_bytes=estimate_hdf5_schur_scratch_bytes(
            source.shape[0], dtype=source.dtype
        ),
    )
    file_descriptor = None
    scratch_path: Path | None = None
    try:
        file_descriptor, raw_path = tempfile.mkstemp(
            prefix="rex3-hdf5-schur-",
            suffix=".h5",
            dir=options.scratch_directory,
        )
        os.close(file_descriptor)
        file_descriptor = None
        scratch_path = Path(raw_path)
        with h5py.File(scratch_path, "w") as scratch_handle:
            system = _create_matrix(
                scratch_handle, "system", source.shape, source.dtype, options
            )
            _write_identity_minus(source, system, options)
            root_work = scratch_handle.create_group("root_work")
            inverse = _inverse_node(system, root_work, options)
            _copy_matrix(inverse, output, options)
            output.flush()
    except InversionError:
        raise
    except (OSError, TypeError, ValueError) as exc:
        raise InversionError("hdf5-schur-cupy backend failed") from exc
    finally:
        if file_descriptor is not None:
            try:
                os.close(file_descriptor)
            except OSError:
                pass
        if scratch_path is not None:
            try:
                scratch_path.unlink(missing_ok=True)
            except OSError:
                pass


def sample_hdf5_inverse_residuals(
    coefficients: h5py.Dataset,
    inverse: h5py.Dataset,
    sample_indices: Iterable[int],
) -> dict[str, float]:
    """Calculate left/right residual entries using vector-sized HDF5 reads."""

    source = _matrix_dataset(coefficients, field="hdf5-schur-cupy coefficients")
    output = _matrix_dataset(inverse, field="hdf5-schur-cupy inverse")
    if source.shape != output.shape:
        raise InversionError("hdf5-schur-cupy residual matrices have different shapes")
    indices = tuple(sample_indices)
    if not indices:
        raise InversionError("hdf5-schur-cupy residual sample is empty")
    if any(isinstance(index, bool) or not isinstance(index, Integral) or int(index) < 0 or int(index) >= source.shape[0] for index in indices):
        raise InversionError("hdf5-schur-cupy residual sample index is invalid")
    left_maximum = 0.0
    right_maximum = 0.0
    dimension = source.shape[0]
    for row in indices:
        system_row = -np.asarray(source[int(row), :], dtype=np.float64)
        system_row[int(row)] += 1.0
        inverse_row = np.asarray(output[int(row), :], dtype=np.float64)
        for column in indices:
            system_column = -np.asarray(source[:, int(column)], dtype=np.float64)
            system_column[int(column)] += 1.0
            inverse_column = np.asarray(output[:, int(column)], dtype=np.float64)
            expected = 1.0 if int(row) == int(column) else 0.0
            left_maximum = max(
                left_maximum,
                abs(float(system_row @ inverse_column) - expected),
            )
            right_maximum = max(
                right_maximum,
                abs(float(inverse_row @ system_column) - expected),
            )
    return {"left": left_maximum, "right": right_maximum}


__all__ = [
    "Hdf5SchurOptions",
    "ensure_hdf5_schur_scratch",
    "estimate_hdf5_schur_scratch_bytes",
    "invert_hdf5_schur",
    "sample_hdf5_inverse_residuals",
]
