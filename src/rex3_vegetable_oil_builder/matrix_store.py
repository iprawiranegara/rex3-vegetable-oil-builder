"""Bounded HDF5 matrix storage used by the production rebuild path."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
import hashlib
from numbers import Integral
from pathlib import Path
import re

import h5py
import numpy as np

from .errors import BaseH5Error
from .schema import value_checksum_header


_MATRIX_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")


@dataclass(frozen=True)
class MatrixTile:
    """A rectangular matrix tile represented by two ordinary slices."""

    row_slice: slice
    column_slice: slice


@dataclass(frozen=True)
class MatrixDescription:
    """Path-free metadata for a numeric two-dimensional HDF5 dataset."""

    shape: tuple[int, int]
    dtype: str


def _positive_integer(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
        raise BaseH5Error(f"{field} must be a positive integer")
    return int(value)


def _matrix_dataset(value: object, *, field: str = "matrix") -> h5py.Dataset:
    if not isinstance(value, h5py.Dataset):
        raise BaseH5Error(f"{field} must be an HDF5 dataset")
    if value.ndim != 2:
        raise BaseH5Error(f"{field} must be two-dimensional")
    if not np.issubdtype(value.dtype, np.number):
        raise BaseH5Error(f"{field} must have a numeric dtype")
    if any(int(dimension) < 1 for dimension in value.shape):
        raise BaseH5Error(f"{field} dimensions must be positive")
    return value


def iter_row_slices(row_count: int, rows_per_block: int) -> Iterator[slice]:
    """Yield contiguous row slabs without an empty final slab."""

    total = _positive_integer(row_count, field="row_count")
    block = _positive_integer(rows_per_block, field="rows_per_block")
    for start in range(0, total, block):
        yield slice(start, min(total, start + block))


def iter_matrix_tiles(
    shape: Sequence[int], rows_per_tile: int, columns_per_tile: int
) -> Iterator[MatrixTile]:
    """Yield deterministic row-major tiles for a two-dimensional shape."""

    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence) or len(shape) != 2:
        raise BaseH5Error("matrix shape must contain exactly two dimensions")
    rows = _positive_integer(shape[0], field="matrix row count")
    columns = _positive_integer(shape[1], field="matrix column count")
    row_block = _positive_integer(rows_per_tile, field="rows_per_tile")
    column_block = _positive_integer(columns_per_tile, field="columns_per_tile")
    for row_slice in iter_row_slices(rows, row_block):
        for column_start in range(0, columns, column_block):
            yield MatrixTile(
                row_slice=row_slice,
                column_slice=slice(column_start, min(columns, column_start + column_block)),
            )


def streaming_value_checksum(
    dataset: h5py.Dataset,
    *,
    rows_per_block: int,
) -> str:
    """Return the ndarray-compatible checksum without a full dataset read."""

    checked = _matrix_dataset(dataset)
    digest = hashlib.sha256()
    digest.update(value_checksum_header(checked.dtype, checked.shape))
    for row_slice in iter_row_slices(checked.shape[0], rows_per_block):
        slab = np.ascontiguousarray(checked[row_slice, :])
        digest.update(slab.view(np.uint8))
    return digest.hexdigest()


def copy_dataset_by_tiles(
    source: h5py.Dataset,
    destination: h5py.Dataset,
    *,
    rows_per_block: int,
) -> None:
    """Copy a matrix by row slabs after validating its schema-compatible shape."""

    source_checked = _matrix_dataset(source, field="source matrix")
    destination_checked = _matrix_dataset(destination, field="destination matrix")
    if source_checked.shape != destination_checked.shape:
        raise BaseH5Error("source and destination matrix shapes differ")
    if source_checked.dtype != destination_checked.dtype:
        raise BaseH5Error("source and destination matrix dtypes differ")
    for row_slice in iter_row_slices(source_checked.shape[0], rows_per_block):
        destination_checked[row_slice, :] = source_checked[row_slice, :]


class H5MatrixStore(AbstractContextManager["H5MatrixStore"]):
    """A small HDF5 scratch store with validated 2D matrix access."""

    def __init__(self, handle: h5py.File):
        if not isinstance(handle, h5py.File):
            raise BaseH5Error("matrix store requires an open HDF5 file")
        self._handle = handle
        self._matrices = handle.require_group("matrices")

    @classmethod
    def create(cls, path: str | Path) -> "H5MatrixStore":
        try:
            handle = h5py.File(Path(path), "w")
        except (OSError, TypeError, ValueError) as exc:
            raise BaseH5Error("cannot create matrix store") from exc
        return cls(handle)

    @classmethod
    def open(cls, path: str | Path, *, mode: str = "r+") -> "H5MatrixStore":
        if mode not in {"r", "r+", "a"}:
            raise BaseH5Error("matrix store mode is unsupported")
        try:
            handle = h5py.File(Path(path), mode)
        except (OSError, TypeError, ValueError) as exc:
            raise BaseH5Error("cannot open matrix store") from exc
        return cls(handle)

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
        return None

    def close(self) -> None:
        if self._handle.id.valid:
            self._handle.close()

    def create_matrix(
        self,
        name: str,
        shape: Sequence[int],
        *,
        dtype: np.dtype | str | type[np.generic] = np.float64,
        chunks: tuple[int, int] | None = None,
    ) -> h5py.Dataset:
        if not isinstance(name, str) or not _MATRIX_NAME.fullmatch(name):
            raise BaseH5Error("matrix store name is invalid")
        if name in self._matrices:
            raise BaseH5Error("matrix store already contains this matrix")
        if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence) or len(shape) != 2:
            raise BaseH5Error("matrix shape must contain exactly two dimensions")
        matrix_shape = (
            _positive_integer(shape[0], field="matrix row count"),
            _positive_integer(shape[1], field="matrix column count"),
        )
        matrix_dtype = np.dtype(dtype)
        if not np.issubdtype(matrix_dtype, np.number):
            raise BaseH5Error("matrix store dtype must be numeric")
        if chunks is not None:
            if (
                not isinstance(chunks, tuple)
                or len(chunks) != 2
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, Integral)
                    or int(value) < 1
                    for value in chunks
                )
            ):
                raise BaseH5Error("matrix store chunks must be two positive integers")
        try:
            return self._matrices.create_dataset(
                name,
                shape=matrix_shape,
                dtype=matrix_dtype,
                chunks=chunks,
            )
        except (OSError, TypeError, ValueError) as exc:
            raise BaseH5Error("cannot create matrix store dataset") from exc

    def matrix(self, name: str) -> h5py.Dataset:
        if not isinstance(name, str) or not _MATRIX_NAME.fullmatch(name):
            raise BaseH5Error("matrix store name is invalid")
        try:
            return _matrix_dataset(self._matrices[name])
        except KeyError as exc:
            raise BaseH5Error("matrix store dataset is missing") from exc

    @staticmethod
    def describe(dataset: h5py.Dataset) -> MatrixDescription:
        """Return shape and dtype without accessing the value dataset."""

        checked = _matrix_dataset(dataset)
        return MatrixDescription(
            shape=tuple(int(dimension) for dimension in checked.shape),
            dtype=str(checked.dtype),
        )


__all__ = [
    "H5MatrixStore",
    "MatrixDescription",
    "MatrixTile",
    "copy_dataset_by_tiles",
    "iter_matrix_tiles",
    "iter_row_slices",
    "streaming_value_checksum",
]
