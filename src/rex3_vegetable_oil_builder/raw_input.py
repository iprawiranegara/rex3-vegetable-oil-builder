"""Declared, portable adapters for the small REX3 raw-input boundary."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
import csv
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .errors import RawInputError
from .source_register import SourceRegister, sha256_file, validate_source_register
from .schema import stable_json


# REX3 stores the intermediate-use matrix under ``T``.  The public base
# contract calls that matrix ``Z``.  Y and Q retain their source names.
_RAW_VARIABLE_TO_MATRIX = {
    # Canonical public spellings.
    "T": "Z",
    "Z": "Z",
    "Y": "Y",
    "Q": "Q",
    # Publisher-native aliases used by REX3 MATLAB/HDF5 releases.
    "T_REX3": "Z",
    "Z_REX3": "Z",
    "Y_REX3": "Y",
    "Q_REX3": "Q",
}
_CANONICAL_MATRIX_NAMES = frozenset({"Z", "Y", "Q"})
_ORIENTATIONS = frozenset({"as_is", "native", "transpose", "identity"})


@dataclass(frozen=True)
class RawMatrixDeclaration:
    """A source variable plus its explicit orientation declaration.

    ``source_shape`` and ``dtype`` describe the value as stored by the source.
    They are checked before applying ``orientation``.  An orientation is never
    inferred, including when the source matrix is square.
    """

    source_id: str
    path: Path
    variable_name: str
    matrix_name: str
    source_shape: tuple[int, int] | None = None
    dtype: str | None = None
    orientation: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        object.__setattr__(self, "matrix_name", str(self.matrix_name))
        if self.source_shape is not None:
            if isinstance(self.source_shape, np.ndarray) and self.source_shape.ndim != 1:
                raise ValueError("source_shape must contain exactly two dimensions")
            if not isinstance(self.source_shape, (list, tuple, np.ndarray)) or len(self.source_shape) != 2:
                raise ValueError("source_shape must contain exactly two dimensions")
            if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or int(value) < 1 for value in self.source_shape):
                raise ValueError("source_shape dimensions must be positive integers")
            object.__setattr__(
                self,
                "source_shape",
                tuple(int(value) for value in self.source_shape),
            )


# A shorter spelling is convenient for callers and preserves one public
# declaration type for future raw-variable adapters.
RawMatrixSpec = RawMatrixDeclaration


@dataclass(frozen=True)
class LabelDeclaration:
    """A one-dimensional label source."""

    source_id: str
    path: Path
    variable_name: str | None = None
    expected_length: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        if self.expected_length is not None:
            if isinstance(self.expected_length, (bool, np.bool_)) or not isinstance(self.expected_length, Integral) or int(self.expected_length) < 1:
                raise ValueError("expected_length must be a positive integer")
            object.__setattr__(self, "expected_length", int(self.expected_length))


@dataclass(frozen=True)
class RawInputResult:
    """Adapted arrays and a portable source-orientation receipt."""

    matrices: Mapping[str, np.ndarray]
    receipt: Mapping[str, Mapping[str, object]]
    source_fingerprints: Mapping[str, str]

    @property
    def orientation_manifest(self) -> Mapping[str, Mapping[str, object]]:
        """Name used by build receipts."""

        return self.receipt


def _load_variable(path: Path, variable_name: str) -> np.ndarray:
    if not path.is_file():
        raise RawInputError(f"missing raw input: {path.name}")

    suffix = path.suffix.lower()
    try:
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as container:
                if variable_name not in container.files:
                    raise RawInputError(
                        f"variable {variable_name!r} not found in {path.name}"
                    )
                return np.asarray(container[variable_name])
        if suffix == ".npy":
            if variable_name not in {"T", "Z", "Y", "Q", "T_REX3", "Z_REX3", "Y_REX3", "Q_REX3"}:
                raise RawInputError(
                    f"variable {variable_name!r} cannot be represented by a .npy source"
                )
            return np.asarray(np.load(path, allow_pickle=False))
        if suffix in {".mat", ".m"}:
            try:
                from scipy.io import loadmat

                values = loadmat(path, variable_names=[variable_name])
                if variable_name in values:
                    return np.asarray(values[variable_name])
                # A readable MATLAB v5 file with no requested variable is a
                # declaration error.  Only unreadable/v7.3 files should fall
                # through to the HDF5 fallback below.
                raise RawInputError(
                    f"variable {variable_name!r} not found in {path.name}"
                )
            except (ImportError, KeyError, NotImplementedError, OSError, TypeError, ValueError):
                # MATLAB v7.3 files are HDF5 containers; use the small fallback
                # below rather than silently changing orientation.
                pass
        if suffix in {".h5", ".hdf5", ".mat"}:
            import h5py

            with h5py.File(path, "r") as handle:
                if variable_name not in handle:
                    raise RawInputError(
                        f"variable {variable_name!r} not found in {path.name}"
                    )
                return np.asarray(handle[variable_name][()])
    except RawInputError:
        raise
    except (OSError, ValueError, TypeError) as exc:
        raise RawInputError(f"cannot read variable {variable_name}: {path.name}") from exc

    raise RawInputError(
        f"unsupported raw format or missing variable {variable_name!r}: {path.name}"
    )


def _normalise_orientation(value: str | None) -> str:
    if value is None:
        raise RawInputError("raw matrix orientation must be declared")
    normalized = str(value).lower()
    if normalized not in _ORIENTATIONS:
        raise RawInputError(f"unsupported orientation: {value}")
    return "transpose" if normalized == "transpose" else "as_is"


def _adapt_declaration(declaration: RawMatrixDeclaration) -> tuple[np.ndarray, dict[str, object]]:
    variable = declaration.variable_name
    if variable not in _RAW_VARIABLE_TO_MATRIX:
        raise RawInputError(f"unsupported REX3 variable: {variable}")
    expected_matrix_name = _RAW_VARIABLE_TO_MATRIX[variable]
    if declaration.matrix_name not in _CANONICAL_MATRIX_NAMES:
        raise RawInputError(f"unsupported canonical matrix name: {declaration.matrix_name}")
    if declaration.matrix_name != expected_matrix_name:
        raise RawInputError(
            f"variable {variable} is declared for {declaration.matrix_name}, "
            f"expected {expected_matrix_name}"
        )

    orientation = _normalise_orientation(declaration.orientation)
    values = np.asarray(_load_variable(declaration.path, variable))
    if values.ndim != 2:
        raise RawInputError(
            f"{declaration.matrix_name} source must be two-dimensional, got {values.ndim}D"
        )
    source_shape = tuple(int(value) for value in values.shape)
    if declaration.source_shape is not None and source_shape != declaration.source_shape:
        raise RawInputError(
            f"source shape mismatch for {declaration.source_id}: "
            f"expected {declaration.source_shape}, got {source_shape}"
        )
    source_dtype = np.dtype(values.dtype)
    if declaration.dtype is not None and source_dtype != np.dtype(declaration.dtype):
        raise RawInputError(
            f"source dtype mismatch for {declaration.source_id}: "
            f"expected {np.dtype(declaration.dtype)}, got {source_dtype}"
        )

    adapted = values.T if orientation == "transpose" else values
    # The HDF5 source-receipt schema intentionally stores the canonical matrix
    # variable (T/Z/Y/Q).  The build receipt retains the declared alias when it
    # needs to explain the publisher-native variable name.
    canonical_variable = {
        "T_REX3": "T",
        "Z_REX3": "Z",
        "Y_REX3": "Y",
        "Q_REX3": "Q",
    }.get(variable, variable)
    receipt = {
        "source_id": declaration.source_id,
        "source_variable": canonical_variable,
        "source_file": declaration.path.name,
        "source_shape": list(source_shape),
        "final_shape": list(adapted.shape),
        "dtype": str(source_dtype),
        "orientation": orientation,
    }
    return np.asarray(adapted), receipt


def load_raw_input(
    declarations: Sequence[RawMatrixDeclaration],
    source_register: SourceRegister | None = None,
) -> RawInputResult:
    """Load and orient declared REX3 arrays without shape-based inference."""

    if not declarations:
        raise RawInputError("at least one raw matrix declaration is required")

    if not isinstance(source_register, SourceRegister):
        raise RawInputError("a verified source register is required")

    fingerprints = validate_source_register(source_register)
    registered = {source.source_id: source for source in source_register.files}
    seen_source_ids: set[str] = set()
    for declaration in declarations:
        if declaration.source_id in seen_source_ids:
            raise RawInputError(
                f"duplicate declaration source: {declaration.source_id}"
            )
        seen_source_ids.add(declaration.source_id)
        source = registered.get(declaration.source_id)
        if source is None or declaration.source_id not in fingerprints:
            raise RawInputError(
                f"raw declaration has no registered source: {declaration.source_id}"
            )
        if declaration.path.resolve() != source.path.resolve():
            raise RawInputError(
                f"raw declaration path does not match registered source: "
                f"{declaration.source_id}"
            )
        actual = sha256_file(declaration.path)
        if actual != fingerprints[declaration.source_id]:
            raise RawInputError(
                f"registered source fingerprint mismatch: {declaration.source_id}"
            )

    matrices: dict[str, np.ndarray] = {}
    receipt: dict[str, Mapping[str, object]] = {}
    for declaration in declarations:
        if declaration.matrix_name in matrices:
            raise RawInputError(f"duplicate matrix declaration: {declaration.matrix_name}")
        adapted, item_receipt = _adapt_declaration(declaration)
        matrices[declaration.matrix_name] = adapted
        receipt[declaration.matrix_name] = item_receipt
    return RawInputResult(
        matrices=matrices,
        receipt=receipt,
        source_fingerprints=fingerprints,
    )


def load_rex3_inputs(
    declarations: Sequence[RawMatrixDeclaration],
    source_register: SourceRegister | None = None,
) -> RawInputResult:
    """Convenience entry point for :func:`load_raw_input`."""

    return load_raw_input(declarations, source_register)


def load_labels(
    declaration: LabelDeclaration,
    source_register: SourceRegister | None = None,
) -> tuple[str, ...]:
    """Load one-dimensional labels from text, NumPy, or MATLAB sources."""

    if not isinstance(source_register, SourceRegister):
        raise RawInputError("a verified source register is required")

    fingerprints = validate_source_register(source_register)
    registered = {source.source_id: source for source in source_register.files}
    source = registered.get(declaration.source_id)
    if source is None or declaration.source_id not in fingerprints:
        raise RawInputError(
            f"label declaration has no registered source: {declaration.source_id}"
        )
    if declaration.path.resolve() != source.path.resolve():
        raise RawInputError(
            "label declaration path does not match registered source: "
            f"{declaration.source_id}"
        )
    actual = sha256_file(declaration.path)
    if actual != fingerprints[declaration.source_id]:
        raise RawInputError(
            "registered source fingerprint mismatch: "
            f"{declaration.source_id}"
        )

    path = declaration.path
    if not path.is_file():
        raise RawInputError(f"missing label input: {path.name}")

    def _unbox(value):
        """Convert MATLAB object-cell scalars while preserving label rows."""

        if isinstance(value, np.ndarray):
            if value.ndim == 0 or value.size == 1:
                return _unbox(value.reshape(-1)[0])
            return [_unbox(item) for item in value.tolist()]
        if isinstance(value, (list, tuple)):
            if len(value) == 1:
                return _unbox(value[0])
            return [_unbox(item) for item in value]
        return value

    suffix = path.suffix.lower()
    try:
        if suffix in {".txt", ".tsv", ".csv"}:
            delimiter = "," if suffix == ".csv" else "\t"
            rows = []
            for row in csv.reader(path.read_text(encoding="utf-8").splitlines(), delimiter=delimiter):
                cleaned = [cell.strip() for cell in row]
                while cleaned and not cleaned[-1]:
                    cleaned.pop()
                if not any(cleaned):
                    continue
                rows.append(cleaned[0] if len(cleaned) == 1 else cleaned)
            values = tuple(rows)
        elif suffix == ".json":
            parsed = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(parsed, Mapping):
                key = declaration.variable_name or "labels"
                if key in parsed:
                    parsed = parsed[key]
            if not isinstance(parsed, (list, tuple)):
                raise RawInputError("structured label JSON must contain an ordered array")
            values = tuple(parsed)
        elif suffix == ".npy":
            loaded = np.load(path, allow_pickle=False)
            loaded = np.asarray(loaded)
            values = tuple(_unbox(row) for row in (loaded.tolist() if loaded.ndim > 1 else loaded.reshape(-1).tolist()))
        else:
            variable = declaration.variable_name or "labels"
            loaded = _load_variable(path, variable)
            loaded = np.asarray(loaded)
            values = tuple(_unbox(row) for row in (loaded.tolist() if loaded.ndim > 1 else loaded.reshape(-1).tolist()))
    except (OSError, UnicodeError) as exc:
        raise RawInputError(f"cannot read labels: {path.name}") from exc
    if declaration.expected_length is not None and len(values) != declaration.expected_length:
        raise RawInputError(
            f"label length mismatch for {declaration.source_id}: "
            f"expected {declaration.expected_length}, got {len(values)}"
        )
    if not values or any(value is None or (isinstance(value, str) and not value.strip()) for value in values):
        raise RawInputError(f"labels must be non-empty: {declaration.source_id}")
    if len({stable_json(value) for value in values}) != len(values):
        raise RawInputError(f"duplicate labels: {declaration.source_id}")
    return values
