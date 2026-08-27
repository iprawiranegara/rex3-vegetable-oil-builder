"""Schema primitives shared by raw input, base-H5, and oil-split stages."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import SchemaError


REQUIRED_GROUPS: tuple[str, ...] = ("Z", "Y", "x", "A", "B", "L", "G", "F", "S", "Q")
MATRIX_AXIS_ROLES: dict[str, tuple[str, str]] = {
    "Z": ("sector_country", "sector_country"),
    "A": ("sector_country", "sector_country"),
    "B": ("sector_country", "sector_country"),
    "L": ("sector_country", "sector_country"),
    "G": ("sector_country", "sector_country"),
    "Y": ("sector_country", "final_demand"),
    "x": ("sector_country", "x_columns"),
    "F": ("stressor", "sector_country"),
    "S": ("stressor", "sector_country"),
    "Q": ("stressor", "sector_country"),
}


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def stable_json(value: Any) -> str:
    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"))


def axis_hash(labels: Sequence[Any]) -> str:
    """Hash ordered axis labels; order is part of the public contract."""

    return hashlib.sha256(stable_json(list(labels)).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AxisSpec:
    """An explicitly ordered, named axis."""

    name: str
    labels: Sequence[Any]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("axis name must not be empty")
        object.__setattr__(self, "labels", tuple(self.labels))
        if not self.labels:
            raise ValueError(f"axis {self.name} must have at least one label")

    @property
    def hash(self) -> str:
        return axis_hash(self.labels)

    def manifest(self) -> dict[str, object]:
        return {
            "name": self.name,
            "length": len(self.labels),
            "labels": [_jsonable(label) for label in self.labels],
            "hash": self.hash,
        }


def value_checksum(values: np.ndarray) -> str:
    """Fingerprint dtype, shape, and values in a deterministic byte order."""

    array = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(value_checksum_header(array.dtype, array.shape))
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def value_checksum_header(dtype: np.dtype | str, shape: Sequence[int]) -> bytes:
    """Return the dtype-and-shape prefix used by :func:`value_checksum`.

    HDF5 writers use this helper to produce the same fingerprint without
    materializing a matrix before iterating its row slabs.
    """

    normalized_dtype = np.dtype(dtype)
    normalized_shape = tuple(int(dimension) for dimension in shape)
    if any(dimension < 0 for dimension in normalized_shape):
        raise SchemaError("value checksum shape must have non-negative dimensions")
    return (
        str(normalized_dtype).encode("utf-8")
        + stable_json(list(normalized_shape)).encode("utf-8")
    )


_RECEIPT_GROUPS = frozenset({"Z", "Y", "Q"})
_RECEIPT_FIELDS = frozenset(
    {
        "source_id",
        "source_variable",
        "source_file",
        "source_shape",
        "final_shape",
        "dtype",
        "orientation",
    }
)
_RECEIPT_VARIABLES = frozenset({"T", "Z", "Y", "Q"})
_RECEIPT_ORIENTATIONS = frozenset({"as_is", "transpose"})
_RECEIPT_GROUP_TO_VARIABLE = {
    "Z": frozenset({"T", "Z"}),
    "Y": frozenset({"Y"}),
    "Q": frozenset({"Q"}),
}
_URI_OR_SCHEME_PREFIX = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _portable_receipt_text(value: Any, *, field: str, basename: bool = False) -> str:
    if not isinstance(value, str):
        raise SchemaError(
            f"source_receipt field {field!r} must be a portable string"
        )
    if not value or value in {".", ".."}:
        raise SchemaError(f"source_receipt field {field!r} must not be empty")
    if _URI_OR_SCHEME_PREFIX.match(value) or "/" in value or "\\" in value:
        qualifier = " filename" if basename else " value"
        raise SchemaError(
            f"source_receipt field {field!r} contains a nonportable{qualifier}"
        )
    return value


def _portable_receipt_shape(value: Any, *, field: str) -> list[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise SchemaError(
            f"source_receipt field {field!r} must be a two-dimensional shape"
        )
    shape: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise SchemaError(
                f"source_receipt field {field!r} must contain integer dimensions"
            )
        dimension = int(item)
        if dimension < 0:
            raise SchemaError(
                f"source_receipt field {field!r} must contain nonnegative dimensions"
            )
        shape.append(dimension)
    return shape


def _portable_receipt_item(matrix_name: str, item: Any) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        raise SchemaError(
            f"source_receipt group {matrix_name!r} must contain a mapping"
        )
    fields = set(item)
    if not all(isinstance(key, str) for key in fields):
        raise SchemaError("source_receipt keys must be strings")
    unknown = fields - _RECEIPT_FIELDS
    if unknown:
        name = sorted(unknown)[0]
        raise SchemaError(
            f"source_receipt contains unsupported or nonportable field: {name}"
        )
    missing = _RECEIPT_FIELDS - fields
    if missing:
        name = sorted(missing)[0]
        raise SchemaError(f"source_receipt is missing required field: {name}")

    source_id = _portable_receipt_text(item["source_id"], field="source_id")
    source_variable = _portable_receipt_text(
        item["source_variable"], field="source_variable"
    )
    if source_variable not in _RECEIPT_VARIABLES:
        raise SchemaError(
            f"source_receipt field 'source_variable' is unsupported: {source_variable}"
        )
    expected_variables = _RECEIPT_GROUP_TO_VARIABLE[matrix_name]
    if source_variable not in expected_variables:
        expected_text = "/".join(sorted(expected_variables))
        raise SchemaError(
            f"source_receipt group {matrix_name!r} requires source_variable "
            f"{expected_text!r}, got {source_variable!r}"
        )
    source_file = _portable_receipt_text(
        item["source_file"], field="source_file", basename=True
    )
    dtype = _portable_receipt_text(item["dtype"], field="dtype")
    orientation = _portable_receipt_text(item["orientation"], field="orientation")
    if orientation not in _RECEIPT_ORIENTATIONS:
        raise SchemaError(
            f"source_receipt field 'orientation' is unsupported: {orientation}"
        )
    source_shape = _portable_receipt_shape(
        item["source_shape"], field="source_shape"
    )
    final_shape = _portable_receipt_shape(item["final_shape"], field="final_shape")
    expected_final_shape = (
        [source_shape[1], source_shape[0]]
        if orientation == "transpose"
        else source_shape
    )
    if final_shape != expected_final_shape:
        raise SchemaError(
            f"source_receipt group {matrix_name!r} has contradictory orientation "
            f"and shape metadata"
        )
    return {
        "source_id": source_id,
        "source_variable": source_variable,
        "source_file": source_file,
        "source_shape": source_shape,
        "final_shape": final_shape,
        "dtype": dtype,
        "orientation": orientation,
    }


def validate_portable_receipt(receipt: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize the explicit raw-input receipt schema."""

    if receipt is None:
        return {}
    if not isinstance(receipt, Mapping):
        raise SchemaError("source_receipt must be a mapping")

    result: dict[str, Any] = {}
    for raw_name, item in receipt.items():
        if not isinstance(raw_name, str):
            raise SchemaError("source_receipt keys must be strings")
        if raw_name not in _RECEIPT_GROUPS:
            raise SchemaError(
                f"source_receipt contains unsupported or nonportable field: {raw_name}"
            )
        result[raw_name] = _portable_receipt_item(raw_name, item)
    return result


@dataclass(frozen=True)
class BaseMatrices:
    """Explicit arrays required by the base-H5 contract."""

    arrays: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "arrays",
            {str(name): np.asarray(values) for name, values in self.arrays.items()},
        )

    @classmethod
    def from_mapping(cls, arrays: Mapping[str, np.ndarray]) -> "BaseMatrices":
        return cls(arrays)

    def missing(self) -> tuple[str, ...]:
        return tuple(name for name in REQUIRED_GROUPS if name not in self.arrays)


@dataclass(frozen=True)
class BaseBuildResult:
    """Portable build result; the local path is intentionally not serialized."""

    h5_path: Path
    source_fingerprints: Mapping[str, str]
    axis_manifest: Mapping[str, Mapping[str, object]]
    source_receipt: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "h5_path", Path(self.h5_path))
        object.__setattr__(self, "source_receipt", validate_portable_receipt(self.source_receipt))

    def to_dict(self) -> dict[str, object]:
        return {
            "h5_file": self.h5_path.name,
            "source_fingerprints": dict(self.source_fingerprints),
            "axis_manifest": {
                key: dict(value) for key, value in self.axis_manifest.items()
            },
            "source_receipt": self.source_receipt,
        }
