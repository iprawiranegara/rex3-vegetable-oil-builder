"""Public raw-Rex3-to-base-HDF5 build boundary.

This module is deliberately separate from the vegetable-oil allocation build.
It accepts a small, path-bearing runtime configuration, verifies every source
fingerprint and declared orientation, constructs the ten arrays required by
``write_base_h5``, and writes a path-free base-build receipt.

The configuration is intentionally tolerant about the spelling of declaration
containers (``matrices``/``raw_matrices`` and ``sources``/``source_files``),
but the values inside a declaration remain explicit.  In particular, matrix
orientation is never inferred from a square shape.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

import numpy as np

from .base_h5 import inspect_base_h5, read_base_h5, write_base_h5
from .errors import AllocationError, RawInputError
from .inversion import managed_cupy_inverse_provider, numpy_inverse_provider, validate_inverse_matrices
from .raw_input import (
    LabelDeclaration,
    RawInputResult,
    RawMatrixDeclaration,
    _adapt_declaration,
    load_labels,
)
from .receipt import _safe_artifact_name, derive_output_identity, finalize_output_identity
from .schema import AxisSpec, BaseMatrices, REQUIRED_GROUPS, stable_json
from .source_register import SourceFile, SourceRegister, validate_source_register

if TYPE_CHECKING:
    from .streamed_base_build import StreamedBaseBuildResult


BASE_BUILD_RECEIPT_SCHEMA = "rex3-base-build-receipt-1"
BASE_BUILD_SOFTWARE = "rex3-vegetable-oil-builder-0.1.0"
BASE_BUILD_COMMAND = "build-base"
BASE_BUILD_RELEASE_VERSION = "0.1.0"
BASE_BUILD_PROFILE_VALUES = frozenset({"production", "test-fixture"})
PRODUCTION_COUNTRY_COUNT = 189
PRODUCTION_PARENT_SECTOR_COUNT = 163
PRODUCTION_BASE_DIMENSION = PRODUCTION_COUNTRY_COUNT * PRODUCTION_PARENT_SECTOR_COUNT
PRODUCTION_FINAL_DEMAND_COUNT = 189
PRODUCTION_STRESSOR_COUNT = 24
_BASE_OUTPUT_THRESHOLD = 1e-3
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_MATRIX_KEYS = ("Z", "Y", "Q")
_MATRIX_VARIABLE_ALIASES = {
    "T": ("T", "T_REX3"),
    "Z": ("T", "T_REX3", "Z", "Z_REX3"),
    "Y": ("Y", "Y_REX3"),
    "Q": ("Q", "Q_REX3"),
}
_AXIS_NAMES = frozenset({"sector_country", "final_demand", "stressor", "x_columns"})
_PUBLIC_BACKENDS = frozenset({"numpy", "cupy-managed", "hdf5-schur-cupy"})
_GHG_AXIS_ORDERS = {
    "stressor_sector_year": (0, 1, 2),
    "year_stressor_sector": (1, 2, 0),
    "stressor_year_sector": (0, 2, 1),
}
_GHG_TOP_FIELDS = frozenset({
    "source", "matrix", "source_id", "id", "path", "location", "file",
    "variable_name", "variable", "raw_variable", "source_shape", "shape",
    "expected_shape", "dimensions", "dtype", "orientation", "axis_order",
    "years", "value_kind", "kind", "labels", "stressor_labels", "year",
})
_GHG_SOURCE_FIELDS = _GHG_TOP_FIELDS - {"source", "matrix"}
_MATRIX_DECLARATION_FIELDS = frozenset({
    "matrix", "matrix_name", "source_id", "source", "id", "path", "location", "file",
    "variable_name", "variable", "raw_variable", "name", "orientation", "source_shape",
    "shape", "expected_shape", "dimensions", "dtype",
})
_BASE_CONFIG_FIELDS = frozenset({
    "public_build_identity", "build_identity", "release_version", "year", "profile", "backend", "tolerance",
    "dimensions", "expected_dimensions", "sources", "source_files", "raw_sources", "source_register",
    "matrices", "raw_matrices", "raw_inputs", "labels", "axes", "ghg_extension", "ghg", "release_map_bindings",
    "staged_hdf5",
})
_LABEL_DOMAIN = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*\.[A-Za-z]{2,63}$"
)
_LABEL_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:(?://|[^\s])")
_LABEL_HOST_ASSIGNMENT = re.compile(r"(?:^|\s)(?:host|hostname|machine|user|username)\s*[=:]", re.IGNORECASE)
_LABEL_IPV4 = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?$")
_LABEL_HOST_PORT = re.compile(r"^[A-Za-z0-9.-]+:\d{1,5}$")
_LABEL_COUNTRY_SECTOR = re.compile(r"^[^:\s]+::[^:\s]+$")
_LABEL_RELATIVE_PATH = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+$")


@dataclass(frozen=True)
class RawBaseBuildResult:
    """Local result plus the portable receipt emitted by a base build."""

    h5_path: Path
    receipt_path: Path
    receipt: Mapping[str, Any]
    matrices: BaseMatrices
    axes: Mapping[str, AxisSpec]


def _decode(value: Any) -> Any:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _public_text(value: Any, *, field: str, allow_empty: bool = False, allow_domain: bool = False) -> str:
    value = _decode(value)
    if not isinstance(value, str) or value != value.strip() or (not value and not allow_empty):
        raise ValueError(f"{field} must be a nonblank public string")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{field} contains control characters")
    if any(token in value for token in ("/", "\\")) or value.startswith((".", "~")):
        raise ValueError(f"{field} must be path-free")
    if "://" in value or re.match(r"^[A-Za-z]:", value):
        raise ValueError(f"{field} must be path-free")
    if _LABEL_SCHEME.match(value) or _LABEL_HOST_ASSIGNMENT.search(value):
        raise ValueError(f"{field} must be URI-free and host-free")
    if value.lower() in {"localhost", "localhost.localdomain"} or _LABEL_IPV4.fullmatch(value) or _LABEL_HOST_PORT.fullmatch(value):
        raise ValueError(f"{field} must be host-free")
    if not allow_domain and _LABEL_DOMAIN.fullmatch(value):
        raise ValueError(f"{field} must not contain host-like text")
    if not allow_domain and ".." in value:
        raise ValueError(f"{field} must not contain traversal-like text")
    return value


def _safe_id(value: Any, *, field: str) -> str:
    text = _public_text(value, field=field)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", text):
        raise ValueError(f"{field} has an unsafe identifier")
    return text


def _digest(value: Any, *, field: str) -> str:
    text = _decode(value)
    if not isinstance(text, str) or not _SHA256.fullmatch(text):
        raise ValueError(f"{field} must be a 64-character SHA-256 digest")
    return text.lower()


def _native_int(value: Any, *, field: str, minimum: int | None = None) -> int:
    value = _decode(value)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{field} must be a native integer")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{field} must be at least {minimum}")
    return result


def _shape(value: Any, *, field: str, dimensions: int) -> tuple[int, ...]:
    if isinstance(value, np.ndarray) and value.ndim != 1:
        raise ValueError(f"{field} must declare exactly {dimensions} dimensions")
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != dimensions:
        raise ValueError(f"{field} must declare exactly {dimensions} dimensions")
    return tuple(_native_int(item, field=f"{field}[{index}]", minimum=1) for index, item in enumerate(value))


def _backend_provider(backend: Any):
    if not isinstance(backend, str) or backend not in _PUBLIC_BACKENDS:
        raise ValueError("base build backend must explicitly be numpy, cupy-managed, or hdf5-schur-cupy")
    if backend == "hdf5-schur-cupy":
        raise ValueError("hdf5-schur-cupy requires the disk-backed base build path")
    return (numpy_inverse_provider if backend == "numpy" else managed_cupy_inverse_provider), backend


def _label_text(value: Any, *, field: str) -> str:
    value = _decode(value)
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{field} must be a nonblank public label")
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise ValueError(f"{field} contains control characters")
    if value.startswith(("/", "\\", ".", "~")) or re.match(r"^[A-Za-z]:[\\/]", value):
        raise ValueError(f"{field} must be path-free")
    scheme_like = _LABEL_SCHEME.match(value) and not _LABEL_COUNTRY_SECTOR.fullmatch(value)
    if "\\" in value or "://" in value or scheme_like or _LABEL_RELATIVE_PATH.fullmatch(value):
        raise ValueError(f"{field} must be path-free and URI-free")
    if (
        "@" in value
        or _LABEL_HOST_ASSIGNMENT.search(value)
        or _LABEL_DOMAIN.fullmatch(value)
        or value.lower() in {"localhost", "localhost.localdomain"}
        or _LABEL_IPV4.fullmatch(value)
        or _LABEL_HOST_PORT.fullmatch(value)
        or ".." in value
    ):
        raise ValueError(f"{field} must not contain host-like text")
    return value


def _config_object(path: str | Path | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(path, Mapping):
        value = path
    else:
        source = Path(path)
        try:
            value = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read base-build configuration: {source.name}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("base-build configuration must be a JSON object")
    return value


def _path_from(value: Any, *, field: str, config_path: Path | None) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a local path selected at runtime")
    result = Path(value)
    if not result.is_absolute() and config_path is not None:
        result = config_path.parent / result
    return result


def _declaration_map(config: Mapping[str, Any], names: tuple[str, ...]) -> Mapping[str, Any]:
    for name in names:
        value = config.get(name)
        if value is not None:
            if not isinstance(value, Mapping):
                raise ValueError(f"{name} must be an object keyed by public names")
            return value
    raise ValueError(f"configuration must declare {names[0]}")


def _reject_unknown_fields(value: Mapping[str, Any], allowed: frozenset[str], *, field: str) -> None:
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"{field} contains unsupported fields: {sorted(unknown)}")


def _source_entries(config: Mapping[str, Any], *, config_path: Path | None) -> tuple[SourceRegister, dict[str, dict[str, Any]]]:
    raw = None
    for key in ("sources", "source_files", "raw_sources", "source_register"):
        if key in config:
            raw = config[key]
            break
    if raw is None:
        raise ValueError("configuration must declare sources with locations and SHA-256 expectations")
    source_register_payload = raw if isinstance(raw, Mapping) and "files" in raw else None
    if source_register_payload is not None:
        raw = source_register_payload["files"]
    if isinstance(raw, Mapping):
        values = []
        for source_id, item in raw.items():
            if not isinstance(item, Mapping):
                raise ValueError(f"source declaration {source_id!r} must be an object")
            values.append(dict(item, source_id=source_id))
    elif isinstance(raw, list):
        values = raw
    else:
        raise ValueError("sources must be an array or object")

    release_version = str(
        (source_register_payload or {}).get("release_version", config.get("release_version", "0.1.0"))
    )
    files: list[SourceFile] = []
    details: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, Mapping):
            raise ValueError("each source declaration must be an object")
        source_id = _safe_id(item.get("source_id", item.get("id")), field="source_id")
        if source_id in seen:
            raise ValueError(f"duplicate source id: {source_id}")
        seen.add(source_id)
        path_value = item.get("path", item.get("location", item.get("file")))
        source_path = _path_from(path_value, field=f"source {source_id} path", config_path=config_path)
        if "sha256" not in item:
            raise ValueError(f"source {source_id} must declare an expected SHA-256")
        expected = _digest(item["sha256"], field=f"source {source_id} sha256")
        required = item.get("required", True)
        if type(required) is not bool:
            raise ValueError(f"source {source_id} required must be boolean")
        role = _public_text(item.get("role", "raw input"), field=f"source {source_id} role")
        public_identity = item.get("public_identity", item.get("identity", source_id))
        public_identity = _public_text(public_identity, field=f"source {source_id} public identity")
        files.append(SourceFile(source_id, source_path, expected, required))
        details[source_id] = {
            "source_id": source_id,
            "sha256": expected,
            "source_file": source_path.name,
            "role": role,
            "public_identity": public_identity,
        }
    register = SourceRegister(release_version=release_version, files=tuple(files))
    validate_source_register(register)
    return register, details


def _source_lookup(register: SourceRegister) -> dict[str, SourceFile]:
    return {entry.source_id: entry for entry in register.files}


def _load_base_matrices(
    declarations: Sequence[RawMatrixDeclaration],
    register: SourceRegister,
) -> RawInputResult:
    """Load each matrix independently so one file may expose T, Y, and Q.

    ``load_raw_input`` keeps its duplicate-source guard for the lower-level
    public adapter.  A raw base build has a separate explicit matrix identity,
    so it is valid for the three variables to share one publisher file.
    """

    matrices: dict[str, np.ndarray] = {}
    receipt: dict[str, Mapping[str, object]] = {}
    fingerprints = validate_source_register(register)
    for declaration in declarations:
        source = _source_lookup(register).get(declaration.source_id)
        if source is None or declaration.path.resolve() != source.path.resolve():
            raise RawInputError(f"raw declaration path does not match registered source: {declaration.source_id}")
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


def _matrix_declarations(config: Mapping[str, Any], *, config_path: Path | None, register: SourceRegister) -> tuple[RawMatrixDeclaration, ...]:
    raw = None
    for key in ("matrices", "raw_matrices", "raw_inputs"):
        if key in config:
            raw = config[key]
            break
    if raw is None:
        # A compact top-level mapping is accepted as a convenience, but the
        # source declaration remains explicit inside each matrix object.
        raw = {key: config[key] for key in _MATRIX_KEYS if key in config}
    if isinstance(raw, Mapping):
        items: list[tuple[str, Any]] = list(raw.items())
    elif isinstance(raw, list):
        items = []
        for value in raw:
            if not isinstance(value, Mapping):
                raise ValueError("matrix declarations must be objects")
            items.append((str(value.get("matrix", value.get("matrix_name", ""))), value))
    else:
        raise ValueError("matrices must be an object or array")

    source_files = _source_lookup(register)
    declarations: list[RawMatrixDeclaration] = []
    seen: set[str] = set()
    for raw_name, value in items:
        canonical_name = str(raw_name).upper()
        if canonical_name in {"T", "T_REX3", "Z_REX3"}:
            matrix_name = "Z"
        elif canonical_name in {"Y", "Y_REX3"}:
            matrix_name = "Y"
        elif canonical_name in {"Q", "Q_REX3"}:
            matrix_name = "Q"
        else:
            matrix_name = canonical_name
        if matrix_name not in _MATRIX_KEYS:
            raise ValueError(f"unsupported raw matrix declaration: {raw_name}")
        if matrix_name in seen:
            raise ValueError(f"duplicate matrix declaration: {matrix_name}")
        if not isinstance(value, Mapping):
            raise ValueError(f"matrix {matrix_name} declaration must be an object")
        _reject_unknown_fields(value, _MATRIX_DECLARATION_FIELDS, field=f"matrix {matrix_name}")
        seen.add(matrix_name)
        source_id = _safe_id(value.get("source_id", value.get("source", value.get("id"))), field=f"{matrix_name} source_id")
        source = source_files.get(source_id)
        if source is None:
            raise ValueError(f"matrix {matrix_name} references an undeclared source: {source_id}")
        explicit_path = value.get("path", value.get("location", value.get("file")))
        if explicit_path is not None:
            path = _path_from(explicit_path, field=f"{matrix_name} path", config_path=config_path)
            if path.resolve() != source.path.resolve():
                raise ValueError(f"matrix {matrix_name} path does not match source {source_id}")
        else:
            path = source.path
        variable = value.get("variable_name", value.get("variable", value.get("raw_variable", value.get("name"))))
        if not isinstance(variable, str) or not variable.strip():
            raise ValueError(f"matrix {matrix_name} must declare a source variable alias")
        aliases = _MATRIX_VARIABLE_ALIASES[matrix_name]
        alias_by_upper = {item.upper(): item for item in aliases}
        if variable.upper() not in alias_by_upper:
            raise ValueError(
                f"matrix {matrix_name} variable {variable!r} is unsupported; "
                f"accepted aliases are {', '.join(aliases)}"
            )
        variable = alias_by_upper[variable.upper()]
        orientation = value.get("orientation")
        if not isinstance(orientation, str) or orientation.lower() not in {"as_is", "native", "identity", "transpose"}:
            raise ValueError(f"matrix {matrix_name} must declare orientation as as_is or transpose")
        orientation = "transpose" if orientation.lower() == "transpose" else "as_is"
        shape = value.get("source_shape", value.get("shape", value.get("expected_shape", value.get("dimensions"))))
        if shape is None:
            raise ValueError(f"matrix {matrix_name} must declare source dimensions")
        shape = _shape(shape, field=f"matrix {matrix_name} source dimensions", dimensions=2)
        dtype = value.get("dtype")
        if dtype is None:
            raise ValueError(f"matrix {matrix_name} must declare a numeric dtype")
        try:
            dtype_value = np.dtype(dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"matrix {matrix_name} dtype is invalid") from exc
        if not np.issubdtype(dtype_value, np.number):
            raise ValueError(f"matrix {matrix_name} dtype must be numeric")
        dtype = str(dtype_value)
        declarations.append(
            RawMatrixDeclaration(
                source_id=source_id,
                path=path,
                variable_name=variable,
                matrix_name=matrix_name,
                source_shape=shape,
                dtype=dtype,
                orientation=str(orientation) if orientation is not None else None,
            )
        )
    if set(seen) != set(_MATRIX_KEYS):
        raise ValueError("matrices must declare exactly Z (or T), Y, and Q")
    return tuple(declarations)


def _normalise_label_value(value: Any, *, axis: str, position: int) -> Any:
    value = _decode(value)
    if value is None:
        raise ValueError(f"{axis} label at position {position} must not be null")
    if isinstance(value, Mapping):
        if axis == "sector_country":
            country_keys = tuple(key for key in ("country", "region") if key in value)
            sector_keys = tuple(key for key in ("sector", "activity") if key in value)
            if len(country_keys) != 1 or len(sector_keys) != 1 or set(value) - {"country", "region", "sector", "activity"}:
                raise ValueError(f"malformed sector-country label at position {position}")
            value = (value[country_keys[0]], value[sector_keys[0]])
        elif axis == "final_demand":
            country_keys = tuple(key for key in ("country", "region") if key in value)
            category_keys = tuple(key for key in ("category", "final_demand", "demand") if key in value)
            if len(country_keys) != 1 or len(category_keys) != 1 or set(value) - {"country", "region", "category", "final_demand", "demand"}:
                raise ValueError(f"malformed final-demand label at position {position}")
            value = (value[country_keys[0]], value[category_keys[0]])
        elif axis == "stressor":
            stressor_keys = tuple(key for key in ("name", "label") if key in value)
            if len(stressor_keys) != 1 or set(value) - {"name", "label"}:
                raise ValueError(f"malformed stressor label at position {position}")
            value = value[stressor_keys[0]]
        else:
            raise ValueError(f"structured labels are not supported for {axis}")
    if isinstance(value, (list, tuple)):
        if axis in {"sector_country", "final_demand"}:
            if len(value) != 2:
                raise ValueError(f"{axis} labels must contain exactly country and member")
            value = tuple(_label_text(item, field=f"{axis} label {position} member {index}") for index, item in enumerate(value))
        else:
            raise ValueError(f"stressor labels must be scalar strings")
    else:
        value = _label_text(value, field=f"{axis} label {position}")
    return value


def _validate_labels(values: Sequence[Any], *, axis: str, expected: int | None = None) -> tuple[Any, ...]:
    if not isinstance(values, (list, tuple, np.ndarray)):
        raise ValueError(f"{axis} labels must be an ordered array")
    normalized = tuple(_normalise_label_value(item, axis=axis, position=index) for index, item in enumerate(values))
    if expected is not None and len(normalized) != expected:
        raise ValueError(f"{axis} label length mismatch: expected {expected}, got {len(normalized)}")
    keys = [stable_json(item) for item in normalized]
    if not normalized or len(set(keys)) != len(keys):
        raise ValueError(f"{axis} labels must be non-empty and duplicate-free")
    return normalized


def _labels_from_declaration(value: Any, *, axis: str, config_path: Path | None, register: SourceRegister, expected: int | None) -> tuple[Any, ...]:
    if isinstance(value, (list, tuple, np.ndarray)):
        return _validate_labels(value, axis=axis, expected=expected)
    if not isinstance(value, Mapping):
        raise ValueError(f"{axis} labels must be an ordered array or declaration")
    if "values" in value:
        return _validate_labels(value["values"], axis=axis, expected=expected)
    source_id = _safe_id(value.get("source_id", value.get("source")), field=f"{axis} label source_id")
    source = _source_lookup(register).get(source_id)
    if source is None:
        raise ValueError(f"{axis} labels reference an undeclared source: {source_id}")
    explicit_path = value.get("path", value.get("location", value.get("file")))
    path = source.path if explicit_path is None else _path_from(explicit_path, field=f"{axis} label path", config_path=config_path)
    if path.resolve() != source.path.resolve():
        raise ValueError(f"{axis} label path does not match source {source_id}")
    variable = value.get("variable_name", value.get("variable"))
    labels = load_labels(
        LabelDeclaration(source_id, path, str(variable) if variable is not None else None, expected),
        register,
    )
    return _validate_labels(labels, axis=axis, expected=expected)


def _axis_labels(config: Mapping[str, Any], *, config_path: Path | None, register: SourceRegister, dimensions: Mapping[str, int]) -> dict[str, AxisSpec]:
    labels_value = config.get("labels", config.get("axes"))
    if not isinstance(labels_value, Mapping):
        raise ValueError("configuration must declare ordered labels for sector-country, final-demand, and stressor axes")
    aliases = {
        "sector_country": ("sector_country", "sector-country", "T", "t"),
        "final_demand": ("final_demand", "final-demand", "Y", "y"),
        "stressor": ("stressor", "stressors", "Q", "q"),
    }
    axes: dict[str, AxisSpec] = {}
    for axis, keys in aliases.items():
        value = next((labels_value[key] for key in keys if key in labels_value), None)
        if value is None:
            raise ValueError(f"configuration is missing ordered {axis} labels")
        labels = _labels_from_declaration(value, axis=axis, config_path=config_path, register=register, expected=dimensions[axis])
        axes[axis] = AxisSpec(axis, labels)
    axes["x_columns"] = AxisSpec("x_columns", ("Total Output",))
    return axes


def _sector_country_parts(label: Any, *, position: int) -> tuple[str, str]:
    if isinstance(label, str):
        if "::" not in label:
            raise ValueError("production sector-country labels must use country::sector form")
        country, sector = label.split("::", 1)
    elif isinstance(label, (tuple, list)) and len(label) == 2:
        country, sector = label
    else:
        raise ValueError(f"production sector-country label {position} is not consumable")
    return (
        _label_text(country, field=f"sector-country country {position}"),
        _label_text(sector, field=f"sector-country sector {position}"),
    )


def _validate_production_axes(
    axes: Mapping[str, AxisSpec],
    *,
    country_count: int | None = None,
    parent_sector_count: int | None = None,
    final_demand_count: int | None = None,
) -> tuple[str, ...]:
    country_count = PRODUCTION_COUNTRY_COUNT if country_count is None else country_count
    parent_sector_count = PRODUCTION_PARENT_SECTOR_COUNT if parent_sector_count is None else parent_sector_count
    final_demand_count = PRODUCTION_FINAL_DEMAND_COUNT if final_demand_count is None else final_demand_count
    labels = tuple(axes["sector_country"].labels)
    expected = country_count * parent_sector_count
    if len(labels) != expected:
        raise ValueError("production base sector-country axis must contain 30,807 labels")
    countries: list[str] = []
    for block_start in range(0, expected, parent_sector_count):
        block = [_sector_country_parts(label, position=block_start + offset) for offset, label in enumerate(labels[block_start : block_start + parent_sector_count])]
        country = block[0][0]
        if any(member[0] != country for member in block):
            raise ValueError("production sector-country labels must use contiguous country blocks")
        sectors = [member[1] for member in block]
        if len(set(sectors)) != len(sectors):
            raise ValueError("production sector-country labels must not duplicate sectors within a country block")
        countries.append(country)
    if len(countries) != country_count or len(set(countries)) != country_count:
        raise ValueError("production sector-country labels must contain 189 ordered countries")
    if len(axes["final_demand"].labels) != final_demand_count:
        raise ValueError("production base final-demand axis must contain 189 labels")
    for position, label in enumerate(axes["final_demand"].labels):
        if isinstance(label, (tuple, list)):
            if len(label) != 2 or any(not isinstance(member, str) for member in label):
                raise ValueError(f"final_demand label {position} must be a two-string pair or scalar")
            for member_index, member in enumerate(label):
                _label_text(member, field=f"final_demand label {position} member {member_index}")
        else:
            _label_text(label, field=f"final_demand label {position}")
    for position, label in enumerate(axes["stressor"].labels):
        if isinstance(label, (tuple, list)):
            raise ValueError(f"stressor label {position} must be a scalar string")
        _label_text(label, field=f"stressor label {position}")
    return tuple(countries)


def _country_order_from_axis(axes: Mapping[str, AxisSpec]) -> tuple[str, ...]:
    """Extract the contiguous production country order from an axis."""
    # Keep independent receipt validation on exactly the same authority as
    # the build boundary.  Looking only at the first label of each block is
    # insufficient: a later malformed member or a scalar sector label could
    # otherwise be smuggled into a mutated HDF5 axis.
    return _validate_production_axes(axes)


def _profile_dimensions(profile: str, dimensions: Mapping[str, int]) -> None:
    if profile != "production":
        return
    if dimensions["sector_country"] != PRODUCTION_BASE_DIMENSION or dimensions["final_demand"] != PRODUCTION_FINAL_DEMAND_COUNT:
        raise ValueError("production base dimensions must be (30807, 189) before transformation")


def _ghg_source_value(config: Mapping[str, Any]) -> Mapping[str, Any]:
    value = config.get("ghg_extension", config.get("ghg"))
    if not isinstance(value, Mapping):
        raise ValueError("2022 base builds must declare a GHG extension input")
    source_value = value.get("source", value.get("matrix", value))
    if not isinstance(source_value, Mapping):
        raise ValueError("GHG extension source declaration must be an object")
    return value


def _ghg_label_count(config: Mapping[str, Any], *, config_path: Path | None, register: SourceRegister, dimensions: Mapping[str, int]) -> int:
    value = _ghg_source_value(config)
    _reject_unknown_fields(value, _GHG_TOP_FIELDS, field="GHG extension")
    source_value = value.get("source", value.get("matrix", value))
    _reject_unknown_fields(source_value, _GHG_SOURCE_FIELDS, field="GHG source")
    declared_year = _native_int(value.get("year"), field="GHG year", minimum=1)
    if declared_year != int(config.get("year", 2022)):
        raise ValueError("GHG extension year must match the selected build year")
    variable = source_value.get("variable_name", source_value.get("variable", source_value.get("raw_variable")))
    if not isinstance(variable, str) or not variable.strip():
        raise ValueError("GHG extension must declare a source variable")
    _public_text(variable, field="GHG source variable")
    declared_dtype = source_value.get("dtype", value.get("dtype"))
    if declared_dtype is None:
        raise ValueError("GHG extension must declare a numeric dtype")
    try:
        dtype = np.dtype(declared_dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError("GHG extension dtype is invalid") from exc
    if not np.issubdtype(dtype, np.number):
        raise ValueError("GHG extension dtype must be numeric")
    shape_value = source_value.get("source_shape", source_value.get("shape", source_value.get("expected_shape", source_value.get("dimensions"))))
    if isinstance(shape_value, np.ndarray) and shape_value.ndim != 1:
        raise ValueError("GHG source dimensions must contain two or three entries")
    if not isinstance(shape_value, (list, tuple, np.ndarray)) or len(shape_value) not in {2, 3}:
        raise ValueError("GHG source dimensions must contain two or three entries")
    shape = _shape(shape_value, field="GHG source dimensions", dimensions=len(shape_value))
    orientation = source_value.get("orientation", value.get("orientation"))
    if orientation is None:
        raise ValueError("GHG extension orientation must be declared")
    orientation = str(orientation).lower()
    if orientation not in {"as_is", "native", "identity", "transpose"}:
        raise ValueError("GHG extension orientation is invalid")
    if len(shape) == 2:
        declared_axis_order = source_value.get("axis_order", value.get("axis_order"))
        if declared_axis_order is not None:
            raise ValueError("2-D GHG declarations must not declare axis_order")
        extra_years = value.get("years", source_value.get("years"))
        if extra_years is not None:
            empty_years = isinstance(extra_years, (list, tuple, np.ndarray)) and len(extra_years) == 0
            if not empty_years:
                raise ValueError("2-D GHG declarations must not declare a year axis")
        stressor_count = shape[0] if orientation != "transpose" else shape[1]
    else:
        axis_order = source_value.get("axis_order", value.get("axis_order"))
        if not isinstance(axis_order, str) or axis_order.lower().replace("-", "_") not in _GHG_AXIS_ORDERS:
            raise ValueError("GHG 3-D source must declare an allowed axis_order")
        order = _GHG_AXIS_ORDERS[axis_order.lower().replace("-", "_")]
        oriented_shape = (shape[1], shape[0], shape[2]) if orientation == "transpose" else shape
        canonical_shape = tuple(oriented_shape[index] for index in order)
        stressor_count = canonical_shape[0]
        years = value.get("years", source_value.get("years"))
        if not isinstance(years, (list, tuple, np.ndarray)) or len(years) != canonical_shape[2]:
            raise ValueError("GHG years must match the selected year axis")
        native_years = [_native_int(item, field="GHG year", minimum=1) for item in years]
        if len(set(native_years)) != len(native_years) or native_years != sorted(native_years):
            raise ValueError("GHG years must be ordered native integers without duplicates")
    labels_value = value.get("labels", value.get("stressor_labels"))
    if labels_value is None:
        labels_value = source_value.get("labels", source_value.get("stressor_labels"))
    if labels_value is None:
        raise ValueError("GHG extension must declare matching stressor labels")
    labels = _labels_from_declaration(labels_value, axis="stressor", config_path=config_path, register=register, expected=stressor_count)
    return len(labels)


def _dimensions(config: Mapping[str, Any]) -> dict[str, int]:
    value = config.get("dimensions", config.get("expected_dimensions"))
    if not isinstance(value, Mapping):
        raise ValueError("configuration must declare expected dimensions")
    aliases = {
        "sector_country": ("sector_country", "sector-country", "n"),
        "final_demand": ("final_demand", "final-demand", "m"),
        "stressor": ("stressor", "stressors", "q"),
    }
    result: dict[str, int] = {}
    for name, keys in aliases.items():
        raw = next((value[key] for key in keys if key in value), None)
        result[name] = _native_int(raw, field=f"expected dimension {name}", minimum=1)
    return result


def _source_receipt(raw: RawInputResult) -> dict[str, Any]:
    # ``raw_input`` already emits basename-only entries.  Keep this mapping
    # restricted to the three source matrix groups accepted by base-h5-1.
    return {name: dict(value) for name, value in raw.receipt.items() if name in _MATRIX_KEYS}


def _semantic_digest(value: Any) -> str:
    """Return a stable digest for a path-free semantic value."""

    return hashlib.sha256(stable_json(value).encode("utf-8")).hexdigest()


def _source_semantics(
    source_id: str,
    digest: str,
    detail: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Build the self-contained source identity embedded in a declaration."""

    source_id = _safe_id(source_id, field="source_id")
    result: dict[str, str] = {"source_id": source_id, "sha256": _digest(digest, field="source digest")}
    if detail is not None:
        for field in ("source_file", "role", "public_identity"):
            result[field] = _public_text(
                detail[field],
                field=f"source {source_id} {field}",
                allow_domain=(field == "source_file"),
            )
    return result


def _resolved_semantic_payload(
    *,
    raw: RawInputResult,
    declarations: Sequence[RawMatrixDeclaration],
    source_fingerprints: Mapping[str, str],
    numerical_manifest: Mapping[str, Any],
    source_details: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return the canonical path-free declaration semantics used everywhere.

    The same normalized object is hashed into the receipt, configuration
    fingerprint, and base-HDF5 root.  Keeping this assembly in one helper
    prevents a structurally valid receipt from silently drifting from the
    metadata bound to the written artifact.
    """

    declared_variables = {
        declaration.matrix_name: declaration.variable_name for declaration in declarations
    }
    matrix_receipts: list[dict[str, Any]] = []
    for name in _MATRIX_KEYS:
        item = dict(raw.receipt[name])
        source_id = _safe_id(item["source_id"], field=f"{name} source_id")
        source_shape = list(_shape(item["source_shape"], field=f"{name} source_shape", dimensions=2))
        final_shape = list(_shape(item["final_shape"], field=f"{name} final_shape", dimensions=2))
        item["matrix"] = name
        item["source_variable"] = declared_variables.get(name, item["source_variable"])
        item = {
            "matrix": name,
            "source": _source_semantics(source_id, source_fingerprints[source_id], (source_details or {}).get(source_id)),
            "source_variable": item["source_variable"],
            "source_shape": source_shape,
            "final_shape_sha256": _semantic_digest(final_shape),
            "dtype": item["dtype"],
            "orientation": item["orientation"],
        }
        matrix_receipts.append(item)
    ghg_manifest = dict(numerical_manifest["ghg_extension"])
    ghg_source_id = ghg_manifest.get("source_id")
    if ghg_source_id not in source_fingerprints:
        raise ValueError("GHG extension source is missing from source fingerprints")
    ghg_source_id = _safe_id(ghg_source_id, field="GHG source_id")
    ghg_shape = list(_shape(ghg_manifest["source_shape"], field="GHG source_shape", dimensions=len(ghg_manifest["source_shape"])))
    years = tuple(_native_int(item, field="GHG year", minimum=1) for item in ghg_manifest.get("years", ()))
    final_shape = list(_shape(ghg_manifest["final_shape"], field="GHG final_shape", dimensions=2))
    ghg_manifest = {
        "source": _source_semantics(ghg_source_id, source_fingerprints[ghg_source_id], (source_details or {}).get(ghg_source_id)),
        "source_variable": _public_text(ghg_manifest["source_variable"], field="GHG source_variable"),
        "source_shape": ghg_shape,
        "dtype": _public_text(ghg_manifest["dtype"], field="GHG dtype"),
        "orientation": ghg_manifest["orientation"],
        "axis_order": ghg_manifest.get("axis_order"),
        "year_count": len(years),
        "years_sha256": _semantic_digest(list(years)),
        "selected_year": _native_int(ghg_manifest["selected_year"], field="GHG selected_year", minimum=1),
        "value_kind": ghg_manifest["value_kind"],
        "final_shape_sha256": _semantic_digest(final_shape),
        "labels": list(ghg_manifest["labels"]),
        "year": _native_int(ghg_manifest["year"], field="GHG year", minimum=1),
    }
    return {"matrix_declarations": matrix_receipts, "ghg_extension": ghg_manifest}


def _semantic_fingerprint(semantic_payload: Mapping[str, Any]) -> str:
    """Hash canonical resolved raw/GHG declaration semantics."""

    canonical = {
        "matrix_declarations": sorted(
            (dict(item) for item in semantic_payload["matrix_declarations"]),
            key=lambda item: item["matrix"],
        ),
        "ghg_extension": dict(semantic_payload["ghg_extension"]),
    }
    return hashlib.sha256(stable_json(canonical).encode("utf-8")).hexdigest()


def _matrix_shapes_for_receipt(
    arrays: BaseMatrices | Mapping[str, Any],
) -> dict[str, list[int]]:
    """Return required matrix shapes without forcing a streamed value read."""

    values = arrays.arrays if isinstance(arrays, BaseMatrices) else arrays
    if set(values) != set(REQUIRED_GROUPS):
        raise ValueError("base-build receipt shapes must declare all required matrices")
    result: dict[str, list[int]] = {}
    for name in REQUIRED_GROUPS:
        value = values[name]
        if isinstance(value, (tuple, list)) and len(value) == 2:
            shape = _shape(value, field=f"matrix shape {name}", dimensions=2)
        else:
            shape = tuple(int(item) for item in np.asarray(value).shape)
            if len(shape) != 2 or any(item < 1 for item in shape):
                raise ValueError(f"matrix shape {name} must contain two positive dimensions")
        result[name] = list(shape)
    return result


def _portable_config_fingerprint(
    config: Mapping[str, Any],
    *,
    sources: Mapping[str, str],
    axes: Mapping[str, AxisSpec],
    arrays: BaseMatrices | Mapping[str, Any],
    identity: str,
    declarations: Sequence[RawMatrixDeclaration],
    raw_receipt: Mapping[str, Mapping[str, Any]],
    numerical_manifest: Mapping[str, Any],
    source_details: Mapping[str, Mapping[str, Any]],
    backend: str,
    release_map_bindings: Mapping[str, Any] | None,
) -> str:
    matrix_semantics = []
    for declaration in declarations:
        receipt = dict(raw_receipt[declaration.matrix_name])
        receipt.pop("source_file", None)
        matrix_semantics.append(
            {
                "matrix": declaration.matrix_name,
                "source_id": declaration.source_id,
                "source_variable": declaration.variable_name,
                "orientation": receipt.get("orientation"),
                "source_shape": receipt.get("source_shape"),
                "final_shape_sha256": _semantic_digest(receipt.get("final_shape")),
                "dtype": receipt.get("dtype"),
                "sha256": sources[declaration.source_id],
            }
        )
    semantic_payload = _resolved_semantic_payload(
        raw=RawInputResult(matrices={}, receipt=raw_receipt, source_fingerprints=sources),
        declarations=declarations,
        source_fingerprints=sources,
        numerical_manifest=numerical_manifest,
        source_details=source_details,
    )
    payload = {
        "public_build_identity": identity,
        "year": int(config.get("year", 2022)),
        "release_version": str(config.get("release_version", "0.1.0")),
        "profile": str(config.get("profile", "test-fixture")),
        "backend": backend,
        "tolerance": float(config.get("tolerance", 1e-7)),
        "sources": dict(sorted(sources.items())),
        "source_identities": {
            key: {field: item for field, item in value.items() if field != "source_file"}
            for key, value in sorted(source_details.items())
        },
        "matrix_declarations": sorted(matrix_semantics, key=lambda item: item["matrix"]),
        "resolved_semantics": semantic_payload,
        "axes": {name: axis.manifest() for name, axis in sorted(axes.items())},
        "shapes": _matrix_shapes_for_receipt(arrays),
        "ghg_extension": dict(numerical_manifest.get("ghg_extension", {})),
        "release_map_bindings": release_map_bindings,
    }
    return hashlib.sha256(stable_json(payload).encode("utf-8")).hexdigest()


def _check(name: str, message: str, *, passed: bool = True, observed: Any = None, expected: Any = None) -> dict[str, Any]:
    return {
        "name": name,
        "status": "passed" if passed else "failed",
        "passed": bool(passed),
        "message": _public_text(message, field="check message"),
        "observed": observed,
        "expected": expected,
    }


def _receipt_payload(
    *,
    config: Mapping[str, Any],
    identity: str,
    source_details: Mapping[str, Mapping[str, Any]],
    source_fingerprints: Mapping[str, str],
    raw: RawInputResult,
    declarations: Sequence[RawMatrixDeclaration],
    axes: Mapping[str, AxisSpec],
    arrays: BaseMatrices | Mapping[str, Any],
    output_identity: Mapping[str, Any],
    checks: Sequence[Mapping[str, Any]],
    numerical_manifest: Mapping[str, Any],
    backend: str,
    release_map_bindings: Mapping[str, Any] | None,
) -> dict[str, Any]:
    semantic_payload = _resolved_semantic_payload(
        raw=raw,
        declarations=declarations,
        source_fingerprints=source_fingerprints,
        numerical_manifest=numerical_manifest,
        source_details=source_details,
    )
    matrix_receipts = {
        item["matrix"]: {key: value for key, value in item.items() if key != "matrix"}
        for item in semantic_payload["matrix_declarations"]
    }
    ghg_manifest = semantic_payload["ghg_extension"]
    semantic_fingerprint = _semantic_fingerprint(semantic_payload)
    declared_ids = {
        item["source"]["source_id"] for item in semantic_payload["matrix_declarations"]
    }
    declared_ids.add(ghg_manifest["source"]["source_id"])
    auxiliary_sources = {
        source_id: _source_semantics(source_id, source_fingerprints[source_id], source_details[source_id])
        for source_id in sorted(source_fingerprints)
        if source_id not in declared_ids
    }
    output_payload = dict(output_identity)
    output_payload["semantic_fingerprint"] = semantic_fingerprint
    # The output identity used by the generic receipt helper includes source
    # fingerprints for its own checks.  The public base-build receipt carries
    # those identities in the keyed ``sources`` object instead, avoiding a
    # second dynamic cross-reference surface in the schema.
    output_payload.pop("source_fingerprints", None)
    payload = {
        "receipt_schema": BASE_BUILD_RECEIPT_SCHEMA,
        "command": BASE_BUILD_COMMAND,
        "public_build_identity": identity,
        "release_version": str(config.get("release_version", "0.1.0")),
        "year": int(config.get("year", 2022)),
        "software": BASE_BUILD_SOFTWARE,
        "semantic_fingerprint": semantic_fingerprint,
        "configuration_fingerprint": _portable_config_fingerprint(
            config,
            sources=source_fingerprints,
            axes=axes,
            arrays=arrays,
            identity=identity,
            declarations=declarations,
            raw_receipt=raw.receipt,
            numerical_manifest=numerical_manifest,
            source_details=source_details,
            backend=backend,
            release_map_bindings=release_map_bindings,
        ),
        "matrix_declarations": matrix_receipts,
        "ghg_extension": ghg_manifest,
        "auxiliary_sources": auxiliary_sources,
        "output": output_payload,
        "checks": [dict(item) for item in checks],
    }
    return payload


def _assert_no_local_paths(value: Any, *, field: str = "receipt") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_no_local_paths(key, field=field)
            _assert_no_local_paths(item, field=f"{field}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_no_local_paths(item, field=f"{field}[{index}]")
    elif isinstance(value, str):
        if value.startswith(("/", "\\", "~/", "./", "../")) or re.match(r"^[A-Za-z]:[\\/]", value):
            raise ValueError(f"{field} contains a local path")
        if "\\" in value or re.search(r"(^|\s)[^\s/]+/[^\s]*", value):
            raise ValueError(f"{field} contains a local path")


def write_base_build_receipt(path: str | Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and write a path-free raw-base receipt."""

    normalized = validate_base_build_receipt_payload(payload)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(normalized, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return normalized


def read_base_build_receipt(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read a valid base-build receipt: {source.name}") from exc
    return validate_base_build_receipt_payload(payload)


def validate_base_build_receipt_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("base-build receipt must be an object")
    required = {"receipt_schema", "command", "public_build_identity", "release_version", "year", "software", "configuration_fingerprint", "semantic_fingerprint", "matrix_declarations", "ghg_extension", "auxiliary_sources", "output", "checks"}
    if set(payload) != required:
        raise ValueError("base-build receipt fields are incomplete or unsupported")
    if payload["receipt_schema"] != BASE_BUILD_RECEIPT_SCHEMA or payload["command"] != BASE_BUILD_COMMAND:
        raise ValueError("base-build receipt schema or command is unsupported")
    _safe_id(payload["public_build_identity"], field="public_build_identity")
    release_version = _public_text(payload["release_version"], field="release_version")
    if release_version != BASE_BUILD_RELEASE_VERSION:
        raise ValueError(f"base-build receipt release_version must be {BASE_BUILD_RELEASE_VERSION}")
    if type(payload["year"]) is not int or payload["year"] != 2022:
        raise ValueError("base-build receipt year must be 2022")
    _public_text(payload["software"], field="software")
    _digest(payload["configuration_fingerprint"], field="configuration_fingerprint")
    declared_semantic_fingerprint = _digest(payload["semantic_fingerprint"], field="semantic_fingerprint")

    declarations = payload["matrix_declarations"]
    if not isinstance(declarations, Mapping) or set(declarations) != set(_MATRIX_KEYS):
        raise ValueError("base-build receipt must declare exactly Z, Y, and Q matrix objects")
    canonical_declarations: list[dict[str, Any]] = []
    declaration_fields = {"source", "source_variable", "source_shape", "final_shape_sha256", "dtype", "orientation"}
    source_identity_fields = {"source_id", "sha256", "source_file", "role", "public_identity"}
    for matrix in _MATRIX_KEYS:
        item = declarations[matrix]
        if not isinstance(item, Mapping) or set(item) != declaration_fields:
            raise ValueError(f"base-build {matrix} declaration fields are incomplete or unsupported")
        source = item["source"]
        if not isinstance(source, Mapping) or set(source) != source_identity_fields:
            raise ValueError(f"base-build {matrix} source identity is incomplete")
        source_id = _safe_id(source["source_id"], field=f"{matrix} source_id")
        source_digest = _digest(source["sha256"], field=f"{matrix} source digest")
        _public_text(source["source_file"], field=f"{matrix} source_file", allow_domain=True)
        _public_text(source["role"], field=f"{matrix} source role")
        _public_text(source["public_identity"], field=f"{matrix} source public_identity")
        source_variable = _public_text(item["source_variable"], field=f"{matrix} source_variable")
        if source_variable not in set(_MATRIX_VARIABLE_ALIASES[matrix]):
            raise ValueError(f"{matrix} source_variable is not a supported public alias")
        source_shape = list(_shape(item["source_shape"], field=f"{matrix} source_shape", dimensions=2))
        _digest(item["final_shape_sha256"], field=f"{matrix} final_shape_sha256")
        if item["orientation"] not in {"as_is", "transpose"}:
            raise ValueError(f"{matrix} orientation is invalid")
        try:
            dtype = np.dtype(item["dtype"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{matrix} dtype is invalid") from exc
        if not np.issubdtype(dtype, np.number):
            raise ValueError(f"{matrix} dtype must be numeric")
        canonical_declarations.append({
            "matrix": matrix,
            "source": {
                "source_id": source_id,
                "sha256": source_digest,
                "source_file": source["source_file"],
                "role": source["role"],
                "public_identity": source["public_identity"],
            },
            "source_variable": source_variable,
            "source_shape": source_shape,
            "final_shape_sha256": item["final_shape_sha256"].lower(),
            "dtype": str(dtype),
            "orientation": item["orientation"],
        })

    ghg = payload["ghg_extension"]
    ghg_fields = {"source", "source_variable", "source_shape", "dtype", "orientation", "axis_order", "year_count", "years_sha256", "selected_year", "value_kind", "final_shape_sha256", "labels", "year"}
    if not isinstance(ghg, Mapping) or set(ghg) != ghg_fields:
        raise ValueError("base-build receipt GHG extension declaration is invalid")
    ghg_source = ghg["source"]
    if not isinstance(ghg_source, Mapping) or set(ghg_source) != source_identity_fields:
        raise ValueError("base-build receipt GHG source identity is incomplete")
    ghg_source_id = _safe_id(ghg_source["source_id"], field="GHG source_id")
    ghg_digest = _digest(ghg_source["sha256"], field="GHG source digest")
    _public_text(ghg_source["source_file"], field="GHG source_file", allow_domain=True)
    _public_text(ghg_source["role"], field="GHG source role")
    _public_text(ghg_source["public_identity"], field="GHG source public_identity")
    _public_text(ghg["source_variable"], field="GHG source_variable")
    ghg_shape = _shape(ghg["source_shape"], field="GHG source_shape", dimensions=len(ghg["source_shape"]))
    if len(ghg_shape) not in {2, 3}:
        raise ValueError("base-build receipt GHG source_shape is invalid")
    try:
        ghg_dtype = np.dtype(ghg["dtype"])
    except (TypeError, ValueError) as exc:
        raise ValueError("base-build receipt GHG dtype is invalid") from exc
    if not np.issubdtype(ghg_dtype, np.number):
        raise ValueError("base-build receipt GHG dtype must be numeric")
    if ghg["orientation"] not in {"as_is", "transpose"}:
        raise ValueError("base-build receipt GHG orientation is invalid")
    if type(ghg["year"]) is not int or ghg["year"] != 2022 or type(ghg["selected_year"]) is not int or ghg["selected_year"] != 2022:
        raise ValueError("base-build receipt GHG selected year must be 2022")
    year_count = _native_int(ghg["year_count"], field="GHG year_count", minimum=0)
    years_digest = _digest(ghg["years_sha256"], field="GHG years_sha256")
    if len(ghg_shape) == 2:
        if ghg["axis_order"] is not None or year_count != 0 or years_digest != _semantic_digest([]):
            raise ValueError("base-build receipt 2-D GHG declarations cannot contain year-axis semantics")
    elif ghg["axis_order"] not in _GHG_AXIS_ORDERS or year_count < 1:
        raise ValueError("base-build receipt 3-D GHG declarations require axis order and years")
    if ghg["value_kind"] not in {"intensity", "absolute"}:
        raise ValueError("base-build receipt GHG value_kind is invalid")
    _digest(ghg["final_shape_sha256"], field="GHG final_shape_sha256")
    labels = ghg["labels"]
    if not isinstance(labels, list) or not labels or len({stable_json(item) for item in labels}) != len(labels):
        raise ValueError("base-build receipt GHG labels are invalid")
    for position, label in enumerate(labels):
        _label_text(label, field=f"GHG receipt label {position}")

    auxiliary = payload["auxiliary_sources"]
    if not isinstance(auxiliary, Mapping):
        raise ValueError("base-build auxiliary_sources must be an object keyed by source ID")
    auxiliary_fields = {"source_id", "sha256", "source_file", "role", "public_identity"}
    declared_ids = {item["source"]["source_id"] for item in canonical_declarations}
    declared_ids.add(ghg_source_id)
    canonical_auxiliary: dict[str, dict[str, str]] = {}
    for key, source in auxiliary.items():
        source_id = _safe_id(key, field="auxiliary source key")
        if source_id in declared_ids:
            raise ValueError("base-build auxiliary source duplicates a declared matrix or GHG source")
        if not isinstance(source, Mapping) or set(source) != auxiliary_fields:
            raise ValueError("base-build auxiliary source identity is incomplete")
        if _safe_id(source["source_id"], field="auxiliary source_id") != source_id:
            raise ValueError("base-build auxiliary source key does not match source_id")
        source_digest = _digest(source["sha256"], field=f"auxiliary source {source_id} digest")
        _public_text(source["source_file"], field=f"auxiliary source {source_id} source_file", allow_domain=True)
        _public_text(source["role"], field=f"auxiliary source {source_id} role")
        _public_text(source["public_identity"], field=f"auxiliary source {source_id} public_identity")
        canonical_auxiliary[source_id] = {
            "source_id": source_id,
            "sha256": source_digest,
            "source_file": source["source_file"],
            "role": source["role"],
            "public_identity": source["public_identity"],
        }

    output = payload["output"]
    if not isinstance(output, Mapping):
        raise ValueError("base-build receipt output must be an object")
    output_required = {"artifact_name", "hdf5_sha256", "schema_version", "release_version", "year", "required_groups", "shapes", "total_output_column", "axis_lengths", "axis_hashes", "backend_identity", "profile", "semantic_fingerprint"}
    output_allowed = output_required | {"release_map_bindings"}
    if set(output) - output_allowed or not output_required.issubset(output):
        raise ValueError("base-build receipt output fields are incomplete or unsupported")
    _safe_artifact_name(output["artifact_name"])
    _digest(output["hdf5_sha256"], field="output hdf5_sha256")
    if _digest(output["semantic_fingerprint"], field="output semantic_fingerprint") != declared_semantic_fingerprint:
        raise ValueError("base-build receipt output semantic fingerprint does not match receipt semantics")
    if type(output["year"]) is not int or output["schema_version"] != "base-h5-1" or output["release_version"] != release_version or output["year"] != 2022:
        raise ValueError("base-build receipt output identity is inconsistent")
    if not isinstance(output["required_groups"], list) or tuple(output["required_groups"]) != tuple(REQUIRED_GROUPS) or output["total_output_column"] != "Total Output":
        raise ValueError("base-build receipt output matrix contract is invalid")
    if output["profile"] not in BASE_BUILD_PROFILE_VALUES or output["backend_identity"] not in _PUBLIC_BACKENDS:
        raise ValueError("base-build receipt output backend or profile is invalid")
    if output["profile"] == "production" and "release_map_bindings" not in output:
        raise ValueError("production base-build receipt output requires release map bindings")
    if "release_map_bindings" in output:
        try:
            from .release_maps import validate_release_map_bindings
            validate_release_map_bindings(output["release_map_bindings"], release_version=release_version)
            bindings = output["release_map_bindings"]
            if bindings.get("release_version") != BASE_BUILD_RELEASE_VERSION:
                raise ValueError("release-map binding release_version is not the public release")
            if any(
                artifact.get("version") != BASE_BUILD_RELEASE_VERSION
                for artifact in bindings.get("artifacts", {}).values()
            ):
                raise ValueError("release-map artifact version is not the public release")
        except (AllocationError, ImportError, TypeError, ValueError) as exc:
            raise ValueError("base-build receipt release map bindings are invalid") from exc
    if not isinstance(output["shapes"], Mapping) or not isinstance(output["axis_lengths"], Mapping) or not isinstance(output["axis_hashes"], Mapping) or set(output["shapes"]) != set(REQUIRED_GROUPS) or set(output["axis_lengths"]) != set(_AXIS_NAMES) or set(output["axis_hashes"]) != set(_AXIS_NAMES):
        raise ValueError("base-build receipt output dimensions are incomplete")
    for key, value in output["axis_hashes"].items():
        _safe_id(key, field="axis_hashes key")
        _digest(value, field=f"axis_hashes.{key}")
    for axis_name, length in output["axis_lengths"].items():
        _native_int(length, field=f"axis length {axis_name}", minimum=1)
    for group, shape in output["shapes"].items():
        _shape(shape, field=f"output shape {group}", dimensions=2)

    checks = payload["checks"]
    if not isinstance(checks, list) or not checks:
        raise ValueError("base-build receipt must contain checks")
    check_fields = {"name", "status", "passed", "message", "observed", "expected"}
    for check in checks:
        if not isinstance(check, Mapping) or set(check) - check_fields or not _safe_id(check.get("name"), field="check name") or check.get("status") != "passed" or check.get("passed") is not True:
            raise ValueError("base-build receipt contains a failed or malformed check")
        _public_text(check.get("message"), field="check message")

    canonical_ghg = {
        "source": {
            "source_id": ghg_source_id,
            "sha256": ghg_digest,
            "source_file": ghg_source["source_file"],
            "role": ghg_source["role"],
            "public_identity": ghg_source["public_identity"],
        },
        "source_variable": ghg["source_variable"],
        "source_shape": list(ghg_shape),
        "dtype": str(ghg_dtype),
        "orientation": ghg["orientation"],
        "axis_order": ghg["axis_order"],
        "year_count": year_count,
        "years_sha256": years_digest,
        "selected_year": ghg["selected_year"],
        "value_kind": ghg["value_kind"],
        "final_shape_sha256": ghg["final_shape_sha256"].lower(),
        "labels": labels,
        "year": ghg["year"],
    }
    computed_semantic_fingerprint = _semantic_fingerprint({"matrix_declarations": canonical_declarations, "ghg_extension": canonical_ghg})
    if computed_semantic_fingerprint != declared_semantic_fingerprint:
        raise ValueError("base-build receipt semantic fingerprint does not match declarations")
    normalized = json.loads(json.dumps(payload, sort_keys=True))
    normalized["auxiliary_sources"] = {
        source_id: canonical_auxiliary[source_id]
        for source_id in sorted(canonical_auxiliary)
    }
    _assert_no_local_paths(normalized)
    return normalized


def validate_base_build_receipt(h5_path: str | Path, receipt: Mapping[str, Any] | str | Path) -> bool:
    """Independently validate a base HDF5 and its portable receipt."""

    try:
        payload = read_base_build_receipt(receipt) if isinstance(receipt, (str, Path)) else validate_base_build_receipt_payload(receipt)
        inspection = inspect_base_h5(h5_path)
        axes = inspection.axes
        import h5py

        with h5py.File(h5_path, "r") as handle:
            raw_semantic = handle.attrs.get("base_build_semantic_fingerprint")
            if raw_semantic is None:
                return False
            if isinstance(raw_semantic, bytes):
                raw_semantic = raw_semantic.decode("utf-8")
            if _digest(raw_semantic, field="HDF5 semantic_fingerprint") != payload["semantic_fingerprint"]:
                return False
            if payload["output"]["profile"] == "production":
                from .release_maps import validate_release_map_bindings

                # Re-run every production-axis rule before deriving the map
                # binding.  This rejects a later malformed label even when a
                # caller mutates HDF5 labels and hashes consistently.
                country_order = _validate_production_axes(axes)
                receipt_bindings = validate_release_map_bindings(
                    payload["output"]["release_map_bindings"],
                    release_version=payload["release_version"],
                    country_order=country_order,
                )
                raw_bindings = handle.attrs.get("release_map_bindings")
                if raw_bindings is None:
                    return False
                if isinstance(raw_bindings, bytes):
                    raw_bindings = raw_bindings.decode("utf-8")
                hdf5_bindings = validate_release_map_bindings(
                    json.loads(raw_bindings),
                    release_version=payload["release_version"],
                    country_order=country_order,
                )
                if stable_json(receipt_bindings) != stable_json(hdf5_bindings):
                    return False
        output = payload["output"]
        declared_sources: dict[str, str] = {}
        for item in tuple(payload["matrix_declarations"].values()) + (payload["ghg_extension"],):
            source = item["source"]
            source_id = source["source_id"]
            digest = source["sha256"].lower()
            if source_id in declared_sources and declared_sources[source_id] != digest:
                return False
            declared_sources[source_id] = digest
        for source_id, source in payload["auxiliary_sources"].items():
            digest = source["sha256"].lower()
            if source_id in declared_sources and declared_sources[source_id] != digest:
                return False
            declared_sources[source_id] = digest
        actual = derive_output_identity(
            h5_path,
            artifact_name=output["artifact_name"],
            backend_identity=output["backend_identity"],
            profile=output["profile"],
            release_map_bindings=output.get("release_map_bindings"),
        )
        if actual.to_dict()["hdf5_sha256"] != output["hdf5_sha256"]:
            return False
        if actual.release_version != payload["release_version"] or actual.year != 2022:
            return False
        if actual.source_fingerprints != declared_sources:
            return False
        expected_shapes = dict(inspection.shapes)
        if expected_shapes != output["shapes"]:
            return False
        expected_axes = {name: len(axis.labels) for name, axis in axes.items()}
        return expected_axes == output["axis_lengths"] and {name: axis.hash for name, axis in axes.items()} == output["axis_hashes"]
    except Exception:
        return False


def _identity_from_config(config: Mapping[str, Any]) -> str:
    value = config.get("public_build_identity", config.get("build_identity", "rex3-base-2022"))
    if isinstance(value, Mapping):
        value = value.get("id", value.get("name"))
    return _safe_id(value, field="public_build_identity")


def build_base_from_config(
    config_path: str | Path | Mapping[str, Any],
    output_path: str | Path,
    receipt_path: str | Path,
) -> RawBaseBuildResult | StreamedBaseBuildResult:
    """Build a portable base HDF5 from a user-selected raw configuration."""

    config = _config_object(config_path)
    if config.get("backend") == "hdf5-schur-cupy":
        # Keep the import local: streamed_base_build depends on this module's
        # declarations and helpers, while callers retain one public entry point.
        from .streamed_base_build import build_streamed_base_from_config

        return build_streamed_base_from_config(config_path, output_path, receipt_path)
    config_file = Path(config_path) if not isinstance(config_path, Mapping) else None
    year = config.get("year", 2022)
    if type(year) is not int or year != 2022:
        raise ValueError("base build year must be 2022")
    profile = config.get("profile", "test-fixture")
    if profile not in BASE_BUILD_PROFILE_VALUES:
        raise ValueError("base build profile must be 'production' or 'test-fixture'")
    unknown = set(config) - _BASE_CONFIG_FIELDS
    if unknown:
        raise ValueError(f"base-build configuration contains unsupported fields: {sorted(unknown)}")
    release_version = _public_text(config.get("release_version", "0.1.0"), field="release_version")
    if release_version != BASE_BUILD_RELEASE_VERSION:
        raise ValueError(f"base-build release_version must be {BASE_BUILD_RELEASE_VERSION}")
    inverse_provider, backend = _backend_provider(config.get("backend"))
    dimensions = _dimensions(config)
    _profile_dimensions(profile, dimensions)
    if "tolerance" not in config:
        raise ValueError("base build configuration must declare tolerance")
    tolerance = config["tolerance"]
    if isinstance(tolerance, (bool, np.bool_)) or not isinstance(tolerance, (int, float)) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    register, source_details = _source_entries(config, config_path=config_file)
    declarations = _matrix_declarations(config, config_path=config_file, register=register)
    axes = _axis_labels(config, config_path=config_file, register=register, dimensions=dimensions)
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
        extension_count = _ghg_label_count(config, config_path=config_file, register=register, dimensions=dimensions)
        if dimensions["stressor"] + extension_count != PRODUCTION_STRESSOR_COUNT:
            raise ValueError("production base stressor count plus GHG extension must equal 24")
    elif isinstance(release_bindings, Mapping):
        from .release_maps import validate_release_map_bindings

        release_bindings = validate_release_map_bindings(release_bindings, release_version=release_version)
    raw = _load_base_matrices(declarations, register)
    arrays, axes, numerical_manifest = _construct_arrays_with_path(
        config,
        raw,
        axes,
        register=register,
        config_path=config_file,
        inverse_provider=inverse_provider,
    )
    source_fingerprints = validate_source_register(register)
    if any(source_fingerprints.get(source_id) != detail["sha256"] for source_id, detail in source_details.items()):
        raise ValueError("source fingerprint verification failed")
    semantic_payload = _resolved_semantic_payload(
        raw=raw,
        declarations=declarations,
        source_fingerprints=source_fingerprints,
        numerical_manifest=numerical_manifest,
        source_details=source_details,
    )
    semantic_fingerprint = _semantic_fingerprint(semantic_payload)
    write_base_h5(
        output_path,
        arrays=arrays,
        axes=axes,
        release_version=release_version,
        source_fingerprints=source_fingerprints,
        source_receipt=_source_receipt(raw),
        release_map_bindings=release_bindings,
        base_build_semantic_fingerprint=semantic_fingerprint,
        year=2022,
    )
    finalize_output_identity(output_path, backend_identity=backend, profile=profile, source_fingerprints=source_fingerprints)
    output_identity = derive_output_identity(
        output_path,
        source_fingerprints=source_fingerprints,
        backend_identity=backend,
        profile=profile,
        release_map_bindings=release_bindings,
    ).to_dict()
    checks = (
        _check("source-fingerprints", "all declared source digests match", observed=len(source_fingerprints), expected=len(register.files)),
        _check("raw-orientation", "all raw matrix orientations were explicit and validated"),
        _check("axis-contract", "ordered axis labels and dimensions are valid"),
        _check("inverse-identities", "Leontief and Ghosh inverse residuals passed"),
        _check("base-hdf5-contract", "all ten base matrix groups were written and reread"),
        _check("portable-metadata", "receipt and HDF5 metadata contain no local paths"),
    )
    payload = _receipt_payload(
        config=config,
        identity=_identity_from_config(config),
        source_details=source_details,
        source_fingerprints=source_fingerprints,
        raw=raw,
        declarations=declarations,
        axes=axes,
        arrays=arrays,
        output_identity=output_identity,
        checks=checks,
        numerical_manifest=numerical_manifest,
        backend=backend,
        release_map_bindings=release_bindings,
    )
    receipt_written = write_base_build_receipt(receipt_path, payload)
    if not validate_base_build_receipt(output_path, receipt_written):
        raise ValueError("written base-build receipt did not independently validate")
    matrices, reread_axes = read_base_h5(output_path)
    return RawBaseBuildResult(Path(output_path), Path(receipt_path), receipt_written, matrices, reread_axes)


def _construct_arrays_with_path(config: Mapping[str, Any], raw: RawInputResult, axes: Mapping[str, AxisSpec], *, register: SourceRegister, config_path: Path | None, inverse_provider) -> tuple[BaseMatrices, dict[str, AxisSpec], dict[str, Any]]:
    """Path-aware wrapper kept separate so timeline sources resolve correctly."""

    # The core constructor accepts a config mapping and currently resolves its
    # GHG file through the register; set a temporary private marker consumed by
    # the declaration helper without serializing it.
    return _construct_arrays_core(config, raw, axes, register=register, config_path=config_path, inverse_provider=inverse_provider)


def _construct_arrays_core(config: Mapping[str, Any], raw: RawInputResult, axes: Mapping[str, AxisSpec], *, register: SourceRegister, config_path: Path | None, inverse_provider) -> tuple[BaseMatrices, dict[str, AxisSpec], dict[str, Any]]:
    matrices = raw.matrices
    dimensions = {
        "sector_country": len(axes["sector_country"].labels),
        "final_demand": len(axes["final_demand"].labels),
        "stressor": len(axes["stressor"].labels),
    }
    z, y, q_base = (np.asarray(matrices[name], dtype=float) for name in _MATRIX_KEYS)
    expected = {
        "Z": (dimensions["sector_country"], dimensions["sector_country"]),
        "Y": (dimensions["sector_country"], dimensions["final_demand"]),
        "Q": (dimensions["stressor"], dimensions["sector_country"]),
    }
    for name, value in (("Z", z), ("Y", y), ("Q", q_base)):
        if tuple(value.shape) != expected[name]:
            raise ValueError(f"{name} dimensions do not match declared axes: expected {expected[name]}, got {value.shape}")
        if not np.issubdtype(value.dtype, np.number) or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} values must be finite numeric data")
    x = (z.sum(axis=1) + y.sum(axis=1)).reshape(-1, 1)
    denominator = x.reshape(-1)
    safe = np.where(denominator >= _BASE_OUTPUT_THRESHOLD, denominator, np.nan)
    a = np.divide(z, safe.reshape(1, -1), out=np.zeros_like(z), where=np.isfinite(safe).reshape(1, -1))
    b = np.divide(z, safe.reshape(-1, 1), out=np.zeros_like(z), where=np.isfinite(safe).reshape(-1, 1))
    tolerance = config["tolerance"]
    extension, extension_labels, extension_manifest = _ghg_declaration_with_path(
        config, config_path=config_path, register=register, dimensions=dimensions, x=x
    )
    inverses = inverse_provider(a, b)
    validate_inverse_matrices(inverses, a, b, tolerance=float(tolerance))
    if len(axes["stressor"].labels) != q_base.shape[0]:
        raise ValueError("base stressor labels do not match Q rows")
    combined_labels = tuple(axes["stressor"].labels) + tuple(extension_labels)
    if len(set(stable_json(item) for item in combined_labels)) != len(combined_labels):
        raise ValueError("base and GHG stressor labels must be duplicate-free")
    q = np.vstack([q_base, extension])
    f = np.array(q, copy=True)
    s = np.divide(f, safe.reshape(1, -1), out=np.zeros_like(f), where=np.isfinite(safe).reshape(1, -1))
    result_arrays = BaseMatrices({"Z": z, "Y": y, "x": x, "A": a, "B": b, "L": inverses.leontief, "G": inverses.ghosh, "F": f, "S": s, "Q": q})
    result_axes = dict(axes)
    result_axes["stressor"] = AxisSpec("stressor", combined_labels)
    return result_arrays, result_axes, {"ghg_extension": extension_manifest, "backend": inverses.backend}


def _ghg_declaration_with_path(config: Mapping[str, Any], *, config_path: Path | None, register: SourceRegister, dimensions: Mapping[str, int], x: np.ndarray) -> tuple[np.ndarray, tuple[Any, ...], dict[str, Any]]:
    value = _ghg_source_value(config)
    _reject_unknown_fields(value, _GHG_TOP_FIELDS, field="GHG extension")
    declared_year = _native_int(value.get("year"), field="GHG year", minimum=1)
    if declared_year != int(config.get("year", 2022)):
        raise ValueError("GHG extension year must match the selected build year")
    source_value = value.get("source", value.get("matrix", value))
    _reject_unknown_fields(source_value, _GHG_SOURCE_FIELDS, field="GHG source")
    source_id = _safe_id(source_value.get("source_id", source_value.get("source", source_value.get("id"))), field="GHG source_id")
    source = _source_lookup(register).get(source_id)
    if source is None:
        raise ValueError(f"GHG extension references an undeclared source: {source_id}")
    explicit_path = source_value.get("path", source_value.get("location", source_value.get("file")))
    path = source.path if explicit_path is None else _path_from(explicit_path, field="GHG path", config_path=config_path)
    if path.resolve() != source.path.resolve():
        raise ValueError("GHG path does not match its source declaration")
    variable = source_value.get("variable_name", source_value.get("variable", source_value.get("raw_variable")))
    if not isinstance(variable, str) or not variable.strip():
        raise ValueError("GHG extension must declare a source variable")
    _public_text(variable, field="GHG source variable")
    shape_value = source_value.get("source_shape", source_value.get("shape", source_value.get("expected_shape", source_value.get("dimensions"))))
    if isinstance(shape_value, np.ndarray) and shape_value.ndim != 1:
        raise ValueError("GHG extension must declare source dimensions")
    if not isinstance(shape_value, (list, tuple, np.ndarray)):
        raise ValueError("GHG extension must declare source dimensions")
    shape = _shape(shape_value, field="GHG source dimensions", dimensions=len(shape_value))
    if len(shape) not in {2, 3}:
        raise ValueError("GHG source dimensions must contain two or three entries")
    declared_dtype = source_value.get("dtype", value.get("dtype"))
    if declared_dtype is None:
        raise ValueError("GHG extension must declare a numeric dtype")
    try:
        expected_dtype = np.dtype(declared_dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError("GHG extension dtype is invalid") from exc
    if not np.issubdtype(expected_dtype, np.number):
        raise ValueError("GHG extension dtype must be numeric")
    raw_orientation = source_value.get("orientation", value.get("orientation"))
    if raw_orientation is None:
        raise ValueError("GHG extension orientation must be declared")
    normalized_orientation = str(raw_orientation).lower()
    if normalized_orientation not in {"as_is", "native", "identity", "transpose"}:
        raise ValueError("GHG extension orientation is invalid")
    normalized_orientation = "transpose" if normalized_orientation == "transpose" else "as_is"
    from .raw_input import _load_variable
    values = np.asarray(_load_variable(path, variable))
    if tuple(values.shape) != shape:
        raise ValueError(f"GHG source shape mismatch: expected {shape}, got {values.shape}")
    if np.dtype(values.dtype) != expected_dtype:
        raise ValueError(f"GHG source dtype mismatch: expected {expected_dtype}, got {values.dtype}")
    if not np.issubdtype(values.dtype, np.number) or not np.all(np.isfinite(values)):
        raise ValueError("GHG extension values must be finite numeric data")
    axis_order: str | None = None
    years: tuple[int, ...] = ()
    if values.ndim == 2:
        if source_value.get("axis_order", value.get("axis_order")) is not None:
            raise ValueError("2-D GHG declarations must not declare axis_order")
        if normalized_orientation == "transpose":
            values = values.T
        if values.shape[1] != dimensions["sector_country"]:
            raise ValueError("GHG extension dimensions do not match the sector-country axis")
    else:
        axis_order_value = source_value.get("axis_order", value.get("axis_order"))
        if not isinstance(axis_order_value, str):
            raise ValueError("GHG 3-D source must declare an allowed axis_order")
        axis_order = axis_order_value.lower().replace("-", "_")
        if axis_order not in _GHG_AXIS_ORDERS:
            raise ValueError("GHG axis_order must identify stressor, sector, and year")
        if normalized_orientation == "transpose":
            # ``transpose`` has the same public meaning as for 2-D inputs:
            # swap the first two native axes before applying the explicit
            # stressor/sector/year declaration.
            values = np.transpose(values, (1, 0, 2))
        values = np.transpose(values, _GHG_AXIS_ORDERS[axis_order])
        if values.shape[1] != dimensions["sector_country"]:
            raise ValueError("GHG extension dimensions do not match the sector-country axis")
        years_value = value.get("years", source_value.get("years"))
        if not isinstance(years_value, (list, tuple, np.ndarray)):
            raise ValueError("GHG timeline must declare ordered year labels")
        years = tuple(_native_int(item, field="GHG year label", minimum=1) for item in years_value)
        if len(years) != values.shape[2] or not years or len(set(years)) != len(years) or years != tuple(sorted(years)):
            raise ValueError("GHG years must match the year axis and be ordered without duplicates")
        target_year = int(config.get("year", 2022))
        if target_year not in years:
            raise ValueError(f"GHG extension does not declare year {target_year}")
        values = values[:, :, years.index(target_year)]
    labels_value = value.get("labels", value.get("stressor_labels"))
    if labels_value is None:
        labels_value = source_value.get("labels", source_value.get("stressor_labels"))
    if labels_value is None:
        raise ValueError("GHG extension must declare matching stressor labels")
    labels = _labels_from_declaration(labels_value, axis="stressor", config_path=config_path, register=register, expected=values.shape[0])
    raw_mode = value.get("value_kind", value.get("kind"))
    if not isinstance(raw_mode, str) or not raw_mode.strip():
        raise ValueError("GHG extension must declare value_kind as intensity or absolute")
    mode = raw_mode.lower()
    if mode not in {"intensity", "absolute", "q"}:
        raise ValueError("GHG value_kind must be intensity or absolute")
    extension = values if mode in {"absolute", "q"} else values * x.reshape(1, -1)
    manifest = {
        "source_id": source_id,
        "source_variable": variable,
        "source_shape": list(shape),
        "dtype": str(expected_dtype),
        "orientation": normalized_orientation,
        "axis_order": axis_order,
        "years": list(years),
        "selected_year": int(declared_year),
        "value_kind": "absolute" if mode in {"absolute", "q"} else "intensity",
        "final_shape": [int(item) for item in extension.shape],
        "labels": list(labels),
        "year": int(declared_year),
    }
    return np.asarray(extension, dtype=float), labels, manifest


# Friendly aliases for callers that prefer a noun-based function name.
build_base = build_base_from_config
build_base_hdf5 = build_base_from_config


__all__ = [
    "BASE_BUILD_COMMAND",
    "BASE_BUILD_RELEASE_VERSION",
    "BASE_BUILD_RECEIPT_SCHEMA",
    "BASE_BUILD_SOFTWARE",
    "RawBaseBuildResult",
    "build_base",
    "build_base_from_config",
    "build_base_hdf5",
    "read_base_build_receipt",
    "validate_base_build_receipt",
    "validate_base_build_receipt_payload",
    "write_base_build_receipt",
]
