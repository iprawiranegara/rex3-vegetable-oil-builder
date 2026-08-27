"""Portable rebuild receipts and local allocation bundles.

Receipts are the public boundary between the builder and its consumers.  This
module deliberately keeps user-selected paths, raw source rows, and arbitrary
diagnostic objects out of serialized JSON.  The HDF5 output is reopened when a
receipt is validated; values reported by a receipt are never trusted as the
source of its own validation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any
from urllib.parse import parse_qsl, urlparse

import h5py
import numpy as np

from .base_h5 import inspect_base_h5
from .allocation_records import UNAVAILABLE_COUNTRY_NAMES
from .errors import AllocationError, OutputValidationError, SourceInputError, ValidationError
from .inversion import PUBLIC_INVERSE_BACKENDS, validate_backend_identity
from .schema import REQUIRED_GROUPS, AxisSpec, stable_json
from .release_maps import (
    load_release_map_bindings,
    validate_release_map_bindings,
    release_map_bindings_match,
)
from .source_metadata import (
    PublicSourceRecord,
    SourceIdentity,
    source_identity_to_dict,
    validate_public_source_text,
    validate_runtime_source_id,
    validate_source_identity,
)
from .validation import FallbackOutcome, ValidationCheck, ValidationReport
from .weights import VegetableOilWeights, validate_weights


RECEIPT_SCHEMA_VERSION = "vegetable-oil-rebuild-receipt-1"
BUNDLE_SCHEMA_VERSION = "vegetable-oil-allocation-bundle-1"
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:(?://|[^\s])")
_EMBEDDED_SCHEME = re.compile(r"(?:^|\s)[A-Za-z][A-Za-z0-9+.-]*:(?://|[^\s])")
_CREDENTIAL = re.compile(
    r"(?:^|[^A-Za-z0-9_])(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?token|authorization|private[_-]?key|sig|signature|key|auth|client[_-]?secret)\s*[=:]",
    re.IGNORECASE,
)
_HOST_USER = re.compile(r"(?:^|[^A-Za-z0-9_])(?:host|hostname|machine|user|username)\s*[=:]", re.IGNORECASE)
_SCHEME_TOKEN = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9+.-]*):(?://|[^\s]|$)")
_FQDN = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*\.[A-Za-z]{2,63}$"
)
_BARE_FILE = re.compile(
    r"^[^\s/\\]+\.(?:csv|h5|hdf5|json|mat|npz|parquet|txt|xlsx|zip)$",
    re.IGNORECASE,
)
_EMBEDDED_FILE = re.compile(
    r"(?<![A-Za-z0-9_/-])[^\s/\\]+\.(?:csv|h5|hdf5|json|mat|npz|parquet|txt|xlsx|zip)(?![A-Za-z0-9_/-])",
    re.IGNORECASE,
)
_URL = re.compile(r"https?://", re.IGNORECASE)
_COMMANDS = frozenset({"build", "prepare-weights", "validate"})
_PROFILES = frozenset({"production", "test-fixture"})
_CHECK_STATUSES = frozenset({"passed", "failed", "not_run"})
_FALLBACK_STATUSES = frozenset({"fallback_used", "recorded", "not_used"})
_AXIS_NAMES = frozenset({"sector_country", "final_demand", "stressor", "x_columns"})
_OUTPUT_FIELDS = frozenset(
    {
        "artifact_name",
        "hdf5_sha256",
        "schema_version",
        "release_version",
        "year",
        "required_groups",
        "shapes",
        "total_output_column",
        "axis_lengths",
        "axis_hashes",
        "source_fingerprints",
        "backend_identity",
        "profile",
    }
)
_H5_ROOT_ATTRS = frozenset(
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
_H5_REQUIRED_ROOT_ATTRS = frozenset(
    {
        "schema_version",
        "release_version",
        "year",
        "axis_manifest",
        "source_fingerprints",
        "source_receipt",
        "backend_identity",
        "profile",
    }
)
_REQUIRED_RELEASE_MAP_CHECKS = frozenset(
    {"release-map-country", "release-map-item", "release-map-scope", "release-map-country-order"}
)
_CHECK_FIELDS = frozenset(
    {
        "name",
        "status",
        "passed",
        "required",
        "reason",
        "message",
        "evidence",
        "observed",
        "expected",
        "tolerance",
    }
)
_CHECK_REQUIRED_FIELDS = frozenset(
    {"name", "status", "passed", "required", "reason", "message", "evidence", "observed", "expected", "tolerance"}
)
_FALLBACK_FIELDS = frozenset(
    {"name", "status", "reason", "backend", "source", "policy", "evidence"}
)
_TOP_LEVEL_FIELDS = frozenset(
    {
        "receipt_schema",
        "release_version",
        "command_name",
        "configuration_fingerprint",
        "source_records",
        "output",
        "checks",
        "optional_checks",
        "backend_identity",
        "software_identity",
        "fallbacks",
    }
)


def _strict_backend(value: Any, *, field: str = "backend_identity") -> str:
    if not isinstance(value, str) or value != value.strip():
        raise ValueError(f"{field} must be a canonical backend identity")
    return validate_backend_identity(value)


def _strict_profile(value: Any, *, field: str = "profile") -> str:
    if not isinstance(value, str) or value != value.strip() or value not in _PROFILES:
        raise ValueError(f"{field} must be 'production' or 'test-fixture'")
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _safe_text(value: Any, *, field: str, allow_url: bool = False) -> str:
    """Validate a public text field without accepting a local locator."""

    value = _decode(value)
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{field} must be a nonblank public string")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{field} contains control characters")
    if _CREDENTIAL.search(value):
        raise ValueError(f"{field} contains credential-like text")
    if _HOST_USER.search(value):
        raise ValueError(f"{field} contains host/user text")
    if "@" in value or _BARE_FILE.fullmatch(value) or _EMBEDDED_FILE.search(value):
        raise ValueError(f"{field} contains host/user or local-file text")
    if allow_url:
        return value
    if "\\" in value or "/" in value or _SCHEME.match(value) or _EMBEDDED_SCHEME.search(value) or _SCHEME_TOKEN.search(value):
        raise ValueError(f"{field} must be path-free")
    if value.startswith(("/", "./", "../", "~/")) or re.match(r"^[A-Za-z]:[\\/]", value):
        raise ValueError(f"{field} must be path-free")
    if value in {".", ".."} or ".." in value:
        raise ValueError(f"{field} must be path-free")
    if _URL.search(value):
        raise ValueError(f"{field} must not contain a URL")
    if len(value) > 512:
        raise ValueError(f"{field} is too long")
    return value


def _safe_source_text(value: Any, *, field: str) -> str:
    """Validate source attribution text with public HTTPS citation support."""

    value = _decode(value)
    try:
        return validate_public_source_text(value, field=field)
    except SourceInputError as exc:
        raise ValueError(str(exc)) from exc


def sanitize_receipt_text(value: Any, *, fallback: str) -> str:
    """Return a whitelisted diagnostic string or a fixed public fallback."""

    try:
        return _safe_text(value, field="receipt diagnostic")
    except Exception:
        return _safe_text(fallback, field="receipt diagnostic fallback")


def _safe_identifier(value: Any, *, field: str) -> str:
    text = _safe_text(value, field=field)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", text):
        raise ValueError(f"{field} has an unsafe identifier")
    if _FQDN.fullmatch(text):
        raise ValueError(f"{field} must not contain host-like text")
    return text


def _safe_artifact_name(value: Any) -> str:
    text = _decode(value)
    if not isinstance(text, str) or not text or text != text.strip():
        raise ValueError("artifact_name must be a nonblank relative name")
    if text.startswith(("/", "\\", "~")) or "\\" in text or _SCHEME.match(text) or _SCHEME_TOKEN.search(text):
        raise ValueError("artifact_name must be a safe relative name")
    if any(ord(char) < 32 or ord(char) == 127 for char in text) or "?" in text or "#" in text:
        raise ValueError("artifact_name must not contain control or query text")
    if ".." in text or _FQDN.fullmatch(text):
        raise ValueError("artifact_name must be a safe relative name")
    path = PurePosixPath(text)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("artifact_name must be a safe relative name")
    if len(text) > 240:
        raise ValueError("artifact_name is too long")
    return text


def _digest(value: Any, *, field: str) -> str:
    value = _decode(value)
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{field} must be a 64-character SHA-256 digest")
    return value.lower()


def _safe_scalar(value: Any, *, field: str) -> Any:
    value = _decode(value)
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(f"{field} must be finite")
        return float(value)
    if isinstance(value, str):
        return _safe_text(value, field=field)
    raise ValueError(f"{field} contains unsupported diagnostic data")


def _read_json_mapping(value: Mapping[str, Any], *, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} keys must be strings")
    return dict(value)


@dataclass(frozen=True)
class OutputIdentity:
    """Portable identity of one written HDF5 output.

    ``hdf5_sha256`` is the sole serialized output digest.  The selected
    inversion backend is part of the HDF5-bound identity.
    """

    artifact_name: str
    hdf5_sha256: str | None = None
    schema_version: str = "base-h5-1"
    release_version: str = "0.1.0"
    year: int = 2022
    required_groups: tuple[str, ...] = REQUIRED_GROUPS
    shapes: Mapping[str, Sequence[int]] = field(default_factory=dict)
    total_output_column: str = "Total Output"
    axis_lengths: Mapping[str, int] = field(default_factory=dict)
    axis_hashes: Mapping[str, str] = field(default_factory=dict)
    source_fingerprints: Mapping[str, str] = field(default_factory=dict)
    backend_identity: str | None = None
    profile: str | None = None
    release_map_bindings: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "artifact_name", _safe_artifact_name(self.artifact_name))
        if self.hdf5_sha256 is None:
            raise ValueError("hdf5_sha256 is required")
        digest = _digest(self.hdf5_sha256, field="hdf5_sha256")
        object.__setattr__(self, "hdf5_sha256", digest)
        object.__setattr__(self, "schema_version", _safe_identifier(self.schema_version, field="schema_version"))
        object.__setattr__(self, "release_version", _safe_text(self.release_version, field="release_version"))
        if self.backend_identity is None:
            raise ValueError("backend_identity is required")
        object.__setattr__(self, "backend_identity", _strict_backend(self.backend_identity))
        if self.profile is None:
            raise ValueError("profile is required")
        profile = _strict_profile(self.profile)
        object.__setattr__(self, "profile", profile)
        bindings = self.release_map_bindings
        if bindings is None:
            if profile == "production":
                raise ValueError("production output requires release_map_bindings")
        else:
            normalized_bindings = validate_release_map_bindings(
                bindings,
                release_version=self.release_version,
            )
            object.__setattr__(self, "release_map_bindings", normalized_bindings)
        if isinstance(self.year, (bool, np.bool_)) or not isinstance(self.year, (int, np.integer)) or self.year < 1:
            raise ValueError("year must be a positive integer")
        object.__setattr__(self, "year", int(self.year))
        groups = tuple(_safe_identifier(group, field="required_groups") for group in self.required_groups)
        if groups != tuple(REQUIRED_GROUPS):
            raise ValueError("required_groups must contain all ten matrix groups in public order")
        object.__setattr__(self, "required_groups", groups)

        raw_shapes = self.shapes
        shapes: dict[str, tuple[int, int]] = {}
        for name, shape in _read_json_mapping(raw_shapes, name="shapes").items():
            name = _safe_identifier(name, field="shape group")
            if name not in REQUIRED_GROUPS:
                raise ValueError(f"shapes contains unknown matrix group: {name}")
            if not isinstance(shape, (list, tuple)) or len(shape) != 2:
                raise ValueError(f"shape for {name} must have two dimensions")
            dims: list[int] = []
            for dimension in shape:
                if type(dimension) is not int or dimension < 1:
                    raise ValueError(f"shape for {name} contains an invalid dimension")
                dims.append(dimension)
            shapes[name] = (dims[0], dims[1])
        if set(shapes) != set(REQUIRED_GROUPS):
            raise ValueError("shapes must declare every matrix group")
        object.__setattr__(self, "shapes", shapes)

        object.__setattr__(self, "total_output_column", _safe_text(self.total_output_column, field="total_output_column"))
        if self.total_output_column != "Total Output":
            raise ValueError("total_output_column must be 'Total Output'")
        axis_lengths: dict[str, int] = {}
        for name, length in _read_json_mapping(self.axis_lengths, name="axis_lengths").items():
            if name not in _AXIS_NAMES:
                raise ValueError(f"axis_lengths contains unknown axis: {name}")
            if type(length) is not int or length < 1:
                raise ValueError(f"axis length for {name} is invalid")
            axis_lengths[name] = length
        if set(axis_lengths) != set(_AXIS_NAMES):
            raise ValueError("axis_lengths must declare every public axis")
        object.__setattr__(self, "axis_lengths", axis_lengths)
        axis_hashes: dict[str, str] = {}
        for name, digest_value in _read_json_mapping(self.axis_hashes, name="axis_hashes").items():
            if name not in _AXIS_NAMES:
                raise ValueError(f"axis_hashes contains unknown axis: {name}")
            axis_hashes[name] = _digest(digest_value, field=f"axis_hashes.{name}")
        if set(axis_hashes) != set(_AXIS_NAMES):
            raise ValueError("axis_hashes must declare every public axis")
        object.__setattr__(self, "axis_hashes", axis_hashes)
        fingerprints: dict[str, str] = {}
        for source_id, digest_value in _read_json_mapping(self.source_fingerprints, name="source_fingerprints").items():
            safe_source_id = _safe_identifier(source_id, field="source_fingerprints key")
            validate_runtime_source_id(safe_source_id, field="source_fingerprints key")
            fingerprints[safe_source_id] = _digest(
                digest_value, field=f"source_fingerprints.{source_id}"
            )
        object.__setattr__(self, "source_fingerprints", fingerprints)

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "artifact_name": self.artifact_name,
            "hdf5_sha256": self.hdf5_sha256,
            "schema_version": self.schema_version,
            "release_version": self.release_version,
            "year": self.year,
            "required_groups": list(self.required_groups),
            "shapes": {name: list(shape) for name, shape in self.shapes.items()},
            "total_output_column": self.total_output_column,
            "axis_lengths": dict(self.axis_lengths),
            "axis_hashes": dict(self.axis_hashes),
            "source_fingerprints": dict(self.source_fingerprints),
            "backend_identity": self.backend_identity,
            "profile": self.profile,
        }
        if self.release_map_bindings is not None:
            result["release_map_bindings"] = dict(self.release_map_bindings)
        return result

    @property
    def axis_fingerprints(self) -> Mapping[str, str]:
        return self.axis_hashes

    @classmethod
    def from_h5(
        cls,
        h5_path: str | Path,
        *,
        artifact_name: str | None = None,
        source_fingerprints: Mapping[str, str] | None = None,
        backend_identity: str | None = None,
        profile: str | None = None,
        release_map_bindings: Mapping[str, Any] | None = None,
    ) -> "OutputIdentity":
        return derive_output_identity(
            h5_path,
            artifact_name=artifact_name,
            source_fingerprints=source_fingerprints,
            backend_identity=backend_identity,
            profile=profile,
            release_map_bindings=release_map_bindings,
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "OutputIdentity":
        payload = _read_json_mapping(value, name="output")
        unknown = set(payload) - _OUTPUT_FIELDS - {"release_map_bindings"}
        if unknown:
            raise ValueError(f"output contains unsupported fields: {sorted(unknown)}")
        missing = _OUTPUT_FIELDS - set(payload)
        if missing:
            raise ValueError(f"output is missing required fields: {sorted(missing)}")
        return cls(**payload)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _h5_text(value: Any) -> str:
    value = _decode(value)
    return str(value)


def _read_h5_root(path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    try:
        with h5py.File(path, "r") as handle:
            root_attrs = set(handle.attrs.keys())
            unknown_root_attrs = root_attrs - _H5_ROOT_ATTRS
            missing_root_attrs = _H5_REQUIRED_ROOT_ATTRS - root_attrs
            if unknown_root_attrs:
                raise ValueError(f"HDF5 root has unknown attributes: {sorted(unknown_root_attrs)}")
            if missing_root_attrs:
                raise ValueError(f"HDF5 root is missing attributes: {sorted(missing_root_attrs)}")
            schema_version = _h5_text(handle.attrs.get("schema_version", ""))
            release_version = _h5_text(handle.attrs.get("release_version", ""))
            year_value = handle.attrs.get("year")
            if year_value is None or isinstance(_decode(year_value), (bool, np.bool_)) or type(_decode(year_value)) is not int:
                # np.integer attrs are common in HDF5 files.
                decoded_year = _decode(year_value)
                year_value = int(year_value) if isinstance(decoded_year, (int, np.integer)) and not isinstance(decoded_year, (bool, np.bool_)) else None
            if year_value is None:
                raise ValueError("HDF5 output year is missing")
            backend_identity = _h5_text(handle.attrs.get("backend_identity", ""))
            try:
                backend_identity = _strict_backend(backend_identity)
            except Exception as exc:
                raise ValueError("HDF5 backend identity is missing or invalid") from exc
            profile = _h5_text(handle.attrs.get("profile", ""))
            try:
                profile = _strict_profile(profile, field="HDF5 profile")
            except Exception as exc:
                raise ValueError("HDF5 profile is missing or invalid") from exc
            raw_sources = handle.attrs.get("source_fingerprints", "{}")
            sources = json.loads(_h5_text(raw_sources))
            if not isinstance(sources, dict):
                raise ValueError("HDF5 source fingerprints are not an object")
                try:
                    json.loads(_h5_text(handle.attrs["axis_manifest"]))
                    json.loads(_h5_text(handle.attrs["source_receipt"]))
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise ValueError("HDF5 root JSON metadata is invalid") from exc
                if "base_build_semantic_fingerprint" in root_attrs:
                    _digest(
                        handle.attrs["base_build_semantic_fingerprint"],
                        field="HDF5 semantic fingerprint",
                    )
            roots = {
                "schema_version": schema_version,
                "release_version": release_version,
                "year": int(year_value),
                "backend_identity": backend_identity,
                "profile": profile,
            }
            raw_bindings = handle.attrs.get("release_map_bindings")
            if raw_bindings is None:
                roots["release_map_bindings"] = None
            else:
                try:
                    bindings = json.loads(_h5_text(raw_bindings))
                    roots["release_map_bindings"] = dict(validate_release_map_bindings(bindings, release_version=release_version))
                except (TypeError, ValueError, json.JSONDecodeError, AllocationError) as exc:
                    raise ValueError("HDF5 release map bindings are invalid") from exc
            normalized_sources = {
                validate_runtime_source_id(
                    _safe_identifier(key, field="HDF5 source fingerprint key"),
                    field="HDF5 source fingerprint key",
                ): _digest(value, field="HDF5 source fingerprint")
                for key, value in sources.items()
            }
            return roots, normalized_sources
    except SourceInputError as exc:
        raise ValueError(str(exc)) from exc
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot inspect HDF5 output: {path.name}") from exc


def derive_output_identity(
    h5_path: str | Path,
    *,
    artifact_name: str | None = None,
    source_fingerprints: Mapping[str, str] | None = None,
    backend_identity: str | None = None,
    profile: str | None = None,
    release_map_bindings: Mapping[str, Any] | None = None,
) -> OutputIdentity:
    """Derive an output identity after writing and reopening an HDF5 file."""

    path = Path(h5_path)
    if source_fingerprints is not None:
        for source_id in source_fingerprints:
            safe_source_id = _safe_identifier(source_id, field="source fingerprint key")
            validate_runtime_source_id(safe_source_id, field="source fingerprint key")
    roots, actual_sources = _read_h5_root(path)
    inspection = inspect_base_h5(path, verify_values=False)
    axes = inspection.axes
    if roots["schema_version"] != "base-h5-1":
        raise ValueError("output schema version is unsupported")
    if not roots["release_version"]:
        raise ValueError("output release version is missing")
    if source_fingerprints is not None:
        expected_sources = {
            _safe_identifier(key, field="source fingerprint key"): _digest(value, field="source fingerprint")
            for key, value in source_fingerprints.items()
        }
        if expected_sources != actual_sources:
            raise ValueError("HDF5 source fingerprints do not match requested binding")
    else:
        expected_sources = actual_sources
    actual_backend = _strict_backend(roots["backend_identity"])
    if backend_identity is not None and actual_backend != _strict_backend(backend_identity):
        raise ValueError("HDF5 backend identity does not match requested binding")
    actual_profile = _strict_profile(roots["profile"], field="HDF5 profile")
    if profile is not None and actual_profile != _strict_profile(profile):
        raise ValueError("HDF5 profile does not match requested binding")
    actual_bindings = roots.get("release_map_bindings")
    if release_map_bindings is not None:
        expected_bindings = validate_release_map_bindings(
            release_map_bindings,
            release_version=roots["release_version"],
        )
        if actual_bindings is None or not release_map_bindings_match(actual_bindings, expected_bindings):
            raise ValueError("HDF5 release map bindings do not match requested binding")
    elif actual_profile == "production" and actual_bindings is None:
        raise ValueError("production HDF5 output is missing release map bindings")
    axis_lengths = {name: len(axis.labels) for name, axis in axes.items()}
    axis_hashes = {name: axis.hash for name, axis in axes.items()}
    shapes = {
        name: tuple(int(dimension) for dimension in shape)
        for name, shape in inspection.shapes.items()
    }
    if tuple(axes["x_columns"].labels) != ("Total Output",):
        raise ValueError("output x axis must contain Total Output")
    return OutputIdentity(
        artifact_name=artifact_name or path.name,
        hdf5_sha256=_hash_file(path),
        schema_version=roots["schema_version"],
        release_version=roots["release_version"],
        year=roots["year"],
        shapes=shapes,
        total_output_column="Total Output",
        axis_lengths=axis_lengths,
        axis_hashes=axis_hashes,
        source_fingerprints=expected_sources,
        backend_identity=actual_backend,
        profile=actual_profile,
        release_map_bindings=actual_bindings,
    )


def finalize_output_identity(
    h5_path: str | Path,
    *,
    backend_identity: str,
    profile: str,
    artifact_name: str | None = None,
    source_fingerprints: Mapping[str, str] | None = None,
) -> OutputIdentity:
    """Bind the selected backend to an HDF5 root and derive its final hash."""

    backend = _strict_backend(backend_identity)
    selected_profile = _strict_profile(profile)
    path = Path(h5_path)
    try:
        with h5py.File(path, "r+") as handle:
            handle.attrs["backend_identity"] = backend
            handle.attrs["profile"] = selected_profile
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError("cannot bind backend identity to HDF5 output") from exc
    return derive_output_identity(
        path,
        artifact_name=artifact_name,
        source_fingerprints=source_fingerprints,
        backend_identity=backend,
        profile=selected_profile,
    )


@dataclass(frozen=True)
class CheckResult:
    """Whitelisted check outcome used in a portable receipt."""

    name: str
    passed: bool = False
    required: bool = True
    status: str | None = None
    reason: str = ""
    message: str = ""
    evidence: str = ""
    observed: Any = None
    expected: Any = None
    tolerance: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _safe_identifier(self.name, field="check name"))
        if type(self.passed) is not bool:
            raise ValueError("check passed must be a native boolean")
        if type(self.required) is not bool:
            raise ValueError("check required must be boolean")
        status = self.status or ("passed" if self.passed else "failed")
        status = _safe_identifier(status, field="check status")
        if status not in _CHECK_STATUSES:
            raise ValueError("check status is invalid")
        if status == "not_run" and self.required:
            raise ValueError("required checks cannot be not_run")
        if status == "not_run" and self.passed:
            raise ValueError("not_run checks must have passed=False")
        reason = self.reason or self.message or self.evidence
        if status == "not_run" and not str(self.reason).strip():
            raise ValueError("optional not_run checks require a nonempty reason")
        if status == "not_run":
            for field_name in ("reason", "message", "evidence"):
                if not isinstance(getattr(self, field_name), str) or not getattr(self, field_name).strip():
                    raise ValueError(f"optional not_run checks require nonempty {field_name}")
        if status == "passed" and not bool(self.passed):
            raise ValueError("passed checks must have passed=True")
        if status == "failed" and bool(self.passed):
            raise ValueError("failed checks must have passed=False")
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "passed", status == "passed")
        object.__setattr__(self, "reason", _safe_text(reason, field="check reason") if reason else "")
        object.__setattr__(self, "message", _safe_text(self.message, field="check message") if self.message else "")
        object.__setattr__(self, "evidence", _safe_text(self.evidence, field="check evidence") if self.evidence else "")
        if self.tolerance is not None:
            if isinstance(self.tolerance, bool) or not isinstance(self.tolerance, (int, float)) or not np.isfinite(self.tolerance) or self.tolerance < 0:
                raise ValueError("check tolerance must be finite and non-negative")
            object.__setattr__(self, "tolerance", float(self.tolerance))
        if self.observed is not None:
            object.__setattr__(self, "observed", _safe_scalar(self.observed, field="check observed"))
        if self.expected is not None:
            object.__setattr__(self, "expected", _safe_scalar(self.expected, field="check expected"))

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "status": self.status,
            "passed": self.passed,
            "required": self.required,
            "reason": self.reason,
            "message": self.message,
            "evidence": self.evidence,
            "observed": self.observed,
            "expected": self.expected,
            "tolerance": self.tolerance,
        }

    @classmethod
    def from_any(cls, value: Any, *, required_default: bool = True) -> "CheckResult":
        if isinstance(value, cls):
            return value
        if isinstance(value, ValidationCheck):
            return cls(
                name=value.name,
                passed=value.passed,
                required=value.required,
                status=value.status,
                reason=value.message or value.evidence,
                message=value.message,
                evidence=value.evidence,
                observed=value.observed,
                expected=value.expected,
                tolerance=value.tolerance,
            )
        if isinstance(value, Mapping):
            payload = dict(value)
            unknown = set(payload) - _CHECK_FIELDS
            if unknown:
                raise ValueError(f"check contains unsupported fields: {sorted(unknown)}")
            missing = _CHECK_REQUIRED_FIELDS - set(payload)
            if missing:
                raise ValueError(f"check is missing required fields: {sorted(missing)}")
            if payload.get("status") == "not_run" and not str(payload.get("reason", "")).strip():
                raise ValueError("optional not_run checks require a nonempty reason")
            return cls(**payload)
        raise ValueError("checks must be CheckResult or ValidationCheck instances")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], *, required_default: bool = True) -> "CheckResult":
        return cls.from_any(value, required_default=required_default)


_UPSTREAM_EVIDENCE_ALIASES = {
    "coefficient/intensity": "coefficient and intensity validation",
    "left/right identity residual calculation": "left and right identity residual calculation",
}


def _validation_check_for_receipt(value: ValidationCheck) -> CheckResult:
    def normalize(value: str, *, field: str, fallback: str = "") -> str:
        try:
            return _safe_text(value, field=field) if value else fallback
        except ValueError:
            if value in _UPSTREAM_EVIDENCE_ALIASES:
                return _UPSTREAM_EVIDENCE_ALIASES[value]
            raise

    return CheckResult(
        name=value.name,
        passed=value.passed,
        required=value.required,
        status=value.status,
        reason=normalize(value.message or value.evidence, field="check reason", fallback="validation outcome"),
        message=normalize(value.message, field="check message", fallback="validation not run" if value.status == "not_run" else ""),
        evidence=normalize(value.evidence, field="check evidence", fallback="validation evidence"),
        observed=value.observed,
        expected=value.expected,
        tolerance=value.tolerance,
    )


@dataclass(frozen=True)
class ReceiptValidationResult:
    """Structured result returned by independent receipt validation."""

    accepted: bool
    errors: tuple[str, ...] = ()
    checks: tuple[CheckResult, ...] = ()

    @property
    def passed(self) -> bool:
        return self.accepted

    def to_dict(self) -> dict[str, object]:
        return {
            "accepted": self.accepted,
            "errors": list(self.errors),
            "checks": [check.to_dict() for check in self.checks],
        }


class ReceiptDocument(dict):
    """Dictionary receipt payload with convenient typed accessors."""

    @property
    def output_identity(self) -> OutputIdentity:
        return OutputIdentity.from_dict(self["output"])

    @property
    def output(self) -> OutputIdentity:
        return self.output_identity

    @property
    def checks(self) -> tuple[CheckResult, ...]:
        return tuple(CheckResult.from_dict(item) for item in self.get("checks", []))

    @property
    def optional_checks(self) -> tuple[CheckResult, ...]:
        return tuple(CheckResult.from_dict(item, required_default=False) for item in self.get("optional_checks", []))


def _fallback_to_dict(value: Any) -> dict[str, object]:
    if isinstance(value, FallbackOutcome):
        payload = value.to_dict()
    elif isinstance(value, Mapping):
        payload = dict(value)
    else:
        raise ValueError("fallbacks must be FallbackOutcome instances or mappings")
    unknown = set(payload) - _FALLBACK_FIELDS
    if unknown:
        raise ValueError(f"fallback contains unsupported fields: {sorted(unknown)}")
    for field_name in ("name", "status", "reason"):
        if field_name not in payload:
            raise ValueError(f"fallback is missing {field_name}")
    result: dict[str, object] = {
        "name": _safe_identifier(payload["name"], field="fallback name"),
        "status": _safe_identifier(payload["status"], field="fallback status"),
        "reason": _safe_text(payload["reason"], field="fallback reason"),
    }
    if result["status"] not in _FALLBACK_STATUSES:
        raise ValueError("fallback status is invalid")
    for field_name in ("backend", "source", "policy", "evidence"):
        if field_name in payload:
            if payload[field_name] is None:
                if isinstance(value, FallbackOutcome):
                    continue
                raise ValueError(f"fallback {field_name} must not be null")
            value = payload[field_name]
            if field_name == "backend":
                value = _strict_backend(value, field="fallback backend")
            elif field_name in {"source", "policy"}:
                value = _safe_identifier(value, field=f"fallback {field_name}")
                if field_name == "source":
                    validate_runtime_source_id(value, field="fallback source")
            else:
                value = _safe_text(value, field=f"fallback {field_name}")
            result[field_name] = value
    return result


def _source_identity_from_dict(value: Mapping[str, Any]) -> SourceIdentity:
    payload = _read_json_mapping(value, name="source identity")
    allowed = {
        "source_id",
        "publisher",
        "acquisition_url",
        "expected_format",
        "attribution",
        "reuse_condition",
        "version",
        "retrieved_at",
        "sha256",
    }
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"source identity contains unsupported fields: {sorted(unknown)}")
    required = allowed
    if set(payload) != required:
        raise ValueError("source identity must contain the public source fields and runtime identity")
    for field_name, field_value in payload.items():
        if field_name in {"attribution", "reuse_condition"}:
            _safe_source_text(field_value, field=field_name)
        elif field_name != "acquisition_url":
            _safe_text(field_value, field=field_name)
    identity = SourceIdentity(
        source=PublicSourceRecord(
            source_id=payload["source_id"],
            publisher=payload["publisher"],
            acquisition_url=payload["acquisition_url"],
            expected_format=payload["expected_format"],
            attribution=payload["attribution"],
            reuse_condition=payload["reuse_condition"],
        ),
        version=payload["version"],
        retrieved_at=payload["retrieved_at"],
        sha256=payload["sha256"],
    )
    return _validate_receipt_source_identity(identity)


def _validate_receipt_source_identity(identity: SourceIdentity) -> SourceIdentity:
    try:
        checked = validate_source_identity(identity)
    except SourceInputError as exc:
        raise ValueError(str(exc)) from exc
    except Exception as exc:
        raise ValueError("source identity is not valid for a portable receipt") from exc
    payload = source_identity_to_dict(checked)
    _safe_identifier(payload["source_id"], field="source_id")
    for field_name, field_value in payload.items():
        if field_name in {"attribution", "reuse_condition"}:
            _safe_source_text(field_value, field=field_name)
        elif field_name != "acquisition_url":
            _safe_text(field_value, field=field_name)
    # The public source-record validator owns URL syntax and credential-query
    # checks; retain a strict boundary check for embedded credential text too.
    url = payload["acquisition_url"]
    if _CREDENTIAL.search(url) or _HOST_USER.search(url):
        raise ValueError("acquisition_url contains host/user or credential text")
    parsed = urlparse(url)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("acquisition_url contains credentials")
    for key, _ in parse_qsl(parsed.query, keep_blank_values=True):
        if re.search(r"(?:token|secret|password|passwd|pwd|api[_-]?key|access[_-]?token|authorization|private[_-]?key|sig|signature|key|auth|client[_-]?secret|host|hostname|machine|user|username)", key, re.I):
            raise ValueError("acquisition_url contains credential-like query text")
    return checked


def validate_receipt_source_identity(identity: SourceIdentity) -> SourceIdentity:
    """Validate a source identity for receipt serialization."""

    return _validate_receipt_source_identity(identity)


def _canonical_fingerprint(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_rebuild_receipt(
    path: str | Path,
    *,
    release_version: str,
    source_records: Sequence[SourceIdentity],
    output: OutputIdentity,
    checks: Sequence[CheckResult | ValidationCheck | Mapping[str, Any]],
    optional_checks: Sequence[CheckResult | ValidationCheck | Mapping[str, Any]],
    command_name: str = "build",
    configuration_fingerprint: str | None = None,
    backend_identity: str = "numpy",
    profile: str | None = None,
    software_identity: str = "rex3-vegetable-oil-builder-0.1.0",
    fallbacks: Sequence[FallbackOutcome | Mapping[str, Any]] = (),
) -> dict[str, object]:
    """Write a strict path-free rebuild receipt and return its payload."""

    release_version = _safe_text(release_version, field="release_version")
    command_name = _safe_identifier(command_name, field="command_name")
    if command_name not in _COMMANDS:
        raise ValueError("command_name is not a public builder command")
    config_fp = _digest(configuration_fingerprint, field="configuration_fingerprint") if configuration_fingerprint is not None else _canonical_fingerprint({})
    backend_identity = _strict_backend(backend_identity)
    software_identity = _safe_text(software_identity, field="software_identity")
    if not isinstance(output, OutputIdentity):
        output = OutputIdentity.from_dict(output)  # type: ignore[arg-type]
    if output.release_version != release_version:
        raise ValueError("output release_version does not match receipt release_version")
    if output.backend_identity != backend_identity:
        raise ValueError("output backend identity does not match receipt backend_identity")
    output_profile = _strict_profile(output.profile)
    receipt_profile = _strict_profile(profile if profile is not None else output_profile)
    if output_profile != receipt_profile:
        raise ValueError("output profile does not match receipt profile")
    identities = tuple(_validate_receipt_source_identity(identity) for identity in source_records)
    source_payload = [source_identity_to_dict(identity) for identity in identities]
    source_fingerprints = {identity.source.source_id: identity.sha256.lower() for identity in identities}
    if source_fingerprints != dict(output.source_fingerprints):
        raise ValueError("source identities do not match output source-fingerprint binding")
    required_values = checks.values() if isinstance(checks, Mapping) else checks
    optional_values = optional_checks.values() if isinstance(optional_checks, Mapping) else optional_checks
    required = tuple(
        _validation_check_for_receipt(item) if isinstance(item, ValidationCheck) else CheckResult.from_any(item, required_default=True)
        for item in required_values
    )
    optional = tuple(
        _validation_check_for_receipt(item) if isinstance(item, ValidationCheck) else CheckResult.from_any(item, required_default=False)
        for item in optional_values
    )
    if not required:
        raise ValueError("at least one required check is required")
    if any(not item.required for item in required):
        raise ValueError("checks must contain only required checks")
    if any(item.required for item in optional):
        raise ValueError("optional_checks must contain only optional checks")
    if len({item.name for item in required}) != len(required) or len({item.name for item in optional}) != len(optional):
        raise ValueError("receipt checks must have unique names")
    if {item.name for item in required} & {item.name for item in optional}:
        raise ValueError("a check cannot be both required and optional")
    if output_profile == "production" and output.release_map_bindings is not None:
        missing_map_checks = _REQUIRED_RELEASE_MAP_CHECKS - {item.name for item in required}
        if missing_map_checks:
            raise ValueError(f"production receipt is missing required release-map checks: {sorted(missing_map_checks)}")
    if any(item.status != "passed" for item in required):
        raise ValueError("all required checks must pass before writing a receipt")
    fallback_values = (fallbacks,) if isinstance(fallbacks, Mapping) else fallbacks
    fallback_payload = [_fallback_to_dict(item) for item in fallback_values]
    payload: dict[str, object] = {
        "receipt_schema": RECEIPT_SCHEMA_VERSION,
        "release_version": release_version,
        "command_name": command_name,
        "configuration_fingerprint": config_fp,
        "source_records": source_payload,
        "output": output.to_dict(),
        "checks": [item.to_dict() for item in required],
        "optional_checks": [item.to_dict() for item in optional],
        "backend_identity": backend_identity,
        "software_identity": software_identity,
        "fallbacks": fallback_payload,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return payload


def _normalise_receipt(value: Mapping[str, Any]) -> tuple[dict[str, Any], tuple[CheckResult, ...], tuple[CheckResult, ...]]:
    payload = _read_json_mapping(value, name="receipt")
    unknown = set(payload) - _TOP_LEVEL_FIELDS
    if unknown:
        raise ValueError(f"receipt contains unsupported fields: {sorted(unknown)}")
    required_top = _TOP_LEVEL_FIELDS
    missing = required_top - set(payload)
    if missing:
        raise ValueError(f"receipt is missing required fields: {sorted(missing)}")
    if payload["receipt_schema"] != RECEIPT_SCHEMA_VERSION:
        raise ValueError("receipt schema version is unsupported")
    release_version = _safe_text(payload["release_version"], field="release_version")
    command_name = _safe_identifier(payload["command_name"], field="command_name")
    if command_name not in _COMMANDS:
        raise ValueError("receipt command_name is invalid")
    config_fp = _digest(payload["configuration_fingerprint"], field="configuration_fingerprint")
    backend = _strict_backend(payload["backend_identity"])
    software = _safe_text(payload["software_identity"], field="software_identity")
    source_values = payload["source_records"]
    if not isinstance(source_values, list):
        raise ValueError("source_records must be an array")
    identities = tuple(_source_identity_from_dict(item) for item in source_values)
    if len({identity.source.source_id for identity in identities}) != len(identities):
        raise ValueError("source_records contains duplicate source IDs")
    output = OutputIdentity.from_dict(payload["output"])
    if output.release_version != release_version:
        raise ValueError("receipt release_version differs from output identity")
    if output.backend_identity != backend:
        raise ValueError("receipt backend identity differs from output identity")
    profile = _strict_profile(output.profile)
    source_fingerprints = {identity.source.source_id: identity.sha256.lower() for identity in identities}
    if source_fingerprints != dict(output.source_fingerprints):
        raise ValueError("source_records do not bind output source fingerprints")
    checks_value = payload["checks"]
    optional_value = payload["optional_checks"]
    if not isinstance(checks_value, list) or not isinstance(optional_value, list):
        raise ValueError("checks and optional_checks must be arrays")
    checks = tuple(CheckResult.from_dict(item, required_default=True) for item in checks_value)
    optional = tuple(CheckResult.from_dict(item, required_default=False) for item in optional_value)
    if not checks:
        raise ValueError("receipt is missing required checks")
    if any(not check.required or check.status != "passed" for check in checks):
        raise ValueError("receipt contains a missing or failed required check")
    if any(check.required for check in optional):
        raise ValueError("optional_checks contains a required check")
    if len({check.name for check in checks}) != len(checks) or len({check.name for check in optional}) != len(optional):
        raise ValueError("receipt checks must have unique names")
    if {check.name for check in checks} & {check.name for check in optional}:
        raise ValueError("a check cannot be both required and optional")
    if profile == "production" and output.release_map_bindings is not None:
        missing_map_checks = _REQUIRED_RELEASE_MAP_CHECKS - {check.name for check in checks}
        if missing_map_checks:
            raise ValueError(f"production receipt is missing required release-map checks: {sorted(missing_map_checks)}")
    fallbacks_value = payload["fallbacks"]
    if not isinstance(fallbacks_value, list):
        raise ValueError("fallbacks must be an array")
    fallback_payload = [_fallback_to_dict(item) for item in fallbacks_value]
    normalized = {
        "receipt_schema": RECEIPT_SCHEMA_VERSION,
        "release_version": release_version,
        "command_name": command_name,
        "configuration_fingerprint": config_fp,
        "source_records": [source_identity_to_dict(identity) for identity in identities],
        "output": output.to_dict(),
        "checks": [check.to_dict() for check in checks],
        "optional_checks": [check.to_dict() for check in optional],
        "backend_identity": backend,
        "software_identity": software,
        "fallbacks": fallback_payload,
    }
    return normalized, checks, optional


def read_rebuild_receipt(path: str | Path) -> dict[str, object]:
    """Read and strictly normalize one rebuild receipt JSON document."""

    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read a valid rebuild receipt: {source.name}") from exc
    normalized, _, _ = _normalise_receipt(payload)
    return ReceiptDocument(normalized)


def _compare_output(actual: OutputIdentity, reported: OutputIdentity) -> list[str]:
    differences: list[str] = []
    for field_name in (
        "artifact_name",
        "hdf5_sha256",
        "schema_version",
        "release_version",
        "year",
        "required_groups",
        "shapes",
        "total_output_column",
        "axis_lengths",
        "axis_hashes",
        "source_fingerprints",
        "backend_identity",
        "profile",
        "release_map_bindings",
    ):
        if getattr(actual, field_name) != getattr(reported, field_name):
            differences.append(f"output {field_name} does not match HDF5")
    return differences


def validate_rebuild_receipt(
    h5_path: str | Path,
    receipt: Mapping[str, Any] | str | Path,
    *,
    release_dir: str | Path | None = None,
) -> ReceiptValidationResult:
    """Independently check a receipt and its HDF5 output, failing closed."""

    errors: list[str] = []
    try:
        if isinstance(receipt, (str, Path)):
            receipt = read_rebuild_receipt(receipt)
        normalized, checks, optional = _normalise_receipt(receipt)  # type: ignore[arg-type]
        reported_output = OutputIdentity.from_dict(normalized["output"])
        actual_output = derive_output_identity(
            h5_path,
            artifact_name=reported_output.artifact_name,
            source_fingerprints=reported_output.source_fingerprints,
            backend_identity=reported_output.backend_identity,
            profile=reported_output.profile,
            release_map_bindings=reported_output.release_map_bindings,
        )
        errors.extend(_compare_output(actual_output, reported_output))
        path_name = Path(h5_path).name
        if reported_output.artifact_name != path_name and PurePosixPath(reported_output.artifact_name).name != path_name:
            errors.append("receipt artifact_name does not match selected HDF5")
        roots, root_sources = _read_h5_root(Path(h5_path))
        if roots["schema_version"] != reported_output.schema_version:
            errors.append("HDF5 root schema version does not match receipt")
        if roots["release_version"] != normalized["release_version"]:
            errors.append("HDF5 root release version does not match receipt")
        if roots["year"] != reported_output.year:
            errors.append("HDF5 root year does not match receipt")
        if roots["backend_identity"] != normalized["backend_identity"]:
            errors.append("HDF5 backend identity does not match receipt")
        if roots["profile"] != reported_output.profile:
            errors.append("HDF5 profile does not match receipt")
        if root_sources != dict(reported_output.source_fingerprints):
            errors.append("HDF5 source fingerprints do not match receipt")
        root_bindings = roots.get("release_map_bindings")
        reported_bindings = reported_output.release_map_bindings
        if reported_output.profile == "production":
            if reported_bindings is None:
                errors.append("production receipt is missing release map bindings")
            else:
                try:
                    loaded_bindings = load_release_map_bindings(
                        release_dir,
                        release_version=normalized["release_version"],
                    )
                    if not release_map_bindings_match(loaded_bindings, reported_bindings):
                        errors.append("release maps do not match receipt bindings")
                except Exception as exc:
                    errors.append(str(exc) or "release map validation failed")
        elif reported_bindings is not None and root_bindings is None:
            errors.append("receipt release map bindings are missing from HDF5")
        if reported_bindings is not None and root_bindings is not None and not release_map_bindings_match(reported_bindings, root_bindings):
            errors.append("HDF5 release map bindings do not match receipt")
        if normalized["backend_identity"] not in PUBLIC_INVERSE_BACKENDS:
            errors.append("receipt backend identity is not recognized")
        if any(check.status != "passed" for check in checks):
            errors.append("receipt required checks are not all passed")
        for check in optional:
            if check.status == "not_run" and not (check.reason or check.message or check.evidence).strip():
                errors.append(f"optional check {check.name} has no not_run reason")
    except Exception as exc:  # malformed receipt/HDF5 must return a structured rejection
        errors.append(str(exc) or "receipt validation failed")
    return ReceiptValidationResult(accepted=not errors, errors=tuple(dict.fromkeys(errors)), checks=tuple(checks) if "checks" in locals() else ())


@dataclass(frozen=True)
class AllocationBundle:
    """Portable local allocation weights and country order."""

    weights: VegetableOilWeights
    countries: tuple[str, ...]
    metadata: Mapping[str, str] = field(default_factory=dict)
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.countries, tuple) or not self.countries:
            raise ValueError("bundle countries must be a nonempty ordered tuple")
        checked_countries: list[str] = []
        for country in self.countries:
            checked_countries.append(_safe_text(country, field="bundle country"))
        object.__setattr__(self, "countries", tuple(checked_countries))
        if len(set(self.countries)) != len(self.countries):
            raise ValueError("bundle countries must be unique")
        unavailable_indices = tuple(
            index for index, country in enumerate(self.countries) if country in UNAVAILABLE_COUNTRY_NAMES
        )
        validate_weights(self.weights, unavailable_country_indices=unavailable_indices)
        if self.weights.domestic_oilseed.shape[0] != len(self.countries):
            raise ValueError("bundle country order does not match weight dimensions")
        metadata: dict[str, str] = {}
        for key, value in _read_json_mapping(self.metadata, name="bundle metadata").items():
            key = _safe_identifier(key, field="bundle metadata key")
            if any(token in key.lower() for token in ("path", "row", "file", "host", "user", "source")):
                raise ValueError("bundle metadata may not contain local/source fields")
            metadata[key] = _safe_text(value, field=f"bundle metadata.{key}")
        object.__setattr__(self, "metadata", metadata)
        object.__setattr__(self, "fingerprint", _digest(self.fingerprint, field="bundle fingerprint") if self.fingerprint else "")

    def _fingerprint_payload(self) -> dict[str, object]:
        return {
            "schema": BUNDLE_SCHEMA_VERSION,
            "countries": list(self.countries),
            "weights": {
                "bilateral_oilseed": np.asarray(self.weights.bilateral_oilseed, dtype=float).tolist(),
                "domestic_oilseed": np.asarray(self.weights.domestic_oilseed, dtype=float).tolist(),
                "bilateral_vegetable_oil": np.asarray(self.weights.bilateral_vegetable_oil, dtype=float).tolist(),
                "domestic_vegetable_oil": np.asarray(self.weights.domestic_vegetable_oil, dtype=float).tolist(),
            },
            "metadata": dict(self.metadata),
        }

    def to_dict(self) -> dict[str, object]:
        payload = self._fingerprint_payload()
        fingerprint = _canonical_fingerprint(payload)
        if self.fingerprint and self.fingerprint != fingerprint:
            raise ValueError("bundle fingerprint does not match portable contents")
        return {
            "bundle_schema": BUNDLE_SCHEMA_VERSION,
            "countries": list(self.countries),
            "weights": payload["weights"],
            "metadata": dict(self.metadata),
            "fingerprint": fingerprint,
        }

    def __iter__(self):
        yield self.weights
        yield self.countries
        yield dict(self.metadata)


def write_allocation_bundle(
    path: str | Path,
    weights: VegetableOilWeights,
    countries: tuple[str, ...],
    *,
    metadata: Mapping[str, str] | None = None,
) -> dict[str, object]:
    bundle = AllocationBundle(weights, tuple(countries), metadata or {})
    payload = bundle.to_dict()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return payload


def read_allocation_bundle(path: str | Path) -> AllocationBundle:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or set(payload) != {"bundle_schema", "countries", "weights", "metadata", "fingerprint"}:
            raise ValueError("allocation bundle has unsupported fields")
        if payload["bundle_schema"] != BUNDLE_SCHEMA_VERSION:
            raise ValueError("allocation bundle schema is unsupported")
        countries = payload["countries"]
        if not isinstance(countries, list):
            raise ValueError("allocation bundle countries must be an array")
        weights_payload = payload["weights"]
        if not isinstance(weights_payload, dict) or set(weights_payload) != {"bilateral_oilseed", "domestic_oilseed", "bilateral_vegetable_oil", "domestic_vegetable_oil"}:
            raise ValueError("allocation bundle weights are invalid")
        weights = VegetableOilWeights(
            bilateral_oilseed=np.asarray(weights_payload["bilateral_oilseed"], dtype=float),
            domestic_oilseed=np.asarray(weights_payload["domestic_oilseed"], dtype=float),
            bilateral_vegetable_oil=np.asarray(weights_payload["bilateral_vegetable_oil"], dtype=float),
            domestic_vegetable_oil=np.asarray(weights_payload["domestic_vegetable_oil"], dtype=float),
        )
        bundle = AllocationBundle(weights, tuple(countries), payload.get("metadata", {}), _digest(payload["fingerprint"], field="bundle fingerprint"))
        if bundle.to_dict()["fingerprint"] != payload["fingerprint"]:
            raise ValueError("allocation bundle fingerprint does not match contents")
        return bundle
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError, AllocationError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("allocation bundle"):
            raise
        raise ValueError(f"cannot read allocation bundle: {source.name}") from exc


# Compatibility aliases make the format discoverable without exposing a
# second implementation surface.
write_weights_bundle = write_allocation_bundle
read_weights_bundle = read_allocation_bundle
build_output_identity = derive_output_identity
ReceiptCheck = CheckResult
RebuildReceiptValidationResult = ReceiptValidationResult


__all__ = [
    "AllocationBundle",
    "BUNDLE_SCHEMA_VERSION",
    "CheckResult",
    "OutputIdentity",
    "RECEIPT_SCHEMA_VERSION",
    "ReceiptValidationResult",
    "ReceiptDocument",
    "ReceiptCheck",
    "RebuildReceiptValidationResult",
    "build_output_identity",
    "derive_output_identity",
    "finalize_output_identity",
    "read_allocation_bundle",
    "read_rebuild_receipt",
    "read_weights_bundle",
    "sanitize_receipt_text",
    "validate_receipt_source_identity",
    "validate_rebuild_receipt",
    "write_allocation_bundle",
    "write_rebuild_receipt",
    "write_weights_bundle",
]
