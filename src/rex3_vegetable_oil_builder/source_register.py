"""Portable source identity checks for user-supplied inputs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Sequence

from .errors import SourceInputError
from .source_metadata import _reject_local_or_path_like, validate_runtime_source_id


_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass(frozen=True)
class SourceFile:
    """One user-supplied file declared by a build."""

    source_id: str
    path: Path
    sha256: str | None
    required: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))


@dataclass(frozen=True)
class SourceRegister:
    """The runtime file register for one builder release."""

    release_version: str
    files: Sequence[SourceFile]


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of *path* without loading it all at once."""

    source = Path(path)
    digest = hashlib.sha256()
    try:
        with source.open("rb") as handle:
            for chunk in iter(lambda: handle.read(chunk_size), b""):
                digest.update(chunk)
    except OSError as exc:
        raise SourceInputError(f"cannot read source: {source}") from exc
    return digest.hexdigest()


def validate_source_register(register: SourceRegister) -> dict[str, str]:
    """Validate declared files and return source-id to SHA-256 fingerprints."""

    _validate_portable_text(register.release_version, field="release_version")

    fingerprints: dict[str, str] = {}
    seen_ids: set[str] = set()
    for source in register.files:
        _validate_portable_text(source.source_id, field="source_id")
        validate_runtime_source_id(source.source_id)
        if type(source.required) is not bool:
            raise SourceInputError("required must be a boolean")
        if source.sha256 is not None and (
            not isinstance(source.sha256, str) or not _SHA256.fullmatch(source.sha256)
        ):
            raise SourceInputError(f"sha256 must be a 64-character hexadecimal digest: {source.source_id}")
        if source.source_id in seen_ids:
            raise SourceInputError(f"duplicate source id: {source.source_id}")
        seen_ids.add(source.source_id)
        if source.required and not source.path.is_file():
            raise SourceInputError(f"missing required source: {source.source_id}")
        if not source.path.is_file():
            continue
        actual = sha256_file(source.path)
        if source.sha256 is not None and actual != source.sha256:
            raise SourceInputError(f"sha256 mismatch: {source.source_id}")
        fingerprints[source.source_id] = actual
    return fingerprints


def portable_source_manifest(register: SourceRegister) -> dict[str, object]:
    """Serialize declarations with portable source identifiers."""

    fingerprints = validate_source_register(register)
    return {
        "release_version": register.release_version,
        "files": [
            {
                "source_id": source.source_id,
                "sha256": fingerprints.get(source.source_id, source.sha256),
                "required": source.required,
            }
            for source in register.files
        ],
    }


def _validate_portable_text(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise SourceInputError(f"{field} must be a nonblank portable string")
    try:
        _reject_local_or_path_like(value, field=field)
    except SourceInputError:
        raise SourceInputError(f"{field} must be portable and path-free") from None
    return value
