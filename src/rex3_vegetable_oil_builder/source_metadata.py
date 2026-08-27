"""Portable public source records for local vegetable-oil builds."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import ipaddress
import re
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import urlparse

from .errors import SourceInputError


class _PortableTextError(SourceInputError, ValueError):
    """Reject portable text while preserving receipt-boundary ValueError semantics."""


PUBLIC_SOURCE_RECORD_FIELDS: tuple[str, ...] = (
    "source_id",
    "publisher",
    "acquisition_url",
    "expected_format",
    "attribution",
    "reuse_condition",
)

UNSUPPORTED_RUNTIME_SOURCE_IDS = frozenset({"usda-psd", "un-comtrade"})

_SCHEME_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9+.-]*):(?://|[^\s]|$)"
)
_HTTPS_URL_TOKEN = re.compile(r"(?<![A-Za-z0-9_])https://[^\s]*", re.IGNORECASE)
_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_BARE_FILENAME = re.compile(
    r"^[^\s/\\]+\.(?:csv|h5|hdf5|json|mat|npz|parquet|txt|xlsx|zip)$",
    re.IGNORECASE,
)
_EMBEDDED_FILENAME = re.compile(
    r"(?<![A-Za-z0-9_/-])[^\s/\\]+\.(?:csv|h5|hdf5|json|mat|npz|parquet|txt|xlsx|zip)(?![A-Za-z0-9_/-])",
    re.IGNORECASE,
)
_CREDENTIAL_QUERY_NAME = re.compile(
    r"(?:^|[._:-])(?:api[_-]?key|access[_-]?token|token|key|password|"
    r"passwd|pwd|secret|auth|authorization|client[_-]?secret|private[_-]?key|"
    r"signature|sig|host|hostname|machine|user|username)(?=[._:-]|$)",
    re.IGNORECASE,
)
_PLAIN_CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:host|hostname|machine|user(?:name)?|token|key|password|passwd|pwd|"
    r"api[_-]?key|access[_-]?token|secret|auth(?:orization)?|credential|"
    r"client[_-]?secret|private[_-]?key|signature|sig)\s*[=:]"
)
_ATTACHED_SCHEME = re.compile(
    r"([A-Za-z][A-Za-z0-9+.-]*):/{2}"
)
_BLOCKED_LOCATOR_SCHEME = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])(?:file|ftp|git(?:\+ssh)?|http|javascript|mailto|news|nntp|sftp|smb|ssh|tel|urn|ws|wss):(?://|[^\s]|$)"
)
_EMBEDDED_WINDOWS_DRIVE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]")
_ASCII_HOST_LABEL = re.compile(
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
)
_ASCII_HOST = re.compile(
    rf"(?:{_ASCII_HOST_LABEL.pattern})(?:\.(?:{_ASCII_HOST_LABEL.pattern}))*"
)
_ASCII_PORT = re.compile(r"[0-9]+")


def _valid_port(port_text: str) -> bool:
    if not _ASCII_PORT.fullmatch(port_text):
        return False
    normalized = port_text.lstrip("0") or "0"
    return len(normalized) <= 5 and int(normalized) <= 65535


@dataclass(frozen=True)
class PublicSourceRecord:
    """The six public fields needed to identify one source.

    A record contains source identity and rights guidance only.  Local file
    names, paths, checksums, retrieval timestamps, and downloaded values
    belong to a user's local build receipt and are not part of this type.
    """

    source_id: str
    publisher: str
    acquisition_url: str
    expected_format: str
    attribution: str
    reuse_condition: str

    def to_dict(self) -> dict[str, str]:
        """Return the validated, JSON-compatible public representation."""

        return public_source_record_to_dict(self)


def _require_text(value: Any, *, field: str) -> str:
    if not isinstance(value, str):
        raise SourceInputError(f"{field} must be a string")
    if not value.strip():
        raise SourceInputError(f"{field} must not be blank")
    if value != value.strip():
        raise SourceInputError(f"{field} must not have surrounding whitespace")
    if any(ord(character) < 0x20 or ord(character) == 0x7F for character in value):
        raise SourceInputError(f"{field} must not contain control characters")
    return value


def validate_runtime_source_id(value: Any, *, field: str = "source_id") -> str:
    """Reject reference-only source IDs at runtime source boundaries."""

    source_id = _require_text(value, field=field)
    if source_id in UNSUPPORTED_RUNTIME_SOURCE_IDS:
        raise _PortableTextError(f"{field} {source_id!r} is not a supported runtime source")
    return source_id


def _parse_public_https_url(url: str):
    """Parse and validate the public HTTPS authority used by source text."""

    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        return None
    authority = parsed.netloc
    if "@" in authority:
        return None
    if authority.startswith("["):
        closing = authority.find("]")
        if closing <= 1:
            return None
        host_text = authority[1:closing]
        try:
            host = ipaddress.ip_address(host_text)
        except ValueError:
            return None
        if not isinstance(host, ipaddress.IPv6Address):
            return None
        port_text = authority[closing + 1 :]
        if port_text:
            if not port_text.startswith(":") or not _valid_port(port_text[1:]):
                return None
        return parsed
    if "[" in authority or "]" in authority:
        return None
    if ":" in authority:
        host_text, port_text = authority.rsplit(":", 1)
        if not _valid_port(port_text):
            return None
    else:
        host_text = authority
    if not host_text:
        return None
    if not _ASCII_HOST.fullmatch(host_text):
        return None
    return parsed


def _has_public_https_host(url: str) -> bool:
    try:
        parsed = _parse_public_https_url(url)
    except ValueError:
        return False
    return parsed is not None


def _reject_attached_non_https_locator(value: str, *, field: str) -> None:
    """Reject a non-HTTPS locator appended to an otherwise safe citation."""

    for match in _ATTACHED_SCHEME.finditer(value):
        if match.start() == 0 and match.group(1).lower() == "https":
            continue
        if match.group(1).lower() != "https":
            raise SourceInputError(
                f"{field} must not contain an attached non-HTTPS locator"
            )
    if _BLOCKED_LOCATOR_SCHEME.search(value):
        raise SourceInputError(f"{field} must not contain an attached non-HTTPS locator")
    if _EMBEDDED_WINDOWS_DRIVE.search(value):
        raise SourceInputError(f"{field} must not contain a local path or locator")


def _reject_local_or_path_like(
    value: str, *, field: str, allow_public_https: bool = True
) -> None:
    """Reject path and local-locator text in portable non-URL fields."""

    stripped = value.strip()
    lowered = stripped.lower()
    if (
        stripped.startswith(("/", "./", "../", "~/", "\\"))
        or _WINDOWS_DRIVE.match(stripped)
        or lowered.startswith("file:")
        or _BARE_FILENAME.match(stripped)
    ):
        raise SourceInputError(f"{field} must not contain a local path or locator")
    # A slash without a URL host is path-like.  Backslashes are never part of
    # the public record grammar.  Scheme-like values other than HTTPS URLs
    # are also rejected in descriptive fields so a local URI cannot be hidden
    # in a serializable record.
    if "\\" in stripped:
        raise SourceInputError(f"{field} must not contain a local path or locator")
    if "/" in stripped and "://" not in stripped:
        raise SourceInputError(f"{field} must not contain a local path or locator")
    protected_spans: list[tuple[int, int]] = []
    for url_match in _HTTPS_URL_TOKEN.finditer(stripped):
        token = url_match.group(0)
        _reject_attached_non_https_locator(token, field=field)
        if _url_contains_credentials(token):
            raise _PortableTextError(f"{field} must not contain credential-bearing URLs")
        if _url_query_contains_percent_escape(token):
            raise SourceInputError(f"{field} must not contain percent escapes in HTTPS queries")
        if not allow_public_https:
            raise SourceInputError(f"{field} must not contain a local path or locator")
        if not _has_public_https_host(token):
            raise SourceInputError(f"{field} must contain a valid public HTTPS host")
        protected_spans.append(url_match.span())
    residual_chars = list(stripped)
    for start, end in protected_spans:
        residual_chars[start:end] = [" "] * (end - start)
    residual_text = "".join(residual_chars)
    if _BLOCKED_LOCATOR_SCHEME.search(residual_text):
        raise SourceInputError(f"{field} must not contain a local path or locator")
    if _EMBEDDED_WINDOWS_DRIVE.search(residual_text):
        raise SourceInputError(f"{field} must not contain a local path or locator")
    if _PLAIN_CREDENTIAL_ASSIGNMENT.search(residual_text):
        raise _PortableTextError(f"{field} must not contain credential-like assignments")
    if "://" in residual_text:
        raise SourceInputError(f"{field} must not contain a local path or locator")
    for match in _SCHEME_TOKEN.finditer(residual_text):
        raise SourceInputError(f"{field} must not contain a local path or locator")
    if "@" in stripped:
        raise _PortableTextError(f"{field} must not contain host or email-like text")
    if ".." in stripped:
        raise SourceInputError(f"{field} must not contain traversal-like text")
    if _EMBEDDED_FILENAME.search(stripped):
        raise SourceInputError(f"{field} must not contain a local path or locator")


def validate_public_source_text(value: Any, *, field: str = "source_text") -> str:
    """Validate citation text shared by source serializers and receipts."""

    text = _require_text(value, field=field)
    _reject_local_or_path_like(text, field=field, allow_public_https=True)
    return text


def _url_contains_credentials(url: str) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.username is not None or parsed.password is not None:
            return True
        for parameter in re.split(r"[&;]", parsed.query):
            name = parameter.split("=", 1)[0]
            if _CREDENTIAL_QUERY_NAME.search(name):
                return True
    except ValueError:
        return False
    return False


def _url_query_contains_percent_escape(url: str) -> bool:
    """Reject encoded query text at the public source boundary."""

    try:
        return "%" in urlparse(url).query
    except ValueError:
        return False


def _validate_acquisition_url(value: Any) -> str:
    url = _require_text(value, field="acquisition_url")
    try:
        parsed = urlparse(url)
    except ValueError as exc:
        raise SourceInputError("acquisition_url has an invalid host") from exc
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise SourceInputError("acquisition_url must be an HTTPS URL")
    if parsed.username is not None or parsed.password is not None:
        raise _PortableTextError("acquisition_url must not contain credential-bearing URLs")
    if _url_contains_credentials(url):
        raise _PortableTextError("acquisition_url must not contain credential-bearing URLs")
    if _url_query_contains_percent_escape(url):
        raise SourceInputError("acquisition_url must not contain percent escapes in HTTPS queries")
    if "\\" in url:
        raise SourceInputError("acquisition_url must not contain backslashes")
    if "@" in url:
        raise _PortableTextError("acquisition_url must not contain host or email-like text")
    if ".." in url:
        raise SourceInputError("acquisition_url must not contain traversal-like text")
    if any(character.isspace() for character in url):
        raise SourceInputError("acquisition_url must not contain whitespace")
    if _parse_public_https_url(url) is None:
        raise SourceInputError("acquisition_url must include a valid public HTTPS host")
    return url


def validate_public_source_record(record: PublicSourceRecord) -> PublicSourceRecord:
    """Validate one record and return it unchanged.

    Validation is deliberately separate from dataclass construction so callers
    can build records from trusted configuration and decide where to handle a
    rejected record.
    """

    if not isinstance(record, PublicSourceRecord):
        raise SourceInputError("record must be a PublicSourceRecord")

    for field in PUBLIC_SOURCE_RECORD_FIELDS:
        value = _require_text(getattr(record, field), field=field)
        if field not in {"acquisition_url"}:
            if field in {"attribution", "reuse_condition"}:
                validate_public_source_text(value, field=field)
            else:
                _reject_local_or_path_like(value, field=field, allow_public_https=False)
    _validate_acquisition_url(record.acquisition_url)
    return record


def public_source_record_to_dict(record: PublicSourceRecord) -> dict[str, str]:
    """Serialize a validated source record without local metadata."""

    validate_public_source_record(record)
    return {
        field: str(getattr(record, field))
        for field in PUBLIC_SOURCE_RECORD_FIELDS
    }


def serialize_public_source_record(record: PublicSourceRecord) -> dict[str, str]:
    """Compatibility name for callers that prefer an explicit verb."""

    return public_source_record_to_dict(record)


def validate_public_source_records(
    records: Iterable[PublicSourceRecord],
) -> tuple[PublicSourceRecord, ...]:
    """Validate a sequence and reject duplicate source identifiers."""

    if isinstance(records, (str, bytes)):
        raise SourceInputError("records must be an iterable of source records")
    validated: list[PublicSourceRecord] = []
    seen: set[str] = set()
    try:
        iterator = iter(records)
    except TypeError as exc:
        raise SourceInputError("records must be an iterable of source records") from exc
    for record in iterator:
        checked = validate_public_source_record(record)
        if checked.source_id in seen:
            raise SourceInputError(f"duplicate source_id: {checked.source_id}")
        seen.add(checked.source_id)
        validated.append(checked)
    return tuple(validated)


def portable_source_records(
    records: Iterable[PublicSourceRecord],
) -> list[dict[str, str]]:
    """Serialize a validated sequence for a JSON release or receipt."""

    return [public_source_record_to_dict(record) for record in validate_public_source_records(records)]


@dataclass(frozen=True)
class SourceIdentity:
    """A local-build identity wrapper with portable version evidence.

    The public source record stays limited to its six release fields.  A build
    receipt can pair it with this wrapper to record a selected version or
    retrieval timestamp and the SHA-256 fingerprint of the user-supplied file.
    No local filename or path is accepted.
    """

    source: PublicSourceRecord
    version: str
    retrieved_at: str
    sha256: str

    def to_dict(self) -> dict[str, str]:
        return source_identity_to_dict(self)


def _require_portable_identity_text(value: Any, *, field: str) -> str:
    text = _require_text(value, field=field)
    _reject_local_or_path_like(text, field=field, allow_public_https=False)
    return text


def validate_source_identity(identity: SourceIdentity) -> SourceIdentity:
    """Validate a source record plus portable runtime identity fields."""

    if not isinstance(identity, SourceIdentity):
        raise SourceInputError("identity must be a SourceIdentity")
    validate_runtime_source_id(identity.source.source_id)
    validate_public_source_record(identity.source)
    _require_portable_identity_text(identity.version, field="version")
    retrieved_at = _require_portable_identity_text(
        identity.retrieved_at, field="retrieved_at"
    )
    try:
        parsed_timestamp = datetime.fromisoformat(retrieved_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise SourceInputError(
            "retrieved_at must be an ISO-8601 timestamp"
        ) from exc
    if parsed_timestamp.tzinfo is None:
        raise SourceInputError(
            "retrieved_at must include an ISO-8601 timezone"
        )
    sha256 = _require_text(identity.sha256, field="sha256")
    if not _SHA256.fullmatch(sha256):
        raise SourceInputError("sha256 must be a 64-character hexadecimal digest")
    return identity


def source_identity_to_dict(identity: SourceIdentity) -> dict[str, str]:
    """Serialize a source identity without a local path or filename."""

    validate_source_identity(identity)
    result = public_source_record_to_dict(identity.source)
    result.update(
        {
            "version": identity.version,
            "retrieved_at": identity.retrieved_at,
            "sha256": identity.sha256.lower(),
        }
    )
    return result


# More explicit alias for callers that want to distinguish this wrapper from
# the six-field public release record.
PublicSourceIdentity = SourceIdentity


__all__ = [
    "PUBLIC_SOURCE_RECORD_FIELDS",
    "UNSUPPORTED_RUNTIME_SOURCE_IDS",
    "PublicSourceRecord",
    "PublicSourceIdentity",
    "SourceIdentity",
    "portable_source_records",
    "public_source_record_to_dict",
    "serialize_public_source_record",
    "source_identity_to_dict",
    "validate_public_source_text",
    "validate_public_source_record",
    "validate_public_source_records",
    "validate_runtime_source_id",
    "validate_source_identity",
]
