from dataclasses import replace
import json
from pathlib import Path

import pytest

from rex3_vegetable_oil_builder.errors import SourceInputError
from rex3_vegetable_oil_builder.source_metadata import (
    PublicSourceRecord,
    SourceIdentity,
    public_source_record_to_dict,
    source_identity_to_dict,
    validate_public_source_record,
    validate_source_identity,
)


def _record() -> PublicSourceRecord:
    return PublicSourceRecord(
        source_id="faostat-trade",
        publisher="Food and Agriculture Organization of the United Nations",
        acquisition_url="https://www.fao.org/faostat/en/#data",
        expected_format="csv",
        attribution="FAOSTAT; cite the source record in the release.",
        reuse_condition="Check current data-domain terms before redistribution.",
    )


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_runtime_source_identity_rejects_external_reference_ids(source_id: str) -> None:
    record = replace(_record(), source_id=source_id)
    assert validate_public_source_record(record) == record
    identity = SourceIdentity(
        source=record,
        version="2022-release",
        retrieved_at="2026-08-25T00:00:00Z",
        sha256="a" * 64,
    )
    with pytest.raises(SourceInputError, match="runtime source"):
        validate_source_identity(identity)


def test_validate_public_source_record_returns_the_same_record() -> None:
    record = _record()
    assert validate_public_source_record(record) == record


def test_public_source_record_serialization_has_exact_portable_fields() -> None:
    payload = public_source_record_to_dict(_record())
    assert tuple(payload) == (
        "source_id",
        "publisher",
        "acquisition_url",
        "expected_format",
        "attribution",
        "reuse_condition",
    )
    assert all(isinstance(value, str) for value in payload.values())


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_id", ""),
        ("publisher", " "),
        ("acquisition_url", ""),
        ("expected_format", ""),
        ("attribution", ""),
        ("reuse_condition", ""),
    ],
)
def test_validate_public_source_record_rejects_missing_metadata(
    field: str, value: str
) -> None:
    with pytest.raises(SourceInputError, match=field):
        validate_public_source_record(replace(_record(), **{field: value}))


@pytest.mark.parametrize(
    "field",
    [
        "source_id",
        "publisher",
        "acquisition_url",
        "expected_format",
        "attribution",
        "reuse_condition",
    ],
)
def test_validate_public_source_record_rejects_surrounding_whitespace(field: str) -> None:
    value = getattr(_record(), field)
    with pytest.raises(SourceInputError, match=field):
        validate_public_source_record(replace(_record(), **{field: f" {value} "}))


@pytest.mark.parametrize(
    "value",
    [
        "/" + "tmp" + "/" + "source.csv",
        ".." + "/" + "source.csv",
        "C:" + "\\" + "data" + "\\" + "source.csv",
        "file:" + "/" * 3 + "tmp" + "/" + "source.csv",
        "local:" + "/" * 2 + "source.csv",
        "See " + "file:" + "/" * 3 + "tmp" + "/" + "source.csv",
    ],
)
def test_validate_public_source_record_rejects_local_or_path_like_metadata(
    value: str,
) -> None:
    with pytest.raises(SourceInputError):
        validate_public_source_record(replace(_record(), attribution=value))


@pytest.mark.parametrize(
    "field,value",
    [
        ("attribution", "See C:source.mat before reuse."),
        ("reuse_condition", "Check file:source.mat before reuse."),
        ("attribution", "The source is urn:source."),
        ("reuse_condition", "Review the source.csv artifact."),
    ],
)
def test_validate_public_source_record_rejects_embedded_local_locators(
    field: str, value: str
) -> None:
    with pytest.raises(SourceInputError):
        validate_public_source_record(replace(_record(), **{field: value}))


def test_validate_public_source_record_requires_https_acquisition() -> None:
    with pytest.raises(SourceInputError, match="HTTPS"):
        validate_public_source_record(
            replace(_record(), acquisition_url="http://www.fao.org/faostat/en/")
        )


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org:bad/path",
        "https://example.org:65536/path",
        "https://example.org:/path",
        "https://example.org./path",
        "https://example.org/path\\x",
        "https://bücher.example/path",
        "https://[::::]/path",
        "https://[v6]/path",
    ],
)
def test_validate_public_source_record_rejects_malformed_https_authority(url: str) -> None:
    with pytest.raises(SourceInputError):
        validate_public_source_record(replace(_record(), acquisition_url=url))


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/public-record",
        "https://example.org/public-record?download=1",
        "https://[2001:db8::1]:443/path",
    ],
)
def test_validate_public_source_record_accepts_valid_https_authority(url: str) -> None:
    assert validate_public_source_record(
        replace(_record(), acquisition_url=url)
    ).acquisition_url == url


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/download?token=abc",
        "https://example.org/download?API_KEY=abc",
        "https://example.org/download?Password=abc",
        "https://example.org/download?access-token=abc",
        "https://user:pass@example.org/download",
    ],
)
def test_validate_public_source_record_rejects_credential_bearing_acquisition(url: str) -> None:
    with pytest.raises(
        SourceInputError,
        match=r"acquisition_url must not contain credential-bearing URLs",
    ):
        validate_public_source_record(replace(_record(), acquisition_url=url))


@pytest.mark.parametrize(
    "field",
    ["source_id", "publisher", "expected_format", "attribution", "reuse_condition"],
)
@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/download?token=abc",
        "https://user:pass@example.org/download",
    ],
)
def test_validate_public_source_record_rejects_embedded_credential_urls(
    field: str, url: str
) -> None:
    with pytest.raises(
        SourceInputError,
        match=rf"{field} must not contain credential-bearing URLs",
    ):
        validate_public_source_record(replace(_record(), **{field: f"See {url}."}))


def test_validate_public_source_record_accepts_noncredential_https_reference() -> None:
    record = replace(
        _record(),
        attribution="See https://example.org/public-record for the source record.",
    )
    assert validate_public_source_record(record) == record


@pytest.mark.parametrize("field", ["attribution", "reuse_condition"])
def test_public_source_record_allows_https_citations_only_in_citation_fields(field: str) -> None:
    record = replace(_record(), **{field: "See https://example.org/public-record"})
    assert public_source_record_to_dict(record)[field].endswith("public-record")


@pytest.mark.parametrize("field", ["attribution", "reuse_condition"])
@pytest.mark.parametrize("citation", ["See https://", "See https:///path", "See https://#frag", "See https://."])
def test_public_source_record_rejects_embedded_https_without_host(field: str, citation: str) -> None:
    with pytest.raises(SourceInputError):
        public_source_record_to_dict(replace(_record(), **{field: citation}))


@pytest.mark.parametrize(
    "field,value,accepted",
    [
        ("attribution", "See https://example.org/public-record", True),
        ("reuse_condition", "Reuse under HTTPS://example.org/terms", True),
        ("attribution", "See https://example.org:443/path", True),
        ("reuse_condition", "See https://example.org/path:segment", True),
        ("attribution", "See https://example.org/?foo:bar", True),
        ("reuse_condition", "See https://example.org/path?foo=bar:baz", True),
        ("attribution", "See https://example.org/one/two/three?foo=bar:baz", True),
        ("reuse_condition", "See https://[2001:db8::1]:443/one/two?foo=bar:baz", True),
        ("attribution", "See https://", False),
        ("attribution", "See https:///path", False),
        ("attribution", "See https://#frag", False),
        ("attribution", "See https://.", False),
        ("attribution", "See https://-", False),
        ("attribution", "See https://_", False),
        ("attribution", "See https://:", False),
        ("attribution", "See https://:443", False),
        ("attribution", "See https://%", False),
        ("attribution", "See https://[", False),
        ("attribution", "See https://]", False),
        ("attribution", "See https://example.org:bad/path", False),
        ("attribution", "See https:foo", False),
        ("reuse_condition", "See HTTPS:foo", False),
        ("attribution", "See file:source", False),
        ("reuse_condition", "See urn:source", False),
        ("attribution", "See C:source", False),
        ("reuse_condition", "See api_key:abc", False),
        ("attribution", "Data source: public release", True),
        ("reuse_condition", "foo_xbar:bar", True),
        ("attribution", "See https://example.org/public?foo=bar", True),
        ("reuse_condition", "See https://example.org/public?xuser=alice", True),
        ("attribution", "See https://example.org/public?note=a:b", True),
        ("attribution", "See https://example.org/public,ssh://host", False),
        ("reuse_condition", "See https://example.org/public,ssh:host", False),
        ("reuse_condition", "(ssh:host)", False),
        ("attribution", "[ssh:host]", False),
        ("reuse_condition", ";ssh:host", False),
        ("attribution", "_ssh:host", False),
        ("reuse_condition", ".ssh:host", False),
        ("attribution", "_sftp:host", False),
        ("reuse_condition", "public_C:/source", False),
        ("attribution", "public://host", False),
        ("attribution", "See https://example.org/public?foo=%20", False),
        ("reuse_condition", "See https://example.org/public?note=a%3Ab", False),
        ("attribution", "See note://source", False),
        ("reuse_condition", "See _foo://bar", False),
        ("reuse_condition", "See https://example.org/public?key:ok", False),
        ("attribution", "See https://example.org/public?xapi_key=ok", False),
        ("reuse_condition", "See https://example.org/public?xapi_key:ok", False),
        ("attribution", "See https://example.org/public?user_nameplate", False),
        ("reuse_condition", "See https://example.org/public?my_key=ok", False),
        ("attribution", "See https://example.org/public?token;foo=bar", False),
        ("reuse_condition", "See https://example.org/public?foo=bar;token=bad", False),
        ("attribution", "See https://example.org/public?token-ok", False),
        ("reuse_condition", "See https://example.org/public?key-ok", False),
        ("attribution", "See https://example.org/public?api_key-ok", False),
        ("reuse_condition", "See https://example.org/public?access_token-ok", False),
        ("attribution", "See https://example.org/public?user-ok", False),
        ("reuse_condition", "See https://example.org/public?username-ok", False),
        ("attribution", "See https://example.org/public?host-ok", False),
        ("reuse_condition", "See https://example.org/public?hostname-ok", False),
        ("attribution", "See https://example.org/public?machine-ok", False),
        ("reuse_condition", "See https://example.org/public?password-ok", False),
        ("attribution", "See https://example.org/public?secret-ok", False),
        ("reuse_condition", "See https://example.org/public?xapi_key-ok", False),
        ("attribution", "See https://example.org/public?my_key-ok", False),
        ("reuse_condition", "See https://example.org/public?foo=bar;xapi_key=bad", False),
        ("attribution", "See https://example.org/public?foo=bar;my_key=bad", False),
    ],
)
def test_public_source_text_uses_one_safe_citation_rule(
    field: str, value: str, accepted: bool
) -> None:
    record = replace(_record(), **{field: value})
    if accepted:
        assert public_source_record_to_dict(record)[field] == value
    else:
        with pytest.raises(SourceInputError):
            public_source_record_to_dict(record)


@pytest.mark.parametrize("field", ["source_id", "publisher", "expected_format"])
def test_public_source_record_rejects_embedded_https_in_identifier_fields(field: str) -> None:
    record = replace(_record(), **{field: "See https://example.org/public-record"})
    with pytest.raises(
        SourceInputError,
        match=rf"{field} must not contain a local path or locator",
    ):
        public_source_record_to_dict(record)


@pytest.mark.parametrize(
    "value",
    [
        "host=server",
        "host:server",
        "(host:server)",
        "machine=box",
        "hostname=box",
        "USER=alice",
        "token=abc",
        "api_key:abc",
        "PASSWORD=abc",
        "api_key=abc",
        "See user=alice before reuse.",
        "See (user:alice) before reuse.",
    ],
)
def test_public_source_record_serializer_rejects_plain_credential_assignments(value: str) -> None:
    record = replace(_record(), attribution=value)
    with pytest.raises(SourceInputError, match="credential"):
        public_source_record_to_dict(record)


@pytest.mark.parametrize(
    "value",
    [
        "(file:source)",
        "[urn:source]",
        "{C:source}",
        "See (foo:bar)",
    ],
)
def test_public_source_record_serializer_rejects_punctuation_wrapped_locators(value: str) -> None:
    with pytest.raises(SourceInputError):
        public_source_record_to_dict(replace(_record(), attribution=value))


@pytest.mark.parametrize("field", ["source_id", "publisher", "expected_format", "reuse_condition"])
def test_public_source_record_serializer_accepts_safe_plain_text(field: str) -> None:
    record = replace(_record(), **{field: "Public source information"})
    assert public_source_record_to_dict(record)[field] == "Public source information"


def test_public_source_record_serializer_accepts_noncredential_https_query() -> None:
    record = replace(_record(), acquisition_url="https://example.org/public?format=csv")
    assert public_source_record_to_dict(record)["acquisition_url"].endswith("format=csv")


@pytest.mark.parametrize(
    "query",
    (
        "foo=bar_token=bad",
        "foo=bar.token=bad",
        "foo=bar:token=bad",
        "foo=bar-token=bad",
        "foo=bar=token=bad",
        "foo=bar#token=bad",
        "foo=bar.api_key=bad",
        "foo=bar:access_token=bad",
        "foo=bar-user=bad",
    ),
)
def test_public_source_text_does_not_scan_credential_assignments_inside_url_values(
    query: str,
) -> None:
    record = replace(
        _record(),
        attribution=f"See https://example.org/public?{query}",
    )
    assert public_source_record_to_dict(record)["attribution"].endswith(
        f"?{query}"
    )


@pytest.mark.parametrize("field", ["source_id", "publisher", "expected_format", "attribution", "reuse_condition"])
@pytest.mark.parametrize("value", ["line\nbreak", "alice@example.org", "foo..bar"])
def test_public_source_record_serializer_rejects_control_host_and_traversal_text(
    field: str, value: str
) -> None:
    with pytest.raises(SourceInputError):
        public_source_record_to_dict(replace(_record(), **{field: value}))


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/public\npath",
        "https://example.org/contact?email=alice@example.org",
        "https://example.org/foo..bar",
        "https://example.org/public?foo=%20",
    ],
)
def test_public_source_record_serializer_rejects_unsafe_acquisition_text(url: str) -> None:
    with pytest.raises(SourceInputError):
        public_source_record_to_dict(replace(_record(), acquisition_url=url))


def test_source_identity_rejects_embedded_credential_url_in_runtime_text() -> None:
    identity = SourceIdentity(
        source=_record(),
        version="See https://example.org/release?access_token=abc",
        retrieved_at="2026-08-25T00:00:00Z",
        sha256="a" * 64,
    )
    with pytest.raises(
        SourceInputError,
        match=r"version must not contain credential-bearing URLs",
    ):
        validate_source_identity(identity)


def test_source_identity_rejects_embedded_https_in_version() -> None:
    identity = SourceIdentity(
        source=_record(),
        version="release at https://example.org/public-record",
        retrieved_at="2026-08-25T00:00:00Z",
        sha256="a" * 64,
    )
    with pytest.raises(
        SourceInputError,
        match=r"version must not contain a local path or locator",
    ):
        source_identity_to_dict(identity)


@pytest.mark.parametrize(
    "value",
    [
        "host=server",
        "host:server",
        "(host:server)",
        "machine=box",
        "hostname=box",
        "User=alice",
        "TOKEN=abc",
        "api_key=abc",
        "api_key:abc",
        "See (user:alice)",
    ],
)
def test_source_identity_serializer_rejects_plain_credential_assignments(value: str) -> None:
    identity = SourceIdentity(
        source=_record(),
        version=value,
        retrieved_at="2026-08-25T00:00:00Z",
        sha256="a" * 64,
    )
    with pytest.raises(SourceInputError, match="credential"):
        source_identity_to_dict(identity)


@pytest.mark.parametrize("value", ["(file:source)", "[urn:source]", "{C:source}", "See (foo:bar)"])
def test_source_identity_serializer_rejects_punctuation_wrapped_locators(value: str) -> None:
    identity = SourceIdentity(
        source=replace(_record(), attribution=value),
        version="2022-release",
        retrieved_at="2026-08-25T00:00:00Z",
        sha256="a" * 64,
    )
    with pytest.raises(SourceInputError):
        source_identity_to_dict(identity)


@pytest.mark.parametrize("field", ["version", "retrieved_at"])
@pytest.mark.parametrize("value", ["line\nbreak", "alice@example.org", "foo..bar"])
def test_source_identity_serializer_rejects_control_host_and_traversal_text(
    field: str, value: str
) -> None:
    identity = SourceIdentity(
        source=_record(),
        version="2022-release",
        retrieved_at="2026-08-25T00:00:00Z",
        sha256="a" * 64,
    )
    with pytest.raises(SourceInputError):
        source_identity_to_dict(replace(identity, **{field: value}))


def test_validate_public_source_record_rejects_non_record_values() -> None:
    with pytest.raises(SourceInputError):
        validate_public_source_record({"source_id": "faostat-trade"})


def test_source_identity_adds_portable_runtime_fingerprint_and_timestamp() -> None:
    identity = SourceIdentity(
        source=_record(),
        version="2022-release",
        retrieved_at="2026-08-25T00:00:00Z",
        sha256="A" * 64,
    )
    assert validate_source_identity(identity) == identity
    payload = source_identity_to_dict(identity)
    assert payload["version"] == "2022-release"
    assert payload["retrieved_at"] == "2026-08-25T00:00:00Z"
    assert payload["sha256"] == "a" * 64
    assert all(
        "/" not in payload[field] and "\\" not in payload[field]
        for field in ("version", "retrieved_at", "sha256")
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("sha256", "not-a-digest"),
        ("version", "../release"),
        ("retrieved_at", "2026-08-25"),
        ("retrieved_at", "not-a-timestamp"),
    ],
)
def test_source_identity_rejects_bad_runtime_metadata(field: str, value: str) -> None:
    identity = SourceIdentity(
        source=_record(),
        version="2022-release",
        retrieved_at="2026-08-25T00:00:00Z",
        sha256="a" * 64,
    )
    with pytest.raises(SourceInputError, match=field):
        validate_source_identity(replace(identity, **{field: value}))


def test_source_identity_rejects_embedded_local_artifact_in_version() -> None:
    identity = SourceIdentity(
        source=_record(),
        version="release source.csv",
        retrieved_at="2026-08-25T00:00:00Z",
        sha256="a" * 64,
    )
    with pytest.raises(SourceInputError, match="version"):
        validate_source_identity(identity)


def test_source_register_uses_a_trade_acquisition_locator_for_comtrade() -> None:
    release_dir = Path(__file__).resolve().parents[1] / "release"
    payload = json.loads(
        (release_dir / "source-register.json").read_text(encoding="utf-8")
    )
    comtrade = next(item for item in payload["sources"] if item["source_id"] == "un-comtrade")
    assert comtrade["acquisition_url"] == "https://comtradeplus.un.org/TradeFlow/"
    assert "re-dissemination" in comtrade["reuse_condition"]
    usda = next(item for item in payload["sources"] if item["source_id"] == "usda-psd")
    assert usda["acquisition_url"].startswith("https://agdatacommons.nal.usda.gov/")
    assert "Public Domain" in usda["reuse_condition"]


def test_external_reference_records_do_not_claim_supported_runtime_routes() -> None:
    release_dir = Path(__file__).resolve().parents[1] / "release"
    register = json.loads(
        (release_dir / "source-register.json").read_text(encoding="utf-8")
    )
    attribution = (release_dir / "ATTRIBUTION.md").read_text(encoding="utf-8")
    prohibited = ("fallback", "comparator", "comparison", "not_run", "enable")
    for source_id in ("usda-psd", "un-comtrade"):
        entry = next(item for item in register["sources"] if item["source_id"] == source_id)
        assert "optional" not in entry
        text = json.dumps(entry).lower()
        assert "external reference" in text
        assert "not a builder input" in text
        assert not any(term in text for term in prohibited)
    assert "external reference" in attribution.lower()
    assert "not a builder input" in attribution.lower()
    assert not any(term in attribution.lower() for term in prohibited)


def test_source_metadata_static_scan_excludes_unsupported_feature_claims() -> None:
    release_dir = Path(__file__).resolve().parents[1] / "release"
    files = (
        release_dir / "source-register.json",
        release_dir / "ATTRIBUTION.md",
        release_dir / "vegetable-oil-scope.json",
    )
    text = "\n".join(path.read_text(encoding="utf-8").lower() for path in files)
    for source_id in ("usda-psd", "un-comtrade"):
        start = text.find(source_id)
        assert start >= 0
        excerpt = text[start : start + 900]
        assert not any(term in excerpt for term in ("fallback", "comparator", "comparison", "not_run", "enable"))
