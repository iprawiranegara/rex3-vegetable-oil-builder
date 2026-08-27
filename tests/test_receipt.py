"""Focused receipt and independent HDF5 validation tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from jsonschema import Draft202012Validator

from rex3_vegetable_oil_builder.base_h5 import write_base_h5
from rex3_vegetable_oil_builder.cli import main
from rex3_vegetable_oil_builder.receipt import (
    AllocationBundle,
    CheckResult,
    OutputIdentity,
    ReceiptValidationResult,
    derive_output_identity,
    finalize_output_identity,
    read_rebuild_receipt,
    validate_receipt_source_identity,
    validate_rebuild_receipt,
    write_rebuild_receipt,
)
from rex3_vegetable_oil_builder.schema import AxisSpec
from rex3_vegetable_oil_builder.source_metadata import PublicSourceRecord, SourceIdentity
from rex3_vegetable_oil_builder.validation import ValidationCheck


def _source() -> SourceIdentity:
    return SourceIdentity(
        source=PublicSourceRecord(
            source_id="synthetic-base",
            publisher="Synthetic publisher",
            acquisition_url="https://example.org/synthetic",
            expected_format="hdf5",
            attribution="Synthetic fixture",
            reuse_condition="Use for tests only",
        ),
        version="fixture-1",
        retrieved_at="2026-08-25T00:00:00Z",
        sha256="a" * 64,
    )


def _axes() -> dict[str, AxisSpec]:
    return {
        "sector_country": AxisSpec("sector_country", ("A::s", "B::s")),
        "final_demand": AxisSpec("final_demand", ("A::fd", "B::fd")),
        "stressor": AxisSpec("stressor", ("co2",)),
        "x_columns": AxisSpec("x_columns", ("Total Output",)),
    }


def _arrays() -> dict[str, np.ndarray]:
    z = np.array([[0.1, 0.02], [0.03, 0.1]], dtype=float)
    y = np.array([[1.0, 0.2], [0.2, 1.0]], dtype=float)
    x = (z.sum(axis=1) + y.sum(axis=1))[:, None]
    a = z / x.reshape(1, -1)
    b = z / x.reshape(-1, 1)
    l = np.linalg.inv(np.eye(2) - a)
    g = np.linalg.inv(np.eye(2) - b)
    f = np.array([[1.0, 2.0]])
    s = f / x.reshape(1, -1)
    q = np.array([[1.5, 2.5]])
    return {"Z": z, "Y": y, "x": x, "A": a, "B": b, "L": l, "G": g, "F": f, "S": s, "Q": q}


def _output(tmp_path: Path) -> tuple[Path, OutputIdentity]:
    h5_path = tmp_path / "vegetable-oil.h5"
    write_base_h5(
        h5_path,
        arrays=_arrays(),
        axes=_axes(),
        release_version="0.1.0",
        source_fingerprints={"synthetic-base": "a" * 64},
        year=2022,
    )
    with h5py.File(h5_path, "r+") as handle:
        handle.attrs["backend_identity"] = "numpy"
        handle.attrs["profile"] = "test-fixture"
    return h5_path, derive_output_identity(h5_path, source_fingerprints={"synthetic-base": "a" * 64}, profile="test-fixture")


def _checks() -> tuple[CheckResult, ...]:
    return (
        CheckResult("shape", True, required=True, evidence="fixture shape"),
        CheckResult(
            "optional-comparison",
            False,
            required=False,
            status="not_run",
            reason="no permitted comparator",
            message="no permitted comparator",
            evidence="no permitted comparator",
        ),
    )


def test_receipt_round_trip_and_independent_validation(tmp_path: Path) -> None:
    h5_path, output = _output(tmp_path)
    receipt_path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        receipt_path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=_checks()[:1],
        optional_checks=_checks()[1:],
        backend_identity="numpy",
        software_identity="rex3-vegetable-oil-builder-0.1.0",
        fallbacks=(),
    )
    receipt = read_rebuild_receipt(receipt_path)
    assert receipt["output"]["artifact_name"] == "vegetable-oil.h5"
    result = validate_rebuild_receipt(h5_path, receipt)
    assert isinstance(result, ReceiptValidationResult)
    assert result.accepted


def test_receipt_rejects_path_and_unsafe_text_injection(tmp_path: Path) -> None:
    h5_path, output = _output(tmp_path)
    with pytest.raises(ValueError):
        write_rebuild_receipt(
            tmp_path / "receipt.json",
            release_version="0.1.0",
            command_name="build --config " + "/" + "tmp/private.json",
            configuration_fingerprint="b" * 64,
            source_records=(_source(),),
            output=output,
            checks=(CheckResult("shape", True, evidence="fixture"),),
            optional_checks=(),
            backend_identity="numpy",
            software_identity="rex3-vegetable-oil-builder-0.1.0",
            fallbacks=({"reason": "/" + "tmp/private"},),
        )


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_receipt_write_rejects_external_reference_fallback_source(tmp_path: Path, source_id: str) -> None:
    h5_path, output = _output(tmp_path)
    with pytest.raises(ValueError, match="runtime source"):
        write_rebuild_receipt(
            tmp_path / "receipt.json",
            release_version="0.1.0",
            command_name="build",
            configuration_fingerprint="b" * 64,
            source_records=(_source(),),
            output=output,
            checks=(CheckResult("shape", True, evidence="fixture"),),
            optional_checks=(),
            backend_identity="numpy",
            fallbacks=({
                "name": "allocation-route",
                "status": "recorded",
                "reason": "synthetic route",
                "source": source_id,
                "policy": "synthetic",
                "evidence": "fixture",
            },),
        )


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_receipt_write_rejects_external_reference_source_record(tmp_path: Path, source_id: str) -> None:
    h5_path, output = _output(tmp_path)
    blocked_source = replace(_source(), source=replace(_source().source, source_id=source_id))
    with pytest.raises(ValueError, match="runtime source"):
        write_rebuild_receipt(
            tmp_path / "receipt.json",
            release_version="0.1.0",
            command_name="build",
            configuration_fingerprint="b" * 64,
            source_records=(blocked_source,),
            output=output,
            checks=(CheckResult("shape", True, evidence="fixture"),),
            optional_checks=(),
            backend_identity="numpy",
            fallbacks=(),
        )


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_output_identity_rejects_external_reference_source_fingerprint(tmp_path: Path, source_id: str) -> None:
    h5_path, _ = _output(tmp_path)
    with pytest.raises(ValueError, match="runtime source"):
        derive_output_identity(
            h5_path,
            source_fingerprints={source_id: "a" * 64},
            profile="test-fixture",
        )


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_hdf5_source_fingerprint_rejects_external_reference_id(tmp_path: Path, source_id: str) -> None:
    h5_path, _ = _output(tmp_path)
    with h5py.File(h5_path, "r+") as handle:
        handle.attrs["source_fingerprints"] = json.dumps({source_id: "a" * 64})
    with pytest.raises(ValueError, match="runtime source"):
        derive_output_identity(h5_path, profile="test-fixture")


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_direct_receipt_read_rejects_external_reference_source_fields(tmp_path: Path, source_id: str) -> None:
    h5_path, output = _output(tmp_path)
    receipt_path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        receipt_path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        fallbacks=(),
    )
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    payload["source_records"][0]["source_id"] = source_id
    payload["output"]["source_fingerprints"] = {source_id: "a" * 64}
    payload["fallbacks"] = []
    receipt_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="runtime source"):
        read_rebuild_receipt(receipt_path)


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_direct_receipt_read_rejects_external_reference_fallback_source(tmp_path: Path, source_id: str) -> None:
    h5_path, output = _output(tmp_path)
    receipt_path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        receipt_path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        fallbacks=(),
    )
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    payload["fallbacks"] = [{
        "name": "allocation-route",
        "status": "recorded",
        "reason": "synthetic route",
        "source": source_id,
        "policy": "synthetic",
        "evidence": "fixture",
    }]
    receipt_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="runtime source"):
        read_rebuild_receipt(receipt_path)


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_receipt_validation_rejects_external_reference_source_record(tmp_path: Path, source_id: str) -> None:
    h5_path, output = _output(tmp_path)
    receipt_path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        receipt_path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        fallbacks=(),
    )
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    payload["source_records"][0]["source_id"] = source_id
    payload["output"]["source_fingerprints"] = {source_id: "a" * 64}
    result = validate_rebuild_receipt(h5_path, payload)
    assert not result.accepted
    assert any("runtime source" in error for error in result.errors)


@pytest.mark.parametrize(
    ("field", "source_id"),
    [
        ("source_records", "usda-psd"),
        ("source_records", "un-comtrade"),
        ("fallbacks", "usda-psd"),
        ("fallbacks", "un-comtrade"),
    ],
)
def test_cli_validate_rejects_external_reference_source_fields(
    tmp_path: Path,
    field: str,
    source_id: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    h5_path, output = _output(tmp_path)
    receipt_path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        receipt_path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        fallbacks=(),
    )
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    if field == "source_records":
        payload["source_records"][0]["source_id"] = source_id
        payload["output"]["source_fingerprints"] = {source_id: "a" * 64}
    else:
        payload["fallbacks"] = [{
            "name": "allocation-route",
            "status": "recorded",
            "reason": "synthetic route",
            "source": source_id,
            "policy": "synthetic",
            "evidence": "fixture",
        }]
    receipt_path.write_text(json.dumps(payload), encoding="utf-8")
    assert main(["validate", "--database", str(h5_path), "--receipt", str(receipt_path)]) != 0
    assert "runtime source" in capsys.readouterr().err


def test_receipt_fails_closed_for_mutated_hdf5_bytes_axes_and_year(tmp_path: Path) -> None:
    h5_path, output = _output(tmp_path)
    receipt_path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        receipt_path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        software_identity="rex3-vegetable-oil-builder-0.1.0",
        fallbacks=(),
    )
    receipt = read_rebuild_receipt(receipt_path)
    with h5py.File(h5_path, "r+") as handle:
        handle["mrio_data"]["Z"]["values"][0, 0] += 1.0
    assert not validate_rebuild_receipt(h5_path, receipt).accepted


def test_receipt_rejects_boolean_hdf5_year(tmp_path: Path) -> None:
    h5_path, output = _output(tmp_path)
    path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        fallbacks=(),
    )
    with h5py.File(h5_path, "r+") as handle:
        handle.attrs["year"] = True
    assert not validate_rebuild_receipt(h5_path, json.loads(path.read_text())).accepted


def test_receipt_malformed_json_and_missing_required_check_fail_closed(tmp_path: Path) -> None:
    h5_path, output = _output(tmp_path)
    path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        software_identity="rex3-vegetable-oil-builder-0.1.0",
        fallbacks=(),
    )
    payload = json.loads(path.read_text())
    payload["checks"] = []
    path.write_text(json.dumps(payload))
    assert not validate_rebuild_receipt(h5_path, json.loads(path.read_text())).accepted
    path.write_text("{not-json")
    with pytest.raises(ValueError):
        read_rebuild_receipt(path)


def test_receipt_schema_parity_requires_fallbacks_and_canonical_hash(tmp_path: Path) -> None:
    h5_path, output = _output(tmp_path)
    path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        software_identity="rex3-vegetable-oil-builder-0.1.0",
        fallbacks=(),
    )
    payload = json.loads(path.read_text())
    assert set(payload) == {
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
    assert "profile" not in payload
    assert payload["output"]["profile"] == "test-fixture"
    assert "hdf5_sha256" in payload["output"]
    assert "sha256" not in payload["output"]
    assert "h5_sha256" not in payload["output"]
    payload.pop("fallbacks")
    assert not validate_rebuild_receipt(h5_path, payload).accepted
    payload = json.loads(path.read_text())
    payload["output"]["sha256"] = payload["output"]["hdf5_sha256"]
    assert not validate_rebuild_receipt(h5_path, payload).accepted


def test_receipt_profile_is_bound_to_output_and_hdf5(tmp_path: Path) -> None:
    h5_path, output = _output(tmp_path)
    path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        profile="test-fixture",
        fallbacks=(),
    )
    payload = json.loads(path.read_text())
    assert validate_rebuild_receipt(h5_path, payload).accepted
    for mutated in ("production", "unknown"):
        candidate = json.loads(path.read_text())
        candidate["profile"] = mutated
        candidate["output"]["profile"] = mutated
        assert not validate_rebuild_receipt(h5_path, candidate).accepted
    missing = json.loads(path.read_text())
    missing["output"].pop("profile")
    assert not validate_rebuild_receipt(h5_path, missing).accepted
    with h5py.File(h5_path, "r+") as handle:
        handle.attrs["profile"] = "production"
    assert not validate_rebuild_receipt(h5_path, payload).accepted


def test_output_identity_requires_every_schema_field(tmp_path: Path) -> None:
    h5_path, output = _output(tmp_path)
    path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        path, release_version="0.1.0", command_name="build", configuration_fingerprint="b" * 64,
        source_records=(_source(),), output=output, checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(), backend_identity="numpy", fallbacks=(),
    )
    payload = json.loads(path.read_text())
    for field in tuple(payload["output"]):
        sparse = json.loads(path.read_text())
        sparse["output"].pop(field)
        assert not validate_rebuild_receipt(h5_path, sparse).accepted


def test_receipt_backend_is_bound_to_hdf5_and_not_self_reported(tmp_path: Path) -> None:
    h5_path, output = _output(tmp_path)
    path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        software_identity="rex3-vegetable-oil-builder-0.1.0",
        fallbacks=(),
    )
    payload = json.loads(path.read_text())
    payload["backend_identity"] = "cupy-managed"
    payload["output"]["backend_identity"] = "cupy-managed"
    assert not validate_rebuild_receipt(h5_path, payload).accepted


def test_finalize_output_identity_requires_and_binds_backend(tmp_path: Path) -> None:
    h5_path = tmp_path / "unbound.h5"
    write_base_h5(
        h5_path,
        arrays=_arrays(),
        axes=_axes(),
        release_version="0.1.0",
        source_fingerprints={"synthetic-base": "a" * 64},
        year=2022,
    )
    with pytest.raises(ValueError):
        derive_output_identity(h5_path, source_fingerprints={"synthetic-base": "a" * 64})
    output = finalize_output_identity(h5_path, backend_identity="numpy", profile="test-fixture", source_fingerprints={"synthetic-base": "a" * 64})
    assert output.backend_identity == "numpy"


@pytest.mark.parametrize(
    "text",
    (
        "loaded foo.csv",
        "foo/../bar",
        "..",
        "https://example.org/?token=bad",
        "(file:source)",
        "[urn:source]",
        "{C:source}",
        "See (foo:bar)",
    ),
)
def test_receipt_text_fields_reject_path_artifact_and_credential_forms(text: str) -> None:
    with pytest.raises(ValueError):
        CheckResult("unsafe", True, evidence=text)
    with pytest.raises(ValueError):
        CheckResult("unsafe", True, observed=text)


@pytest.mark.parametrize("field", ("source_id", "publisher", "version", "attribution"))
def test_receipt_source_identity_rejects_host_user_credential_text(tmp_path: Path, field: str) -> None:
    h5_path, output = _output(tmp_path)
    source_payload = _source()
    values = {
        "source_id": source_payload.source.source_id,
        "publisher": source_payload.source.publisher,
        "acquisition_url": source_payload.source.acquisition_url,
        "expected_format": source_payload.source.expected_format,
        "attribution": source_payload.source.attribution,
        "reuse_condition": source_payload.source.reuse_condition,
        "version": source_payload.version,
        "retrieved_at": source_payload.retrieved_at,
        "sha256": source_payload.sha256,
    }
    values[field] = "host=server"
    bad = SourceIdentity(
        source=PublicSourceRecord(
            source_id=values["source_id"], publisher=values["publisher"], acquisition_url=values["acquisition_url"],
            expected_format=values["expected_format"], attribution=values["attribution"], reuse_condition=values["reuse_condition"],
        ),
        version=values["version"], retrieved_at=values["retrieved_at"], sha256=values["sha256"],
    )
    with pytest.raises(ValueError):
        write_rebuild_receipt(
            tmp_path / "bad-source.json", release_version="0.1.0", command_name="build",
            configuration_fingerprint="b" * 64, source_records=(bad,), output=output,
            checks=(CheckResult("shape", True, evidence="fixture"),), optional_checks=(), backend_identity="numpy", fallbacks=(),
        )


@pytest.mark.parametrize("value", ("api_key:abc", "(host:server)", "See (user:alice)"))
def test_receipt_source_boundary_rejects_punctuation_assignments(value: str) -> None:
    source = _source()
    bad = SourceIdentity(
        source=PublicSourceRecord(
            source_id=source.source.source_id,
            publisher=value,
            acquisition_url=source.source.acquisition_url,
            expected_format=source.source.expected_format,
            attribution=source.source.attribution,
            reuse_condition=source.source.reuse_condition,
        ),
        version=source.version,
        retrieved_at=source.retrieved_at,
        sha256=source.sha256,
    )
    with pytest.raises(ValueError):
        validate_receipt_source_identity(bad)


def test_receipt_source_attribution_allows_public_https_citations(tmp_path: Path) -> None:
    h5_path, output = _output(tmp_path)
    source = _source()
    cited = SourceIdentity(
        source=PublicSourceRecord(
            source_id=source.source.source_id,
            publisher=source.source.publisher,
            acquisition_url=source.source.acquisition_url,
            expected_format=source.source.expected_format,
            attribution="See https://example.org/public-record",
            reuse_condition="Reuse under https://example.org/public-terms",
        ),
        version=source.version,
        retrieved_at=source.retrieved_at,
        sha256=source.sha256,
    )
    path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(cited,),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        fallbacks=(),
    )
    schema = json.loads((Path(__file__).parents[1] / "release" / "vegetable-oil-rebuild-receipt.schema.json").read_text())
    validator = Draft202012Validator(schema)
    valid_payload = json.loads(path.read_text())
    validator.validate(valid_payload)
    boundary_safe = json.loads(path.read_text())
    boundary_safe["source_records"][0]["attribution"] = "See xuser=alice"
    validator.validate(boundary_safe)
    ordinary_colon = json.loads(path.read_text())
    ordinary_colon["source_records"][0]["attribution"] = "Data source: public release"
    validator.validate(ordinary_colon)
    bad_texts = (
        "See https://user:pass@example.org/public-record",
        "See https://example.org/public-record?token=bad",
        "See https://example.org/public-record?token",
        "See https://example.org/public-record?token&x=1",
        "See https://example.org/public-record?api_key",
        "See https://example.org/public-record?user",
        "See https://example.org/public-record?host",
        "See https://example.org/public-record?password",
        "See https://example.org/public-record?token%3Dabc",
        "See https://example.org/public-record?to%6Ben=abc",
        "See https://example.org/public-record?foo=%20",
        "See https://example.org/public-record?note=a%3Ab",
        "See https://example.org/public-record?key:ok",
        "See https://example.org/public-record?xapi_key=ok",
        "See https://example.org/public-record?xapi_key:ok",
        "See https://example.org/public-record?user_nameplate",
        "See https://example.org/public-record?my_key=ok",
        "See https://example.org/public-record?token;foo=bar",
        "See https://example.org/public-record?foo=bar;token=bad",
        "See https://example.org/public,ssh://host",
        "See https://example.org/public,ssh:host",
        "(ssh:host)",
        "[ssh:host]",
        ";ssh:host",
        "_ssh:host",
        ".ssh:host",
        "_sftp:host",
        "public_C:/source",
        "public://host",
        "See note://source",
        "See _foo://bar",
        "See https://example.org:bad/path",
        "See https://example.org./path",
        "See https://bücher.example/path",
        "See https://",
        "See https:///path",
        "See https://#frag",
        "See https://.",
        "See https://-",
        "See https://_",
        "See https://:",
        "See https://:443",
        "See https://%",
        "See https://[",
        "See https://]",
        "See https://[g]",
        "See https://[v6]",
        "See https://[::::]",
        "See https:foo",
        "See HTTPS:foo",
        "See file:source",
        "See urn:source",
        "See (file:source)",
        "See [urn:source]",
        "See {C:source}",
        "See (foo:bar)",
        "See ../private-record",
        "See(foo/bar)",
        "See (host=server)",
        "See [machine:box]",
    )
    for bad_text in bad_texts:
        candidate = json.loads(path.read_text())
        candidate["source_records"][0]["attribution"] = bad_text
        with pytest.raises(Exception):
            validator.validate(candidate)
        candidate_path = tmp_path / "unsafe-citation.json"
        candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
        with pytest.raises(ValueError):
            read_rebuild_receipt(candidate_path)
        bad_source = SourceIdentity(
            source=PublicSourceRecord(
                source_id=source.source.source_id,
                publisher=source.source.publisher,
                acquisition_url=source.source.acquisition_url,
                expected_format=source.source.expected_format,
                attribution=bad_text,
                reuse_condition=source.source.reuse_condition,
            ),
            version=source.version,
            retrieved_at=source.retrieved_at,
            sha256=source.sha256,
        )
        with pytest.raises(ValueError):
            write_rebuild_receipt(
                tmp_path / "bad-citation.json",
                release_version="0.1.0",
                command_name="build",
                configuration_fingerprint="b" * 64,
                source_records=(bad_source,),
                output=output,
                checks=(CheckResult("shape", True, evidence="fixture"),),
                optional_checks=(),
                backend_identity="numpy",
                fallbacks=(),
            )
    for structural_text in ("", "line\x00feed"):
        candidate = json.loads(path.read_text())
        candidate["source_records"][0]["attribution"] = structural_text
        with pytest.raises(Exception):
            validator.validate(candidate)


@pytest.mark.parametrize(
    "citation",
    (
        "See https://example.org:443/path",
        "See https://example.org/path:segment",
        "See https://example.org/?foo:bar",
        "See https://example.org/path?foo=bar:baz",
        "See https://example.org/one/two/three?foo=bar:baz",
        "See https://[2001:db8::1]:443/one/two?foo=bar:baz",
        "See https://example.org/public?foo=bar",
        "See https://example.org/public?xuser=alice",
        "See https://example.org/public?note=a:b",
    ),
)
def test_receipt_accepts_colons_inside_safe_https_citations(tmp_path: Path, citation: str) -> None:
    h5_path, output = _output(tmp_path)
    source = _source()
    cited = replace(source, source=replace(source.source, attribution=citation))
    receipt_path = tmp_path / "colon-receipt.json"
    write_rebuild_receipt(
        receipt_path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(cited,),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        fallbacks=(),
    )
    schema = json.loads((Path(__file__).parents[1] / "release" / "vegetable-oil-rebuild-receipt.schema.json").read_text())
    Draft202012Validator(schema).validate(json.loads(receipt_path.read_text()))
    assert validate_receipt_source_identity(cited).source.attribution == citation


@pytest.mark.parametrize(
    ("query", "accepted"),
    (
        ("foo=bar", True),
        ("xuser=alice", True),
        ("note=a:b", True),
        ("foo=bar_token=bad", True),
        ("foo=bar.token=bad", True),
        ("foo=bar:token=bad", True),
        ("foo=bar-token=bad", True),
        ("foo=bar=token=bad", True),
        ("foo=bar#token=bad", True),
        ("foo=bar.api_key=bad", True),
        ("foo=bar:access_token=bad", True),
        ("foo=bar-user=bad", True),
        ("token;foo=bar", False),
        ("foo=bar;token=bad", False),
        ("foo=bar;xapi_key=bad", False),
        ("foo=bar;my_key=bad", False),
        ("foo=bar&token=bad", False),
        ("key:ok", False),
        ("xapi_key=ok", False),
        ("user_nameplate", False),
        ("my_key=ok", False),
        ("token-ok", False),
        ("key-ok", False),
        ("api_key-ok", False),
        ("access_token-ok", False),
        ("user-ok", False),
        ("username-ok", False),
        ("host-ok", False),
        ("hostname-ok", False),
        ("machine-ok", False),
        ("password-ok", False),
        ("secret-ok", False),
        ("xapi_key-ok", False),
        ("my_key-ok", False),
    ),
)
def test_receipt_schema_mirrors_parameter_oriented_https_query_policy(
    tmp_path: Path, query: str, accepted: bool
) -> None:
    h5_path, output = _output(tmp_path)
    path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        fallbacks=(),
    )
    payload = json.loads(path.read_text())
    payload["source_records"][0]["attribution"] = (
        f"See https://example.org/public?{query}"
    )
    schema = json.loads(
        (Path(__file__).parents[1] / "release" / "vegetable-oil-rebuild-receipt.schema.json").read_text()
    )
    validator = Draft202012Validator(schema)
    if accepted:
        validator.validate(payload)
    else:
        with pytest.raises(Exception):
            validator.validate(payload)


def test_receipt_accepts_identifier_bound_colon_prose(tmp_path: Path) -> None:
    h5_path, output = _output(tmp_path)
    source = _source()
    cited = replace(source, source=replace(source.source, attribution="foo_xbar:bar"))
    receipt_path = tmp_path / "identifier-colon-receipt.json"
    write_rebuild_receipt(
        receipt_path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(cited,),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        fallbacks=(),
    )
    schema = json.loads((Path(__file__).parents[1] / "release" / "vegetable-oil-rebuild-receipt.schema.json").read_text())
    Draft202012Validator(schema).validate(json.loads(receipt_path.read_text()))
    assert read_rebuild_receipt(receipt_path)["source_records"][0]["attribution"] == "foo_xbar:bar"


def test_receipt_reader_requires_every_schema_check_field(tmp_path: Path) -> None:
    h5_path, output = _output(tmp_path)
    path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        software_identity="rex3-vegetable-oil-builder-0.1.0",
        fallbacks=(),
    )
    payload = json.loads(path.read_text())
    for field in ("reason", "message", "evidence", "observed", "expected", "tolerance"):
        sparse = json.loads(path.read_text())
        sparse["checks"][0].pop(field)
        assert not validate_rebuild_receipt(h5_path, sparse).accepted


@pytest.mark.parametrize("value", (1, "true"))
def test_receipt_check_passed_requires_native_boolean(tmp_path: Path, value: object) -> None:
    h5_path, output = _output(tmp_path)
    path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        fallbacks=(),
    )
    payload = json.loads(path.read_text())
    payload["checks"][0]["passed"] = value
    with pytest.raises(ValueError):
        CheckResult.from_dict(payload["checks"][0])
    assert not validate_rebuild_receipt(h5_path, payload).accepted


def test_receipt_check_status_requires_consistent_fields() -> None:
    with pytest.raises(ValueError):
        CheckResult("passed-mismatch", False, status="passed", reason="ok", message="ok", evidence="ok")
    with pytest.raises(ValueError):
        CheckResult("failed-mismatch", True, status="failed", reason="bad", message="bad", evidence="bad")
    with pytest.raises(ValueError):
        CheckResult(
            "not-run-required",
            False,
            required=True,
            status="not_run",
            reason="not run",
            message="not run",
            evidence="not run",
        )
    with pytest.raises(ValueError):
        CheckResult(
            "not-run-passed",
            True,
            required=False,
            status="not_run",
            reason="not run",
            message="not run",
            evidence="not run",
        )
    with pytest.raises(ValueError):
        CheckResult("not-run-sparse", False, required=False, status="not_run", reason="not run")


def test_bundle_metadata_is_closed_and_path_free() -> None:
    weights = _bundle_weights()
    for value in ("foo/../bar", "loaded foo.csv", ".."):
        with pytest.raises(ValueError):
            AllocationBundle(weights, ("A", "B"), {"note": value})


def test_receipt_schema_rejects_unsafe_check_text_and_aliases(tmp_path: Path) -> None:
    h5_path, output = _output(tmp_path)
    path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        software_identity="rex3-vegetable-oil-builder-0.1.0",
        fallbacks=(),
    )
    schema = json.loads((Path(__file__).parents[1] / "release" / "vegetable-oil-rebuild-receipt.schema.json").read_text())
    validator = Draft202012Validator(schema)
    payload = json.loads(path.read_text())
    validator.validate(payload)
    unsafe = json.loads(path.read_text())
    unsafe["checks"][0]["evidence"] = "loaded foo.csv"
    with pytest.raises(Exception):
        validator.validate(unsafe)
    for text in (
        "host:server",
        "user:alice",
        "machine:box",
        "token:abc",
        "file:source",
        "urn:source",
        "(file:source)",
        "[urn:source]",
        "{C:source}",
        "See (foo:bar)",
        "C:source",
        "alice@box",
        "source..name",
        "..x",
        "foo.json?x",
    ):
        candidate = json.loads(path.read_text())
        candidate["checks"][0]["evidence"] = text
        with pytest.raises(Exception):
            validator.validate(candidate)
    for text in (" evidence ", "\tevidence", "evidence\t", "line\x00feed"):
        candidate = json.loads(path.read_text())
        candidate["checks"][0]["evidence"] = text
        with pytest.raises(Exception):
            validator.validate(candidate)
    for artifact_name in ("foo.h5\x00", "foo.h5?x", "foo.h5#x"):
        candidate = json.loads(path.read_text())
        candidate["output"]["artifact_name"] = artifact_name
        with pytest.raises(Exception):
            validator.validate(candidate)
    safe_artifact = json.loads(path.read_text())
    safe_artifact["output"]["artifact_name"] = "artifacts/vegetable-oil.h5"
    validator.validate(safe_artifact)
    for status, passed, required in (("passed", False, True), ("failed", True, True), ("not_run", True, False), ("not_run", False, True)):
        candidate = json.loads(path.read_text())
        candidate["checks"][0].update(
            status=status,
            passed=passed,
            required=required,
            reason="not run" if status == "not_run" else candidate["checks"][0]["reason"],
            message="not run" if status == "not_run" else candidate["checks"][0]["message"],
            evidence="not run" if status == "not_run" else candidate["checks"][0]["evidence"],
        )
        with pytest.raises(Exception):
            validator.validate(candidate)
    valid_not_run = json.loads(path.read_text())
    valid_not_run["checks"][0].update(
        status="not_run",
        passed=False,
        required=False,
        reason="not run",
        message="not run",
        evidence="not run",
    )
    validator.validate(valid_not_run)
    valid_query = json.loads(path.read_text())
    valid_query["source_records"][0]["acquisition_url"] = "https://example.org/synthetic?download=1"
    validator.validate(valid_query)
    valid_ipv6 = json.loads(path.read_text())
    valid_ipv6["source_records"][0]["acquisition_url"] = "https://[2001:db8::1]:443/path"
    validator.validate(valid_ipv6)
    percent_query = json.loads(path.read_text())
    percent_query["source_records"][0]["acquisition_url"] = "https://example.org/synthetic?foo=%20"
    with pytest.raises(Exception):
        validator.validate(percent_query)
    for query in ("host=server", "user=alice", "machine=box", "HOST=server", "HoStNaMe=box", "cLiEnT-SeCrEt=abc"):
        candidate = json.loads(path.read_text())
        candidate["source_records"][0]["acquisition_url"] = f"https://example.org/synthetic?{query}"
        with pytest.raises(Exception):
            validator.validate(candidate)
    alias = json.loads(path.read_text())
    alias["output"]["sha256"] = alias["output"]["hdf5_sha256"]
    with pytest.raises(Exception):
        validator.validate(alias)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org:bad/path",
        "https://example.org:65536/path",
        "https://example.org:/path",
        "https://example.org./path",
        "https://example.org/path\\x",
        "https://bücher.example/path",
        "https://example.org/contact?email=alice@example.org",
        "https://[::::]/path",
        "https://[v6]/path",
    ],
)
def test_receipt_schema_rejects_malformed_acquisition_authority(
    tmp_path: Path, url: str
) -> None:
    _h5_path, output = _output(tmp_path)
    path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(CheckResult("shape", True, evidence="fixture"),),
        optional_checks=(),
        backend_identity="numpy",
        fallbacks=(),
    )
    payload = json.loads(path.read_text())
    payload["source_records"][0]["acquisition_url"] = url
    schema = json.loads(
        (Path(__file__).parents[1] / "release" / "vegetable-oil-rebuild-receipt.schema.json").read_text()
    )
    with pytest.raises(Exception):
        Draft202012Validator(schema).validate(payload)


def test_writer_sanitizes_known_upstream_validation_evidence(tmp_path: Path) -> None:
    h5_path, output = _output(tmp_path)
    receipt_path = tmp_path / "receipt.json"
    write_rebuild_receipt(
        receipt_path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="b" * 64,
        source_records=(_source(),),
        output=output,
        checks=(ValidationCheck("shape", True, evidence="coefficient/intensity"),),
        optional_checks=(),
        backend_identity="numpy",
        fallbacks=(),
    )
    written = json.loads(receipt_path.read_text())
    assert written["checks"][0]["evidence"] == "coefficient and intensity validation"
    with pytest.raises(ValueError):
        write_rebuild_receipt(
            tmp_path / "unsafe.json",
            release_version="0.1.0",
            command_name="build",
            configuration_fingerprint="b" * 64,
            source_records=(_source(),),
            output=output,
            checks=(ValidationCheck("shape", True, evidence="data/file.csv"),),
            optional_checks=(),
            backend_identity="numpy",
            fallbacks=(),
        )


def _bundle_weights():
    from rex3_vegetable_oil_builder.weights import VegetableOilWeights

    ones = np.full((2, 2, 5), 0.2)
    ones[np.arange(2), np.arange(2), :] = 0.0
    domestic = np.full((2, 5), 0.2)
    return VegetableOilWeights(
        bilateral_oilseed=ones.copy(),
        domestic_oilseed=domestic.copy(),
        bilateral_vegetable_oil=ones.copy(),
        domestic_vegetable_oil=domestic.copy(),
    )
