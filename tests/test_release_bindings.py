"""Synthetic tests for public release-map binding contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import h5py
import pytest
import numpy as np

from rex3_vegetable_oil_builder.base_h5 import read_base_h5, write_base_h5
from rex3_vegetable_oil_builder.cli import main
from rex3_vegetable_oil_builder.inversion import InverseMatrices
from rex3_vegetable_oil_builder.errors import AllocationError, OutputValidationError
from rex3_vegetable_oil_builder.release_maps import (
    CANONICAL_RELEASE_MAP_FILENAMES,
    load_release_map_bindings,
    packaged_release_map_dir,
    release_map_bindings_match,
)
from rex3_vegetable_oil_builder.receipt import (
    AllocationBundle,
    CheckResult,
    OutputIdentity,
    finalize_output_identity,
    validate_rebuild_receipt,
    write_rebuild_receipt,
)
from rex3_vegetable_oil_builder.schema import AxisSpec, BaseMatrices
from rex3_vegetable_oil_builder.validation import ValidationCheck, ValidationReport
from rex3_vegetable_oil_builder.weights import VegetableOilWeights, validate_weights


def _release_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "release"


def test_readme_describes_import_allocation_and_fail_closed_coverage() -> None:
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text(
        encoding="utf-8"
    )

    assert "import-allocation" in text
    assert "No uniform or implicit fallback" in text
    assert "hdf5-schur-cupy" in text
    assert "not switch to NumPy" in text


def _country_order(release_dir: Path) -> tuple[str, ...]:
    payload = json.loads((release_dir / "country-concordance.json").read_text(encoding="utf-8"))
    return tuple(entry["rex3_country_name"] for entry in payload["entries"])


def _gap_weights(country_count: int, gap_indices: tuple[int, ...]) -> VegetableOilWeights:
    bilateral = np.full((country_count, country_count, 5), 0.2, dtype=float)
    bilateral[np.arange(country_count), np.arange(country_count), :] = 0.0
    domestic = np.full((country_count, 5), 0.2, dtype=float)
    for index in gap_indices:
        domestic[index, :] = 0.0
        bilateral[index, :, :] = 0.0
        bilateral[:, index, :] = 0.0
    return VegetableOilWeights(
        bilateral_oilseed=bilateral.copy(),
        domestic_oilseed=domestic.copy(),
        bilateral_vegetable_oil=bilateral.copy(),
        domestic_vegetable_oil=domestic.copy(),
    )


def _copy_release_dir(destination: Path) -> Path:
    source = _release_dir()
    destination.mkdir()
    for filename in CANONICAL_RELEASE_MAP_FILENAMES:
        shutil.copyfile(source / filename, destination / filename)
    return destination


def test_release_map_bindings_are_path_free_and_complete() -> None:
    release_dir = _release_dir()
    bindings = load_release_map_bindings(
        release_dir,
        release_version="0.1.0",
        country_order=_country_order(release_dir),
    )

    assert bindings["schema"] == "release-map-bindings-1"
    assert bindings["release_version"] == "0.1.0"
    assert set(bindings["artifacts"]) == set(CANONICAL_RELEASE_MAP_FILENAMES)
    assert bindings["country_order_sha256"]
    assert bindings["country_unavailable_indices"] == [77, 103]
    for filename, artifact in bindings["artifacts"].items():
        assert artifact["sha256"] == hashlib.sha256((release_dir / filename).read_bytes()).hexdigest()
        assert artifact["validation"]["status"] == "passed"
        assert "release_dir" not in json.dumps(bindings)
        assert str(release_dir) not in json.dumps(bindings)


def test_packaged_release_maps_are_available_without_a_source_checkout() -> None:
    source_release_dir = _release_dir()
    expected = load_release_map_bindings(
        source_release_dir,
        release_version="0.1.0",
        country_order=_country_order(source_release_dir),
    )

    with packaged_release_map_dir() as packaged_release_dir:
        assert packaged_release_dir.is_dir()
        for filename in CANONICAL_RELEASE_MAP_FILENAMES:
            assert (packaged_release_dir / filename).read_bytes() == (source_release_dir / filename).read_bytes()
        assert load_release_map_bindings(
            None,
            release_version="0.1.0",
            country_order=_country_order(source_release_dir),
        ) == expected


def test_map_byte_mutation_changes_binding_and_old_binding_does_not_match(tmp_path: Path) -> None:
    source = _release_dir()
    for filename in CANONICAL_RELEASE_MAP_FILENAMES:
        (tmp_path / filename).write_bytes((source / filename).read_bytes())
    order = _country_order(source)
    original = load_release_map_bindings(tmp_path, release_version="0.1.0", country_order=order)

    item_path = tmp_path / "item-map.json"
    item_path.write_bytes(item_path.read_bytes() + b"\n")
    mutated = load_release_map_bindings(tmp_path, release_version="0.1.0", country_order=order)
    assert mutated["artifacts"]["item-map.json"]["sha256"] != original["artifacts"]["item-map.json"]["sha256"]
    assert not release_map_bindings_match(original, mutated)


def test_scope_mutation_is_rejected(tmp_path: Path) -> None:
    source = _release_dir()
    for filename in CANONICAL_RELEASE_MAP_FILENAMES:
        (tmp_path / filename).write_bytes((source / filename).read_bytes())
    scope_path = tmp_path / "vegetable-oil-scope.json"
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    scope["parent_sector_ids"] = list(reversed(scope["parent_sector_ids"]))
    scope_path.write_text(json.dumps(scope, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(AllocationError):
        load_release_map_bindings(tmp_path, release_version="0.1.0", country_order=_country_order(source))


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("root", "scope_status", "alternate scope"),
        ("root", "coverage_policy", "alternate coverage"),
        ("root", "domestic_policy", "alternate domestic policy"),
        ("root", "bilateral_policy", "alternate bilateral policy"),
        ("root", "fallback_policy", "alternate fallback policy"),
        ("source_normalizations.production", "source", "alternate source"),
        ("source_normalizations.production", "conversion", "alternate conversion"),
        ("source_normalizations.faostat_trade", "source", "alternate trade source"),
        ("source_normalizations.faostat_trade", "conversion", "alternate trade conversion"),
        ("map_requirements", "country_concordance", "alternate country requirement"),
        ("map_requirements", "item_map", "alternate item requirement"),
        ("map_requirements", "status", "alternate map status"),
    ],
)
def test_scope_semantic_mutations_are_rejected(
    tmp_path: Path,
    section: str,
    field: str,
    value: str,
) -> None:
    source = _release_dir()
    for filename in CANONICAL_RELEASE_MAP_FILENAMES:
        (tmp_path / filename).write_bytes((source / filename).read_bytes())
    scope_path = tmp_path / "vegetable-oil-scope.json"
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    target = scope
    if section != "root":
        for component in section.split("."):
            target = target[component]
    target[field] = value
    scope_path.write_text(json.dumps(scope, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(AllocationError):
        load_release_map_bindings(tmp_path, release_version="0.1.0", country_order=_country_order(source))


def test_scope_rejects_removed_external_reference_normalization(tmp_path: Path) -> None:
    source = _release_dir()
    for filename in CANONICAL_RELEASE_MAP_FILENAMES:
        (tmp_path / filename).write_bytes((source / filename).read_bytes())
    scope_path = tmp_path / "vegetable-oil-scope.json"
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    scope["source_normalizations"]["un_comtrade"] = {
        "source": "External reference",
        "fields": ["m49", "flow", "HS", "value"],
        "conversion": "Reference metadata only.",
    }
    scope_path.write_text(json.dumps(scope, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(AllocationError):
        load_release_map_bindings(tmp_path, release_version="0.1.0", country_order=_country_order(source))


def test_production_map_reload_rejects_mutated_map_bytes(tmp_path: Path) -> None:
    source = _release_dir()
    for filename in CANONICAL_RELEASE_MAP_FILENAMES:
        (tmp_path / filename).write_bytes((source / filename).read_bytes())
    order = _country_order(source)
    binding = load_release_map_bindings(tmp_path, release_version="0.1.0", country_order=order)
    axes = {
        "sector_country": AxisSpec("sector_country", ("A::sector",)),
        "final_demand": AxisSpec("final_demand", ("A::fd",)),
        "stressor": AxisSpec("stressor", ("impact",)),
        "x_columns": AxisSpec("x_columns", ("Total Output",)),
    }
    arrays = {name: np.ones((1, 1)) for name in ("Z", "Y", "x", "A", "B", "L", "G", "F", "S", "Q")}
    h5_path = tmp_path / "production.h5"
    write_base_h5(h5_path, arrays=arrays, axes=axes, release_version="0.1.0", year=2022, release_map_bindings=binding)
    output = finalize_output_identity(h5_path, backend_identity="numpy", profile="production")
    checks = [
        CheckResult(name=name, passed=True, required=True, message="validated", evidence="validated")
        for name in ("release-map-country", "release-map-item", "release-map-scope", "release-map-country-order")
    ]
    payload = write_rebuild_receipt(
        tmp_path / "receipt.json",
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="a" * 64,
        source_records=(),
        output=output,
        checks=checks,
        optional_checks=[],
        backend_identity="numpy",
        profile="production",
    )
    (tmp_path / "item-map.json").write_bytes((tmp_path / "item-map.json").read_bytes() + b"\n")
    result = validate_rebuild_receipt(h5_path, payload, release_dir=tmp_path)
    assert not result.accepted
    assert any("release maps do not match" in error for error in result.errors)


def test_builder_production_receipt_requires_map_checks(tmp_path: Path) -> None:
    payload = {
        "receipt_schema": "vegetable-oil-rebuild-receipt-1",
        "release_version": "0.1.0",
        "command_name": "build",
        "configuration_fingerprint": "a" * 64,
        "source_records": [],
        "output": {
            "artifact_name": "vegetable-oil.h5",
            "hdf5_sha256": "b" * 64,
            "schema_version": "base-h5-1",
            "release_version": "0.1.0",
            "year": 2022,
            "required_groups": ["Z", "Y", "x", "A", "B", "L", "G", "F", "S", "Q"],
            "shapes": {name: [1, 1] for name in ("Z", "Y", "x", "A", "B", "L", "G", "F", "S", "Q")},
            "total_output_column": "Total Output",
            "axis_lengths": {"sector_country": 1, "final_demand": 1, "stressor": 1, "x_columns": 1},
            "axis_hashes": {name: "c" * 64 for name in ("sector_country", "final_demand", "stressor", "x_columns")},
            "source_fingerprints": {},
            "backend_identity": "numpy",
            "profile": "production",
            "release_map_bindings": load_release_map_bindings(_release_dir(), release_version="0.1.0"),
        },
        "checks": [CheckResult(name="synthetic", passed=True, required=True, message="ok", evidence="ok").to_dict()],
        "optional_checks": [],
        "backend_identity": "numpy",
        "software_identity": "synthetic",
        "fallbacks": [],
    }
    receipt_path = tmp_path / "production-receipt.json"
    receipt_path.write_text(json.dumps(payload), encoding="utf-8")
    from rex3_vegetable_oil_builder.receipt import read_rebuild_receipt

    with pytest.raises(ValueError, match="release-map"):
        read_rebuild_receipt(receipt_path)


def test_production_cli_rejects_an_incomplete_explicit_map_override(tmp_path: Path) -> None:
    config = tmp_path / "production.json"
    config.write_text(json.dumps({"profile": "production", "release_version": "0.1.0"}), encoding="utf-8")
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    assert main(["build", "--config", str(config), "--release-dir", str(release_dir)]) != 0


def test_map_binding_rejects_crafted_country_order_gap_substitution(tmp_path: Path) -> None:
    source = _release_dir()
    for filename in CANONICAL_RELEASE_MAP_FILENAMES:
        (tmp_path / filename).write_bytes((source / filename).read_bytes())
    order = list(_country_order(source))
    order[76] = "Synthetic replacement"
    with pytest.raises(AllocationError, match="country_order"):
        load_release_map_bindings(tmp_path, release_version="0.1.0", country_order=order)


@pytest.mark.parametrize("unavailable", ["Former USSR", "Netherlands Antilles"])
def test_allocation_bundle_rejects_nonzero_unavailable_country_use(unavailable: str) -> None:
    countries = (unavailable, "Mapped country")
    weights = _gap_weights(2, ())
    with pytest.raises(AllocationError, match="unavailable"):
        AllocationBundle(weights, countries)


def test_allocation_bundle_accepts_zero_declared_gaps_in_full_country_order() -> None:
    release_dir = _release_dir()
    countries = _country_order(release_dir)
    bundle = AllocationBundle(_gap_weights(len(countries), (76, 102)), countries)
    assert bundle.countries == countries


@pytest.mark.parametrize("field", ("domestic_oilseed", "domestic_vegetable_oil", "bilateral_oilseed", "bilateral_vegetable_oil"))
@pytest.mark.parametrize("value", (1e-13, -1e-13))
def test_unavailable_country_rejects_any_nonzero_contribution(field: str, value: float) -> None:
    weights = _gap_weights(2, (0,))
    target = getattr(weights, field)
    if field.startswith("domestic"):
        target[0, 0] = value
    else:
        target[0, 1, 0] = value
    with pytest.raises(AllocationError):
        validate_weights(weights, unavailable_country_indices=(0,))


def test_production_cli_uses_packaged_maps_by_default_and_checks_explicit_override(tmp_path: Path, monkeypatch) -> None:
    import rex3_vegetable_oil_builder.cli as cli

    release_dir = _copy_release_dir(tmp_path / "release")
    countries = _country_order(release_dir)
    weights = _gap_weights(len(countries), (76, 102))
    bundle_path = tmp_path / "bundle.json"
    from rex3_vegetable_oil_builder.receipt import write_allocation_bundle

    write_allocation_bundle(bundle_path, weights, countries)
    country_count = len(countries)
    parent_count = 4
    expanded_count = 12
    old_dimension = country_count * parent_count
    axes = {
        "sector_country": AxisSpec(
            "sector_country",
            tuple(f"{country}::sector{parent}" for country in countries for parent in range(parent_count)),
        ),
        "final_demand": AxisSpec("final_demand", tuple(f"{country}::fd" for country in countries)),
        "stressor": AxisSpec("stressor", ("impact",)),
        "x_columns": AxisSpec("x_columns", ("Total Output",)),
    }
    z = np.zeros((old_dimension, old_dimension), dtype=float)
    y = np.ones((old_dimension, country_count), dtype=float)
    for gap_index in (76, 102):
        y[gap_index * parent_count : (gap_index + 1) * parent_count, :] = 0.0
    x = y.sum(axis=1, keepdims=True)
    arrays = {
        "Z": z,
        "Y": y,
        "x": x,
        "A": z.copy(),
        "B": z.copy(),
        "L": np.eye(old_dimension),
        "G": np.eye(old_dimension),
        "F": np.ones((1, old_dimension), dtype=float),
        "S": np.ones((1, old_dimension), dtype=float),
        "Q": np.ones((1, old_dimension), dtype=float),
    }
    base_path = tmp_path / "base.h5"
    source_digest = "a" * 64
    write_base_h5(
        base_path,
        arrays=arrays,
        axes=axes,
        release_version="0.1.0",
        source_fingerprints={"synthetic-base": source_digest},
        year=2022,
    )
    with h5py.File(base_path, "r+") as handle:
        handle.attrs["profile"] = "production"
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "profile": "production",
                "release_version": "0.1.0",
                "year": 2022,
                "backend": "numpy",
                "output_floor": 0.001,
                "tolerance": 1e-7,
                "base_h5": str(base_path),
                "bundle": str(bundle_path),
                "output_dir": str(tmp_path / "out"),
                "layout": {
                    "country_count": country_count,
                    "parent_sector_count": parent_count,
                    "expanded_sector_count": expanded_count,
                        "parent_index": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3],
                    "oilseed_child_start": 0,
                    "vegetable_oil_child_start": 5,
                },
                "final_demand_country": list(range(country_count)),
                "source_identities": [
                    {
                        "source_id": "synthetic-base",
                        "publisher": "Synthetic publisher",
                        "acquisition_url": "https://example.org/synthetic",
                        "expected_format": "hdf5",
                        "attribution": "Synthetic fixture",
                        "reuse_condition": "Use for tests only",
                        "version": "fixture-1",
                        "retrieved_at": "2026-08-25T00:00:00Z",
                        "sha256": source_digest,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    fake_layout = SimpleNamespace(
        country_count=country_count,
        parent_sector_count=parent_count,
        expanded_sector_count=parent_count,
        parent_index=(0, 0, 0, 0),
        oilseed_child_start=0,
        vegetable_oil_child_start=0,
        old_dimension=old_dimension,
        new_dimension=old_dimension,
    )
    fake_report = ValidationReport(
        checks={"synthetic": ValidationCheck(name="synthetic", passed=True, required=True, message="ok", evidence="ok")},
        inversion_backend="numpy",
    )

    seen_unavailable_indices: list[object] = []

    def fake_transform(*, matrices, axes, **kwargs):  # type: ignore[no-untyped-def]
        seen_unavailable_indices.append(kwargs.get("unavailable_country_indices"))
        return SimpleNamespace(
            matrices=BaseMatrices(matrices.arrays),
            axes=axes,
            inverses=InverseMatrices(np.eye(old_dimension), np.eye(old_dimension), backend="numpy"),
            validation=fake_report,
        )

    monkeypatch.setattr(cli, "_layout", lambda _config: fake_layout)
    monkeypatch.setattr(cli, "transform_vegetable_oil", fake_transform)
    monkeypatch.setattr(cli, "validate_transform", lambda *_args, **_kwargs: fake_report)
    monkeypatch.setattr(cli, "PRODUCTION_COUNTRY_COUNT", country_count)
    monkeypatch.setattr(cli, "PRODUCTION_PARENT_SECTOR_COUNT", parent_count)
    monkeypatch.setattr(cli, "PRODUCTION_EXPANDED_SECTOR_COUNT", parent_count)
    monkeypatch.setattr(cli, "PRODUCTION_DIMENSION", old_dimension)
    monkeypatch.setattr(cli, "PRODUCTION_FINAL_DEMAND_COUNT", country_count)
    monkeypatch.setattr(cli, "PRODUCTION_STRESSOR_COUNT", 1)

    assert main(["build", "--config", str(config_path)]) == 0
    assert seen_unavailable_indices == [(76, 102)]
    output_dir = tmp_path / "out"
    assert main(
        [
            "validate",
            "--database",
            str(output_dir / "vegetable-oil.h5"),
            "--receipt",
            str(output_dir / "vegetable-oil-rebuild-receipt.json"),
        ]
    ) == 0
    (release_dir / "item-map.json").write_bytes((release_dir / "item-map.json").read_bytes() + b"\n")
    assert main(
        [
            "validate",
            "--database",
            str(output_dir / "vegetable-oil.h5"),
            "--receipt",
            str(output_dir / "vegetable-oil-rebuild-receipt.json"),
            "--release-dir",
            str(release_dir),
        ]
    ) != 0


def test_receipt_hdf5_binding_mismatch_fails_closed(tmp_path: Path) -> None:
    axes = {
        "sector_country": AxisSpec("sector_country", ("A::sector",)),
        "final_demand": AxisSpec("final_demand", ("A::fd",)),
        "stressor": AxisSpec("stressor", ("impact",)),
        "x_columns": AxisSpec("x_columns", ("Total Output",)),
    }
    arrays = {
        "Z": np.zeros((1, 1)), "Y": np.ones((1, 1)), "x": np.ones((1, 1)),
        "A": np.zeros((1, 1)), "B": np.zeros((1, 1)), "L": np.ones((1, 1)),
        "G": np.ones((1, 1)), "F": np.ones((1, 1)), "S": np.ones((1, 1)), "Q": np.ones((1, 1)),
    }
    h5_path = tmp_path / "output.h5"
    write_base_h5(h5_path, arrays=arrays, axes=axes, release_version="0.1.0", year=2022)
    output = finalize_output_identity(h5_path, backend_identity="numpy", profile="test-fixture")
    release_dir = _release_dir()
    country_map = json.loads((release_dir / "country-concordance.json").read_text(encoding="utf-8"))
    binding = load_release_map_bindings(
        release_dir,
        release_version="0.1.0",
        country_order=[entry["rex3_country_name"] for entry in country_map["entries"]],
    )
    bound_output = OutputIdentity.from_dict({**output.to_dict(), "release_map_bindings": binding})
    receipt_path = tmp_path / "receipt.json"
    payload = write_rebuild_receipt(
        receipt_path,
        release_version="0.1.0",
        command_name="build",
        configuration_fingerprint="a" * 64,
        source_records=(),
        output=bound_output,
        checks=[CheckResult(name="synthetic", passed=True, required=True, message="ok", evidence="ok")],
        optional_checks=[],
        backend_identity="numpy",
        profile="test-fixture",
    )
    result = validate_rebuild_receipt(h5_path, payload)
    assert not result.accepted
    assert any("release map bindings" in error for error in result.errors)


def test_hdf5_root_mirrors_normalized_binding(tmp_path: Path) -> None:
    release_dir = _release_dir()
    binding = load_release_map_bindings(release_dir, release_version="0.1.0")
    axes = {
        "sector_country": AxisSpec("sector_country", ("A::sector",)),
        "final_demand": AxisSpec("final_demand", ("A::fd",)),
        "stressor": AxisSpec("stressor", ("impact",)),
        "x_columns": AxisSpec("x_columns", ("Total Output",)),
    }
    arrays = {name: np.ones((1, 1)) for name in ("Z", "Y", "x", "A", "B", "L", "G", "F", "S", "Q")}
    h5_path = tmp_path / "bound.h5"
    write_base_h5(h5_path, arrays=arrays, axes=axes, release_version="0.1.0", year=2022, release_map_bindings=binding)
    output = finalize_output_identity(h5_path, backend_identity="numpy", profile="test-fixture")
    assert output.release_map_bindings == binding


def test_builder_root_rejects_unknown_metadata_attribute(tmp_path: Path) -> None:
    release_dir = _release_dir()
    binding = load_release_map_bindings(release_dir, release_version="0.1.0")
    axes = {
        "sector_country": AxisSpec("sector_country", ("A::sector",)),
        "final_demand": AxisSpec("final_demand", ("A::fd",)),
        "stressor": AxisSpec("stressor", ("impact",)),
        "x_columns": AxisSpec("x_columns", ("Total Output",)),
    }
    arrays = {name: np.ones((1, 1)) for name in ("Z", "Y", "x", "A", "B", "L", "G", "F", "S", "Q")}
    h5_path = tmp_path / "unknown-root.h5"
    write_base_h5(h5_path, arrays=arrays, axes=axes, release_version="0.1.0", year=2022, release_map_bindings=binding)
    with h5py.File(h5_path, "r+") as handle:
        handle.attrs["unexpected_root_attribute"] = "reject me"
    with pytest.raises(OutputValidationError, match="root|attribute"):
        read_base_h5(h5_path)


def test_builder_root_rejects_malformed_binding_json(tmp_path: Path) -> None:
    axes = {
        "sector_country": AxisSpec("sector_country", ("A::sector",)),
        "final_demand": AxisSpec("final_demand", ("A::fd",)),
        "stressor": AxisSpec("stressor", ("impact",)),
        "x_columns": AxisSpec("x_columns", ("Total Output",)),
    }
    arrays = {name: np.ones((1, 1)) for name in ("Z", "Y", "x", "A", "B", "L", "G", "F", "S", "Q")}
    h5_path = tmp_path / "malformed-root.h5"
    write_base_h5(h5_path, arrays=arrays, axes=axes, release_version="0.1.0", year=2022)
    with h5py.File(h5_path, "r+") as handle:
        handle.attrs["release_map_bindings"] = "{malformed"
    with pytest.raises(OutputValidationError, match="binding|JSON|root"):
        read_base_h5(h5_path)
