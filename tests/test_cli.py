"""Focused public command tests using only synthetic local fixtures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from jsonschema import Draft202012Validator

import rex3_vegetable_oil_builder.cli as cli
from rex3_vegetable_oil_builder.cli import main
from rex3_vegetable_oil_builder.receipt import read_allocation_bundle, write_allocation_bundle
from rex3_vegetable_oil_builder.release_maps import load_release_map_bindings
from rex3_vegetable_oil_builder.weights import VegetableOilWeights
from rex3_vegetable_oil_builder import streamed_inverse


def test_help_returns_zero() -> None:
    assert main(["--help"]) == 0


def test_import_allocation_command_writes_normalized_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trade = tmp_path / "trade.csv"
    production = tmp_path / "production.csv"
    with trade.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "Reporter Country Code",
                "Partner Country Code",
                "Item Code",
                "Element",
                "Year",
                "Unit",
                "Value",
                "Flag",
            ),
        )
        writer.writeheader()
        for reporter, partner in (("1", "2"), ("2", "1")):
            writer.writerow(
                {
                    "Reporter Country Code": reporter,
                    "Partner Country Code": partner,
                    "Item Code": "257",
                    "Element": "Export Quantity",
                    "Year": "2022",
                    "Unit": "t",
                    "Value": "10",
                    "Flag": "A",
                }
            )
    with production.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "Area Code",
                "Item Code",
                "Element",
                "Year",
                "Unit",
                "Value",
                "Flag",
            ),
        )
        writer.writeheader()
        for area in ("1", "2"):
            writer.writerow(
                {
                    "Area Code": area,
                    "Item Code": "254",
                    "Element": "Production",
                    "Year": "2022",
                    "Unit": "t",
                    "Value": "4",
                    "Flag": "A",
                }
            )

    country_entries = [
        {
            "rex3_country_name": "A",
            "faostat_area_code": 1,
            "resolution_status": "mapped",
        },
        {
            "rex3_country_name": "B",
            "faostat_area_code": 2,
            "resolution_status": "mapped",
        },
    ]
    item_entries = [
        {
            "source_namespace": "faostat-production",
            "source_item_id": "254",
            "source_code_system": "FAOSTAT item code",
            "parent_sector": "cultivation-oil-seeds",
            "parent_sector_label": "test",
            "oil_type": "palm",
            "allocation_factor": 1.0,
            "status": "included",
        },
        {
            "source_namespace": "faostat-trade",
            "source_item_id": "257",
            "source_code_system": "FAOSTAT item code",
            "parent_sector": "processing-vegetable-oils-fats",
            "parent_sector_label": "test",
            "oil_type": "palm",
            "allocation_factor": 1.0,
            "status": "included",
        },
    ]
    binding = load_release_map_bindings(
        Path(__file__).parents[1] / "release", release_version="0.1.0"
    )
    monkeypatch.setattr(
        cli,
        "_load_import_release_maps",
        lambda *args, **kwargs: (country_entries, item_entries, binding),
        raising=False,
    )
    monkeypatch.setattr(
        cli,
        "read_allocation_source_rows",
        lambda *_: pytest.fail("the CLI must not materialize an official bulk CSV"),
        raising=False,
    )

    output_dir = tmp_path / "out"
    code = main(
        [
            "import-allocation",
            "--trade-source",
            str(trade),
            "--production-source",
            str(production),
            "--countries",
            "A,B",
            "--output-dir",
            str(output_dir),
        ]
    )

    assert code == 0
    assert (output_dir / "trade-allocation.csv").is_file()
    assert (output_dir / "production-allocation.csv").is_file()
    assert (output_dir / "allocation-import-receipt.json").is_file()

    all_countries_output = tmp_path / "out-all-countries"
    assert main(
        [
            "import-allocation",
            "--trade-source",
            str(trade),
            "--production-source",
            str(production),
            "--output-dir",
            str(all_countries_output),
        ]
    ) == 0
    receipt = json.loads(
        (all_countries_output / "allocation-import-receipt.json").read_text(
            encoding="utf-8"
        )
    )
    assert receipt["selection"]["countries"] == ["A", "B"]


def test_prepare_weights_and_fixture_build_emit_portable_outputs(tmp_path: Path) -> None:
    trade = tmp_path / "trade.csv"
    production = tmp_path / "production.csv"
    countries = ("A", "B")
    with trade.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("exporter", "importer", "parent_sector", "oil_type", "value"))
        writer.writeheader()
        for exporter, importer in (("A", "B"), ("B", "A")):
            for parent in ("cultivation-oil-seeds", "processing-vegetable-oils-fats"):
                for index, oil in enumerate(("palm", "soybean", "sunflower", "rapeseed", "other"), start=1):
                    writer.writerow({"exporter": exporter, "importer": importer, "parent_sector": parent, "oil_type": oil, "value": str(index)})
    with production.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("country", "parent_sector", "oil_type", "value"))
        writer.writeheader()
        for country in countries:
            for parent in ("cultivation-oil-seeds", "processing-vegetable-oils-fats"):
                for index, oil in enumerate(("palm", "soybean", "sunflower", "rapeseed", "other"), start=1):
                    writer.writerow({"country": country, "parent_sector": parent, "oil_type": oil, "value": str(index)})
    bundle = tmp_path / "weights.json"
    assert main(["prepare-weights", "--trade", str(trade), "--production", str(production), "--countries", "A,B", "--output", str(bundle)]) == 0
    assert bundle.exists()

    base = tmp_path / "base.h5"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"profile": "test-fixture", "base_h5": str(base), "bundle": str(bundle), "output_dir": str(tmp_path / "out"), "backend": "numpy", "year": 2022, "release_version": "0.1.0", "output_floor": 0.001, "tolerance": 1e-7, "source_identities": [], "layout": {"country_count": 2, "parent_sector_count": 4, "expanded_sector_count": 12, "parent_index": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3], "oilseed_child_start": 0, "vegetable_oil_child_start": 5}, "final_demand_country": [0, 1]}))
    # The fixture build path creates a transform-consistent base when the
    # explicit test-fixture profile is selected.
    assert main(["build", "--config", str(config)]) == 0
    output_dir = tmp_path / "out"
    assert {path.name for path in output_dir.iterdir()} == {"vegetable-oil.h5", "vegetable-oil-rebuild-receipt.json", "axis-manifest.json", "source-manifest.json", "validation-report.json"}
    assert main(["validate", "--database", str(output_dir / "vegetable-oil.h5"), "--receipt", str(output_dir / "vegetable-oil-rebuild-receipt.json")]) == 0
    receipt_text = (output_dir / "vegetable-oil-rebuild-receipt.json").read_text()
    assert str(tmp_path) not in receipt_text
    receipt_payload = json.loads(receipt_text)
    assert set(receipt_payload) == {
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
    assert "profile" not in receipt_payload
    assert receipt_payload["output"]["profile"] == "test-fixture"
    assert receipt_payload["optional_checks"] == []
    assert receipt_payload["fallbacks"] == []
    receipt_sources = json.dumps(receipt_payload["source_records"]).lower()
    assert "usda-psd" not in receipt_sources
    assert "un-comtrade" not in receipt_sources
    with h5py.File(output_dir / "vegetable-oil.h5", "r") as handle:
        assert handle.attrs["profile"] == "test-fixture"
    schema = json.loads((Path(__file__).parents[1] / "release" / "vegetable-oil-rebuild-receipt.schema.json").read_text())
    Draft202012Validator(schema).validate(receipt_payload)

    changed_config = json.loads(config.read_text())
    changed_config["tolerance"] = 1e-3
    changed_config["output_dir"] = str(tmp_path / "out-tolerance")
    config.write_text(json.dumps(changed_config))
    assert main(["build", "--config", str(config)]) == 0
    changed_receipt = json.loads((tmp_path / "out-tolerance" / "vegetable-oil-rebuild-receipt.json").read_text())
    assert any(check["tolerance"] == 1e-3 for check in changed_receipt["checks"])

    altered_bundle = tmp_path / "weights-altered.json"
    original_bundle = read_allocation_bundle(bundle)
    write_allocation_bundle(altered_bundle, original_bundle.weights, original_bundle.countries, metadata={"format": "alternate"})
    altered_config = json.loads(config.read_text())
    altered_config["bundle"] = str(altered_bundle)
    altered_config["output_dir"] = str(tmp_path / "out-bundle-altered")
    config.write_text(json.dumps(altered_config))
    assert main(["build", "--config", str(config)]) == 0
    altered_receipt = json.loads((tmp_path / "out-bundle-altered" / "vegetable-oil-rebuild-receipt.json").read_text())
    assert altered_receipt["configuration_fingerprint"] != changed_receipt["configuration_fingerprint"]


def test_fixture_build_and_validate_use_disk_backed_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The public commands must exercise the disk-backed route end to end."""

    monkeypatch.setattr(
        streamed_inverse,
        "_cupy_leaf_inverse",
        lambda system: np.linalg.inv(system),
    )
    bundle = tmp_path / "weights.json"
    unit = np.full((2, 5), 0.2, dtype=np.float64)
    bilateral = np.zeros((2, 2, 5), dtype=np.float64)
    bilateral[0, 1] = 0.2
    bilateral[1, 0] = 0.2
    write_allocation_bundle(
        bundle,
        VegetableOilWeights(
            bilateral_oilseed=bilateral,
            domestic_oilseed=unit,
            bilateral_vegetable_oil=bilateral,
            domestic_vegetable_oil=unit,
        ),
        ("A", "B"),
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    output_dir = tmp_path / "out"
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "profile": "test-fixture",
                "base_h5": str(tmp_path / "base.h5"),
                "bundle": str(bundle),
                "output_dir": str(output_dir),
                "backend": "hdf5-schur-cupy",
                "year": 2022,
                "release_version": "0.1.0",
                "output_floor": 0.001,
                "tolerance": 1e-7,
                "source_identities": [],
                "layout": {
                    "country_count": 2,
                    "parent_sector_count": 4,
                    "expanded_sector_count": 12,
                    "parent_index": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3],
                    "oilseed_child_start": 0,
                    "vegetable_oil_child_start": 5,
                },
                "final_demand_country": [0, 1],
                "staged_hdf5": {
                    "scratch_directory": str(scratch),
                    "rows_per_block": 2,
                    "tile_dimension": 2,
                    "leaf_dimension": 64,
                    "inverse_residual_sample_count": 4,
                },
            }
        ),
        encoding="utf-8",
    )

    assert main(["build", "--config", str(config)]) == 0
    receipt = json.loads((output_dir / "vegetable-oil-rebuild-receipt.json").read_text())
    assert receipt["backend_identity"] == "hdf5-schur-cupy"
    assert any(check["name"] == "streamed-output-floor" for check in receipt["checks"])
    assert main(
        [
            "validate",
            "--database",
            str(output_dir / "vegetable-oil.h5"),
            "--receipt",
            str(output_dir / "vegetable-oil-rebuild-receipt.json"),
        ]
    ) == 0


def test_fixture_build_rejects_reversed_bundle_country_order(tmp_path: Path) -> None:
    trade = tmp_path / "trade.csv"
    production = tmp_path / "production.csv"
    rows_trade = []
    rows_production = []
    oils = ("palm", "soybean", "sunflower", "rapeseed", "other")
    for exporter, importer in (("A", "B"), ("B", "A")):
        for parent in ("cultivation-oil-seeds", "processing-vegetable-oils-fats"):
            for index, oil in enumerate(oils, start=1):
                rows_trade.append({"exporter": exporter, "importer": importer, "parent_sector": parent, "oil_type": oil, "value": str(index)})
    for country in ("A", "B"):
        for parent in ("cultivation-oil-seeds", "processing-vegetable-oils-fats"):
            for index, oil in enumerate(oils, start=1):
                rows_production.append({"country": country, "parent_sector": parent, "oil_type": oil, "value": str(index)})
    with trade.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows_trade[0].keys())
        writer.writeheader(); writer.writerows(rows_trade)
    with production.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows_production[0].keys())
        writer.writeheader(); writer.writerows(rows_production)
    bundle = tmp_path / "weights.json"
    assert main(["prepare-weights", "--trade", str(trade), "--production", str(production), "--countries", "A,B", "--output", str(bundle)]) == 0
    original = read_allocation_bundle(bundle)
    reversed_bundle = tmp_path / "reversed.json"
    write_allocation_bundle(reversed_bundle, original.weights, ("B", "A"))
    config = tmp_path / "config.json"
    config_payload = {
        "profile": "test-fixture",
        "base_h5": str(tmp_path / "base.h5"),
        "bundle": str(bundle),
        "output_dir": str(tmp_path / "out"),
        "backend": "numpy",
        "year": 2022,
        "release_version": "0.1.0",
        "output_floor": 0.001,
        "tolerance": 1e-7,
        "source_identities": [],
        "layout": {"country_count": 2, "parent_sector_count": 4, "expanded_sector_count": 12, "parent_index": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3], "oilseed_child_start": 0, "vegetable_oil_child_start": 5},
        "final_demand_country": [0, 1],
    }
    config.write_text(json.dumps(config_payload))
    assert main(["build", "--config", str(config)]) == 0
    config_payload["bundle"] = str(reversed_bundle)
    config_payload["output_dir"] = str(tmp_path / "out-reversed")
    config.write_text(json.dumps(config_payload))
    # The existing fixture base axis is A,B while the selected bundle is B,A.
    assert main(["build", "--config", str(config)]) != 0


def test_fixture_build_binds_base_year_and_release_identity(tmp_path: Path) -> None:
    trade = tmp_path / "trade.csv"
    production = tmp_path / "production.csv"
    oils = ("palm", "soybean", "sunflower", "rapeseed", "other")
    with trade.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("exporter", "importer", "parent_sector", "oil_type", "value"))
        writer.writeheader()
        for exporter, importer in (("A", "B"), ("B", "A")):
            for parent in ("cultivation-oil-seeds", "processing-vegetable-oils-fats"):
                for index, oil in enumerate(oils, start=1):
                    writer.writerow({"exporter": exporter, "importer": importer, "parent_sector": parent, "oil_type": oil, "value": str(index)})
    with production.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("country", "parent_sector", "oil_type", "value"))
        writer.writeheader()
        for country in ("A", "B"):
            for parent in ("cultivation-oil-seeds", "processing-vegetable-oils-fats"):
                for index, oil in enumerate(oils, start=1):
                    writer.writerow({"country": country, "parent_sector": parent, "oil_type": oil, "value": str(index)})
    bundle = tmp_path / "weights.json"
    assert main(["prepare-weights", "--trade", str(trade), "--production", str(production), "--countries", "A,B", "--output", str(bundle)]) == 0
    config = tmp_path / "config.json"
    payload = {
        "profile": "test-fixture",
        "base_h5": str(tmp_path / "base.h5"),
        "bundle": str(bundle),
        "output_dir": str(tmp_path / "out"),
        "backend": "numpy",
        "year": 2022,
        "release_version": "0.1.0",
        "output_floor": 0.001,
        "tolerance": 1e-7,
        "source_identities": [],
        "layout": {"country_count": 2, "parent_sector_count": 4, "expanded_sector_count": 12, "parent_index": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3], "oilseed_child_start": 0, "vegetable_oil_child_start": 5},
        "final_demand_country": [0, 1],
    }
    config.write_text(json.dumps(payload))
    assert main(["build", "--config", str(config)]) == 0
    first_receipt = json.loads((tmp_path / "out" / "vegetable-oil-rebuild-receipt.json").read_text())
    with h5py.File(tmp_path / "base.h5", "r+") as handle:
        handle.attrs["release_version"] = "0.1.1"
    payload["output_dir"] = str(tmp_path / "out-release")
    config.write_text(json.dumps(payload))
    assert main(["build", "--config", str(config)]) == 0
    second_receipt = json.loads((tmp_path / "out-release" / "vegetable-oil-rebuild-receipt.json").read_text())
    assert second_receipt["configuration_fingerprint"] != first_receipt["configuration_fingerprint"]
    with h5py.File(tmp_path / "base.h5", "r+") as handle:
        handle.attrs["year"] = 2021
    payload["output_dir"] = str(tmp_path / "out-year")
    config.write_text(json.dumps(payload))
    assert main(["build", "--config", str(config)]) != 0
    with h5py.File(tmp_path / "base.h5", "r+") as handle:
        handle.attrs["year"] = 2022
        handle.attrs["profile"] = "production"
    payload["output_dir"] = str(tmp_path / "out-profile")
    config.write_text(json.dumps(payload))
    assert main(["build", "--config", str(config)]) != 0


def test_production_profile_requires_published_dimensions(tmp_path: Path) -> None:
    config = tmp_path / "production.json"
    config.write_text(json.dumps({
        "profile": "production",
        "base_h5": str(tmp_path / "base.h5"),
        "bundle": str(tmp_path / "weights.json"),
        "output_dir": str(tmp_path / "out"),
        "backend": "numpy",
        "year": 2022,
        "release_version": "0.1.0",
        "output_floor": 0.001,
        "tolerance": 1e-7,
        "source_identities": [],
        "layout": {"country_count": 189, "parent_sector_count": 4, "expanded_sector_count": 12, "parent_index": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3], "oilseed_child_start": 0, "vegetable_oil_child_start": 5},
        "final_demand_country": list(range(189)),
    }))
    assert main(["build", "--config", str(config)]) != 0


def test_build_rejects_unknown_and_alias_config_fields(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"profile": "test-fixture", "unsafe_path": str(tmp_path / "secret.csv")}))
    assert main(["build", "--config", str(config)]) != 0
    config.write_text(json.dumps({"profile": "test-fixture", "expansion_layout": {}}))
    assert main(["build", "--config", str(config)]) != 0


def test_build_rejects_unsupported_external_source_feature_fields(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    for field in ("usda_psd_fallback", "comtrade_comparator", "comparison"):
        config.write_text(json.dumps({"profile": "test-fixture", field: True}))
        assert main(["build", "--config", str(config)]) != 0


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_build_rejects_external_reference_source_identity(tmp_path: Path, source_id: str, capsys: pytest.CaptureFixture[str]) -> None:
    config = {
        "profile": "test-fixture",
        "year": 2022,
        "backend": "numpy",
        "output_floor": 0.001,
        "tolerance": 1e-7,
        "layout": {
            "country_count": 2,
            "parent_sector_count": 4,
            "expanded_sector_count": 12,
            "parent_index": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3],
            "oilseed_child_start": 0,
            "vegetable_oil_child_start": 5,
        },
        "final_demand_country": [0, 1],
        "base_h5": "base.h5",
        "bundle": "weights.json",
        "output_dir": "out",
        "source_identities": [{
            "source_id": source_id,
            "publisher": "External publisher",
            "acquisition_url": "https://example.org/source",
            "expected_format": "csv",
            "attribution": "External source record",
            "reuse_condition": "Check current terms",
            "version": "2022-release",
            "retrieved_at": "2026-08-25T00:00:00Z",
            "sha256": "a" * 64,
        }],
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert main(["build", "--config", str(config_path)]) != 0
    assert "runtime source" in capsys.readouterr().err


def test_build_rejects_noninteger_final_demand_country_values(tmp_path: Path) -> None:
    base = {
        "profile": "test-fixture",
        "base_h5": str(tmp_path / "base.h5"),
        "bundle": str(tmp_path / "weights.json"),
        "output_dir": str(tmp_path / "out"),
        "backend": "numpy",
        "year": 2022,
        "output_floor": 0.001,
        "tolerance": 1e-7,
        "source_identities": [],
        "layout": {"country_count": 2, "parent_sector_count": 4, "expanded_sector_count": 12, "parent_index": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3], "oilseed_child_start": 0, "vegetable_oil_child_start": 5},
    }
    config = tmp_path / "config.json"
    for value in ([0.5], ["1"], [True]):
        payload = dict(base, final_demand_country=value)
        config.write_text(json.dumps(payload))
        assert main(["build", "--config", str(config)]) != 0
