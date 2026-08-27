"""Synthetic raw-to-base tests for the public build-base boundary."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.io import savemat
from jsonschema import Draft202012Validator

from rex3_vegetable_oil_builder.base_build import (
    _semantic_fingerprint,
    build_base_from_config,
    read_base_build_receipt,
    validate_base_build_receipt,
    validate_base_build_receipt_payload,
)
from rex3_vegetable_oil_builder.allocation_records import prepare_weights
from rex3_vegetable_oil_builder.cli import main
from rex3_vegetable_oil_builder.errors import RawInputError
from rex3_vegetable_oil_builder.inversion import numpy_inverse_provider
from rex3_vegetable_oil_builder.raw_input import LabelDeclaration, RawMatrixDeclaration, load_labels, load_raw_input
from rex3_vegetable_oil_builder.receipt import write_allocation_bundle
from rex3_vegetable_oil_builder.release_maps import country_order_sha256
from rex3_vegetable_oil_builder.source_register import SourceFile, SourceRegister, sha256_file


def _write_npz(path: Path, name: str, values: np.ndarray) -> str:
    np.savez(path, **{name: values})
    return sha256_file(path)


def _synthetic_release_map_bindings(country_order_digest: str) -> dict[str, object]:
    artifacts = {}
    validators = {
        "country-concordance.json": "validate_country_concordance",
        "item-map.json": "validate_item_map",
        "vegetable-oil-scope.json": "validate_vegetable_oil_scope",
    }
    for filename, validator in validators.items():
        artifacts[filename] = {
            "sha256": "a" * 64,
            "version": "0.1.0",
            "status": "synthetic",
            "coverage": "synthetic",
            "validation": {"status": "passed", "validator": validator},
        }
    return {
        "schema": "release-map-bindings-1",
        "release_version": "0.1.0",
        "country_order_sha256": country_order_digest,
        "country_unavailable_indices": [77, 103],
        "artifacts": artifacts,
        "validation": {"status": "passed", "evidence": "synthetic"},
    }


def _config(tmp_path: Path, *, alias: bool = False, transpose: bool = False) -> tuple[Path, dict[str, object]]:
    n = 2
    z = np.array([[0.1, 0.2], [0.05, 0.1]], dtype=np.float64)
    y = np.array([[1.0, 0.4], [0.3, 0.8]], dtype=np.float64)
    q = np.array([[0.5, 0.25]], dtype=np.float64)
    ghg = np.array([[2.0, 3.0]], dtype=np.float64)
    t_path = tmp_path / "T.npz"
    y_path = tmp_path / "Y.npz"
    q_path = tmp_path / "Q.npz"
    ghg_path = tmp_path / "GHG.npz"
    t_value = z.T if transpose else z
    t_sha = _write_npz(t_path, "T_REX3" if alias else "T", t_value)
    y_sha = _write_npz(y_path, "Y_REX3" if alias else "Y", y_path_value := (y.T if transpose else y))
    q_sha = _write_npz(q_path, "Q_REX3" if alias else "Q", q.T if transpose else q)
    ghg_sha = _write_npz(ghg_path, "timeline", ghg)
    config = {
        "public_build_identity": "synthetic-base-2022",
        "release_version": "0.1.0",
        "year": 2022,
        "profile": "test-fixture",
        "backend": "numpy",
        "tolerance": 1e-7,
        "dimensions": {"sector_country": n, "final_demand": 2, "stressor": 1},
        "sources": [
            {"source_id": "rex3-t", "path": str(t_path), "sha256": t_sha},
            {"source_id": "rex3-y", "path": str(y_path), "sha256": y_sha},
            {"source_id": "rex3-q", "path": str(q_path), "sha256": q_sha},
            {"source_id": "ghg-2022", "path": str(ghg_path), "sha256": ghg_sha},
        ],
        "matrices": {
            "Z": {"source_id": "rex3-t", "variable": "T_REX3" if alias else "T", "shape": list(t_value.shape), "dtype": "float64", "orientation": "transpose" if transpose else "as_is"},
            "Y": {"source_id": "rex3-y", "variable": "Y_REX3" if alias else "Y", "shape": list(y_path_value.shape), "dtype": "float64", "orientation": "transpose" if transpose else "as_is"},
            "Q": {"source_id": "rex3-q", "variable": "Q_REX3" if alias else "Q", "shape": list((q.T if transpose else q).shape), "dtype": "float64", "orientation": "transpose" if transpose else "as_is"},
        },
        "labels": {
            "sector_country": [["A", "s0"], ["B", "s0"]],
            "final_demand": [["A", "fd"], ["B", "fd"]],
            "stressor": ["base-impact"],
        },
        "ghg_extension": {
            "source": {"source_id": "ghg-2022", "variable": "timeline", "shape": list(ghg.shape), "dtype": "float64"},
            "orientation": "as_is",
            "value_kind": "intensity",
            "labels": ["ghg-2022"],
            "year": 2022,
        },
    }
    path = tmp_path / "raw-config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path, config


def test_build_base_writes_all_ten_arrays_and_portable_receipt(tmp_path: Path) -> None:
    config_path, _ = _config(tmp_path, alias=True, transpose=True)
    output = tmp_path / "base.h5"
    receipt = tmp_path / "base-receipt.json"
    result = build_base_from_config(config_path, output, receipt)
    assert result.h5_path == output
    assert validate_base_build_receipt(output, receipt)
    payload = read_base_build_receipt(receipt)
    assert payload["year"] == 2022
    assert payload["output"]["shapes"]["Q"] == [2, 2]
    assert {item["source_variable"] for item in payload["matrix_declarations"].values()} == {"T_REX3", "Y_REX3", "Q_REX3"}
    assert set(result.matrices.arrays) == {"Z", "Y", "x", "A", "B", "L", "G", "F", "S", "Q"}
    assert str(tmp_path) not in receipt.read_text(encoding="utf-8")
    schema = json.loads((Path(__file__).parents[1] / "release" / "rex3-base-build-receipt.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(payload)
    with h5py.File(output, "r") as handle:
        assert set(handle["mrio_data"]) == {"Z", "Y", "x", "A", "B", "L", "G", "F", "S", "Q"}
        assert str(tmp_path) not in json.dumps({key: str(value) for key, value in handle.attrs.items()})


def test_build_base_uses_asymmetric_ghosh_convention(tmp_path: Path) -> None:
    config_path, config = _config(tmp_path)
    output = tmp_path / "base.h5"
    receipt = tmp_path / "base-receipt.json"
    result = build_base_from_config(config_path, output, receipt)
    z = result.matrices.arrays["Z"]
    x = result.matrices.arrays["x"][:, 0]
    b = z / x.reshape(-1, 1)
    expected = numpy_inverse_provider(result.matrices.arrays["A"], b).ghosh
    np.testing.assert_allclose(result.matrices.arrays["B"], b)
    np.testing.assert_allclose(result.matrices.arrays["G"], expected)
    assert not np.allclose(expected, np.linalg.inv(np.eye(2) - b.T))


def test_build_base_preserves_negative_output_and_excludes_it_from_normalization(
    tmp_path: Path,
) -> None:
    """A signed source output stays intact while its coefficients remain zero."""

    config_path, config = _config(tmp_path)
    z = np.array([[0.0, 0.2], [0.1, 0.0]], dtype=np.float64)
    y = np.array([[-0.5, 0.0], [0.5, 0.5]], dtype=np.float64)
    np.savez(tmp_path / "T.npz", T=z)
    np.savez(tmp_path / "Y.npz", Y=y)
    config["sources"][0]["sha256"] = sha256_file(tmp_path / "T.npz")
    config["sources"][1]["sha256"] = sha256_file(tmp_path / "Y.npz")
    config_path.write_text(json.dumps(config), encoding="utf-8")

    result = build_base_from_config(
        config_path,
        tmp_path / "base.h5",
        tmp_path / "base-receipt.json",
    )

    matrices = result.matrices.arrays
    np.testing.assert_allclose(matrices["x"][:, 0], [-0.3, 1.1])
    np.testing.assert_allclose(matrices["A"][:, 0], [0.0, 0.0])
    np.testing.assert_allclose(matrices["B"][0, :], [0.0, 0.0])
    np.testing.assert_allclose(matrices["S"][:, 0], [0.0, 0.0])
    np.testing.assert_allclose(matrices["A"][:, 1], [0.2 / 1.1, 0.0])
    np.testing.assert_allclose(matrices["B"][1, :], [0.1 / 1.1, 0.0])
    assert validate_base_build_receipt(tmp_path / "base.h5", tmp_path / "base-receipt.json")


def test_build_base_excludes_subthreshold_positive_output_from_normalization(
    tmp_path: Path,
) -> None:
    """Near-zero source output stays intact and cannot create unstable coefficients."""

    config_path, config = _config(tmp_path)
    z = np.array([[0.0, 0.2], [0.1, 0.0]], dtype=np.float64)
    y = np.array([[-0.1995, 0.0], [0.5, 0.5]], dtype=np.float64)
    np.savez(tmp_path / "T.npz", T=z)
    np.savez(tmp_path / "Y.npz", Y=y)
    config["sources"][0]["sha256"] = sha256_file(tmp_path / "T.npz")
    config["sources"][1]["sha256"] = sha256_file(tmp_path / "Y.npz")
    config_path.write_text(json.dumps(config), encoding="utf-8")

    result = build_base_from_config(
        config_path,
        tmp_path / "base.h5",
        tmp_path / "base-receipt.json",
    )

    matrices = result.matrices.arrays
    np.testing.assert_allclose(matrices["x"][:, 0], [0.0005, 1.1])
    np.testing.assert_allclose(matrices["A"][:, 0], [0.0, 0.0])
    np.testing.assert_allclose(matrices["B"][0, :], [0.0, 0.0])
    np.testing.assert_allclose(matrices["S"][:, 0], [0.0, 0.0])
    np.testing.assert_allclose(matrices["A"][:, 1], [0.2 / 1.1, 0.0])
    np.testing.assert_allclose(matrices["B"][1, :], [0.1 / 1.1, 0.0])


def test_cli_build_base_does_not_change_build_boundary(tmp_path: Path) -> None:
    config_path, _ = _config(tmp_path)
    output = tmp_path / "base.h5"
    receipt = tmp_path / "base-receipt.json"
    assert main(["build-base", "--config", str(config_path), "--output", str(output), "--receipt", str(receipt)]) == 0
    assert output.exists() and receipt.exists()


def test_base_build_receipt_rejects_changed_output_digest(tmp_path: Path) -> None:
    config_path, _ = _config(tmp_path)
    output = tmp_path / "base.h5"
    receipt = tmp_path / "base-receipt.json"
    build_base_from_config(config_path, output, receipt)
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    payload["output"]["hdf5_sha256"] = "0" * 64
    assert not validate_base_build_receipt(output, payload)


@pytest.mark.parametrize(
    ("section", "mutation"),
    [
        ("ghg_extension", lambda value: value["labels"].__setitem__(0, "changed-ghg")),
        ("matrix_declarations", lambda value: value["Z"].__setitem__("source_variable", "T_REX3")),
    ],
)
def test_base_build_receipt_semantics_are_bound_to_hdf5(
    tmp_path: Path,
    section: str,
    mutation,
) -> None:
    config_path, _ = _config(tmp_path)
    output = tmp_path / "base.h5"
    receipt = tmp_path / "base-receipt.json"
    build_base_from_config(config_path, output, receipt)
    payload = read_base_build_receipt(receipt)
    mutation(payload[section])
    assert not validate_base_build_receipt(output, payload)


def test_production_build_rejects_mismatched_country_order_before_output_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rex3_vegetable_oil_builder.base_build as base_build

    monkeypatch.setattr(base_build, "PRODUCTION_COUNTRY_COUNT", 2)
    monkeypatch.setattr(base_build, "PRODUCTION_PARENT_SECTOR_COUNT", 1)
    monkeypatch.setattr(base_build, "PRODUCTION_BASE_DIMENSION", 2)
    monkeypatch.setattr(base_build, "PRODUCTION_FINAL_DEMAND_COUNT", 2)
    monkeypatch.setattr(base_build, "PRODUCTION_STRESSOR_COUNT", 2)
    config_path, config = _config(tmp_path)
    config["profile"] = "production"
    config["labels"]["sector_country"] = [["A", "s0"], ["B", "s0"]]
    config["release_map_bindings"] = _synthetic_release_map_bindings("f" * 64)
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "production-base.h5"
    receipt = tmp_path / "production-receipt.json"
    with pytest.raises(ValueError, match="country order|country-order|release map"):
        build_base_from_config(config_path, output, receipt)
    assert not output.exists()


def test_production_build_loads_packaged_maps_when_config_omits_bindings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rex3_vegetable_oil_builder.base_build as base_build
    import rex3_vegetable_oil_builder.release_maps as release_maps

    monkeypatch.setattr(base_build, "PRODUCTION_COUNTRY_COUNT", 2)
    monkeypatch.setattr(base_build, "PRODUCTION_PARENT_SECTOR_COUNT", 1)
    monkeypatch.setattr(base_build, "PRODUCTION_BASE_DIMENSION", 2)
    monkeypatch.setattr(base_build, "PRODUCTION_FINAL_DEMAND_COUNT", 2)
    monkeypatch.setattr(base_build, "PRODUCTION_STRESSOR_COUNT", 2)
    config_path, config = _config(tmp_path)
    config["profile"] = "production"
    config["labels"]["sector_country"] = [["A", "s0"], ["B", "s0"]]
    expected_bindings = _synthetic_release_map_bindings(country_order_sha256(["A", "B"]))

    def packaged_bindings(
        release_dir,
        *,
        release_version: str,
        country_order: tuple[str, ...],
    ) -> dict[str, object]:
        assert release_dir is None
        assert release_version == "0.1.0"
        assert country_order == ("A", "B")
        return expected_bindings

    monkeypatch.setattr(release_maps, "load_release_map_bindings", packaged_bindings)
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "production-base.h5"
    receipt = tmp_path / "production-receipt.json"

    build_base_from_config(config_path, output, receipt)

    assert validate_base_build_receipt(output, receipt)


def test_independent_receipt_validation_binds_hdf5_map_to_country_axis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rex3_vegetable_oil_builder.base_build as base_build

    monkeypatch.setattr(base_build, "PRODUCTION_COUNTRY_COUNT", 2)
    monkeypatch.setattr(base_build, "PRODUCTION_PARENT_SECTOR_COUNT", 1)
    monkeypatch.setattr(base_build, "PRODUCTION_BASE_DIMENSION", 2)
    monkeypatch.setattr(base_build, "PRODUCTION_FINAL_DEMAND_COUNT", 2)
    monkeypatch.setattr(base_build, "PRODUCTION_STRESSOR_COUNT", 2)
    config_path, config = _config(tmp_path)
    config["profile"] = "production"
    config["labels"]["sector_country"] = [["A", "s0"], ["B", "s0"]]
    config["release_map_bindings"] = _synthetic_release_map_bindings(country_order_sha256(["A", "B"]))
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "production-base.h5"
    receipt = tmp_path / "production-receipt.json"
    build_base_from_config(config_path, output, receipt)
    payload = read_base_build_receipt(receipt)
    mismatched = _synthetic_release_map_bindings(country_order_sha256(["B", "A"]))
    with h5py.File(output, "r+") as handle:
        handle.attrs["release_map_bindings"] = json.dumps(mismatched, sort_keys=True)
    payload["output"]["release_map_bindings"] = mismatched
    payload["output"]["hdf5_sha256"] = sha256_file(output)
    assert not validate_base_build_receipt(output, payload)


def test_independent_receipt_validation_rejects_later_invalid_production_axis_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rex3_vegetable_oil_builder.base_build as base_build
    from rex3_vegetable_oil_builder.schema import AxisSpec

    monkeypatch.setattr(base_build, "PRODUCTION_COUNTRY_COUNT", 2)
    monkeypatch.setattr(base_build, "PRODUCTION_PARENT_SECTOR_COUNT", 1)
    monkeypatch.setattr(base_build, "PRODUCTION_BASE_DIMENSION", 2)
    monkeypatch.setattr(base_build, "PRODUCTION_FINAL_DEMAND_COUNT", 2)
    monkeypatch.setattr(base_build, "PRODUCTION_STRESSOR_COUNT", 2)
    config_path, config = _config(tmp_path)
    config["profile"] = "production"
    config["labels"]["sector_country"] = [["A", "s0"], ["B", "s0"]]
    config["release_map_bindings"] = _synthetic_release_map_bindings(country_order_sha256(["A", "B"]))
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "production-base.h5"
    receipt = tmp_path / "production-receipt.json"
    build_base_from_config(config_path, output, receipt)
    payload = read_base_build_receipt(receipt)
    with h5py.File(output, "r+") as handle:
        axis_manifest = json.loads(handle.attrs["axis_manifest"])
        axis_manifest["sector_country"]["labels"][1] = "not-consumable"
        axis_manifest["sector_country"]["hash"] = AxisSpec(
            "sector_country", axis_manifest["sector_country"]["labels"]
        ).hash
        handle.attrs["axis_manifest"] = json.dumps(axis_manifest, sort_keys=True)
        for group in handle["mrio_data"].values():
            if group.attrs["row_axis_name"] == "sector_country":
                group["row_labels"][1] = "not-consumable"
                group.attrs["row_axis_hash"] = axis_manifest["sector_country"]["hash"]
            if group.attrs["col_axis_name"] == "sector_country":
                group["col_labels"][1] = "not-consumable"
                group.attrs["col_axis_hash"] = axis_manifest["sector_country"]["hash"]
    payload["output"]["axis_hashes"]["sector_country"] = axis_manifest["sector_country"]["hash"]
    payload["output"]["hdf5_sha256"] = sha256_file(output)
    assert not validate_base_build_receipt(output, payload)


def test_production_country_order_digest_helper_matches_extracted_order() -> None:
    assert country_order_sha256(["A", "B"]) != country_order_sha256(["B", "A"])


def test_raw_input_hdf5_fallback_reports_missing_variable(tmp_path: Path) -> None:
    source = tmp_path / "fallback.h5"
    with h5py.File(source, "w") as handle:
        handle.create_dataset("T_REX3", data=np.eye(2))
    register = SourceRegister("0.1.0", (SourceFile("source", source, sha256_file(source), True),))
    declaration = RawMatrixDeclaration("source", source, "missing", "Z", (2, 2), "float64", "as_is")
    with pytest.raises(RawInputError, match="unsupported REX3"):
        load_raw_input((declaration,), register)


def test_build_base_accepts_mat_aliases_with_shared_source_and_explicit_orientation(tmp_path: Path) -> None:
    """Publisher-native aliases may share one MAT source when orientation is declared."""

    z = np.array([[0.1, 0.2], [0.05, 0.1]], dtype=np.float64)
    y = np.array([[1.0, 0.4], [0.3, 0.8]], dtype=np.float64)
    q = np.array([[0.5, 0.25]], dtype=np.float64)
    raw_path = tmp_path / "rex3.mat"
    # Store all matrices transposed to exercise the explicit adapter path.
    savemat(raw_path, {"T_REX3": z.T, "Y_REX3": y.T, "Q_REX3": q.T})
    ghg_path = tmp_path / "ghg.npz"
    ghg = np.array([[2.0, 3.0]], dtype=np.float64)
    np.savez(ghg_path, timeline=ghg)
    config = {
        "public_build_identity": "synthetic-mat-2022",
        "release_version": "0.1.0",
        "year": 2022,
        "profile": "test-fixture",
        "backend": "numpy",
        "tolerance": 1e-7,
        "dimensions": {"sector_country": 2, "final_demand": 2, "stressor": 1},
        "sources": [
            {"source_id": "rex3-mat", "path": str(raw_path), "sha256": sha256_file(raw_path)},
            {"source_id": "ghg", "path": str(ghg_path), "sha256": sha256_file(ghg_path)},
        ],
        "matrices": {
            "T_REX3": {"source_id": "rex3-mat", "variable": "T_REX3", "shape": [2, 2], "dtype": "float64", "orientation": "transpose"},
            "Y_REX3": {"source_id": "rex3-mat", "variable": "Y_REX3", "shape": [2, 2], "dtype": "float64", "orientation": "transpose"},
            "Q_REX3": {"source_id": "rex3-mat", "variable": "Q_REX3", "shape": [2, 1], "dtype": "float64", "orientation": "transpose"},
        },
        "labels": {
            "sector_country": [{"country": "A", "sector": "s0"}, {"country": "B", "sector": "s0"}],
            "final_demand": [["A", "fd"], ["B", "fd"]],
            "stressor": ["base-impact"],
        },
        "ghg_extension": {
            "source": {"source_id": "ghg", "variable": "timeline", "shape": [1, 2], "dtype": "float64"},
            "orientation": "as_is",
            "value_kind": "intensity",
            "labels": ["ghg-2022"],
            "year": 2022,
        },
    }
    config_path = tmp_path / "mat-config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "base.h5"
    receipt = tmp_path / "base-receipt.json"
    result = build_base_from_config(config_path, output, receipt)
    np.testing.assert_allclose(result.matrices.arrays["Z"], z)
    np.testing.assert_allclose(result.matrices.arrays["Y"], y)
    np.testing.assert_allclose(result.matrices.arrays["Q"][0], q[0])


def test_structured_label_loader_rejects_duplicate_records(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps([{"country": "A", "sector": "s0"}, {"country": "A", "sector": "s0"}]), encoding="utf-8")
    register = SourceRegister("0.1.0", (SourceFile("labels", labels_path, sha256_file(labels_path), True),))
    declaration = LabelDeclaration("labels", labels_path, expected_length=2)
    with pytest.raises(RawInputError, match="duplicate labels"):
        load_labels(declaration, register)


def test_year_specific_ghg_timeline_selects_2022_slice(tmp_path: Path) -> None:
    config_path, config = _config(tmp_path)
    ghg_path = tmp_path / "GHG-timeline.npz"
    timeline = np.array([[[10.0, 20.0], [30.0, 40.0]]], dtype=np.float64)
    np.savez(ghg_path, timeline=timeline)
    config["sources"][-1] = {"source_id": "ghg-2022", "path": str(ghg_path), "sha256": sha256_file(ghg_path)}
    config["ghg_extension"] = {
        "source": {"source_id": "ghg-2022", "variable": "timeline", "shape": [1, 2, 2], "dtype": "float64"},
        "orientation": "as_is",
        "axis_order": "stressor_sector_year",
        "years": [2021, 2022],
        "value_kind": "absolute",
        "labels": ["ghg-2022"],
        "year": 2022,
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "timeline-base.h5"
    receipt = tmp_path / "timeline-receipt.json"
    result = build_base_from_config(config_path, output, receipt)
    np.testing.assert_allclose(result.matrices.arrays["Q"][-1], [20.0, 40.0])


def test_existing_build_consumes_synthetic_base_output(tmp_path: Path) -> None:
    """The base artifact remains a valid input at the existing build boundary."""

    z = np.array([[0.1, 0.2], [0.05, 0.1]], dtype=np.float64)
    y = np.array([[1.0], [0.3]], dtype=np.float64)
    q = np.array([[0.5, 0.25]], dtype=np.float64)
    ghg = np.array([[2.0, 3.0]], dtype=np.float64)
    source_values = (("T", "T", z), ("Y", "Y", y), ("Q", "Q", q), ("GHG", "timeline", ghg))
    sources: list[dict[str, object]] = []
    for source_id, variable, values in source_values:
        path = tmp_path / f"{source_id}.npz"
        np.savez(path, **{variable: values})
        sources.append({"source_id": source_id, "path": str(path), "sha256": sha256_file(path)})
    base_config = {
        "public_build_identity": "synthetic-consume-2022",
        "release_version": "0.1.0",
        "year": 2022,
        "profile": "test-fixture",
        "backend": "numpy",
        "tolerance": 1e-7,
        "dimensions": {"sector_country": 2, "final_demand": 1, "stressor": 1},
        "sources": sources,
        "matrices": {
            "Z": {"source_id": "T", "variable": "T", "shape": [2, 2], "dtype": "float64", "orientation": "as_is"},
            "Y": {"source_id": "Y", "variable": "Y", "shape": [2, 1], "dtype": "float64", "orientation": "as_is"},
            "Q": {"source_id": "Q", "variable": "Q", "shape": [1, 2], "dtype": "float64", "orientation": "as_is"},
        },
        "labels": {
            "sector_country": [["A", "parent-0"], ["A", "parent-1"]],
            "final_demand": [["A", "fd-0"]],
            "stressor": ["base-impact"],
        },
        "ghg_extension": {
            "source": {"source_id": "GHG", "variable": "timeline", "shape": [1, 2], "dtype": "float64"},
            "orientation": "as_is",
            "value_kind": "intensity",
            "labels": ["ghg-2022"],
            "year": 2022,
        },
    }
    base_config_path = tmp_path / "base-config.json"
    base_config_path.write_text(json.dumps(base_config), encoding="utf-8")
    base_path = tmp_path / "base.h5"
    build_base_from_config(base_config_path, base_path, tmp_path / "base-receipt.json")

    oils = ("palm", "soybean", "sunflower", "rapeseed", "other")
    production_rows = [
        {"country": "A", "parent_sector": parent, "oil_type": oil, "value": str(index)}
        for parent in ("cultivation-oil-seeds", "processing-vegetable-oils-fats")
        for index, oil in enumerate(oils, start=1)
    ]
    weights = prepare_weights([], production_rows, countries=("A",))
    bundle_path = tmp_path / "weights.json"
    write_allocation_bundle(bundle_path, weights, ("A",))
    source_identities = []
    for source in sources:
        source_id = str(source["source_id"])
        source_path = Path(str(source["path"]))
        source_identities.append(
            {
                "source_id": source_id,
                "publisher": "Synthetic",
                "acquisition_url": f"https://example.invalid/{source_id}",
                "expected_format": "npz",
                "attribution": "Synthetic fixture",
                "reuse_condition": "test only",
                "version": "0.1.0",
                "retrieved_at": "2022-01-01T00:00:00Z",
                "sha256": sha256_file(source_path),
            }
        )
    transform_config = {
        "profile": "test-fixture",
        "base_h5": str(base_path),
        "bundle": str(bundle_path),
        "output_dir": str(tmp_path / "oil-output"),
        "backend": "numpy",
        "year": 2022,
        "release_version": "0.1.0",
        "output_floor": 0.001,
        "tolerance": 1e-7,
        "source_identities": source_identities,
        "layout": {
            "country_count": 1,
            "parent_sector_count": 2,
            "expanded_sector_count": 10,
            "parent_index": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            "oilseed_child_start": 0,
            "vegetable_oil_child_start": 5,
        },
        "final_demand_country": [0],
    }
    transform_config_path = tmp_path / "transform-config.json"
    transform_config_path.write_text(json.dumps(transform_config), encoding="utf-8")
    assert main(["build", "--config", str(transform_config_path)]) == 0
    assert (tmp_path / "oil-output" / "vegetable-oil.h5").is_file()


def test_public_build_rejects_malformed_structured_axis_before_transform(
    tmp_path: Path,
) -> None:
    """A malformed HDF5 axis must not become a Python-repr output label."""

    config_path, config = _config(tmp_path)
    y_path = tmp_path / "Y.npz"
    np.savez(y_path, Y=np.array([[1.0], [0.3]], dtype=np.float64))
    config["sources"][1]["sha256"] = sha256_file(y_path)
    config["matrices"]["Y"]["shape"] = [2, 1]
    config["dimensions"]["final_demand"] = 1
    config["labels"]["sector_country"] = [["A", "parent-0"], ["A", "parent-1"]]
    config["labels"]["final_demand"] = [["A", "fd-0"]]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    base_path = tmp_path / "base.h5"
    build_base_from_config(config_path, base_path, tmp_path / "base-receipt.json")

    production_rows = [
        {"country": "A", "parent_sector": parent, "oil_type": oil, "value": str(index)}
        for parent in ("cultivation-oil-seeds", "processing-vegetable-oils-fats")
        for index, oil in enumerate(("palm", "soybean", "sunflower", "rapeseed", "other"), start=1)
    ]
    weights = prepare_weights([], production_rows, countries=("A",))
    bundle_path = tmp_path / "weights.json"
    write_allocation_bundle(bundle_path, weights, ("A",))
    source_identities = []
    for source in config["sources"]:
        source_path = Path(str(source["path"]))
        source_identities.append(
            {
                "source_id": str(source["source_id"]),
                "publisher": "Synthetic",
                "acquisition_url": f"https://example.invalid/{source['source_id']}",
                "expected_format": "npz",
                "attribution": "Synthetic fixture",
                "reuse_condition": "test only",
                "version": "0.1.0",
                "retrieved_at": "2022-01-01T00:00:00Z",
                "sha256": sha256_file(source_path),
            }
        )
    transform_config = {
        "profile": "test-fixture",
        "base_h5": str(base_path),
        "bundle": str(bundle_path),
        "output_dir": str(tmp_path / "oil-output"),
        "backend": "numpy",
        "year": 2022,
        "release_version": "0.1.0",
        "output_floor": 0.001,
        "tolerance": 1e-7,
        "source_identities": source_identities,
        "layout": {
            "country_count": 1,
            "parent_sector_count": 2,
            "expanded_sector_count": 10,
            "parent_index": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            "oilseed_child_start": 0,
            "vegetable_oil_child_start": 5,
        },
        "final_demand_country": [0],
    }
    transform_config_path = tmp_path / "transform-config.json"
    transform_config_path.write_text(json.dumps(transform_config), encoding="utf-8")

    from rex3_vegetable_oil_builder.schema import AxisSpec

    with h5py.File(base_path, "r+") as handle:
        axis_manifest = json.loads(handle.attrs["axis_manifest"])
        axis_manifest["sector_country"]["labels"][0] = ["A", "parent-0", "extra"]
        axis_manifest["sector_country"]["hash"] = AxisSpec(
            "sector_country", axis_manifest["sector_country"]["labels"]
        ).hash
        handle.attrs["axis_manifest"] = json.dumps(axis_manifest, sort_keys=True)
        for group in handle["mrio_data"].values():
            if group.attrs["row_axis_name"] == "sector_country":
                group["row_labels"][0] = json.dumps(["A", "parent-0", "extra"], separators=(",", ":"))
                group.attrs["row_axis_hash"] = axis_manifest["sector_country"]["hash"]
            if group.attrs["col_axis_name"] == "sector_country":
                group["col_labels"][0] = json.dumps(["A", "parent-0", "extra"], separators=(",", ":"))
                group.attrs["col_axis_hash"] = axis_manifest["sector_country"]["hash"]
    assert main(["build", "--config", str(transform_config_path)]) != 0
    assert not (tmp_path / "oil-output" / "vegetable-oil.h5").exists()


def test_independent_base_receipt_rejects_rogue_hdf5_source_entry(
    tmp_path: Path,
) -> None:
    config_path, _ = _config(tmp_path)
    output = tmp_path / "base.h5"
    receipt = tmp_path / "base-receipt.json"
    build_base_from_config(config_path, output, receipt)
    payload = read_base_build_receipt(receipt)
    with h5py.File(output, "r+") as handle:
        sources = json.loads(handle.attrs["source_fingerprints"])
        sources["rogue-source"] = "b" * 64
        handle.attrs["source_fingerprints"] = json.dumps(sources, sort_keys=True)
    payload["output"]["hdf5_sha256"] = sha256_file(output)
    # The receipt payload itself remains structurally valid; the independent
    # artifact check must reject the complete HDF5 source map mismatch.
    validate_base_build_receipt_payload(payload)
    assert not validate_base_build_receipt(output, payload)


def _refresh_base_semantic_fingerprint(payload: dict[str, object]) -> None:
    declarations = payload["matrix_declarations"]
    semantic = _semantic_fingerprint(
        {
            "matrix_declarations": [
                {"matrix": name, **declarations[name]}
                for name in ("Z", "Y", "Q")
            ],
            "ghg_extension": payload["ghg_extension"],
        }
    )
    payload["semantic_fingerprint"] = semantic
    payload["output"]["semantic_fingerprint"] = semantic


@pytest.mark.parametrize("mutation", ("empty-years-digest", "fqdn-identifier", "tilde-text", "artifact-name", "ghg-source-variable", "map-metadata"))
def test_base_receipt_schema_and_runtime_share_round4_portability_boundary(
    tmp_path: Path,
    mutation: str,
) -> None:
    config_path, _ = _config(tmp_path)
    receipt = tmp_path / "receipt.json"
    build_base_from_config(config_path, tmp_path / "base.h5", receipt)
    payload = read_base_build_receipt(receipt)
    candidate = json.loads(json.dumps(payload))
    if mutation == "empty-years-digest":
        candidate["ghg_extension"]["years_sha256"] = "a" * 64
        _refresh_base_semantic_fingerprint(candidate)
    elif mutation == "fqdn-identifier":
        candidate["public_build_identity"] = "builder.example.org"
    elif mutation == "tilde-text":
        candidate["software"] = "~builder"
    elif mutation == "artifact-name":
        candidate["output"]["artifact_name"] = "foo..bar.h5"
    elif mutation == "ghg-source-variable":
        candidate["ghg_extension"]["source_variable"] = "ghg.example.org"
        _refresh_base_semantic_fingerprint(candidate)
    elif mutation == "map-metadata":
        candidate["output"]["profile"] = "production"
        candidate["output"]["release_map_bindings"] = _synthetic_release_map_bindings("a" * 64)
        candidate["output"]["release_map_bindings"]["validation"]["evidence"] = "map..metadata"
    else:  # pragma: no cover
        raise AssertionError(mutation)

    schema = json.loads(
        (Path(__file__).parents[1] / "release" / "rex3-base-build-receipt.schema.json").read_text(
            encoding="utf-8"
        )
    )
    assert list(Draft202012Validator(schema).iter_errors(candidate))
    with pytest.raises(ValueError):
        validate_base_build_receipt_payload(candidate)


def test_base_receipt_schema_and_runtime_share_round5_portability_matrix(
    tmp_path: Path,
) -> None:
    """Draft 2020-12 and runtime reject the same portable-text mutations."""

    config_path, _ = _config(tmp_path)
    receipt = tmp_path / "receipt.json"
    build_base_from_config(config_path, tmp_path / "base.h5", receipt)
    payload = read_base_build_receipt(receipt)
    schema = json.loads(
        (Path(__file__).parents[1] / "release" / "rex3-base-build-receipt.schema.json").read_text(
            encoding="utf-8"
        )
    )
    validator = Draft202012Validator(schema)
    assert not list(validator.iter_errors(payload))
    validate_base_build_receipt_payload(payload)

    cases = (
        # Artifact names: ordinary names remain accepted, while query,
        # fragment, and overlong names must fail at both boundaries.
        ("artifact", None, "ordinary-artifact.h5", True),
        ("artifact", None, "artifact?.h5", False),
        ("artifact", None, "artifact#.h5", False),
        ("artifact", None, ("a" * 241) + ".h5", False),
        # GHG labels: simple labels remain accepted, while host/user forms
        # rejected by the established _label_text runtime rule must fail in
        # Draft 2020-12 too.
        ("ghg", None, "simple-ghg-label", True),
        ("ghg", None, "ghg@example", False),
        ("ghg", None, "machine=builder", False),
        ("ghg", None, "user:alice", False),
        ("ghg", None, "username=alice", False),
        # Release-map metadata: status, coverage, and validation evidence
        # are all public text fields with the same @ rejection boundary.
        ("map", "status", "validated", True),
        ("map", "status", "validated@publisher", False),
        ("map", "coverage", "all synthetic rows", True),
        ("map", "coverage", "all@rows", False),
        ("map", "evidence", "synthetic evidence", True),
        ("map", "evidence", "evidence@publisher", False),
    )

    for kind, field, value, expected_valid in cases:
        candidate = json.loads(json.dumps(payload))
        if kind == "artifact":
            candidate["output"]["artifact_name"] = value
        elif kind == "ghg":
            candidate["ghg_extension"]["labels"][0] = value
        elif kind == "map":
            candidate["output"]["profile"] = "production"
            candidate["output"]["release_map_bindings"] = _synthetic_release_map_bindings("a" * 64)
            if field in {"status", "coverage"}:
                candidate["output"]["release_map_bindings"]["artifacts"]["item-map.json"][field] = value
            else:
                candidate["output"]["release_map_bindings"]["validation"]["evidence"] = value
        else:  # pragma: no cover
            raise AssertionError(kind)

        # Keep the candidate's semantic binding current so failures exercise
        # portable-text validation rather than an earlier checksum mismatch.
        _refresh_base_semantic_fingerprint(candidate)
        schema_errors = list(validator.iter_errors(candidate))
        if expected_valid:
            assert not schema_errors, (kind, field, value, schema_errors)
            validate_base_build_receipt_payload(candidate)
        else:
            assert schema_errors, (kind, field, value)
            with pytest.raises(ValueError):
                validate_base_build_receipt_payload(candidate)


def test_base_receipt_accepts_structured_ghg_label_at_both_boundaries(tmp_path: Path) -> None:
    """The narrow country::sector label exception stays schema/runtime-parallel."""

    config_path, _ = _config(tmp_path)
    receipt = tmp_path / "receipt.json"
    build_base_from_config(config_path, tmp_path / "base.h5", receipt)
    payload = read_base_build_receipt(receipt)
    schema = json.loads(
        (Path(__file__).parents[1] / "release" / "rex3-base-build-receipt.schema.json").read_text(
            encoding="utf-8"
        )
    )
    validator = Draft202012Validator(schema)

    accepted = json.loads(json.dumps(payload))
    accepted["ghg_extension"]["labels"][0] = "A::s0"
    _refresh_base_semantic_fingerprint(accepted)
    assert not list(validator.iter_errors(accepted))
    validate_base_build_receipt_payload(accepted)

    for unsafe_label in ("A:s0", "https://host.invalid/s0"):
        rejected = json.loads(json.dumps(payload))
        rejected["ghg_extension"]["labels"][0] = unsafe_label
        _refresh_base_semantic_fingerprint(rejected)
        assert list(validator.iter_errors(rejected))
        with pytest.raises(ValueError):
            validate_base_build_receipt_payload(rejected)


def test_production_base_dimension_contract_is_pre_transform() -> None:
    from rex3_vegetable_oil_builder.cli import (
        PRODUCTION_BASE_DIMENSION,
        PRODUCTION_DIMENSION,
        PRODUCTION_PARENT_SECTOR_COUNT,
    )

    assert PRODUCTION_BASE_DIMENSION == 189 * PRODUCTION_PARENT_SECTOR_COUNT == 30_807
    assert PRODUCTION_DIMENSION == 32_319
    assert PRODUCTION_BASE_DIMENSION != PRODUCTION_DIMENSION


def test_production_base_rejects_wrong_dimensions_before_source_loading(tmp_path: Path) -> None:
    config = {
        "profile": "production",
        "backend": "numpy",
        "year": 2022,
        "dimensions": {"sector_country": 2, "final_demand": 1, "stressor": 1},
    }
    with pytest.raises(ValueError, match="production base"):
        build_base_from_config(config, tmp_path / "base.h5", tmp_path / "receipt.json")


def test_axis_labels_reject_path_and_uri_text(tmp_path: Path) -> None:
    config_path, config = _config(tmp_path)
    config["backend"] = "numpy"
    config["labels"]["sector_country"] = [["../A", "s0"], ["B", "s0"]]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="label|path|portable"):
        build_base_from_config(config_path, tmp_path / "base.h5", tmp_path / "receipt.json")


def test_axis_labels_accept_a_publisher_sector_name_with_a_non_path_slash(tmp_path: Path) -> None:
    config_path, config = _config(tmp_path)
    config["labels"]["sector_country"] = [
        ["A", "Incineration of waste: Oil/Hazardous waste"],
        ["B", "s0"],
    ]
    config_path.write_text(json.dumps(config), encoding="utf-8")

    build_base_from_config(config_path, tmp_path / "base.h5", tmp_path / "receipt.json")


def test_base_build_requires_explicit_backend(tmp_path: Path) -> None:
    config_path, config = _config(tmp_path)
    config.pop("backend")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="backend"):
        build_base_from_config(config_path, tmp_path / "base.h5", tmp_path / "receipt.json")


def test_ghg_timeline_requires_dtype_and_explicit_axis_order(tmp_path: Path) -> None:
    config_path, config = _config(tmp_path)
    config["backend"] = "numpy"
    timeline_path = tmp_path / "GHG-3d.npz"
    np.savez(timeline_path, timeline=np.ones((1, 2, 2), dtype=np.float64))
    config["sources"][-1] = {
        "source_id": "ghg-2022",
        "path": str(timeline_path),
        "sha256": sha256_file(timeline_path),
    }
    config["ghg_extension"] = {
        "source": {"source_id": "ghg-2022", "variable": "timeline", "shape": [1, 2, 2]},
        "orientation": "as_is",
        "years": [2021, 2022],
        "value_kind": "absolute",
        "labels": ["ghg-2022"],
        "year": 2022,
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="axis_order|dtype"):
        build_base_from_config(config_path, tmp_path / "base.h5", tmp_path / "receipt.json")


def test_receipt_rejects_unknown_matrix_and_ghg_fields(tmp_path: Path) -> None:
    config_path, config = _config(tmp_path)
    config["backend"] = "numpy"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    build_base_from_config(config_path, tmp_path / "base.h5", receipt)
    payload = read_base_build_receipt(receipt)
    payload["matrix_declarations"]["Z"]["unexpected"] = "field"
    with pytest.raises(ValueError, match="unsupported|fields"):
        validate_base_build_receipt_payload(payload)


def test_receipt_schema_rejects_sparse_matrix_set_and_unknown_ghg_field(tmp_path: Path) -> None:
    config_path, _ = _config(tmp_path)
    receipt = tmp_path / "receipt.json"
    build_base_from_config(config_path, tmp_path / "base.h5", receipt)
    payload = read_base_build_receipt(receipt)
    schema = json.loads((Path(__file__).parents[1] / "release" / "rex3-base-build-receipt.schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    sparse = json.loads(json.dumps(payload))
    sparse["matrix_declarations"].pop("Q")
    assert list(validator.iter_errors(sparse))
    unknown = json.loads(json.dumps(payload))
    unknown["ghg_extension"]["unexpected"] = True
    assert list(validator.iter_errors(unknown))


def test_receipt_schema_requires_strict_production_release_map_bindings(tmp_path: Path) -> None:
    config_path, _ = _config(tmp_path)
    receipt = tmp_path / "receipt.json"
    build_base_from_config(config_path, tmp_path / "base.h5", receipt)
    payload = read_base_build_receipt(receipt)
    schema = json.loads((Path(__file__).parents[1] / "release" / "rex3-base-build-receipt.schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    production = json.loads(json.dumps(payload))
    production["output"]["profile"] = "production"
    production["output"].pop("release_map_bindings", None)
    assert list(validator.iter_errors(production))
    arbitrary = json.loads(json.dumps(payload))
    arbitrary["output"]["profile"] = "production"
    arbitrary["output"]["release_map_bindings"] = {"anything": True}
    assert list(validator.iter_errors(arbitrary))


def test_receipt_schema_binds_release_map_versions_to_public_release(tmp_path: Path) -> None:
    config_path, _ = _config(tmp_path)
    receipt = tmp_path / "receipt.json"
    build_base_from_config(config_path, tmp_path / "base.h5", receipt)
    payload = read_base_build_receipt(receipt)
    payload["output"]["profile"] = "production"
    payload["output"]["release_map_bindings"] = _synthetic_release_map_bindings("a" * 64)
    schema = json.loads((Path(__file__).parents[1] / "release" / "rex3-base-build-receipt.schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    assert not list(validator.iter_errors(payload))
    for mutate in (
        lambda value: value["output"]["release_map_bindings"].__setitem__("release_version", "0.2.0"),
        lambda value: value["output"]["release_map_bindings"]["artifacts"]["item-map.json"].__setitem__("version", "0.2.0"),
    ):
        candidate = json.loads(json.dumps(payload))
        mutate(candidate)
        assert list(validator.iter_errors(candidate))


def test_receipt_schema_rejects_invalid_public_semantics(tmp_path: Path) -> None:
    config_path, _ = _config(tmp_path)
    receipt = tmp_path / "receipt.json"
    build_base_from_config(config_path, tmp_path / "base.h5", receipt)
    payload = read_base_build_receipt(receipt)
    schema = json.loads((Path(__file__).parents[1] / "release" / "rex3-base-build-receipt.schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    probes = []
    bad_alias = json.loads(json.dumps(payload))
    bad_alias["matrix_declarations"]["Z"]["source_variable"] = "NOPE"
    probes.append(bad_alias)
    unsafe_source_text = json.loads(json.dumps(payload))
    unsafe_source_text["matrix_declarations"]["Z"]["source"]["role"] = "https://host.invalid/raw"
    probes.append(unsafe_source_text)
    for probe in probes:
        assert list(validator.iter_errors(probe))
    bad_year = json.loads(json.dumps(payload))
    bad_year["year"] = 2022.0
    with pytest.raises(ValueError, match="year"):
        validate_base_build_receipt_payload(bad_year)


def test_receipt_schema_rejects_duplicate_source_ids_with_distinct_records(tmp_path: Path) -> None:
    config_path, _ = _config(tmp_path)
    receipt = tmp_path / "receipt.json"
    build_base_from_config(config_path, tmp_path / "base.h5", receipt)
    payload = read_base_build_receipt(receipt)
    schema = json.loads((Path(__file__).parents[1] / "release" / "rex3-base-build-receipt.schema.json").read_text(encoding="utf-8"))
    duplicate = json.loads(json.dumps(payload))
    duplicate["sources"] = [{"source_id": "duplicate", "sha256": "a" * 64}]
    assert list(Draft202012Validator(schema).iter_errors(duplicate))


@pytest.mark.parametrize("unsafe", ["urn:x", "LOCALHOST", "HOST=foo", ".", "/tmp/raw", "https://host.invalid/raw"])
def test_receipt_schema_rejects_case_insensitive_unsafe_text(tmp_path: Path, unsafe: str) -> None:
    config_path, _ = _config(tmp_path)
    receipt = tmp_path / "receipt.json"
    build_base_from_config(config_path, tmp_path / "base.h5", receipt)
    payload = read_base_build_receipt(receipt)
    payload["matrix_declarations"]["Z"]["source"]["role"] = unsafe
    schema = json.loads((Path(__file__).parents[1] / "release" / "rex3-base-build-receipt.schema.json").read_text(encoding="utf-8"))
    assert list(Draft202012Validator(schema).iter_errors(payload))


def test_receipt_schema_rejects_semantic_foreign_reference_mutations(tmp_path: Path) -> None:
    config_path, _ = _config(tmp_path)
    receipt = tmp_path / "receipt.json"
    build_base_from_config(config_path, tmp_path / "base.h5", receipt)
    payload = read_base_build_receipt(receipt)
    schema = json.loads((Path(__file__).parents[1] / "release" / "rex3-base-build-receipt.schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    unknown_source = json.loads(json.dumps(payload))
    unknown_source["matrix_declarations"]["Z"]["source"]["source_id"] = "missing/source"
    mismatched_digest = json.loads(json.dumps(payload))
    mismatched_digest["matrix_declarations"]["Z"]["source"]["sha256"] = "not-a-digest"
    for candidate in (unknown_source, mismatched_digest):
        assert list(validator.iter_errors(candidate))


def test_public_import_surface_keeps_schema_and_raw_result_types_distinct() -> None:
    import rex3_vegetable_oil_builder as package
    from rex3_vegetable_oil_builder.base_build import RawBaseBuildResult
    from rex3_vegetable_oil_builder.schema import BaseBuildResult as SchemaBaseBuildResult

    assert package.BaseBuildResult is SchemaBaseBuildResult
    assert package.RawBaseBuildResult is RawBaseBuildResult


@pytest.mark.parametrize("bad_label", ["/tmp/label", "relative/path", "C:\\label", "https://host.invalid/label", "localhost", "host:443", "example.com", "."])
def test_axis_labels_reject_host_and_path_like_values(tmp_path: Path, bad_label: str) -> None:
    config_path, config = _config(tmp_path)
    config["labels"]["final_demand"] = [[bad_label, "fd"], ["B", "fd"]]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="label|path|host|URI"):
        build_base_from_config(config_path, tmp_path / "base.h5", tmp_path / "receipt.json")


def test_ghg_year_labels_reject_boolean_and_nonintegral_values(tmp_path: Path) -> None:
    for invalid_years in ([2021, True], [2021, 2022.5]):
        case = tmp_path / ("bool" if invalid_years[1] is True else "float")
        case.mkdir()
        config_path, config = _config(case)
        timeline_path = case / "timeline.npz"
        np.savez(timeline_path, timeline=np.ones((1, 2, 2), dtype=np.float64))
        config["sources"][-1] = {"source_id": "ghg-2022", "path": str(timeline_path), "sha256": sha256_file(timeline_path)}
        config["ghg_extension"] = {
            "source": {"source_id": "ghg-2022", "variable": "timeline", "shape": [1, 2, 2], "dtype": "float64"},
            "orientation": "as_is",
            "axis_order": "stressor_sector_year",
            "years": invalid_years,
            "value_kind": "absolute",
            "labels": ["ghg-2022"],
            "year": 2022,
        }
        config_path.write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError, match="year"):
            build_base_from_config(config_path, case / "base.h5", case / "receipt.json")


def test_fingerprint_binds_semantics_but_not_local_source_paths(tmp_path: Path) -> None:
    source_dir = tmp_path / "one"
    source_dir.mkdir()
    config_path, config = _config(source_dir)
    output_one = tmp_path / "one" / "base.h5"
    receipt_one = tmp_path / "one" / "receipt.json"
    build_base_from_config(config_path, output_one, receipt_one)
    first = read_base_build_receipt(receipt_one)

    relocated = tmp_path / "two"
    relocated.mkdir()
    for source in config["sources"]:
        old = Path(str(source["path"]))
        new = relocated / old.name
        new.write_bytes(old.read_bytes())
        source["path"] = str(new)
    config_path_two = relocated / "raw-config.json"
    config_path_two.write_text(json.dumps(config), encoding="utf-8")
    receipt_two = relocated / "receipt.json"
    build_base_from_config(config_path_two, relocated / "base.h5", receipt_two)
    second = read_base_build_receipt(receipt_two)
    assert first["configuration_fingerprint"] == second["configuration_fingerprint"]

    config["tolerance"] = 2e-7
    config_path_three = relocated / "raw-config-mutated.json"
    config_path_three.write_text(json.dumps(config), encoding="utf-8")
    receipt_three = relocated / "mutated-receipt.json"
    build_base_from_config(config_path_three, relocated / "mutated-base.h5", receipt_three)
    third = read_base_build_receipt(receipt_three)
    assert third["configuration_fingerprint"] != second["configuration_fingerprint"]


def test_matrix_declarations_require_dtype_and_orientation(tmp_path: Path) -> None:
    config_path, config = _config(tmp_path)
    del config["matrices"]["Z"]["dtype"]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="dtype"):
        build_base_from_config(config_path, tmp_path / "base.h5", tmp_path / "receipt.json")


def test_production_axes_require_consumer_sector_country_forms() -> None:
    from rex3_vegetable_oil_builder.base_build import _validate_production_axes
    from rex3_vegetable_oil_builder.schema import AxisSpec

    labels = tuple(
        f"country{country}::sector{sector}"
        for country in range(189)
        for sector in range(163)
    )
    axes = {
        "sector_country": AxisSpec("sector_country", labels),
        "final_demand": AxisSpec("final_demand", tuple(f"country{index}::fd" for index in range(189))),
        "stressor": AxisSpec("stressor", tuple(f"impact{index}" for index in range(1))),
    }
    _validate_production_axes(axes)
    bad = dict(axes)
    bad["sector_country"] = AxisSpec("sector_country", tuple(f"sector{index}" for index in range(30_807)))
    with pytest.raises(ValueError, match="country::sector|consumable"):
        _validate_production_axes(bad)
