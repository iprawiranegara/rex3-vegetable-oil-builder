"""Disk-backed raw-to-base build tests for the public builder."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from rex3_vegetable_oil_builder.base_build import (
    build_base_from_config,
    validate_base_build_receipt,
)
from rex3_vegetable_oil_builder.base_h5 import read_base_h5
from rex3_vegetable_oil_builder.cli import main
from rex3_vegetable_oil_builder.errors import InversionError
from rex3_vegetable_oil_builder.raw_input import RawMatrixDeclaration
from rex3_vegetable_oil_builder.source_register import sha256_file
from rex3_vegetable_oil_builder.streamed_base_build import (
    PrimaryMatrixStage,
    StagedBuildOptions,
    _matrix_source_metadata,
    build_streamed_base_from_config,
)
from rex3_vegetable_oil_builder.streamed_inverse import Hdf5SchurOptions
from rex3_vegetable_oil_builder import streamed_inverse


def _write_source(path: Path, variable: str, values: np.ndarray) -> str:
    np.savez(path, **{variable: values})
    return sha256_file(path)


def _config(tmp_path: Path, *, backend: str) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    z = np.array([[0.1, 0.2], [0.05, 0.1]], dtype=np.float64)
    y = np.array([[1.0, 0.4], [0.3, 0.8]], dtype=np.float64)
    q = np.array([[0.5, 0.25]], dtype=np.float64)
    ghg = np.array([[2.0, 3.0]], dtype=np.float64)
    t_path = tmp_path / "T.npz"
    y_path = tmp_path / "Y.npz"
    q_path = tmp_path / "Q.npz"
    ghg_path = tmp_path / "GHG.npz"
    config: dict[str, object] = {
        "public_build_identity": "synthetic-streamed-base-2022",
        "release_version": "0.1.0",
        "year": 2022,
        "profile": "test-fixture",
        "backend": backend,
        "tolerance": 1e-9,
        "dimensions": {"sector_country": 2, "final_demand": 2, "stressor": 1},
        "sources": [
            {"source_id": "rex3-t", "path": str(t_path), "sha256": _write_source(t_path, "T", z)},
            {"source_id": "rex3-y", "path": str(y_path), "sha256": _write_source(y_path, "Y", y)},
            {"source_id": "rex3-q", "path": str(q_path), "sha256": _write_source(q_path, "Q", q)},
            {"source_id": "ghg-2022", "path": str(ghg_path), "sha256": _write_source(ghg_path, "timeline", ghg)},
        ],
        "matrices": {
            "Z": {"source_id": "rex3-t", "variable": "T", "shape": [2, 2], "dtype": "float64", "orientation": "as_is"},
            "Y": {"source_id": "rex3-y", "variable": "Y", "shape": [2, 2], "dtype": "float64", "orientation": "as_is"},
            "Q": {"source_id": "rex3-q", "variable": "Q", "shape": [1, 2], "dtype": "float64", "orientation": "as_is"},
        },
        "labels": {
            "sector_country": [["A", "s0"], ["B", "s0"]],
            "final_demand": [["A", "fd"], ["B", "fd"]],
            "stressor": ["base-impact"],
        },
        "ghg_extension": {
            "source": {"source_id": "ghg-2022", "variable": "timeline", "shape": [1, 2], "dtype": "float64"},
            "orientation": "as_is",
            "value_kind": "intensity",
            "labels": ["ghg-2022"],
            "year": 2022,
        },
    }
    if backend == "hdf5-schur-cupy":
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        config["staged_hdf5"] = {
            "scratch_directory": str(scratch),
            "rows_per_block": 1,
            "tile_dimension": 1,
            "leaf_dimension": 2,
            "inverse_residual_sample_count": 2,
        }
    path = tmp_path / f"{backend}-config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_streamed_base_matches_array_reference_on_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a streamed row/column normalization or HDF5 write mismatch."""

    monkeypatch.setattr(
        streamed_inverse,
        "_cupy_leaf_inverse",
        lambda system: np.linalg.inv(system),
    )
    streamed_config = _config(tmp_path / "streamed", backend="hdf5-schur-cupy")
    reference_config = _config(tmp_path / "reference", backend="numpy")
    output = tmp_path / "streamed.h5"
    receipt = tmp_path / "streamed-receipt.json"

    result = build_streamed_base_from_config(streamed_config, output, receipt)
    actual, _ = read_base_h5(output)
    reference = build_base_from_config(
        reference_config,
        tmp_path / "reference.h5",
        tmp_path / "reference-receipt.json",
    )

    assert result.h5_path == output
    assert result.backend_identity == "hdf5-schur-cupy"
    assert validate_base_build_receipt(output, receipt)
    for name, expected in reference.matrices.arrays.items():
        np.testing.assert_allclose(actual.arrays[name], expected, rtol=1e-10, atol=1e-10)


def test_primary_hdf5_stage_rechunks_a_column_oriented_source(tmp_path: Path) -> None:
    """The real-source staging boundary reads each compressed source tile once."""

    source_path = tmp_path / "column-oriented.h5"
    expected = np.arange(16, dtype=np.float64).reshape(4, 4)
    with h5py.File(source_path, "w") as handle:
        handle.create_dataset(
            "T",
            data=expected,
            chunks=(4, 1),
            compression="gzip",
        )
    metadata = _matrix_source_metadata(
        RawMatrixDeclaration(
            source_id="rex3-t",
            path=source_path,
            variable_name="T",
            matrix_name="Z",
            source_shape=(4, 4),
            dtype="float64",
            orientation="as_is",
        )
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    options = StagedBuildOptions(
        inverse=Hdf5SchurOptions(scratch, tile_dimension=2, leaf_dimension=2),
        rows_per_block=2,
        inverse_residual_sample_count=2,
    )

    with PrimaryMatrixStage(options) as stage:
        with stage.open(metadata) as values:
            assert values.chunks == (2, 2)
            np.testing.assert_array_equal(values[...], expected)

    assert not list(scratch.iterdir())


def test_base_build_api_selects_disk_backed_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The programmatic public entry point honors the declared backend too."""

    monkeypatch.setattr(
        streamed_inverse,
        "_cupy_leaf_inverse",
        lambda system: np.linalg.inv(system),
    )
    config = _config(tmp_path, backend="hdf5-schur-cupy")
    output = tmp_path / "base.h5"
    receipt = tmp_path / "receipt.json"

    result = build_base_from_config(config, output, receipt)

    assert result.backend_identity == "hdf5-schur-cupy"
    assert validate_base_build_receipt(output, receipt)


def test_streamed_base_rejects_insufficient_scratch_before_creating_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a regression that creates a partial public output before preflight."""

    class _NoFreeSpace:
        free = 0

    config = _config(tmp_path, backend="hdf5-schur-cupy")
    output = tmp_path / "base.h5"
    monkeypatch.setattr(streamed_inverse.shutil, "disk_usage", lambda _: _NoFreeSpace())

    with pytest.raises(InversionError, match="insufficient free space"):
        build_streamed_base_from_config(config, output, tmp_path / "receipt.json")

    assert not output.exists()


def test_cli_build_base_selects_the_disk_backed_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The public command dispatches the declared backend without a hidden fallback."""

    monkeypatch.setattr(
        streamed_inverse,
        "_cupy_leaf_inverse",
        lambda system: np.linalg.inv(system),
    )
    config = _config(tmp_path, backend="hdf5-schur-cupy")
    output = tmp_path / "base.h5"
    receipt = tmp_path / "receipt.json"

    assert main(
        [
            "build-base",
            "--config",
            str(config),
            "--output",
            str(output),
            "--receipt",
            str(receipt),
        ]
    ) == 0
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert payload["output"]["backend_identity"] == "hdf5-schur-cupy"
    assert validate_base_build_receipt(output, receipt)
