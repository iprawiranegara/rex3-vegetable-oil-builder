"""Disk-backed vegetable-oil expansion tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rex3_vegetable_oil_builder.base_h5 import read_base_h5, write_base_h5
from rex3_vegetable_oil_builder.inversion import numpy_inverse_provider
from rex3_vegetable_oil_builder.layout import ExpansionLayout
from rex3_vegetable_oil_builder.receipt import finalize_output_identity
from rex3_vegetable_oil_builder.schema import AxisSpec, BaseMatrices
from rex3_vegetable_oil_builder.streamed_inverse import Hdf5SchurOptions
from rex3_vegetable_oil_builder.streamed_transform import (
    StreamedTransformOptions,
    transform_vegetable_oil_streamed,
)
from rex3_vegetable_oil_builder.transform import transform_vegetable_oil
from rex3_vegetable_oil_builder.weights import VegetableOilWeights
from rex3_vegetable_oil_builder import streamed_inverse


def _layout() -> ExpansionLayout:
    return ExpansionLayout(
        country_count=2,
        parent_sector_count=4,
        expanded_sector_count=12,
        parent_index=(0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3),
        oilseed_child_start=0,
        vegetable_oil_child_start=5,
    )


def _axes() -> dict[str, AxisSpec]:
    return {
        "sector_country": AxisSpec(
            "sector_country",
            tuple(
                f"country{country}::parent{parent}"
                for country in range(2)
                for parent in range(4)
            ),
        ),
        "final_demand": AxisSpec("final_demand", ("country0::fd", "country1::fd")),
        "stressor": AxisSpec("stressor", ("co2", "land")),
        "x_columns": AxisSpec("x_columns", ("Total Output",)),
    }


def _weights() -> VegetableOilWeights:
    domestic_oilseed = np.array(
        [[0.50, 0.20, 0.15, 0.10, 0.05], [0.10, 0.20, 0.30, 0.25, 0.15]],
        dtype=float,
    )
    domestic_vegetable_oil = np.array(
        [[0.05, 0.10, 0.20, 0.25, 0.40], [0.30, 0.25, 0.20, 0.15, 0.10]],
        dtype=float,
    )
    bilateral_oilseed = np.zeros((2, 2, 5), dtype=float)
    bilateral_vegetable_oil = np.zeros((2, 2, 5), dtype=float)
    bilateral_oilseed[0, 1] = [0.10, 0.20, 0.30, 0.25, 0.15]
    bilateral_oilseed[1, 0] = [0.20, 0.20, 0.20, 0.20, 0.20]
    bilateral_vegetable_oil[0, 1] = [0.40, 0.25, 0.15, 0.10, 0.10]
    bilateral_vegetable_oil[1, 0] = [0.15, 0.15, 0.20, 0.20, 0.30]
    return VegetableOilWeights(
        bilateral_oilseed=bilateral_oilseed,
        domestic_oilseed=domestic_oilseed,
        bilateral_vegetable_oil=bilateral_vegetable_oil,
        domestic_vegetable_oil=domestic_vegetable_oil,
    )


def _base_matrices() -> BaseMatrices:
    generator = np.random.default_rng(20260826)
    z = generator.uniform(0.001, 0.02, size=(8, 8))
    y = generator.uniform(0.01, 0.2, size=(8, 2))
    x = (z.sum(axis=1) + y.sum(axis=1))[:, None]
    f = generator.uniform(0.01, 1.0, size=(2, 8))
    q = 2.0 * f
    inverses = numpy_inverse_provider(z / x.reshape(1, -1), z / x.reshape(-1, 1))
    return BaseMatrices(
        {
            "Z": z,
            "Y": y,
            "x": x,
            "A": z / x.reshape(1, -1),
            "B": z / x.reshape(-1, 1),
            "L": inverses.leontief,
            "G": inverses.ghosh,
            "F": f,
            "S": f / x.reshape(1, -1),
            "Q": q,
        }
    )


def _base_path(tmp_path: Path, matrices: BaseMatrices) -> Path:
    path = tmp_path / "base.h5"
    fingerprints = {"synthetic": "a" * 64}
    write_base_h5(
        path,
        arrays=matrices,
        axes=_axes(),
        source_fingerprints=fingerprints,
        year=2022,
    )
    finalize_output_identity(
        path,
        source_fingerprints=fingerprints,
        backend_identity="numpy",
        profile="test-fixture",
    )
    return path


def test_streamed_transform_matches_array_reference_on_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a country-block allocation, inverse, or HDF5 write mismatch."""

    monkeypatch.setattr(
        streamed_inverse,
        "_cupy_leaf_inverse",
        lambda system: np.linalg.inv(system),
    )
    layout = _layout()
    weights = _weights()
    base = _base_matrices()
    base_path = _base_path(tmp_path, base)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    output = tmp_path / "expanded.h5"

    result = transform_vegetable_oil_streamed(
        base_path,
        output,
        layout,
        weights,
        StreamedTransformOptions(
            inverse=Hdf5SchurOptions(scratch, tile_dimension=2, leaf_dimension=16),
            final_demand_country=(0, 1),
            rows_per_block=2,
            inverse_residual_sample_count=4,
        ),
    )
    actual, _ = read_base_h5(output)
    expected = transform_vegetable_oil(
        base,
        _axes(),
        layout,
        weights,
        np.array([0, 1], dtype=np.int64),
        inverse_provider=numpy_inverse_provider,
    )

    assert result.h5_path == output
    assert result.backend_identity == "hdf5-schur-cupy"
    for name, values in expected.matrices.arrays.items():
        np.testing.assert_allclose(actual.arrays[name], values, rtol=1e-10, atol=1e-10)
