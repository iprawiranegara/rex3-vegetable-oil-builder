"""Independent block-wise validation tests."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from rex3_vegetable_oil_builder.base_h5 import write_base_h5
from rex3_vegetable_oil_builder.inversion import numpy_inverse_provider
from rex3_vegetable_oil_builder.receipt import finalize_output_identity
from rex3_vegetable_oil_builder.schema import AxisSpec, BaseMatrices
from rex3_vegetable_oil_builder.streamed_validation import (
    StreamedValidationOptions,
    validate_streamed_build,
)


def _valid_output(tmp_path: Path) -> Path:
    z = np.array([[0.1, 0.02], [0.03, 0.1]], dtype=np.float64)
    y = np.array([[0.4], [0.3]], dtype=np.float64)
    x = (z.sum(axis=1) + y.sum(axis=1))[:, None]
    inverses = numpy_inverse_provider(z / x.reshape(1, -1), z / x.reshape(-1, 1))
    f = np.array([[0.5, 0.25]], dtype=np.float64)
    path = tmp_path / "output.h5"
    fingerprints = {"synthetic": "a" * 64}
    write_base_h5(
        path,
        arrays=BaseMatrices(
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
                "Q": 2.0 * f,
            }
        ),
        axes={
            "sector_country": AxisSpec("sector_country", ("A::s0", "B::s0")),
            "final_demand": AxisSpec("final_demand", ("A::fd",)),
            "stressor": AxisSpec("stressor", ("impact",)),
            "x_columns": AxisSpec("x_columns", ("Total Output",)),
        },
        source_fingerprints=fingerprints,
        year=2022,
    )
    finalize_output_identity(
        path,
        source_fingerprints=fingerprints,
        backend_identity="hdf5-schur-cupy",
        profile="test-fixture",
    )
    return path


def test_streamed_validation_detects_mutated_tile(tmp_path: Path) -> None:
    """Catches an on-disk value change even when metadata has not changed."""

    path = _valid_output(tmp_path)
    assert validate_streamed_build(path, options=StreamedValidationOptions()).passed
    with h5py.File(path, "r+") as handle:
        handle["mrio_data/Z/values"][0, 0] += 1.0

    report = validate_streamed_build(path, options=StreamedValidationOptions())

    assert not report.passed
    assert not report.check("hdf5_contract").passed
