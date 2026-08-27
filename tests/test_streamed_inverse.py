from pathlib import Path

import h5py
import numpy as np
import pytest

import rex3_vegetable_oil_builder.streamed_inverse as streamed_inverse
from rex3_vegetable_oil_builder.errors import InversionError
from rex3_vegetable_oil_builder.streamed_inverse import (
    Hdf5SchurOptions,
    invert_hdf5_schur,
)


def _invert_from_hdf5(
    tmp_path: Path,
    coefficients: np.ndarray,
    *,
    leaf_dimension: int,
) -> np.ndarray:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with h5py.File(tmp_path / "input.h5", "w") as input_handle, h5py.File(
        tmp_path / "output.h5", "w"
    ) as output_handle:
        source = input_handle.create_dataset("coefficients", data=coefficients)
        destination = output_handle.create_dataset(
            "inverse", shape=coefficients.shape, dtype=np.float64
        )
        invert_hdf5_schur(
            source,
            destination,
            Hdf5SchurOptions(
                scratch_directory=scratch,
                tile_dimension=1,
                leaf_dimension=leaf_dimension,
            ),
        )
        return np.asarray(destination[()])


def test_hdf5_schur_inverse_matches_numpy_on_small_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coefficients = np.array([[0.1, 0.02], [0.03, 0.2]])
    monkeypatch.setattr(
        streamed_inverse,
        "_cupy_leaf_inverse",
        lambda system: np.linalg.inv(system),
    )

    actual = _invert_from_hdf5(tmp_path, coefficients, leaf_dimension=1)

    np.testing.assert_allclose(
        actual,
        np.linalg.inv(np.eye(2) - coefficients),
        atol=1e-12,
    )


def test_hdf5_schur_backend_does_not_fallback_when_cupy_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def raise_backend_error(_system: np.ndarray) -> np.ndarray:
        raise InversionError("hdf5-schur-cupy leaf failed")

    monkeypatch.setattr(streamed_inverse, "_cupy_leaf_inverse", raise_backend_error)
    with pytest.raises(InversionError, match="hdf5-schur-cupy"):
        _invert_from_hdf5(tmp_path, np.eye(2) * 0.1, leaf_dimension=1)
