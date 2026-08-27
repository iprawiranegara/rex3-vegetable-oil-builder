from pathlib import Path

import h5py
import numpy as np
import pytest

from rex3_vegetable_oil_builder.matrix_store import H5MatrixStore, streaming_value_checksum
from rex3_vegetable_oil_builder.schema import value_checksum


def test_streaming_checksum_matches_ndarray_checksum(tmp_path: Path) -> None:
    values = np.arange(30, dtype=np.float64).reshape(5, 6)

    with H5MatrixStore.create(tmp_path / "store.h5") as store:
        dataset = store.create_matrix("M", values.shape, dtype=np.float64)
        dataset[...] = values

        assert streaming_value_checksum(dataset, rows_per_block=2) == value_checksum(
            values
        )


def test_metadata_read_does_not_materialize_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "store.h5"
    with h5py.File(path, "w") as handle:
        dataset = handle.create_dataset("M", data=np.eye(8))
        original_getitem = h5py.Dataset.__getitem__

        def reject_full_read(instance: h5py.Dataset, key):
            if key == () or key is Ellipsis:
                raise AssertionError("metadata inspection must not read all values")
            return original_getitem(instance, key)

        monkeypatch.setattr(h5py.Dataset, "__getitem__", reject_full_read)
        description = H5MatrixStore.describe(dataset)

    assert description.shape == (8, 8)
    assert description.dtype == "float64"
