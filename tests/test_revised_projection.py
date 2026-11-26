"""Synthetic source projection and independent account-gap regressions."""

import h5py
import numpy as np

from rex3_vegetable_oil_builder.revised.projection import project_source, native_source_gaps


def _source_file(path):
    countries = ["A", "Former USSR"]
    sectors = ["Cultivation of oil seeds", "Processing vegetable oils and fats", "Energy"]
    n, ns = len(countries), len(sectors)
    z = np.arange((n * ns) ** 2, dtype=float).reshape(n * ns, n * ns) / 10.0
    y = np.ones((n * ns, n), dtype=float)
    labels = [[countries[i], sectors[j]] for i in range(n) for j in range(ns)]
    row_labels = [
        ["Value added [Mio Euro]", "Mio Euro"],
        ["Impact", "kg"],
    ]
    with h5py.File(path, "w") as handle:
        data = handle.create_group("mrio_data")
        z_group = data.create_group("Z")
        z_group.create_dataset("values", data=z)
        string = h5py.string_dtype("utf-8")
        z_group.create_dataset("index_level_0_values", data=countries, dtype=string)
        z_group.create_dataset("index_level_1_values", data=sectors, dtype=string)
        y_group = data.create_group("Y")
        y_group.create_dataset("values", data=y)
        for name, amount in (("F", 2.0), ("Q", 3.0)):
            group = data.create_group(name)
            group.create_dataset("values", data=np.full((2, n * ns), amount))
            group.create_dataset("row_labels", data=[str(label).replace("'", '"') for label in row_labels], dtype=string)
    return countries, sectors


def test_projection_zeros_retired_country_and_keeps_separate_native_gaps(tmp_path):
    source = tmp_path / "source.h5"
    countries, sectors = _source_file(source)
    n, ns = len(countries), len(sectors)
    tensor = {
        "W_s39": np.full((n, n, 5), 0.2),
        "D_s39": np.tile([0.1, 0.2, 0.3, 0.15, 0.25], (n, 1)),
    }
    projection = project_source(source, tensor, band=2)
    assert projection.baseline_x.shape == (n, ns)
    assert projection.baseline_x[1].sum() == 0
    assert projection.column_gap.shape == (n, ns)
    gaps = native_source_gaps(source, projection)
    assert set(gaps) == {"F", "Q"}
    assert not np.array_equal(gaps["F"], gaps["Q"])


def test_projection_rejects_source_axis_shape_mismatch(tmp_path):
    source = tmp_path / "bad.h5"
    _source_file(source)
    with h5py.File(source, "r+") as handle:
        del handle["mrio_data/Y/values"]
        handle["mrio_data/Y"].create_dataset("values", data=np.ones((5, 2)))
    tensor = {"W_s39": np.full((2, 2, 5), 0.2), "D_s39": np.full((2, 5), 0.2)}
    import pytest
    with pytest.raises(ValueError, match="shapes"):
        project_source(source, tensor, band=2)
