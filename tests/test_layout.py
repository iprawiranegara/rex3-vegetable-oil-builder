from pathlib import Path

import h5py
import numpy as np
import pytest

from rex3_vegetable_oil_builder.base_h5 import read_base_h5, write_base_h5
from rex3_vegetable_oil_builder.errors import LayoutError, OutputValidationError
from rex3_vegetable_oil_builder.layout import ExpansionLayout
from rex3_vegetable_oil_builder.schema import AxisSpec


def _layout() -> ExpansionLayout:
    return ExpansionLayout(
        country_count=2,
        parent_sector_count=5,
        expanded_sector_count=13,
        parent_index=(0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3, 4),
        oilseed_child_start=0,
        vegetable_oil_child_start=5,
    )


def _axes() -> dict[str, AxisSpec]:
    return {
        "sector_country": AxisSpec("sector_country", ("A::s", "B::s")),
        "final_demand": AxisSpec("final_demand", ("A::fd", "B::fd")),
        "stressor": AxisSpec("stressor", ("co2",)),
        "x_columns": AxisSpec("x_columns", ("Total Output",)),
    }


def _arrays() -> dict[str, np.ndarray]:
    return {
        "Z": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "Y": np.array([[5.0, 6.0], [7.0, 8.0]]),
        "x": np.array([[9.0], [10.0]]),
        "A": np.array([[11.0, 12.0], [13.0, 14.0]]),
        "B": np.array([[15.0, 16.0], [17.0, 18.0]]),
        "L": np.array([[19.0, 20.0], [21.0, 22.0]]),
        "G": np.array([[23.0, 24.0], [25.0, 26.0]]),
        "F": np.array([[27.0, 28.0]]),
        "S": np.array([[29.0, 30.0]]),
        "Q": np.array([[31.0, 32.0]]),
    }


def test_layout_dimensions_and_child_indices() -> None:
    layout = _layout()

    assert layout.old_dimension == 10
    assert layout.new_dimension == 26
    assert layout.child_indices(0) == (0, 1, 2, 3, 4)
    assert layout.child_indices(1) == (5, 6, 7, 8, 9)
    assert layout.child_indices(2) == (10,)


@pytest.mark.parametrize(
    "changes",
    [
        {"parent_index": (-1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3, 4)},
        {"parent_index": (0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3)},
        {"parent_index": (0, 0, 0, 0, 0, 2, 1, 1, 1, 1, 1, 3, 4)},
        {"oilseed_child_start": -1},
        {"vegetable_oil_child_start": 13},
        {"oilseed_child_start": 1},
        {"vegetable_oil_child_start": 6},
        {"parent_index": (0,) * 13},
        {"expanded_sector_count": 12},
    ],
)
def test_layout_rejects_invalid_spans_or_parent_mappings(changes: dict[str, object]) -> None:
    values = {
        "country_count": 2,
        "parent_sector_count": 5,
        "expanded_sector_count": 13,
        "parent_index": (0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3, 4),
        "oilseed_child_start": 0,
        "vegetable_oil_child_start": 5,
    }
    values.update(changes)
    with pytest.raises(LayoutError):
        ExpansionLayout(**values)


def test_read_base_h5_round_trip(tmp_path: Path) -> None:
    output = tmp_path / "base.h5"
    write_base_h5(output, arrays=_arrays(), axes=_axes())

    matrices, axes = read_base_h5(output)

    assert set(matrices.arrays) == set(_arrays())
    for name, expected in _arrays().items():
        np.testing.assert_array_equal(matrices.arrays[name], expected)
    assert axes["sector_country"].labels == ("A::s", "B::s")
    assert axes["x_columns"].labels == ("Total Output",)


def test_read_base_h5_rejects_wrong_groups(tmp_path: Path) -> None:
    output = tmp_path / "base.h5"
    write_base_h5(output, arrays=_arrays(), axes=_axes())
    with h5py.File(output, "r+") as handle:
        handle["mrio_data"].create_group("unexpected")

    with pytest.raises(OutputValidationError, match="group"):
        read_base_h5(output)


def test_read_base_h5_rejects_changed_axis_labels(tmp_path: Path) -> None:
    output = tmp_path / "base.h5"
    write_base_h5(output, arrays=_arrays(), axes=_axes())
    with h5py.File(output, "r+") as handle:
        handle["mrio_data"]["Z"]["row_labels"][0] = "changed"

    with pytest.raises(OutputValidationError, match="label"):
        read_base_h5(output)


def test_read_base_h5_rejects_non_finite_values(tmp_path: Path) -> None:
    output = tmp_path / "base.h5"
    write_base_h5(output, arrays=_arrays(), axes=_axes())
    with h5py.File(output, "r+") as handle:
        handle["mrio_data"]["Z"]["values"][0, 0] = np.nan

    with pytest.raises(OutputValidationError, match="finite"):
        read_base_h5(output)


def test_read_base_h5_rejects_changed_axis_hash(tmp_path: Path) -> None:
    output = tmp_path / "base.h5"
    write_base_h5(output, arrays=_arrays(), axes=_axes())
    with h5py.File(output, "r+") as handle:
        handle["mrio_data"]["Z"].attrs["row_axis_hash"] = "changed"

    with pytest.raises(OutputValidationError, match="axis hash"):
        read_base_h5(output)


def test_read_base_h5_rejects_changed_axis_manifest(tmp_path: Path) -> None:
    output = tmp_path / "base.h5"
    write_base_h5(output, arrays=_arrays(), axes=_axes())
    with h5py.File(output, "r+") as handle:
        handle.attrs["axis_manifest"] = "{}"

    with pytest.raises(OutputValidationError, match="manifest"):
        read_base_h5(output)


def test_read_base_h5_rejects_changed_dtype_metadata(tmp_path: Path) -> None:
    output = tmp_path / "base.h5"
    write_base_h5(output, arrays=_arrays(), axes=_axes())
    with h5py.File(output, "r+") as handle:
        handle["mrio_data"]["Z"].attrs["dtype"] = "float32"

    with pytest.raises(OutputValidationError, match="dtype"):
        read_base_h5(output)


def test_read_base_h5_rejects_changed_value_checksum(tmp_path: Path) -> None:
    output = tmp_path / "base.h5"
    write_base_h5(output, arrays=_arrays(), axes=_axes())
    with h5py.File(output, "r+") as handle:
        handle["mrio_data"]["Z"].attrs["value_checksum"] = "changed"

    with pytest.raises(OutputValidationError, match="checksum"):
        read_base_h5(output)


def test_read_base_h5_rejects_missing_label_dataset(tmp_path: Path) -> None:
    output = tmp_path / "base.h5"
    write_base_h5(output, arrays=_arrays(), axes=_axes())
    with h5py.File(output, "r+") as handle:
        del handle["mrio_data"]["Z"]["row_labels"]

    with pytest.raises(OutputValidationError, match="dataset"):
        read_base_h5(output)


def test_read_base_h5_rejects_malformed_portable_receipt(tmp_path: Path) -> None:
    output = tmp_path / "base.h5"
    write_base_h5(output, arrays=_arrays(), axes=_axes())
    with h5py.File(output, "r+") as handle:
        handle.attrs["source_receipt"] = '{"Z": {"unexpected": true}}'

    with pytest.raises(OutputValidationError, match="receipt"):
        read_base_h5(output)


def test_read_base_h5_rejects_wrong_values_shape(tmp_path: Path) -> None:
    output = tmp_path / "base.h5"
    write_base_h5(output, arrays=_arrays(), axes=_axes())
    with h5py.File(output, "r+") as handle:
        group = handle["mrio_data"]["Z"]
        del group["values"]
        group.create_dataset("values", data=np.ones((1, 1)))

    with pytest.raises(OutputValidationError, match="shape"):
        read_base_h5(output)
