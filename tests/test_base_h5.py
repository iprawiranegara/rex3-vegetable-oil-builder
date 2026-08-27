from pathlib import Path
import json

import h5py
import numpy as np
import pytest

from rex3_vegetable_oil_builder.base_h5 import (
    create_streamed_base_h5,
    inspect_base_h5,
    read_base_h5,
    write_base_h5,
)
from rex3_vegetable_oil_builder.errors import BaseH5Error, OutputValidationError
from rex3_vegetable_oil_builder.schema import AxisSpec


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


def _valid_receipt() -> dict[str, dict[str, object]]:
    return {
        "Z": {
            "source_id": "rex3_t",
            "source_variable": "T",
            "source_file": "rex3.mat",
            "source_shape": [3, 2],
            "final_shape": [2, 3],
            "dtype": "float64",
            "orientation": "transpose",
        },
        "Y": {
            "source_id": "rex3_y",
            "source_variable": "Y",
            "source_file": "rex3.mat",
            "source_shape": [2, 3],
            "final_shape": [2, 3],
            "dtype": "float64",
            "orientation": "as_is",
        },
        "Q": {
            "source_id": "rex3_q",
            "source_variable": "Q",
            "source_file": "rex3.mat",
            "source_shape": [1, 2],
            "final_shape": [2, 1],
            "dtype": "float64",
            "orientation": "transpose",
        },
    }


def test_writer_serializes_all_explicit_contract_groups_and_axes(tmp_path: Path) -> None:
    output = tmp_path / "base.h5"
    arrays = _arrays()

    result = write_base_h5(
        output,
        arrays=arrays,
        axes=_axes(),
        release_version="0.1.0",
        source_fingerprints={"rex3_t": "a" * 64},
    )

    assert result.h5_path == output
    assert result.source_fingerprints == {"rex3_t": "a" * 64}
    assert result.axis_manifest["sector_country"]["hash"]
    with h5py.File(output, "r") as handle:
        assert handle.attrs["schema_version"] == "base-h5-1"
        assert set(handle["mrio_data"]) == set(arrays)
        for name, expected in arrays.items():
            np.testing.assert_array_equal(handle["mrio_data"][name]["values"], expected)
            assert tuple(handle["mrio_data"][name].attrs["shape"]) == expected.shape
            assert handle["mrio_data"][name].attrs["dtype"] == str(expected.dtype)
        assert tuple(handle["mrio_data"]["x"]["columns_values"][()].astype(str)) == (
            "Total Output",
        )


def test_streamed_base_writer_matches_existing_schema(tmp_path: Path) -> None:
    path = tmp_path / "streamed-base.h5"
    arrays = _arrays()

    with create_streamed_base_h5(
        path,
        _axes(),
        source_fingerprints={"synthetic-base": "a" * 64},
        rows_per_block=1,
    ) as writer:
        for name, values in arrays.items():
            def write_tiles(dataset, values=values):
                for start in range(0, len(values), 1):
                    dataset[start : start + 1, :] = values[start : start + 1, :]

            writer.write_matrix(name, write_tiles, dtype=values.dtype)

    info = inspect_base_h5(path, verify_values=True, rows_per_block=1)
    assert info.shapes["Z"] == [2, 2]
    assert info.checksums["Q"]
    matrices, _ = read_base_h5(path)
    np.testing.assert_array_equal(matrices.arrays["Z"], arrays["Z"])


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_writer_rejects_reference_only_source_fingerprint_ids(
    tmp_path: Path,
    source_id: str,
) -> None:
    with pytest.raises(BaseH5Error, match="runtime source"):
        write_base_h5(
            tmp_path / "blocked.h5",
            arrays=_arrays(),
            axes=_axes(),
            source_fingerprints={source_id: "a" * 64},
        )


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_reader_rejects_reference_only_root_source_fingerprint_ids(
    tmp_path: Path,
    source_id: str,
) -> None:
    output = tmp_path / "blocked-root.h5"
    write_base_h5(
        output,
        arrays=_arrays(),
        axes=_axes(),
        source_fingerprints={"synthetic-base": "a" * 64},
    )
    with h5py.File(output, "r+") as handle:
        handle.attrs["source_fingerprints"] = json.dumps({source_id: "a" * 64})

    with pytest.raises(OutputValidationError, match="runtime source") as exc_info:
        read_base_h5(output)
    assert str(output) not in str(exc_info.value)


def test_writer_accepts_complete_source_receipt(tmp_path: Path) -> None:
    receipt = _valid_receipt()

    result = write_base_h5(
        tmp_path / "base.h5",
        arrays=_arrays(),
        axes=_axes(),
        source_receipt=receipt,
    )

    assert result.source_receipt == receipt


def test_writer_accepts_z_source_variable_for_z_group(tmp_path: Path) -> None:
    receipt = _valid_receipt()
    receipt["Z"]["source_variable"] = "Z"

    result = write_base_h5(
        tmp_path / "base.h5",
        arrays=_arrays(),
        axes=_axes(),
        source_receipt=receipt,
    )

    assert result.source_receipt == receipt


def test_writer_requires_every_contract_group(tmp_path: Path) -> None:
    arrays = _arrays()
    del arrays["L"]
    with pytest.raises(BaseH5Error, match="L"):
        write_base_h5(tmp_path / "base.h5", arrays=arrays, axes=_axes())


def test_writer_rejects_nonportable_source_receipt_path(tmp_path: Path) -> None:
    receipt = _valid_receipt()
    receipt["Z"]["input_path"] = str(tmp_path / "raw.mat")
    with pytest.raises(BaseH5Error, match="portable"):
        write_base_h5(
            tmp_path / "base.h5",
            arrays=_arrays(),
            axes=_axes(),
            source_receipt=receipt,
        )


def test_writer_rejects_axis_name_mismatch(tmp_path: Path) -> None:
    axes = _axes()
    axes["sector_country"] = AxisSpec("wrong_axis", axes["sector_country"].labels)

    with pytest.raises(BaseH5Error, match="axis name"):
        write_base_h5(tmp_path / "base.h5", arrays=_arrays(), axes=axes)


@pytest.mark.parametrize(
    ("group", "field", "value"),
    [
        ("Z", "unexpected", "value"),
        ("Z", "source_file", "nested/raw.mat"),
        ("Z", "source_id", "nested/path"),
        ("Z", "source_id", "https://example.invalid/raw.mat"),
        ("Z", "source_id", "urn:source:rex3"),
        ("Z", "source_id", "file:source.mat"),
        ("Z", "source_id", "C:source.mat"),
    ],
)
def test_writer_rejects_unknown_or_path_like_receipt_values(
    tmp_path: Path,
    group: str,
    field: str,
    value: object,
) -> None:
    receipt = _valid_receipt()
    receipt[group][field] = value
    with pytest.raises(BaseH5Error, match="receipt"):
        write_base_h5(
            tmp_path / "base.h5",
            arrays=_arrays(),
            axes=_axes(),
            source_receipt=receipt,
        )


@pytest.mark.parametrize(
    ("group", "source_variable"),
    [("Z", "Y"), ("Y", "T"), ("Q", "Z")],
)
def test_writer_rejects_receipt_source_variable_mismatch(
    tmp_path: Path,
    group: str,
    source_variable: str,
) -> None:
    receipt = _valid_receipt()
    receipt[group]["source_variable"] = source_variable

    with pytest.raises(BaseH5Error, match="receipt"):
        write_base_h5(
            tmp_path / "base.h5",
            arrays=_arrays(),
            axes=_axes(),
            source_receipt=receipt,
        )


@pytest.mark.parametrize(
    ("group", "orientation"),
    [("Z", "as_is"), ("Y", "transpose"), ("Q", "as_is")],
)
def test_writer_rejects_receipt_orientation_shape_mismatch(
    tmp_path: Path,
    group: str,
    orientation: str,
) -> None:
    receipt = _valid_receipt()
    receipt[group]["orientation"] = orientation

    with pytest.raises(BaseH5Error, match="receipt"):
        write_base_h5(
            tmp_path / "base.h5",
            arrays=_arrays(),
            axes=_axes(),
            source_receipt=receipt,
        )
