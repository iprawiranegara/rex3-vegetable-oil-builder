from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from rex3_vegetable_oil_builder.errors import RawInputError
from rex3_vegetable_oil_builder.raw_input import (
    LabelDeclaration,
    RawMatrixDeclaration,
    load_rex3_inputs,
    load_raw_input,
    load_labels,
)
from rex3_vegetable_oil_builder.source_register import SourceFile, SourceRegister, sha256_file


def _register(source: Path, source_id: str = "rex3_t") -> SourceRegister:
    return SourceRegister(
        release_version="0.1.0",
        files=(SourceFile(source_id, source, sha256_file(source), True),),
    )


def test_declared_transpose_returns_canonical_orientation(tmp_path: Path) -> None:
    source = tmp_path / "rex3.mat"
    canonical = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    savemat(source, {"T": canonical.T})
    declaration = RawMatrixDeclaration(
        source_id="rex3_t",
        path=source,
        variable_name="T",
        matrix_name="Z",
        source_shape=(3, 2),
        dtype="float64",
        orientation="transpose",
    )

    result = load_raw_input((declaration,), _register(source))

    np.testing.assert_array_equal(result.matrices["Z"], canonical)
    assert result.receipt["Z"] == {
        "source_id": "rex3_t",
        "source_variable": "T",
        "source_file": "rex3.mat",
        "source_shape": [3, 2],
        "final_shape": [2, 3],
        "dtype": "float64",
        "orientation": "transpose",
    }


def test_unspecified_orientation_is_rejected_even_for_square_matrix(
    tmp_path: Path,
) -> None:
    source = tmp_path / "rex3.mat"
    savemat(source, {"T": np.eye(2)})
    declaration = RawMatrixDeclaration(
        source_id="rex3_t",
        path=source,
        variable_name="T",
        matrix_name="Z",
        source_shape=(2, 2),
        dtype="float64",
        orientation=None,
    )

    with pytest.raises(RawInputError, match="orientation"):
        load_raw_input((declaration,), _register(source))


def test_unknown_raw_variable_name_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "rex3.mat"
    savemat(source, {"not_rex3": np.ones((2, 2))})
    declaration = RawMatrixDeclaration(
        source_id="unknown",
        path=source,
        variable_name="not_rex3",
        matrix_name="Z",
        source_shape=(2, 2),
        dtype="float64",
        orientation="as_is",
    )

    with pytest.raises(RawInputError, match="unsupported REX3"):
        load_raw_input((declaration,), _register(source, "unknown"))


def test_raw_declaration_must_match_registered_file_identity(tmp_path: Path) -> None:
    registered = tmp_path / "registered.mat"
    loaded = tmp_path / "loaded.mat"
    savemat(registered, {"T": np.eye(2)})
    savemat(loaded, {"T": np.ones((2, 2))})
    register = SourceRegister(
        release_version="0.1.0",
        files=(SourceFile("rex3_t", registered, sha256_file(registered), True),),
    )
    declaration = RawMatrixDeclaration(
        source_id="rex3_t",
        path=loaded,
        variable_name="T",
        matrix_name="Z",
        source_shape=(2, 2),
        dtype="float64",
        orientation="as_is",
    )

    with pytest.raises(RawInputError, match="registered source"):
        load_raw_input((declaration,), register)


def test_npy_labels_use_label_specific_default_variable(tmp_path: Path) -> None:
    source = tmp_path / "labels.npy"
    np.save(source, np.array(["A", "B"], dtype="U1"))

    assert load_labels(LabelDeclaration("countries", source), _register(source, "countries")) == (
        "A",
        "B",
    )


def test_text_pair_labels_ignore_a_trailing_delimiter(tmp_path: Path) -> None:
    source = tmp_path / "labels.txt"
    source.write_text("Austria\tCultivation of oil seeds\t\nBelgium\tManufacture\t\n", encoding="utf-8")

    assert load_labels(LabelDeclaration("sector-country", source), _register(source, "sector-country")) == (
        ["Austria", "Cultivation of oil seeds"],
        ["Belgium", "Manufacture"],
    )


def test_label_loader_requires_a_source_register(tmp_path: Path) -> None:
    source = tmp_path / "labels.txt"
    source.write_text("A\nB\n", encoding="utf-8")

    with pytest.raises(RawInputError, match="source register"):
        load_labels(LabelDeclaration("countries", source))


def test_label_loader_must_match_registered_file_identity(tmp_path: Path) -> None:
    registered = tmp_path / "registered.txt"
    loaded = tmp_path / "loaded.txt"
    registered.write_text("A\nB\n", encoding="utf-8")
    loaded.write_text("C\nD\n", encoding="utf-8")
    register = SourceRegister(
        release_version="0.1.0",
        files=(SourceFile("countries", registered, sha256_file(registered), True),),
    )

    with pytest.raises(RawInputError, match="registered source"):
        load_labels(LabelDeclaration("countries", loaded), register)


@pytest.mark.parametrize("loader_name", ["load_raw_input", "load_rex3_inputs"])
def test_raw_entry_points_require_a_source_register(
    tmp_path: Path,
    loader_name: str,
) -> None:
    source = tmp_path / "rex3.mat"
    savemat(source, {"T": np.eye(2)})
    declaration = RawMatrixDeclaration(
        source_id="rex3_t",
        path=source,
        variable_name="T",
        matrix_name="Z",
        source_shape=(2, 2),
        dtype="float64",
        orientation="as_is",
    )

    loader = load_raw_input if loader_name == "load_raw_input" else load_rex3_inputs
    with pytest.raises(RawInputError, match="source register"):
        loader((declaration,))


def test_duplicate_raw_declaration_source_ids_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "rex3.mat"
    savemat(source, {"T": np.eye(2), "Y": np.ones((2, 2))})
    declaration_z = RawMatrixDeclaration(
        source_id="same_source",
        path=source,
        variable_name="T",
        matrix_name="Z",
        source_shape=(2, 2),
        dtype="float64",
        orientation="as_is",
    )
    declaration_y = RawMatrixDeclaration(
        source_id="same_source",
        path=source,
        variable_name="Y",
        matrix_name="Y",
        source_shape=(2, 2),
        dtype="float64",
        orientation="as_is",
    )

    with pytest.raises(RawInputError, match="duplicate declaration source"):
        load_raw_input((declaration_z, declaration_y), _register(source, "same_source"))
