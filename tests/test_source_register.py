from pathlib import Path

import pytest

from rex3_vegetable_oil_builder.errors import SourceInputError
from rex3_vegetable_oil_builder.source_register import (
    SourceFile,
    SourceRegister,
    portable_source_manifest,
    sha256_file,
    validate_source_register,
)


def test_required_file_must_exist(tmp_path: Path) -> None:
    register = SourceRegister(
        release_version="0.1.0",
        files=(SourceFile("rex3_t", tmp_path / "missing.mat", None, True),),
    )
    with pytest.raises(SourceInputError, match="rex3_t"):
        validate_source_register(register)


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_source_register_rejects_external_reference_ids(tmp_path: Path, source_id: str) -> None:
    source = tmp_path / "input.bin"
    source.write_bytes(b"input")
    register = SourceRegister(
        release_version="0.1.0",
        files=(SourceFile(source_id, source, sha256_file(source), True),),
    )
    with pytest.raises(SourceInputError, match="runtime source"):
        validate_source_register(register)


def test_declared_hash_must_match(tmp_path: Path) -> None:
    source = tmp_path / "raw.bin"
    source.write_bytes(b"raw")
    register = SourceRegister(
        release_version="0.1.0",
        files=(SourceFile("rex3_t", source, "0" * 64, True),),
    )
    with pytest.raises(SourceInputError, match="sha256"):
        validate_source_register(register)


def test_valid_file_returns_fingerprint(tmp_path: Path) -> None:
    source = tmp_path / "raw.bin"
    source.write_bytes(b"raw")
    actual = sha256_file(source)
    register = SourceRegister(
        release_version="0.1.0",
        files=(SourceFile("rex3_t", source, actual, True),),
    )
    assert validate_source_register(register) == {"rex3_t": actual}


def test_duplicate_source_id_is_rejected_when_first_entry_is_optional_and_absent(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.bin"
    present = tmp_path / "present.bin"
    present.write_bytes(b"present")
    register = SourceRegister(
        release_version="0.1.0",
        files=(
            SourceFile("same", missing, None, False),
            SourceFile("same", present, sha256_file(present), False),
        ),
    )

    with pytest.raises(SourceInputError, match="duplicate source id"):
        validate_source_register(register)


def test_portable_manifest_excludes_local_file_name_and_path(tmp_path: Path) -> None:
    source = tmp_path / "raw.bin"
    source.write_bytes(b"raw")
    digest = sha256_file(source)
    register = SourceRegister(
        release_version="0.1.0",
        files=(SourceFile("rex3_t", source, digest, True),),
    )
    manifest = portable_source_manifest(register)
    assert manifest == {
        "release_version": "0.1.0",
        "files": [{"source_id": "rex3_t", "sha256": digest, "required": True}],
    }
    assert "raw.bin" not in str(manifest)
    assert str(tmp_path) not in str(manifest)


@pytest.mark.parametrize("digest", ["bad", "0" * 63, "g" * 64, True])
def test_portable_manifest_rejects_unvalidated_digest(tmp_path: Path, digest) -> None:
    source = tmp_path / "raw.bin"
    source.write_bytes(b"raw")
    register = SourceRegister(
        release_version="0.1.0",
        files=(SourceFile("rex3_t", source, digest, True),),
    )
    with pytest.raises(SourceInputError, match="sha256"):
        portable_source_manifest(register)
