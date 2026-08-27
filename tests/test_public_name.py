from pathlib import Path

from rex3_vegetable_oil_builder.base_h5 import write_base_h5


def test_public_builder_package_is_importable() -> None:
    assert callable(write_base_h5)


def test_public_surfaces_do_not_expose_non_public_release_markers() -> None:
    root = Path(__file__).parents[1]
    non_public_release_marker = "non" + "-public-release-" + "marker"
    paths = (
        *(root / "src").rglob("*.py"),
        *(root / "release").rglob("*.json"),
        *(root / "tests").rglob("*.py"),
        root / "README.md",
    )
    for path in paths:
        assert non_public_release_marker not in path.read_text(encoding="utf-8").casefold(), path
