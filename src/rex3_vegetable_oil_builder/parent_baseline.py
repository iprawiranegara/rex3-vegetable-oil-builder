"""Read parent-sector accounts from a receipted, unsplit REX3 base."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from .base_build import (
    PRODUCTION_COUNTRY_COUNT,
    PRODUCTION_PARENT_SECTOR_COUNT,
    read_base_build_receipt,
    validate_base_build_receipt,
)
from .base_h5 import inspect_base_h5
from .errors import OutputValidationError, SourceInputError
from .matrix_store import iter_row_slices


OIL_PARENTS = ("Cultivation of oil seeds", "Processing vegetable oils and fats")
VALUE_ADDED = "Value added [Mio Euro]"


@dataclass(frozen=True)
class ParentBaseline:
    """Signed 2022 parent accounts in the source's country and sector order.

    Output, value added, column totals and gap are country × parent sector.
    Oil rows are seller country × oil parent × (buyer country-sector for Z,
    buyer country for Y). Processing columns are seller country-sector × buyer
    country. None of these arrays provides oil-child values or shares.
    """

    base_sha256: str
    countries: tuple[str, ...]
    parent_sectors: tuple[str, ...]
    output: np.ndarray
    value_added: np.ndarray
    intermediate_column_total: np.ndarray
    column_gap: np.ndarray
    oil_rows_z: np.ndarray
    oil_rows_y: np.ndarray
    processing_columns_z: np.ndarray


def _parent_axes(axes, *, production: bool) -> tuple[tuple[str, ...], tuple[str, ...], int]:
    labels = axes["sector_country"].labels
    if any(
        not isinstance(label, (list, tuple)) or len(label) != 2
        or any(not isinstance(part, str) or not part.strip() for part in label)
        for label in labels
    ):
        raise SourceInputError("sector-country labels must be country and parent sector pairs")
    countries = tuple(dict.fromkeys(country for country, _ in labels))
    sectors = tuple(sector for country, sector in labels if country == countries[0])
    if len(set(sectors)) != len(sectors) or tuple(map(tuple, labels)) != tuple(
        (country, sector) for country in countries for sector in sectors
    ):
        raise SourceInputError("country blocks must have identical parent sector order without duplicates")
    if production and (len(countries), len(sectors)) != (
        PRODUCTION_COUNTRY_COUNT, PRODUCTION_PARENT_SECTOR_COUNT
    ):
        raise SourceInputError("production input must use the unsplit REX3 country and sector counts")
    if any(parent not in sectors for parent in OIL_PARENTS) or any(
        sector.startswith((f"{parent}::", f"{parent} - "))
        for parent in OIL_PARENTS for sector in sectors
    ):
        raise SourceInputError("base must contain each unsplit oil parent and no oil children")
    final = axes["final_demand"].labels
    final_countries = tuple(label[0] if isinstance(label, (tuple, list)) and len(label) == 2 else label
                            for label in final)
    if final_countries != countries:
        raise SourceInputError("final-demand countries must match the ordered sector-country blocks")
    stressors = axes["stressor"].labels
    if stressors.count(VALUE_ADDED) != 1:
        raise SourceInputError("base must identify exactly one value added row")
    return countries, sectors, stressors.index(VALUE_ADDED)


def _file_identity(path: Path) -> tuple[int, int, int, int, int]:
    state = path.stat()
    return state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns


def load_parent_baseline(
    base_h5: str | Path,
    base_receipt: str | Path,
    *,
    rows_per_block: int = 256,
    allow_test_fixture: bool = False,
) -> ParentBaseline:
    """Validate a `build-base` pair and project its parent accounts read-only.

    Read Z by row slabs and retain only the two oil-parent sales rows per
    country, processing purchases by buyer, and column totals. An unavailable
    child-level input is never inferred from the parent matrix here.
    """
    if type(rows_per_block) is not int or rows_per_block < 1:
        raise SourceInputError("rows_per_block must be a positive integer")
    if type(allow_test_fixture) is not bool:
        raise SourceInputError("allow_test_fixture must be a boolean")
    path = Path(base_h5)
    try:
        receipt = read_base_build_receipt(base_receipt)
        production = receipt["output"]["profile"] == "production"
        if not production and not allow_test_fixture:
            raise SourceInputError("a test-fixture base requires explicit opt-in")
        before = _file_identity(path)
        if not validate_base_build_receipt(path, receipt):
            raise SourceInputError("base HDF5 does not match its base-build receipt")
        axes = inspect_base_h5(path, verify_values=False).axes
        countries, sectors, va_row = _parent_axes(axes, production=production)
        n, ns = len(countries), len(sectors)
        dimension = n * ns
        oil_positions = (
            ns * np.arange(n)[:, None] + np.array([sectors.index(parent) for parent in OIL_PARENTS])
        ).ravel()
        processing_positions = oil_positions[1::2]
        oil_rows_z = np.empty((2 * n, dimension), dtype=np.float64)
        processing_columns_z = np.empty((dimension, n), dtype=np.float64)
        column_totals = np.zeros(dimension, dtype=np.float64)
        with h5py.File(path, "r") as handle:
            data = handle["mrio_data"]
            z = data["Z/values"]
            for band in iter_row_slices(dimension, rows_per_block):
                slab = np.asarray(z[band, :], dtype=np.float64)
                column_totals += slab.sum(axis=0, dtype=np.float64)
                processing_columns_z[band] = slab[:, processing_positions]
                take = (oil_positions >= band.start) & (oil_positions < band.stop)
                oil_rows_z[take] = slab[oil_positions[take] - band.start]
            oil_rows_y = np.asarray(data["Y/values"][oil_positions, :], dtype=np.float64)
            output = np.asarray(data["x/values"][:, 0], dtype=np.float64)
            value_added = np.asarray(data["F/values"][va_row, :], dtype=np.float64)
        if _file_identity(path) != before:
            raise SourceInputError("base HDF5 changed while projecting its parent accounts")
    except (OSError, ValueError, OutputValidationError) as exc:
        raise SourceInputError("cannot read a receipted unsplit base HDF5") from exc
    gap = output - column_totals - value_added
    if not np.isfinite(gap).all():
        raise SourceInputError("base accounts produced a non-finite column gap")
    return ParentBaseline(
        base_sha256=receipt["output"]["hdf5_sha256"],
        countries=countries,
        parent_sectors=sectors,
        output=output.reshape(n, ns),
        value_added=value_added.reshape(n, ns),
        intermediate_column_total=column_totals.reshape(n, ns),
        column_gap=gap.reshape(n, ns),
        oil_rows_z=oil_rows_z.reshape(n, 2, dimension),
        oil_rows_y=oil_rows_y.reshape(n, 2, n),
        processing_columns_z=processing_columns_z,
    )
