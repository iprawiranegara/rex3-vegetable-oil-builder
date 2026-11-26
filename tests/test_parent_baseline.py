"""Synthetic tests for the read-only unsplit parent input."""

from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pytest

from rex3_vegetable_oil_builder.base_build import build_base_from_config
from rex3_vegetable_oil_builder.errors import SourceInputError
from test_base_build import _config, _write_npz


@pytest.fixture
def parent_base(tmp_path):
    _, raw_config = _config(tmp_path)
    config = cast(dict[str, Any], raw_config)
    sectors = ("Cultivation of oil seeds", "Energy", "Processing vegetable oils and fats")
    countries = ("A", "B")
    z = np.arange(1, 37, dtype=float).reshape(6, 6) / 1000
    y = np.arange(1, 13, dtype=float).reshape(6, 2) / 10
    y[0, 1] = -0.1
    q = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])
    for matrix, values, source in zip(("Z", "Y", "Q", "GHG"), (z, y, q, q * 2), config["sources"], strict=True):
        entry = config["ghg_extension"]["source"] if matrix == "GHG" else config["matrices"][matrix]
        entry["shape"] = list(values.shape)
        source["sha256"] = _write_npz(Path(source["path"]), entry["variable"], values)
    config["dimensions"]["sector_country"] = 6
    config["labels"] = {
        "sector_country": [[country, sector] for country in countries for sector in sectors],
        "final_demand": [[country, "FinalDemand_Total"] for country in countries],
        "stressor": ["Value added [Mio Euro]"],
    }

    def build(name="base", **label_updates):
        path = tmp_path / f"{name}.h5"
        receipt = tmp_path / f"{name}-receipt.json"
        build_base_from_config({**config, "labels": {**config["labels"], **label_updates}}, path, receipt)
        return path, receipt

    return build, z, y, q[0], sectors, countries


def test_project_parent_accounts_from_receipted_raw_build(parent_base):
    from rex3_vegetable_oil_builder.parent_baseline import load_parent_baseline

    build, z, y, va, sectors, countries = parent_base
    path, receipt = build()
    original = path.read_bytes()
    result = load_parent_baseline(path, receipt, allow_test_fixture=True, rows_per_block=2)
    np.testing.assert_array_equal(result.oil_rows_z, z[[0, 2, 3, 5], :].reshape(2, 2, 6))
    np.testing.assert_array_equal(result.oil_rows_y, y[[0, 2, 3, 5], :].reshape(2, 2, 2))
    np.testing.assert_array_equal(result.processing_columns_z, z[:, [2, 5]])
    np.testing.assert_array_equal(result.value_added, va.reshape(2, 3))
    np.testing.assert_allclose(result.output, (z.sum(axis=1) + y.sum(axis=1)).reshape(2, 3))
    np.testing.assert_allclose(result.intermediate_column_total, z.sum(axis=0).reshape(2, 3))
    np.testing.assert_allclose(result.column_gap.ravel(), z.sum(axis=1) + y.sum(axis=1) - z.sum(axis=0) - va)
    assert result.countries == countries
    assert result.parent_sectors == sectors
    assert len(result.base_sha256) == 64
    assert path.read_bytes() == original


def test_refuse_test_fixture_without_opt_in(parent_base):
    from rex3_vegetable_oil_builder.parent_baseline import load_parent_baseline

    path, receipt = parent_base[0]()
    with pytest.raises(SourceInputError, match="explicit opt-in"):
        load_parent_baseline(path, receipt)


def test_refuse_base_that_no_longer_matches_receipt(parent_base):
    from rex3_vegetable_oil_builder.parent_baseline import load_parent_baseline

    path, receipt = parent_base[0]()
    with h5py.File(path, "r+") as handle:
        handle["mrio_data/Z/values"][0, 0] += 1
    with pytest.raises(SourceInputError, match="does not match"):
        load_parent_baseline(path, receipt, allow_test_fixture=True)


def test_refuse_inconsistent_sector_order_across_country_blocks(parent_base):
    from rex3_vegetable_oil_builder.parent_baseline import load_parent_baseline

    build, _, _, _, (oilseed, energy, processing), _ = parent_base
    path, receipt = build(sector_country=[("A", oilseed), ("A", energy), ("A", processing),
                                          ("B", processing), ("B", energy), ("B", oilseed)])
    with pytest.raises(SourceInputError, match="identical parent sector order"):
        load_parent_baseline(path, receipt, allow_test_fixture=True)


def test_refuse_reversed_final_demand_order(parent_base):
    from rex3_vegetable_oil_builder.parent_baseline import load_parent_baseline

    path, receipt = parent_base[0](final_demand=[("B", "FinalDemand_Total"), ("A", "FinalDemand_Total")])
    with pytest.raises(SourceInputError, match="final-demand countries"):
        load_parent_baseline(path, receipt, allow_test_fixture=True)


def test_refuse_receipted_base_without_value_added(parent_base):
    from rex3_vegetable_oil_builder.parent_baseline import load_parent_baseline

    path, receipt = parent_base[0](stressor=["synthetic-stressor"])
    with pytest.raises(SourceInputError, match="value added"):
        load_parent_baseline(path, receipt, allow_test_fixture=True)


def test_refuse_receipted_base_without_unsplit_oil_parent(parent_base):
    from rex3_vegetable_oil_builder.parent_baseline import load_parent_baseline

    build, _, _, _, (oilseed, energy, processing), countries = parent_base
    labels = [(country, sector) for country in countries for sector in (oilseed, energy, processing + "::palm")]
    path, receipt = build(sector_country=labels)
    with pytest.raises(SourceInputError, match="unsplit oil parent"):
        load_parent_baseline(path, receipt, allow_test_fixture=True)
