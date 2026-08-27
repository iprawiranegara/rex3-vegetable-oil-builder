import csv
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from rex3_vegetable_oil_builder.allocation_import import (
    import_allocation_rows,
    iter_allocation_source_rows,
    write_imported_allocation,
)
from rex3_vegetable_oil_builder.errors import AllocationError
from rex3_vegetable_oil_builder.release_maps import load_release_map_bindings


def _small_country_entries() -> list[dict[str, object]]:
    return [
        {
            "rex3_country_name": "A",
            "faostat_area_code": 1,
            "resolution_status": "mapped",
        },
        {
            "rex3_country_name": "B",
            "faostat_area_code": 2,
            "resolution_status": "mapped",
        },
    ]


def _item(
    namespace: str,
    item_id: str,
    oil_type: str,
) -> dict[str, object]:
    return {
        "source_namespace": namespace,
        "source_item_id": item_id,
        "source_code_system": "FAOSTAT item code",
        "parent_sector": (
            "cultivation-oil-seeds"
            if namespace == "faostat-production"
            else "processing-vegetable-oils-fats"
        ),
        "parent_sector_label": "public test parent",
        "oil_type": oil_type,
        "allocation_factor": 1.0,
        "status": "included",
    }


def _small_item_entries() -> list[dict[str, object]]:
    return [
        _item("faostat-production", "254", "palm"),
        _item("faostat-production", "236", "soybean"),
        _item("faostat-trade", "257", "palm"),
        _item("faostat-trade", "237", "soybean"),
    ]


def _trade_row(reporter: str, partner: str) -> dict[str, str]:
    return {
        "Reporter Country Code": reporter,
        "Partner Country Code": partner,
        "Item Code": "257",
        "Element": "Export Quantity",
        "Year": "2022",
        "Unit": "t",
        "Value": "10",
        "Flag": "A",
    }


def _production_row(area: str) -> dict[str, str]:
    return {
        "Area Code": area,
        "Item Code": "254",
        "Element": "Production",
        "Year": "2022",
        "Unit": "t",
        "Value": "4",
        "Flag": "A",
    }


def _full_production_row(
    area: str,
    *,
    item_code: str = "254",
    element: str = "Production",
    year: str = "2022",
    unit: str = "t",
) -> dict[str, str]:
    row = _production_row(area)
    row.update(
        {
            "Area Code (M49)": "001",
            "Area": "Full source area",
            "Item Code (CPC)": "0111",
            "Item": "Full source item",
            "Element Code": "5510",
            "Year Code": year,
            "Note": "",
        }
    )
    row["Item Code"] = item_code
    row["Element"] = element
    row["Year"] = year
    row["Unit"] = unit
    return row


def _full_trade_row(
    reporter: str,
    partner: str,
    *,
    item_code: str = "257",
    element: str = "Export Quantity",
    year: str = "2022",
    unit: str = "t",
) -> dict[str, str]:
    row = _trade_row(reporter, partner)
    row.update(
        {
            "Reporter Country Code (M49)": "001",
            "Reporter Countries": "Full source reporter",
            "Partner Country Code (M49)": "002",
            "Partner Countries": "Full source partner",
            "Item Code (CPC)": "0111",
            "Item": "Full source item",
            "Element Code": "5910",
            "Year Code": year,
        }
    )
    row["Item Code"] = item_code
    row["Element"] = element
    row["Year"] = year
    row["Unit"] = unit
    return row


def test_import_rows_maps_codes_and_generates_sparse_item_zeros() -> None:
    result = import_allocation_rows(
        trade_rows=[_trade_row("1", "2"), _trade_row("2", "1")],
        production_rows=[_production_row("1"), _production_row("2")],
        country_entries=_small_country_entries(),
        item_entries=_small_item_entries(),
    )

    assert result.trade_rows[0] == {
        "exporter": "A",
        "importer": "B",
        "parent_sector": "cultivation-oil-seeds",
        "oil_type": "palm",
        "value": "10",
    }
    assert result.production_rows[0] == {
        "country": "A",
        "parent_sector": "cultivation-oil-seeds",
        "oil_type": "palm",
        "value": "4",
    }
    assert result.audit["generated_zero_rows"] == 4


def test_import_rows_selects_the_declared_scope_from_full_faostat_rows() -> None:
    """Official bulk rows outside the declared 2022 allocation scope are ignored."""

    result = import_allocation_rows(
        trade_rows=[
            _full_trade_row("1", "2"),
            _full_trade_row("2", "1"),
            _full_trade_row("1", "2", item_code="999"),
            _full_trade_row("999", "2"),
            _full_trade_row("1", "2", element="Import Quantity"),
            _full_trade_row("1", "2", year="2021"),
        ],
        production_rows=[
            _full_production_row("1"),
            _full_production_row("2"),
            _full_production_row("1", item_code="999"),
            _full_production_row("999"),
            _full_production_row("1", element="Area harvested", unit="ha"),
            _full_production_row("1", year="2021"),
        ],
        country_entries=_small_country_entries(),
        item_entries=_small_item_entries(),
    )

    assert result.audit["production_source_rows"] == 2
    assert result.audit["trade_source_rows"] == 2
    assert result.trade_rows[0]["value"] == "10"
    assert result.production_rows[0]["value"] == "4"


def test_import_rows_ignores_a_blank_value_outside_the_declared_scope() -> None:
    """A missing value outside the selected scope does not invalidate a bulk file."""

    ignored_production = _full_production_row("999")
    ignored_production["Value"] = ""
    ignored_trade = _full_trade_row("999", "2")
    ignored_trade["Value"] = ""
    result = import_allocation_rows(
        trade_rows=[_full_trade_row("1", "2"), _full_trade_row("2", "1"), ignored_trade],
        production_rows=[_full_production_row("1"), _full_production_row("2"), ignored_production],
        country_entries=_small_country_entries(),
        item_entries=_small_item_entries(),
    )

    assert result.audit["production_source_rows"] == 2
    assert result.audit["trade_source_rows"] == 2


def test_iter_allocation_source_rows_reads_a_full_source_without_materializing_it(
    tmp_path: Path,
) -> None:
    """The CLI can stream a large official CSV through the scope selector."""

    source_path = tmp_path / "production.csv"
    expected = _full_production_row("1")
    with source_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(expected))
        writer.writeheader()
        writer.writerow(expected)

    rows = iter_allocation_source_rows(source_path)

    assert tuple(rows) == (expected,)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Item Code", "999"),
        ("Element", "Import Quantity"),
        ("Unit", "kg"),
        ("Reporter Country Code", "999"),
    ],
)
def test_import_rows_rejects_undeclared_source_values(
    field: str, value: str
) -> None:
    row = _trade_row("1", "2")
    row[field] = value

    with pytest.raises(AllocationError):
        import_allocation_rows(
            trade_rows=[row],
            production_rows=[_production_row("1"), _production_row("2")],
            country_entries=_small_country_entries(),
            item_entries=_small_item_entries(),
        )


def test_import_rows_rejects_a_key_without_positive_source_mass() -> None:
    with pytest.raises(AllocationError, match="positive total"):
        import_allocation_rows(
            trade_rows=[],
            production_rows=[_production_row("1"), _production_row("2")],
            country_entries=_small_country_entries(),
            item_entries=_small_item_entries(),
        )


def test_import_rows_allows_a_blank_optional_flag() -> None:
    trade_rows = [_trade_row("1", "2"), _trade_row("2", "1")]
    production_rows = [_production_row("1"), _production_row("2")]
    for row in [*trade_rows, *production_rows]:
        row["Flag"] = ""

    result = import_allocation_rows(
        trade_rows=trade_rows,
        production_rows=production_rows,
        country_entries=_small_country_entries(),
        item_entries=_small_item_entries(),
    )

    assert result.audit["production_flags"] == {}
    assert result.audit["trade_flags"] == {}


def _import_result():
    return import_allocation_rows(
        trade_rows=[_trade_row("1", "2"), _trade_row("2", "1")],
        production_rows=[_production_row("1"), _production_row("2")],
        country_entries=_small_country_entries(),
        item_entries=_small_item_entries(),
    )


def _source_identities() -> dict[str, dict[str, str]]:
    return {
        "production": {
            "source_id": "faostat-crop-production",
            "file_name": "production-source.csv",
            "sha256": "a" * 64,
        },
        "trade": {
            "source_id": "faostat-detailed-trade-matrix",
            "file_name": "trade-source.csv",
            "sha256": "b" * 64,
        },
    }


def _map_bindings() -> dict[str, object]:
    release_dir = Path(__file__).parents[1] / "release"
    return load_release_map_bindings(release_dir, release_version="0.1.0")


def test_write_imported_allocation_is_portable(tmp_path: Path) -> None:
    artifacts = write_imported_allocation(
        tmp_path,
        _import_result(),
        _source_identities(),
        _map_bindings(),
    )

    receipt = json.loads(artifacts.receipt_path.read_text(encoding="utf-8"))
    assert set(receipt) == {
        "receipt_schema",
        "sources",
        "maps",
        "selection",
        "rows",
        "flags",
        "artifacts",
    }
    assert str(tmp_path) not in json.dumps(receipt)
    assert receipt["artifacts"] == {
        "production_allocation": "production-allocation.csv",
        "trade_allocation": "trade-allocation.csv",
    }
    assert artifacts.trade_path.name == "trade-allocation.csv"
    assert artifacts.production_path.name == "production-allocation.csv"


def test_allocation_import_receipt_matches_its_public_schema(tmp_path: Path) -> None:
    artifacts = write_imported_allocation(
        tmp_path,
        _import_result(),
        _source_identities(),
        _map_bindings(),
    )

    schema = json.loads(
        (Path(__file__).parents[1] / "release" / "allocation-import-receipt.schema.json").read_text(
            encoding="utf-8"
        )
    )
    receipt = json.loads(artifacts.receipt_path.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(receipt)
