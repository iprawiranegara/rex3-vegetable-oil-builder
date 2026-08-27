from itertools import permutations, product
import json
from pathlib import Path

import numpy as np
import pytest

from rex3_vegetable_oil_builder.allocation_records import (
    PUBLIC_OIL_TYPES,
    PUBLIC_PARENT_SECTORS,
    validate_country_concordance,
    validate_item_map,
    validate_release_maps,
    prepare_weights,
)
from rex3_vegetable_oil_builder.errors import AllocationError


COUNTRIES = ("A", "B")


def _rows(
    countries: tuple[str, ...] = COUNTRIES,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    trade_rows: list[dict[str, str]] = []
    for exporter, importer, parent, oil in product(
        countries, countries, PUBLIC_PARENT_SECTORS, PUBLIC_OIL_TYPES
    ):
        if exporter == importer:
            continue
        trade_rows.append(
            {
                "exporter": exporter,
                "importer": importer,
                "parent_sector": parent,
                "oil_type": oil,
                "value": str(1 + PUBLIC_OIL_TYPES.index(oil)),
            }
        )

    production_rows: list[dict[str, str]] = []
    for country, parent, oil in product(
        countries, PUBLIC_PARENT_SECTORS, PUBLIC_OIL_TYPES
    ):
        production_rows.append(
            {
                "country": country,
                "parent_sector": parent,
                "oil_type": oil,
                "value": str(1 + PUBLIC_OIL_TYPES.index(oil)),
            }
        )
    return trade_rows, production_rows


def test_prepare_weights_returns_strict_width_and_public_oil_order() -> None:
    trade_rows, production_rows = _rows()
    weights = prepare_weights(trade_rows, production_rows, countries=COUNTRIES)

    assert weights.domestic_oilseed.shape == (2, 5)
    assert weights.bilateral_oilseed.shape == (2, 2, 5)
    assert weights.domestic_vegetable_oil.shape == (2, 5)
    assert weights.bilateral_vegetable_oil.shape == (2, 2, 5)
    np.testing.assert_allclose(
        weights.domestic_oilseed[0], np.array([1, 2, 3, 4, 5]) / 15
    )
    np.testing.assert_allclose(
        weights.bilateral_vegetable_oil[0, 1], np.array([1, 2, 3, 4, 5]) / 15
    )
    np.testing.assert_allclose(weights.bilateral_oilseed[:, :, :], weights.bilateral_vegetable_oil)


@pytest.mark.parametrize(
    "field,value",
    [("oil_type", "unknown-oil"), ("parent_sector", "unknown-sector")],
)
def test_prepare_weights_rejects_unknown_categories(field: str, value: str) -> None:
    trade_rows, production_rows = _rows()
    trade_rows[0][field] = value
    with pytest.raises(AllocationError, match="unknown"):
        prepare_weights(trade_rows, production_rows, countries=COUNTRIES)


@pytest.mark.parametrize(
    "field,value",
    [("oil_type", "unknown-oil"), ("parent_sector", "unknown-sector")],
)
def test_prepare_weights_rejects_unknown_categories_in_production(
    field: str, value: str
) -> None:
    trade_rows, production_rows = _rows()
    production_rows[0][field] = value
    with pytest.raises(AllocationError, match="unknown"):
        prepare_weights(trade_rows, production_rows, countries=COUNTRIES)


def test_prepare_weights_rejects_duplicate_keys() -> None:
    trade_rows, production_rows = _rows()
    trade_rows.append(dict(trade_rows[0]))
    with pytest.raises(AllocationError, match="duplicate"):
        prepare_weights(trade_rows, production_rows, countries=COUNTRIES)


def test_prepare_weights_rejects_duplicate_production_keys() -> None:
    trade_rows, production_rows = _rows()
    production_rows.append(dict(production_rows[0]))
    with pytest.raises(AllocationError, match="duplicate"):
        prepare_weights(trade_rows, production_rows, countries=COUNTRIES)


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "", "not-a-number"])
def test_prepare_weights_rejects_bad_numeric_values(value: str) -> None:
    trade_rows, production_rows = _rows()
    trade_rows[0]["value"] = value
    with pytest.raises(AllocationError, match="value"):
        prepare_weights(trade_rows, production_rows, countries=COUNTRIES)


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "", "not-a-number"])
def test_prepare_weights_rejects_bad_production_numeric_values(value: str) -> None:
    trade_rows, production_rows = _rows()
    production_rows[0]["value"] = value
    with pytest.raises(AllocationError, match="value"):
        prepare_weights(trade_rows, production_rows, countries=COUNTRIES)


def test_prepare_weights_rejects_country_outside_declared_tuple() -> None:
    trade_rows, production_rows = _rows()
    trade_rows[0]["exporter"] = "C"
    with pytest.raises(AllocationError, match="country"):
        prepare_weights(trade_rows, production_rows, countries=COUNTRIES)


def test_prepare_weights_rejects_production_country_outside_declared_tuple() -> None:
    trade_rows, production_rows = _rows()
    production_rows[0]["country"] = "C"
    with pytest.raises(AllocationError, match="country"):
        prepare_weights(trade_rows, production_rows, countries=COUNTRIES)


@pytest.mark.parametrize("unavailable", ["Former USSR", "Netherlands Antilles"])
def test_prepare_weights_rejects_unavailable_country_source_rows(unavailable: str) -> None:
    trade_rows, production_rows = _rows()
    for row in trade_rows:
        if row["exporter"] == "A":
            row["exporter"] = unavailable
        if row["importer"] == "A":
            row["importer"] = unavailable
    for row in production_rows:
        if row["country"] == "A":
            row["country"] = unavailable
    with pytest.raises(AllocationError, match="unavailable"):
        prepare_weights(trade_rows, production_rows, countries=(unavailable, "B"))


def test_prepare_weights_zeroes_declared_unavailable_country_gaps() -> None:
    source_countries = ("A", "B")
    country_order = ("A", "Former USSR", "B")
    trade_rows, production_rows = _rows(source_countries)

    weights = prepare_weights(trade_rows, production_rows, countries=country_order)

    unavailable_position = 1
    assert np.all(weights.domestic_oilseed[unavailable_position] == 0.0)
    assert np.all(weights.domestic_vegetable_oil[unavailable_position] == 0.0)
    assert np.all(weights.bilateral_oilseed[unavailable_position, :, :] == 0.0)
    assert np.all(weights.bilateral_oilseed[:, unavailable_position, :] == 0.0)
    assert np.all(weights.bilateral_vegetable_oil[unavailable_position, :, :] == 0.0)
    assert np.all(weights.bilateral_vegetable_oil[:, unavailable_position, :] == 0.0)


@pytest.mark.parametrize("kind", ["trade_missing", "production_missing", "trade_extra", "production_extra"])
def test_prepare_weights_rejects_malformed_row_field_mappings(kind: str) -> None:
    trade_rows, production_rows = _rows()
    if kind == "trade_missing":
        trade_rows[0].pop("value")
    elif kind == "production_missing":
        production_rows[0].pop("value")
    elif kind == "trade_extra":
        trade_rows[0]["extra"] = "not allowed"
    else:
        production_rows[0]["extra"] = "not allowed"
    with pytest.raises(AllocationError, match="field"):
        prepare_weights(trade_rows, production_rows, countries=COUNTRIES)


@pytest.mark.parametrize("countries", [(), ("A", "A"), ["A", "B"], {"A", "B"}, "AB"])
def test_prepare_weights_rejects_non_tuple_or_invalid_country_declarations(countries) -> None:
    trade_rows, production_rows = _rows()
    with pytest.raises(AllocationError, match="countries"):
        prepare_weights(trade_rows, production_rows, countries=countries)


def test_prepare_weights_fails_closed_when_a_required_row_is_missing() -> None:
    trade_rows, production_rows = _rows()
    production_rows.pop()
    with pytest.raises(AllocationError, match="coverage"):
        prepare_weights(trade_rows, production_rows, countries=COUNTRIES)


def test_prepare_weights_rejects_nonzero_diagonal_trade_rows() -> None:
    trade_rows, production_rows = _rows()
    trade_rows.append(
        {
            "exporter": "A",
            "importer": "A",
            "parent_sector": PUBLIC_PARENT_SECTORS[0],
            "oil_type": "palm",
            "value": "1",
        }
    )
    with pytest.raises(AllocationError, match="diagonal"):
        prepare_weights(trade_rows, production_rows, countries=COUNTRIES)


def test_prepare_weights_rejects_zero_total_for_a_share_vector() -> None:
    trade_rows, production_rows = _rows()
    for row in production_rows:
        if row["country"] == "A" and row["parent_sector"] == PUBLIC_PARENT_SECTORS[0]:
            row["value"] = "0"
    with pytest.raises(AllocationError, match="positive"):
        prepare_weights(trade_rows, production_rows, countries=COUNTRIES)


@pytest.mark.parametrize(
    "value",
    [
        "1_000",
        True,
        np.bool_(True),
        np.array(1.0),
        1.0,
        b"1.0",
    ],
)
def test_prepare_weights_accepts_only_canonical_csv_numeric_strings(value) -> None:
    trade_rows, production_rows = _rows()
    trade_rows[0]["value"] = value
    with pytest.raises(AllocationError, match="value"):
        prepare_weights(trade_rows, production_rows, countries=COUNTRIES)


def _release_map(name: str) -> dict[str, object]:
    release_dir = Path(__file__).resolve().parents[1] / "release"
    return json.loads((release_dir / name).read_text(encoding="utf-8"))


def test_grounded_release_maps_validate() -> None:
    country_map = _release_map("country-concordance.json")
    item_map = _release_map("item-map.json")
    assert validate_country_concordance(country_map) is country_map
    assert validate_item_map(item_map) is item_map
    assert validate_release_maps(country_map, item_map) == (country_map, item_map)


@pytest.mark.parametrize("mutation", ["duplicate", "bad_count", "bad_null"])
def test_country_map_validator_rejects_mutated_public_contract(mutation: str) -> None:
    payload = _release_map("country-concordance.json")
    if mutation == "duplicate":
        payload["entries"][1]["rex3_country_index"] = payload["entries"][0]["rex3_country_index"]
    elif mutation == "bad_count":
        payload["expected_row_count"] += 1
    else:
        payload["entries"][0]["faostat_country_name"] = None
    with pytest.raises(AllocationError):
        validate_country_concordance(payload)


@pytest.mark.parametrize("mutation", ["duplicate", "bad_count", "bad_parent", "bad_oil", "missing_exclusion"])
def test_item_map_validator_rejects_mutated_public_contract(mutation: str) -> None:
    payload = _release_map("item-map.json")
    if mutation == "duplicate":
        payload["entries"][1]["source_item_id"] = payload["entries"][0]["source_item_id"]
        payload["entries"][1]["source_namespace"] = payload["entries"][0]["source_namespace"]
    elif mutation == "bad_count":
        payload["included_entry_count"] += 1
    elif mutation == "bad_parent":
        payload["entries"][0]["parent_sector"] = "unknown-parent"
    elif mutation == "bad_oil":
        payload["entries"][0]["oil_type"] = "unknown-oil"
    else:
        payload["entries"] = [entry for entry in payload["entries"] if entry["source_item_id"] != "1276"]
    with pytest.raises(AllocationError):
        validate_item_map(payload)


@pytest.mark.parametrize("mutation", ["top_local", "entry_local", "excluded_non_public", "top_unknown", "entry_unknown"])
def test_release_map_validator_rejects_non_public_fields(mutation: str) -> None:
    payload = _release_map("item-map.json")
    if mutation == "top_local":
        payload["local_path"] = "release/item-map.json"
    elif mutation == "entry_local":
        payload["entries"][0]["local_path"] = "source.csv"
    elif mutation == "excluded_non_public":
        payload["entries"][-1]["non_public_note"] = "provenance"
    elif mutation == "top_unknown":
        payload["unexpected"] = "value"
    else:
        payload["entries"][0]["unexpected"] = "value"
    with pytest.raises(AllocationError):
        validate_item_map(payload)


@pytest.mark.parametrize("mutation", ["code", "factor", "system", "include", "exclude"])
def test_item_map_validator_enforces_declared_item_coverage(mutation: str) -> None:
    payload = _release_map("item-map.json")
    if mutation == "code":
        payload["entries"][0]["source_item_id"] = "999"
    elif mutation == "factor":
        next(entry for entry in payload["entries"] if entry["source_item_id"] == "328")["allocation_factor"] = 1.0
    elif mutation == "system":
        payload["entries"][0]["source_code_system"] = "HS"
    elif mutation == "include":
        payload["entries"] = [entry for entry in payload["entries"] if entry["source_item_id"] != "254"]
        payload["expected_entry_count"] -= 1
    else:
        payload["entries"] = [entry for entry in payload["entries"] if entry["source_item_id"] != "1277"]
        payload["expected_entry_count"] -= 1
    with pytest.raises(AllocationError):
        validate_item_map(payload)


def test_item_map_uses_faostat_codes_for_trade_entries() -> None:
    payload = _release_map("item-map.json")
    trade = [
        entry
        for entry in payload["entries"]
        if entry["source_namespace"] == "faostat-trade"
    ]

    assert {entry["source_code_system"] for entry in trade} == {
        "FAOSTAT item code"
    }
    assert {
        entry["source_item_id"]
        for entry in trade
        if entry["status"] == "included"
    } == {
        "257",
        "258",
        "237",
        "238",
        "268",
        "271",
        "244",
        "261",
        "340",
        "334",
        "266",
        "290",
        "245",
        "341",
    }


@pytest.mark.parametrize("index_values", [[2, 3], [1, 2]])
def test_country_map_validator_requires_exact_public_index_domain(index_values) -> None:
    payload = _release_map("country-concordance.json")
    if index_values == [2, 3]:
        for entry in payload["entries"]:
            entry["rex3_country_index"] += 1
    else:
        payload["entries"][0]["rex3_country_index"] = np.int64(1)
    with pytest.raises(AllocationError):
        validate_country_concordance(payload)


def test_country_map_validator_rejects_unknown_top_level_or_entry_fields() -> None:
    payload = _release_map("country-concordance.json")
    payload["local_path"] = "country-concordance.json"
    with pytest.raises(AllocationError):
        validate_country_concordance(payload)


@pytest.mark.parametrize("field", ["required_fields", "nullable_fields", "unique_fields"])
@pytest.mark.parametrize("bad_value", [None, "not-a-sequence", 1])
def test_country_map_validator_rejects_malformed_sequence_metadata(field: str, bad_value) -> None:
    payload = _release_map("country-concordance.json")
    payload[field] = bad_value
    with pytest.raises(AllocationError):
        validate_country_concordance(payload)


@pytest.mark.parametrize("field", ["expected_row_count", "published_row_count", "fully_mapped_row_count", "unresolved_row_count", "faostat_name_count", "faostat_area_code_count", "m49_code_count"])
@pytest.mark.parametrize("bad_value", [189.0, True, np.int64(189)])
def test_country_map_validator_rejects_non_json_integer_counts(field: str, bad_value) -> None:
    payload = _release_map("country-concordance.json")
    payload[field] = bad_value
    with pytest.raises(AllocationError):
        validate_country_concordance(payload)


@pytest.mark.parametrize("field", ["required_fields_for_included", "unique_fields", "allowed_parent_sectors", "allowed_oil_types"])
@pytest.mark.parametrize("bad_value", [None, "not-a-sequence", 1])
def test_item_map_validator_rejects_malformed_sequence_metadata(field: str, bad_value) -> None:
    payload = _release_map("item-map.json")
    payload[field] = bad_value
    with pytest.raises(AllocationError):
        validate_item_map(payload)


@pytest.mark.parametrize("field", ["expected_entry_count", "included_entry_count", "excluded_entry_count"])
@pytest.mark.parametrize("bad_value", [33.0, True, np.int64(33)])
def test_item_map_validator_rejects_non_json_integer_counts(field: str, bad_value) -> None:
    payload = _release_map("item-map.json")
    payload[field] = bad_value
    with pytest.raises(AllocationError):
        validate_item_map(payload)


@pytest.mark.parametrize(
    "field,mutation",
    [
        ("rex3_country_index", {"type": "number", "minimum": 1}),
        ("rex3_country_index", {"type": "integer", "minimum": 0}),
        ("m49_code", {"type": ["string", "null"], "pattern": "[0-9]+"}),
        ("faostat_area_code", {"type": ["string", "null"], "minimum": 1}),
    ],
)
def test_country_map_validator_rejects_schema_contract_mutations(field: str, mutation: dict[str, object]) -> None:
    payload = _release_map("country-concordance.json")
    payload["entry_schema"]["properties"][field] = mutation
    with pytest.raises(AllocationError):
        validate_country_concordance(payload)


def test_country_map_validator_rejects_malformed_entry_schema_required() -> None:
    payload = _release_map("country-concordance.json")
    payload["entry_schema"]["required"] = None
    with pytest.raises(AllocationError):
        validate_country_concordance(payload)
    payload = _release_map("country-concordance.json")
    payload["entries"][0]["provenance"] = "mapping"
    with pytest.raises(AllocationError):
        validate_country_concordance(payload)
