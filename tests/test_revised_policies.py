"""Regression tests for the revised scenario's declared numerical policies."""

import numpy as np
import pytest

from rex3_vegetable_oil_builder.revised.policies import (
    correct_extraction_tensor,
    derive_extraction_weights,
    extraction_ratio,
    incremental_recipe,
    refining_assumptions,
    scale_direct_accounts,
    satellite_policy,
)


def test_revised_tensor_changes_only_l4_and_inherited_l3_branches():
    tensor = {
        "W_s5": np.full((2, 2, 5), 0.2),
        "D_s5": np.full((2, 5), 0.2),
        "lvl_s5": np.array([[-1, 4], [2, -1]]),
        "Dlvl_s5": np.array([4, 2]),
    }
    weights = np.array([0.5, 0.5, 0.0, 0.0, 0.0])
    result, report = correct_extraction_tensor(tensor, ["A", "B"], {"A": weights})
    np.testing.assert_array_equal(result["W_s5"][0, 1], weights)
    np.testing.assert_array_equal(result["D_s5"][0], weights)
    np.testing.assert_array_equal(result["W_s5"][1, 0], tensor["W_s5"][1, 0])
    np.testing.assert_array_equal(tensor["D_s5"][0], np.full(5, 0.2))
    assert report["changed_vectors"] == 2


def test_extraction_weights_are_derived_and_missing_components_remain_omissions():
    observations = [
        {"dataset": "SUA", "area": "A", "item_code": "244", "element_code": "5510", "value": 11, "unit": "t", "flag": "I"},
        {"dataset": "SUA", "area": "A", "item_code": "242", "element_code": "5023", "value": 74, "unit": "t", "flag": "E"},
        {"dataset": "QCL", "area": "World", "item_code": "257", "element_code": "5510", "value": 20, "unit": "t", "flag": "E"},
        {"dataset": "QCL", "area": "World", "item_code": "254", "element_code": "5510", "value": 100, "unit": "t", "flag": "E"},
    ]
    exposure = [
        {"country": "A", "faostat_country": "A", "crop": "groundnut", "oil": "other", "production_t": 100, "seed_cotton_allocation": 1.0},
        {"country": "A", "faostat_country": "A", "crop": "unmapped", "oil": "other", "production_t": 50, "seed_cotton_allocation": 1.0},
    ]
    weights, details = derive_extraction_weights(exposure, observations, ["A", "B"], {
        "W_s5": np.array([[[0.2] * 5, [0.2] * 5], [[0.2] * 5, [0.2] * 5]]),
        "D_s5": np.full((2, 5), 0.2),
        "lvl_s5": np.array([[4, 4], [2, 2]]),
        "Dlvl_s5": np.array([4, 2]),
    })
    np.testing.assert_allclose(weights["A"], [0, 0, 0, 0, 1])
    assert details[0]["status"] == "PARTIAL_COMPOSITION_PROXY"
    assert details[0]["omissions"][0]["status"] == "OMITTED_UNQUANTIFIED"
    assert details[0]["missing_contributions_not_zero"] is True
    assert "B" not in weights


def test_extraction_uses_country_then_world_ratios_and_preserves_coconut_chain():
    records = [
        {"area": "A", "item_code": "244", "element_code": "5510", "value": 11, "unit": "t", "flag": "I"},
        {"area": "A", "item_code": "242", "element_code": "5023", "value": 74, "unit": "t", "flag": "E"},
        {"area": "World", "item_code": "290", "element_code": "5510", "value": 9, "unit": "t", "flag": "E"},
        {"area": "World", "item_code": "289", "element_code": "5023", "value": 20, "unit": "t", "flag": "E"},
    ]
    assert extraction_ratio(records, "A", "groundnut")["factor"] == pytest.approx(11 / 74)
    world = extraction_ratio(records, "A", "sesame")
    assert world["factor"] == pytest.approx(0.45)
    assert world["basis"] == "World FAO-derived proxy"
    coconut = [
        {"area": "World", "item_code": i, "element_code": e, "value": v, "unit": "t", "flag": "E"}
        for i, e, v in [("251", "5510", 19), ("249", "5023", 100), ("252", "5510", 63), ("251", "5023", 100)]
    ]
    chain = extraction_ratio(coconut, "A", "coconut")
    assert chain["factor"] == pytest.approx(0.19 * 0.63)
    assert len(chain["links"]) == 2


def test_incremental_recipe_excludes_feedstock_and_preserves_other_coefficients():
    recipe = incremental_recipe(np.array([20.0, 30.0, 4.0, 6.0]), 100.0, (0, 1))
    np.testing.assert_allclose(recipe["coefficients"], [0.0, 0.0, 0.04, 0.06])
    assert recipe["intermediate_share"] == pytest.approx(0.1)


def test_refining_defaults_apply_yield_before_product_weighting():
    assumptions = refining_assumptions()
    assert assumptions["151211"]["crude_per_refined"] == pytest.approx(1.0256 * 1.0101)
    assert assumptions["151110"]["coproduct_t_per_t_refined"] == pytest.approx(0.04903)
    assert assumptions["151321"]["evidence_status"] == "INFERRED process-transfer proxy"
    assert assumptions["151321"]["scenario_range_crude_per_refined"] == [1.0246, 1.055]


def test_satellite_policy_withholds_replacements_without_mutating_parent_accounts():
    source = {"F": np.array([[3.0, 7.0]]), "Q": np.array([[5.0, 11.0]])}
    manifest = [{"target_matrix": "F", "array_row_index": 0, "array_column_index": 1, "value_to_write": 999.0}]
    result, report = satellite_policy(source, manifest)
    np.testing.assert_array_equal(result["F"], source["F"])
    assert result["F"] is not source["F"]
    assert report[0]["retained_value"] == 7.0
    assert report[0]["action"] == "WITHHOLD_INCOMPATIBLE_REPLACEMENT"
    with pytest.raises(ValueError, match="duplicate"):
        satellite_policy(source, manifest + manifest)


def test_added_direct_accounts_scale_without_scaling_value_added():
    accounts = np.array([[10.0, 20.0], [30.0, 40.0]])
    scaled = scale_direct_accounts(accounts, np.array([100.0, 200.0]), np.array([110.0, 250.0]), 1)
    np.testing.assert_allclose(scaled[0], [11.0, 25.0])
    np.testing.assert_array_equal(scaled[1], accounts[1])
    with pytest.raises(ValueError, match="zero-output"):
        scale_direct_accounts(accounts, np.array([0.0, 200.0]), np.array([10.0, 250.0]), 1)
