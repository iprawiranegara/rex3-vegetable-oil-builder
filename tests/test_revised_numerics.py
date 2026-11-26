"""Numerical regression checks for the public revised calculation modules."""

import numpy as np
import pandas as pd
import pytest

from rex3_vegetable_oil_builder.revised.markup import (
    apply_refining_yields,
    pair_crude_values,
    product_markups,
    refining_yield_factor,
    weighted_side_markups,
)
from rex3_vegetable_oil_builder.revised.routing import (
    route_processing_inputs,
    size_processing_children,
    tag_floored_column_targets,
)


def test_feedstock_first_child_sizing_keeps_export_floor_and_allocates_need_first():
    pool = np.array([40.0, 60.0])
    exports = np.array([10.0, 20.0])
    committed = np.array([5.0, 10.0])
    result = size_processing_children(pool, exports, committed, 55.0, 100.0,
                                      "c_r1_export_floor", free_split="feedstock_first")
    assert result.status == "PASS"
    np.testing.assert_allclose(result.output, [40.0, 60.0])
    assert result.diagnostics["free_split"] == "feedstock_first"
    assert result.output.sum() == pytest.approx(100.0)


def test_fixed_crude_tags_floor_child_column_targets():
    result = tag_floored_column_targets([0.2, 0.8], 100.0, [30.0, 10.0])
    assert result["status"] == "TAG_FLOOR_BINDING"
    np.testing.assert_allclose(result["targets"], [30.0, 70.0])
    assert sum(result["targets"]) == pytest.approx(100.0)


def test_ipf_routing_preserves_row_and_column_margins_with_tags():
    rows = np.array([40.0, 60.0])
    columns = np.array([50.0, 50.0])
    tags = np.array([[10.0, 0.0], [0.0, 10.0]])
    result = route_processing_inputs(rows, columns, tags, np.array([0, 1]))
    assert result.status == "PASS"
    np.testing.assert_allclose(result.cells.sum(axis=1), rows, atol=1e-10)
    np.testing.assert_allclose(result.cells.sum(axis=0), columns, atol=1e-10)
    assert result.cells[0, 0] >= tags[0, 0]


def test_refining_yield_is_applied_before_crude_value_weighting():
    products = {
        "151110": {"export": {"available": True, "markup": 0.2}, "import": {"available": True, "markup": 0.1}},
        "151190": {"export": {"available": True, "markup": 0.0}, "import": {"available": True, "markup": 0.0}},
    }
    yields = {"151110": {"crude_per_refined": 1.055, "coproduct_t_per_t_refined": 0.04903, "coproduct_price_ratio": 0.80496}}
    adjusted = apply_refining_yields(products, yields)
    factor = refining_yield_factor(yields["151110"])
    assert adjusted["151110"]["export"]["markup"] == pytest.approx(factor * 1.2 - 1.0)
    weighted, report = weighted_side_markups({"151110": 3.0}, adjusted)
    assert weighted["export"] == pytest.approx(factor * 1.2 - 1.0)
    assert report["weights_usd"]["151110"] == 3.0


def test_product_markup_retains_missing_side_as_missing_not_zero():
    status = {"world_unit_values": {"151110": {"export": {"value_usd": 2.0, "net_weight_kg": 1.0}}}}
    result = product_markups(status, ["151110"])
    assert result["151110"]["export"]["available"] is False
    assert result["151110"]["import"]["available"] is False


def test_pair_crude_weights_must_reproduce_form_bridge_numerator():
    bridge = pd.DataFrame([{"exporter_m49": "001", "importer_m49": "002", "oil_type": "palm",
                            "fallback_level": "importer_pair", "crude_numerator_usd": 5.0}])
    trade = pd.DataFrame([{"reporter_m49": "002", "partner_m49": "001", "hs6": "151110",
                           "flow": "import", "primary_value_usd": 4.0}])
    world = pd.DataFrame(columns=["reporter_m49", "partner_m49", "hs6", "flow", "primary_value_usd"])
    with pytest.raises(ValueError, match="do not reproduce"):
        pair_crude_values(bridge, trade, world, {"palm": ("151110",), "soybean": (), "sunflower": (), "rapeseed": (), "other": ()})
