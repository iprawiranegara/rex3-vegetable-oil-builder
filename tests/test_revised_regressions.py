"""Regression checks for retained-input and bounded-memory adapters."""

import h5py
import numpy as np
import pandas as pd

from rex3_vegetable_oil_builder.revised.workflow import _country_codes
from test_revised_workflow import _source_h5, _input_files, _config
from rex3_vegetable_oil_builder.revised import run


def test_shared_territory_trade_code_preserves_each_source_country():
    mapping = pd.DataFrame({"rex3_country_name": ["Aruba", "Netherlands Antilles"],
                            "m49_code": [533, 533]})
    assert _country_codes(mapping, ("Aruba", "Netherlands Antilles")) == {
        "Aruba": "533", "Netherlands Antilles": "533"}


def test_account_build_never_reads_the_complete_source_transaction_matrix(tmp_path, monkeypatch):
    source = tmp_path / "source.h5"
    countries, parents = _source_h5(source)
    inputs = _input_files(tmp_path / "inputs", source, countries, parents)
    config = _config(tmp_path / "inputs", inputs)
    original = h5py.Dataset.__getitem__

    def guarded(dataset, selection):
        if dataset.name == "/mrio_data/Z/values" and dataset.file.filename == str(source):
            assert selection != slice(None), "complete source Z read violates bounded-memory contract"
        return original(dataset, selection)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", guarded)
    assert run(config, stage="build")["pass"]


def test_zero_output_processor_preserves_parent_input_fallback(tmp_path):
    source = tmp_path / "source.h5"
    countries, parents = _source_h5(source)
    with h5py.File(source, "r+") as handle:
        handle["mrio_data/Z/values"][1, :] = 0.0
        handle["mrio_data/Y/values"][1, :] = 0.0
    inputs = _input_files(tmp_path / "inputs", source, countries, parents)
    config = _config(tmp_path / "inputs", inputs)
    assert run(config, stage="build")["pass"]


def test_large_purchase_recipe_is_retained_as_infeasible_reconstruction(tmp_path):
    source = tmp_path / "source.h5"
    countries, parents = _source_h5(source)
    inputs = _input_files(tmp_path / "inputs", source, countries, parents)
    config = _config(tmp_path / "inputs", inputs)
    from rex3_vegetable_oil_builder.revised import workflow
    original = workflow._recipes
    from unittest.mock import patch
    def high_recipe(projection):
        recipes = original(projection)
        for recipe in recipes.values():
            recipe["intermediate_share"] = 1.2
        return recipes
    with patch.object(workflow, "_recipes", high_recipe):
        assert run(config, stage="build")["pass"]


def test_child_value_added_uses_compact_purchase_column_order(tmp_path):
    from test_revised_projection import _source_file
    from rex3_vegetable_oil_builder.revised.projection import project_source, expanded_sectors
    from rex3_vegetable_oil_builder.revised.accounts import close_child_value_added
    source = tmp_path / "three-parents.h5"
    countries, parents = _source_file(source)
    tensor = {"W_s39": np.full((2, 2, 5), 0.2), "D_s39": np.full((2, 5), 0.2)}
    projection = project_source(source, tensor, band=2)
    sectors = expanded_sectors(parents)
    children = np.array([i * len(sectors) + sectors.index(parent + " - " + oil)
                         for i in range(2) for parent in parents[:2]
                         for oil in ("palm", "soybean", "sunflower", "rapeseed", "other")])
    dimension = 2 * len(sectors)
    assembled = {"child": children, "cc": np.zeros((dimension, len(children))),
                 "x": np.ones(dimension), "shares": np.full((2, 2, 5), 0.2),
                 "fq": {name: np.zeros((2, dimension)) for name in ("F", "Q")}}
    report = close_child_value_added(source, projection, assembled)
    assert set(report) == {"F", "Q"}
    np.testing.assert_allclose(assembled["fq"]["F"][0, children][:5],
                               1.0 - assembled["source_gaps"]["F"][0, 0] * 0.2)


def test_domestic_own_use_keeps_retyped_domestic_composition(tmp_path):
    from rex3_vegetable_oil_builder.revised import blocks
    from rex3_vegetable_oil_builder.revised.projection import project_source, typed_reference, make_country_inputs
    from rex3_vegetable_oil_builder.revised.workflow import _recipes
    from test_revised_workflow import _tensor
    from unittest.mock import patch
    source = tmp_path / "own-use.h5"
    countries, parents = _source_h5(source)
    with h5py.File(source, "r+") as handle:
        handle["mrio_data/Z/values"][1, 1] = 0.5
    tensor = _tensor(countries, parents)
    projection = project_source(source, tensor, band=2)
    mapping = pd.DataFrame({"rex3_country_name": countries, "m49_code": [1, 2]})
    cross = pd.DataFrame(columns=["hs6", "parent_sector", "disposition", "hs_nomenclature", "oil_type"])
    trade = pd.DataFrame(columns=["reporter_m49", "partner_m49", "hs6", "flow", "primary_value_usd"])
    forms = pd.DataFrame(columns=["importer_m49", "exporter_m49"])
    recipes = _recipes(projection)
    inps = make_country_inputs(projection, tensor, forms, mapping, trade, cross,
                               {c: np.zeros(5) for c in countries}, recipes, trade)
    reference = typed_reference(projection, tensor)
    original = blocks._size_result
    def size(*args):
        sizing, shares, output = original(*args)
        sizing.domestic_shares = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
        return sizing, shares, output
    oilseed, _ = blocks.type_oilseed_rows(projection, tensor)
    with patch.object(blocks, "_size_result", size):
        result = blocks.country_block(inps[0], 0, projection, tensor, reference, oilseed)
    np.testing.assert_allclose(result["s39_rows"][0, :, 1], [0.0, 0.5, 0.0, 0.0, 0.0])


def test_build_and_validate_with_unsplit_supplier_sector(tmp_path):
    from test_revised_projection import _source_file
    source = tmp_path / "three-parents.h5"
    countries, parents = _source_file(source)
    inputs = _input_files(tmp_path / "inputs", source, countries, parents)
    config = _config(tmp_path / "inputs", inputs)
    assert run(config, stage="build")["pass"]
    assert run(config, stage="inverses")["pass"]
    assert run(config, stage="validate")["pass"]


def test_source_typed_cultivation_accounts_validate_after_routing(tmp_path, monkeypatch):
    from rex3_vegetable_oil_builder.revised import blocks
    original = blocks.materialize

    def rerouted(*args):
        arrays, records = original(*args)
        route = arrays["route_cells"][0]
        moved = route[0].copy() * 0.5
        route[0] -= moved
        route[1] += moved
        return arrays, records

    monkeypatch.setattr(blocks, "materialize", rerouted)
    source = tmp_path / "mixed-oils.h5"
    countries, parents = _source_h5(source)
    inputs = _input_files(tmp_path / "inputs", source, countries, parents)
    with np.load(inputs["revised_tensor_npz"]) as stored:
        tensor = {name: stored[name] for name in stored.files}
    tensor["D_s5"][0] = [0.25, 0.75, 0.0, 0.0, 0.0]
    tensor["W_s5"][0] = [0.25, 0.75, 0.0, 0.0, 0.0]
    tensor["D_s39"][0] = [0.8, 0.2, 0.0, 0.0, 0.0]
    tensor["W_s39"][0] = [0.8, 0.2, 0.0, 0.0, 0.0]
    np.savez(inputs["revised_tensor_npz"], **tensor)
    config = _config(tmp_path / "inputs", inputs)
    assert run(config, stage="build")["pass"]
    assert run(config, stage="inverses")["pass"]
    assert run(config, stage="validate")["pass"]
    import json
    from rex3_vegetable_oil_builder.revised.workflow import _cultivation_allocation, _validate_coefficients_accounts
    output = config.parent / "result" / "vegetable-oil.h5"
    report = json.loads((output.parent / "revised-validation-report.json").read_text())
    for name in ("F", "Q"):
        assert report["accounts"]["accounts"][name]["direct_intensity_failed_cells"] == 0
    with np.load(inputs["old_tensor_npz"]) as stored:
        old = {name: stored[name] for name in stored.files}
    allocation = _cultivation_allocation(inputs, band=2)
    for name in ("F", "Q"):
        with h5py.File(output, "r+") as handle:
            handle[f"mrio_data/{name}/values"][1, 0] += 1.0
        checked = _validate_coefficients_accounts(source, output, old,
                                                  cultivation_allocation=allocation, band=2)
        assert checked["accounts"][name]["direct_intensity_failed_cells"] > 0
        with h5py.File(output, "r+") as handle:
            handle[f"mrio_data/{name}/values"][1, 0] -= 1.0


def test_explicit_gpu_route_reaches_backend_preflight(tmp_path, monkeypatch):
    from rex3_vegetable_oil_builder.revised import workflow
    source = tmp_path / "source.h5"
    countries, parents = _source_h5(source)
    inputs = _input_files(tmp_path / "inputs", source, countries, parents)
    config_path = _config(tmp_path / "inputs", inputs)
    import json
    config = json.loads(config_path.read_text())
    config["backend"] = "cupy-managed"
    config_path.write_text(json.dumps(config))
    def unavailable():
        raise RuntimeError("GPU preflight reached")
    monkeypatch.setattr(workflow, "_gpu_backend", unavailable, raising=False)
    import pytest
    with pytest.raises(RuntimeError, match="GPU preflight reached"):
        run(config_path, stage="build")


def test_maximum_zero_fraction_is_a_supported_inverse_guard(tmp_path):
    from rex3_vegetable_oil_builder.revised.validation import read_config
    import json
    source = tmp_path / "source.h5"
    countries, parents = _source_h5(source)
    inputs = _input_files(tmp_path / "inputs", source, countries, parents)
    path = _config(tmp_path / "inputs", inputs)
    config = json.loads(path.read_text())
    config["maximum_zero_fraction"] = 0.9
    path.write_text(json.dumps(config))
    assert read_config(path)[0]["maximum_zero_fraction"] == 0.9
