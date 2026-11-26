"""Synthetic end-to-end revised workflow and tamper/configuration tests."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from rex3_vegetable_oil_builder.revised import run
from rex3_vegetable_oil_builder.revised.validation import INPUT_FIELDS


def _sha(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def _source_h5(path: Path):
    countries = ["A", "Former USSR"]
    parents = ["Cultivation of oil seeds", "Processing vegetable oils and fats"]
    ns, n = len(parents), len(countries)
    z = np.zeros((n * ns, n * ns), dtype=float)
    # Direct purchases make each parent's source account nonzero and keep the synthetic goods in scope.
    z[0, 1] = 2.0
    z[1, 0] = 1.0
    z[2, 3] = 0.0
    y = np.array([[8.0, 0.0], [0.0, 9.0], [0.0, 0.0], [0.0, 0.0]])
    x = z.sum(axis=1) + y.sum(axis=1)
    sector_country = [[countries[i], parents[j]] for i in range(n) for j in range(ns)]
    string = h5py.string_dtype("utf-8")
    with h5py.File(path, "w") as handle:
        data = handle.create_group("mrio_data")
        for name, value in (("Z", z), ("Y", y)):
            group = data.create_group(name)
            group.create_dataset("values", data=value)
            group.create_dataset("index_level_0_values", data=countries, dtype=string)
            group.create_dataset("index_level_1_values", data=parents, dtype=string)
        x_group = data.create_group("x")
        x_group.create_dataset("values", data=x[:, None])
        x_group.create_dataset("index_level_0_values", data=countries, dtype=string)
        x_group.create_dataset("index_level_1_values", data=parents, dtype=string)
        labels = [["Value added [Mio Euro]", "Mio Euro"], ["Impact", "kg"]]
        for name, va_scale in (("F", 1.0), ("Q", 1.5)):
            group = data.create_group(name)
            values = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]) * va_scale
            group.create_dataset("values", data=values)
            group.create_dataset("row_labels", data=[json.dumps(label) for label in labels], dtype=string)
    return countries, parents


def _tensor(countries, parents):
    n = len(countries)
    weights = np.zeros((n, n, 5), dtype=float)
    weights[:] = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    levels = np.zeros((n, n), dtype=int)
    levels[0, 1] = 4
    return {
        "W_s5": weights.copy(), "D_s5": np.tile([1.0, 0.0, 0.0, 0.0, 0.0], (n, 1)),
        "W_s39": weights.copy(), "D_s39": np.tile([1.0, 0.0, 0.0, 0.0, 0.0], (n, 1)),
        "lvl_s5": levels.copy(), "Dlvl_s5": np.array([4, 2]),
        "lvl_s39": np.zeros((n, n), dtype=int), "Dlvl_s39": np.array([2, 2]),
    }


def _input_files(directory: Path, source: Path, countries, parents):
    directory.mkdir()
    tensor = _tensor(countries, parents)
    old_tensor = {"W_s39": tensor["W_s39"], "D_s5": tensor["D_s5"], "D_s39": tensor["D_s39"]}
    np.savez(directory / "old.npz", **old_tensor)
    np.savez(directory / "revised.npz", **tensor)
    # Empty trade/form sources still have the required schema; no assigned crude is observed.
    pd.DataFrame(columns=["reporter_m49", "partner_m49", "hs6", "flow", "primary_value_usd"]).to_csv(directory / "trade.csv", index=False)
    pd.DataFrame(columns=["reporter_m49", "partner_m49", "hs6", "flow", "primary_value_usd"]).to_csv(directory / "world.csv", index=False)
    pd.DataFrame(columns=["exporter_m49", "importer_m49", "oil_type", "fallback_level", "crude_numerator_usd", "s_crude", "s_refined"]).to_csv(directory / "forms.csv", index=False)
    pd.DataFrame([{"rex3_country_name": country, "m49_code": 1 + index} for index, country in enumerate(countries)]).to_csv(directory / "mapping.csv", index=False)
    crosswalk = pd.DataFrame([
        {"hs6": crude, "parent_sector": "S39", "disposition": "include", "hs_nomenclature": "Crude oil", "oil_type": oil}
        for crude, oil in (("151110", "palm"), ("150710", "soybean"), ("151211", "sunflower"),
                           ("151411", "rapeseed"), ("150810", "other"))
    ] + [
        {"hs6": refined, "parent_sector": "S39", "disposition": "include", "hs_nomenclature": "Refined oil", "oil_type": oil}
        for refined, oil in (("151190", "palm"), ("150790", "soybean"), ("151219", "sunflower"),
                             ("151419", "rapeseed"), ("150890", "other"))
    ])
    crosswalk.to_csv(directory / "crosswalk.csv", index=False)
    unit_values = {}
    for crude, refined in (("151110", "151190"), ("150710", "150790"), ("151211", "151219"),
                           ("151411", "151419"), ("150810", "150890")):
        unit_values[crude] = {}
        unit_values[refined] = {}
        for side in ("export", "import"):
            unit_values[crude][side] = {"value_usd": 10.0, "net_weight_kg": 10.0}
            unit_values[refined][side] = {"value_usd": 12.0, "net_weight_kg": 10.0}
    (directory / "status.json").write_text(json.dumps({"world_unit_values": unit_values}), encoding="utf-8")
    (directory / "observations.json").write_text(json.dumps({"observations": []}), encoding="utf-8")
    pd.DataFrame(columns=["country", "faostat_country", "crop", "oil", "production_t", "seed_cotton_allocation"]).to_csv(directory / "exposure.csv", index=False)
    inputs = {
        "source_h5": source,
        "old_tensor_npz": directory / "old.npz",
        "revised_tensor_npz": directory / "revised.npz",
        "trade_csv": directory / "trade.csv",
        "status_json": directory / "status.json",
        "world_csv": directory / "world.csv",
        "form_bridge_csv": directory / "forms.csv",
        "country_mapping_csv": directory / "mapping.csv",
        "crosswalk_csv": directory / "crosswalk.csv",
        "fao_observations_json": directory / "observations.json",
        "crop_exposure_csv": directory / "exposure.csv",
    }
    return inputs


def _config(directory: Path, inputs: dict[str, Path], output_name="result") -> Path:
    data = {"inputs": {name: {"path": str(path), "sha256": _sha(path)} for name, path in inputs.items()},
            "output_dir": output_name, "backend": "numpy", "rows_per_block": 2,
            "split": 2, "maximum_split_fraction": 0.9}
    config = directory / "config.json"
    config.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return config


def test_synthetic_full_build_and_independent_validate(tmp_path):
    countries, parents = ["A", "Former USSR"], ["Cultivation of oil seeds", "Processing vegetable oils and fats"]
    source = tmp_path / "source.h5"
    _source_h5(source)
    inputs = _input_files(tmp_path / "inputs", source, countries, parents)
    config = _config(tmp_path / "inputs", inputs)
    built = run(config, stage="build")
    assert built["stage"] == "build" and built["pass"] is True
    inverse = run(config, stage="inverses")
    assert inverse["pass"] is True
    validation = run(config, stage="validate")
    assert validation["stage"] == "validate" and validation["pass"] is True
    output = tmp_path / "inputs" / "result"
    with h5py.File(output / "vegetable-oil.h5", "r") as handle:
        assert set(("Z", "Y", "x", "F", "Q", "A", "B", "S", "L", "G")) <= set(handle["mrio_data"])
    receipt = json.loads((output / "revised-build-receipt.json").read_text())
    assert receipt["legacy_production_schema"] is False
    serialized = json.dumps(receipt)
    assert str(source) not in serialized
    assert "\"inputs\"" not in receipt
    assert set(receipt["input_sha256"]) == INPUT_FIELDS
    for country in receipt["method"]["country_ledger"]:
        assert not {"s39_rows", "s39_y", "route_cells"}.intersection(country)


def test_config_unknown_fields_and_invalid_hash_fail_before_output(tmp_path):
    countries, parents = ["A", "Former USSR"], ["Cultivation of oil seeds", "Processing vegetable oils and fats"]
    source = tmp_path / "source.h5"
    _source_h5(source)
    inputs = _input_files(tmp_path / "inputs", source, countries, parents)
    config_path = _config(tmp_path / "inputs", inputs)
    config = json.loads(config_path.read_text())
    config["unreviewed"] = True
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported fields"):
        run(config_path)
    assert not (tmp_path / "inputs" / "result").exists()


def test_input_tamper_is_rejected_before_build(tmp_path):
    countries, parents = ["A", "Former USSR"], ["Cultivation of oil seeds", "Processing vegetable oils and fats"]
    source = tmp_path / "source.h5"
    _source_h5(source)
    inputs = _input_files(tmp_path / "inputs", source, countries, parents)
    config = _config(tmp_path / "inputs", inputs)
    with inputs["world_csv"].open("a", encoding="utf-8") as stream:
        stream.write("tamper\n")
    with pytest.raises(ValueError, match="SHA-256"):
        run(config)
    assert not (tmp_path / "inputs" / "result").exists()


def test_output_hash_tamper_is_rejected_by_validate(tmp_path):
    countries, parents = ["A", "Former USSR"], ["Cultivation of oil seeds", "Processing vegetable oils and fats"]
    source = tmp_path / "source.h5"
    _source_h5(source)
    inputs = _input_files(tmp_path / "inputs", source, countries, parents)
    config = _config(tmp_path / "inputs", inputs)
    run(config, stage="build")
    run(config, stage="inverses")
    output = tmp_path / "inputs" / "result" / "vegetable-oil.h5"
    with h5py.File(output, "r+") as handle:
        handle["mrio_data/x/values"][0, 0] += 0.5
    with pytest.raises(ValueError, match="hash"):
        run(config, stage="validate")
