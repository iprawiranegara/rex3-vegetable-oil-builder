"""Public runner for the revised vegetable-oil build stages."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import h5py
import numpy as np
import pandas as pd

from .accounts import (
    OUTPUT_FLOOR,
    ACCOUNT_ATOL,
    ACCOUNT_RTOL,
    add_coefficients,
    assemble_accounts,
    close_child_value_added,
    validate_accounts,
    write_accounts,
)
from .blocks import materialize
from .markup_adapter import derive_country_markups
from .policies import (
    correct_extraction_tensor,
    derive_extraction_weights,
    incremental_recipe,
    satellite_policy,
)
from .projection import energy_indices, make_country_inputs, project_source, read_tensor, typed_reference
from .validation import (
    INPUT_FIELDS,
    check_build_receipt,
    read_config,
    sha256_file,
    write_build_receipt,
    write_json,
)


def _positive_int(config: dict[str, Any], key: str, default: int) -> int:
    raw = config.get(key, default)
    if type(raw) is not int or raw < 1:
        raise ValueError(f"{key} must be a positive integer")
    return raw


def _free_space(parent: Path, required: Any, *, field: str = "minimum_free_bytes") -> None:
    if type(required) is not int or required < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    parent.mkdir(parents=True, exist_ok=True)
    available = shutil.disk_usage(parent).free
    if available < required:
        raise RuntimeError(f"insufficient free space for revised run; need at least {required} bytes")


def _read_observations(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("observations"), list):
        raise ValueError("FAOSTAT observations JSON must have an observations array")
    required = {"dataset", "area", "item_code", "element_code", "value", "unit"}
    for index, row in enumerate(payload["observations"]):
        if not isinstance(row, dict) or not required.issubset(row):
            raise ValueError(f"FAOSTAT observation {index} lacks required fields")
    return payload["observations"]





def _country_codes(mapping: pd.DataFrame, countries: tuple[str, ...]) -> dict[str, str]:
    required = {"rex3_country_name", "m49_code"}
    if not required.issubset(mapping.columns):
        raise ValueError("country mapping CSV must contain rex3_country_name and m49_code")
    if mapping["rex3_country_name"].astype(str).duplicated().any():
        raise ValueError("country mapping contains duplicate REX3 countries")
    indexed = mapping.set_index("rex3_country_name")
    result: dict[str, str] = {}
    for country in countries:
        if country not in indexed.index or pd.isna(indexed.loc[country, "m49_code"]):
            result[country] = ""
            continue
        raw = indexed.loc[country, "m49_code"]
        code = str(int(raw)).zfill(3)
        result[country] = code
    return result


def _recipes(projection: Any) -> dict[str, dict[str, Any]]:
    parents = projection.parent_sector_labels
    excluded = [parents.index(name) for name in ("Cultivation of oil seeds", "Processing vegetable oils and fats")]
    ns = len(parents)
    recipes: dict[str, dict[str, Any]] = {}
    for index, country in enumerate(projection.country_labels):
        purchases = projection.processing_columns_Z[index * ns:(index + 1) * ns, index].copy()
        output = float(projection.baseline_x[index, parents.index("Processing vegetable oils and fats")])
        active = output > 0
        recipe = incremental_recipe(purchases if active else np.zeros(ns), output, excluded)
        recipes[country] = {**recipe, "application_status": "active domestic non-feedstock recipe" if active else "inactive parent; zero marginal recipe"}
    return recipes


def _validate_output_axes(source: Path, output: Path) -> dict[str, Any]:
    from .projection import OILS, S5, S39, decode
    with h5py.File(source, "r") as original, h5py.File(output, "r") as built:
        src, dst = original["mrio_data"], built["mrio_data"]
        countries = decode(src["Z/index_level_0_values"][:])
        parents = decode(src["Z/index_level_1_values"][:])
        expected_sectors = [child for parent in parents for child in
                            ([parent + " - " + oil for oil in OILS] if parent in (S5, S39) else [parent])]
        axes = {
            "country_order": decode(dst["Z/index_level_0_values"][:]) == countries,
            "sector_order": decode(dst["Z/index_level_1_values"][:]) == expected_sectors,
            "Z_column_order": decode(dst["Z/columns_level_0_values"][:]) == countries
            and decode(dst["Z/columns_level_1_values"][:]) == expected_sectors,
        }
        dimension = len(countries) * len(expected_sectors)
        shapes = {name: tuple(dst[f"{name}/values"].shape) for name in ("Z", "Y", "x", "F", "Q", "A", "B", "S")}
        expected = {"Z": (dimension, dimension), "Y": (dimension, len(countries)), "x": (dimension, 1)}
        shape_ok = shapes["Z"] == expected["Z"] and shapes["Y"] == expected["Y"] and shapes["x"] == expected["x"]
        axes_ok = all(axes.values()) and shape_ok
        return {"axes": axes, "shapes": shapes, "pass": bool(axes_ok)}


def _cultivation_allocation(inputs: dict[str, Path], *, band: int = 512) -> np.ndarray:
    """Rebuild initial cultivation shares from bound inputs, not final child output."""
    from .blocks import type_oilseed_rows
    from .policies import correct_extraction_tensor, derive_extraction_weights
    old_tensor = read_tensor(inputs["old_tensor_npz"])
    tensor = read_tensor(inputs["revised_tensor_npz"])
    projection = project_source(inputs["source_h5"], old_tensor, band=band)
    exposure = pd.read_csv(inputs["crop_exposure_csv"], dtype={
        "country": str, "faostat_country": str, "crop": str, "oil": str,
    }).to_dict("records")
    weights, _ = derive_extraction_weights(
        exposure, _read_observations(inputs["fao_observations_json"]), projection.country_labels, tensor,
    )
    corrected, _ = correct_extraction_tensor(tensor, projection.country_labels, weights)
    rows, y = type_oilseed_rows(projection, corrected)
    totals = rows.sum(axis=2) + y.sum(axis=2)
    denominator = totals.sum(axis=1)
    return np.divide(totals, denominator[:, None],
                     out=np.asarray(old_tensor["D_s5"], dtype=np.float64).copy(),
                     where=denominator[:, None] > 0)


def _validate_coefficients_accounts(source: Path, output: Path, old_tensor: dict[str, np.ndarray],
                                    *, cultivation_allocation: np.ndarray, band: int = 512) -> dict[str, Any]:
    from .projection import OILS, S5, S39, decode
    NAMES = ("Z", "Y", "x", "F", "Q", "A", "B", "S")
    with h5py.File(source, "r") as original, h5py.File(output, "r") as built:
        src, dst = original["mrio_data"], built["mrio_data"]
        countries = decode(src["Z/index_level_0_values"][:])
        parents = decode(src["Z/index_level_1_values"][:])
        sectors = decode(dst["Z/index_level_1_values"][:])
        n, ns, nc = len(countries), len(parents), len(sectors)
        fsu = countries.index("Former USSR")
        sector_parent = np.array([parents.index(next((parent for parent in (S5, S39) if name.startswith(parent + " - ")), name)) for name in sectors])
        parent_columns = np.repeat(np.arange(n) * ns, nc) + np.tile(sector_parent, n)
        x = np.asarray(dst["x/values"][:], dtype=np.float64).reshape(-1)
        z = dst["Z/values"]
        row_sums = np.zeros_like(x)
        column_sums = np.zeros_like(x)
        coefficient_failed = {"A": 0, "B": 0, "S": 0}
        coefficient_max = {"A": 0.0, "B": 0.0, "S": 0.0}
        inverse_x = np.divide(1.0, x, out=np.zeros_like(x), where=x > OUTPUT_FLOOR)
        finite = True
        for first in range(0, len(x), band):
            last = min(first + band, len(x))
            block = np.asarray(z[first:last], dtype=np.float64)
            row_sums[first:last] = block.sum(axis=1)
            column_sums += block.sum(axis=0)
            expected_a = block * inverse_x[None, :]
            expected_b = inverse_x[first:last, None] * block
            for name, actual, expected in (("A", dst["A/values"][first:last], expected_a),
                                           ("B", dst["B/values"][first:last], expected_b)):
                actual = np.asarray(actual, dtype=np.float64)
                error = np.abs(actual - expected)
                coefficient_failed[name] += int(np.count_nonzero(error > ACCOUNT_ATOL + ACCOUNT_RTOL * np.abs(expected)))
                coefficient_max[name] = max(coefficient_max[name], float(error.max(initial=0)))
            finite = finite and bool(np.isfinite(block).all())
        output_y = np.asarray(dst["Y/values"][:], dtype=np.float64)
        row_error = np.abs(row_sums + output_y.sum(axis=1) - x)
        row_failed = int(np.count_nonzero(row_error > ACCOUNT_ATOL + ACCOUNT_RTOL * np.abs(x)))
        source_y = np.asarray(src["Y/values"][:], dtype=np.float64)
        source_y[fsu * ns:(fsu + 1) * ns] = 0.0
        source_y[:, fsu] = 0.0
        source_rows = np.zeros(n * ns)
        source_columns = np.zeros(n * ns)
        for first in range(0, n * ns, band):
            source_block = np.asarray(src["Z/values"][first:first + band], dtype=np.float64)
            source_block[:, fsu * ns:(fsu + 1) * ns] = 0.0
            lo, hi = max(first, fsu * ns), min(first + len(source_block), (fsu + 1) * ns)
            if lo < hi:
                source_block[lo - first:hi - first] = 0.0
            source_rows[first:first + len(source_block)] = source_block.sum(axis=1)
            source_columns += source_block.sum(axis=0)
        source_x = source_rows + source_y.sum(axis=1)
        source_gap_results: dict[str, Any] = {}
        for name in ("F", "Q"):
            src_group, out_group = src[name], dst[name]
            labels = [json.loads(value) for value in decode(src_group["row_labels"][:])]
            va = next(index for index, label in enumerate(labels) if label[0] == "Value added [Mio Euro]")
            source_values = np.asarray(src_group["values"][:], dtype=np.float64)
            source_values[:, fsu * ns:(fsu + 1) * ns] = 0.0
            source_gap = source_x - source_columns - source_values[va]
            output_va = np.asarray(out_group["values"][va], dtype=np.float64)
            expected_gap = source_gap[parent_columns].copy()
            direct_failed = 0
            direct_max = 0.0
            for country in range(n):
                for parent in (S5, S39):
                    parent_index = parents.index(parent)
                    indices = np.array([country * nc + sectors.index(parent + " - " + oil) for oil in OILS])
                    if x[indices].sum() > 0:
                        shares = x[indices] / x[indices].sum()
                    else:
                        fallback = old_tensor["D_" + ("s5" if parent == S5 else "s39")][country]
                        shares = np.asarray(fallback, dtype=np.float64)
                    expected_gap[indices] = source_gap[country * ns + parent_index] * shares
                    old_child_output = source_x[country * ns + parent_index] * shares
                    if source_x[country * ns + parent_index] > 0:
                        ratio = np.divide(x[indices], old_child_output, out=np.zeros(5), where=old_child_output > 0)
                    else:
                        ratio = np.ones(5)
                    nonva = np.arange(source_values.shape[0]) != va
                    allocation = cultivation_allocation[country] if parent == S5 else shares
                    expected_direct = source_values[nonva, country * ns + parent_index][:, None] * allocation[None, :]
                    actual_direct = np.asarray(out_group["values"][nonva][:, indices], dtype=np.float64)
                    expected_direct *= ratio[None, :]
                    delta = np.abs(actual_direct - expected_direct)
                    direct_failed += int(np.count_nonzero(delta > ACCOUNT_ATOL + ACCOUNT_RTOL * np.abs(expected_direct)))
                    direct_max = max(direct_max, float(delta.max(initial=0)))
            gap_error = np.abs(x - column_sums - output_va - expected_gap)
            gap_failed = int(np.count_nonzero(gap_error > ACCOUNT_ATOL + ACCOUNT_RTOL * np.abs(x)))
            if name == "F":
                s_expected = np.asarray(dst["F/values"][:], dtype=np.float64) * inverse_x[None, :]
                s_actual = np.asarray(dst["S/values"][:], dtype=np.float64)
                s_error = np.abs(s_actual - s_expected)
                coefficient_failed["S"] = int(np.count_nonzero(s_error > ACCOUNT_ATOL + ACCOUNT_RTOL * np.abs(s_expected)))
                coefficient_max["S"] = float(s_error.max(initial=0))
            source_gap_results[name] = {
                "failed_cells": gap_failed, "max_abs": float(gap_error.max(initial=0)),
                "direct_intensity_failed_cells": direct_failed,
                "direct_intensity_max_abs": direct_max,
            }
            finite = finite and bool(np.isfinite(out_group["values"][:]).all())
        passed = finite and row_failed == 0 and all(value == 0 for value in coefficient_failed.values()) and all(
            value["failed_cells"] == 0 and value["direct_intensity_failed_cells"] == 0 for value in source_gap_results.values())
        return {"status": "PASS" if passed else "FAIL", "finite": finite,
                "row_identity_failed_cells": row_failed,
                "coefficient_failed_cells": coefficient_failed, "coefficient_max_abs": coefficient_max,
                "accounts": source_gap_results}






def _gpu_backend():
    """Require an explicit, usable CuPy device without a CPU fallback."""
    import cupy as cp
    if cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("cupy-managed requires a CUDA device")
    probe = cp.asarray([1.0], dtype=cp.float64)
    cp.cuda.Stream.null.synchronize()
    del probe
    return cp


def _build_stage(config_path: Path) -> dict[str, Any]:
    from .blocks import materialize
    from .markup_adapter import derive_country_markups
    from .policies import correct_extraction_tensor, derive_extraction_weights, satellite_policy
    config, inputs, output = read_config(config_path)
    rows_per_block = _positive_int(config, "rows_per_block", 512)
    minimum_free = config.get("minimum_free_bytes", 60_000_000_000)
    _free_space(output.parent, minimum_free)
    if config["backend"] == "cupy-managed":
        _gpu_backend()
    # Preflight all hashes and readable source axes before creating output paths.
    old_tensor = read_tensor(inputs["old_tensor_npz"])
    tensor = read_tensor(inputs["revised_tensor_npz"])
    projection = project_source(inputs["source_h5"], old_tensor, band=rows_per_block)
    observations = _read_observations(inputs["fao_observations_json"])
    exposure_frame = pd.read_csv(inputs["crop_exposure_csv"], dtype={
        "country": str, "faostat_country": str, "crop": str, "oil": str,
    })
    observations_reachable = observations
    exposure = exposure_frame.to_dict("records")
    derived_weights, extraction_details = derive_extraction_weights(
        exposure, observations_reachable, projection.country_labels, tensor,
    )
    corrected_tensor, extraction_reach = correct_extraction_tensor(tensor, projection.country_labels, derived_weights)
    tables = {
        "trade": pd.read_csv(inputs["trade_csv"], dtype={"reporter_m49": str, "partner_m49": str, "hs6": str}),
        "world": pd.read_csv(inputs["world_csv"], dtype={"reporter_m49": str, "partner_m49": str, "hs6": str}),
        "forms": pd.read_csv(inputs["form_bridge_csv"], dtype={"exporter_m49": str, "importer_m49": str}),
        "mapping": pd.read_csv(inputs["country_mapping_csv"], dtype={"rex3_country_name": str}),
        "crosswalk": pd.read_csv(inputs["crosswalk_csv"], dtype={"hs6": str}),
    }
    status = json.loads(inputs["status_json"].read_text(encoding="utf-8"))
    if not isinstance(status, dict):
        raise ValueError("trade status JSON must be an object")
    if "historical_satellite_targets" in status:
        raise ValueError("trade-status input must not declare historical satellite targets")
    codes = _country_codes(tables["mapping"], projection.country_labels)
    markups, markup_details, assumptions = derive_country_markups(
        tables["crosswalk"], status, tables["forms"], tables["trade"], tables["world"],
        codes, projection.country_labels,
    )
    recipes = _recipes(projection)
    country_inputs = make_country_inputs(
        projection, corrected_tensor, tables["forms"], tables["mapping"], tables["trade"],
        tables["crosswalk"], markups, recipes, tables["world"],
    )
    reference = typed_reference(projection, corrected_tensor)
    # Output is a new, user-selected folder; no source path is serialized in receipts.
    output.mkdir(parents=False, exist_ok=False)
    arrays, country_records = materialize(country_inputs, projection, corrected_tensor, reference)
    assembled = assemble_accounts(
        inputs["source_h5"], projection, old_tensor, arrays,
        satellite_policy_fn=satellite_policy, manifest=[],
    )
    assembled["source_path"] = inputs["source_h5"]
    va_report = close_child_value_added(inputs["source_h5"], projection, assembled)
    write_json(output / "satellite-dispositions.json", assembled["satellite_dispositions"])
    write_accounts(inputs["source_h5"], output / "vegetable-oil.h5", projection, assembled, band=rows_per_block)
    coefficient_report = add_coefficients(output / "vegetable-oil.h5", band=rows_per_block)
    account_report = validate_accounts(output / "vegetable-oil.h5", projection, assembled, band=rows_per_block)
    if not account_report["pass"]:
        raise ValueError("revised account identity checks failed")
    details = {
        "year": 2022,
        "output_floor": OUTPUT_FLOOR,
        "account_tolerance": {"atol": ACCOUNT_ATOL, "rtol": ACCOUNT_RTOL},
        "extraction": {"derived_weights": derived_weights, "country_details": extraction_details,
                       "branch_reach": extraction_reach},
        "refining": {"assumptions": assumptions, "product_markup_details": markup_details},
        "domestic_nonfeedstock_recipe": recipes,
        "value_added_closure": va_report,
        "satellite_policy": "source-parent accounts retained; no historical replacement values loaded or written",
        "satellite_replacement_targets_loaded": False,
        "country_ledger": country_records,
        "coefficient_build": coefficient_report,
    }
    receipt = write_build_receipt(output, inputs, output / "vegetable-oil.h5", details,
                                  {"account_validation": account_report, "coefficient_build": coefficient_report})
    return {"stage": "build", "pass": True, "output_sha256": receipt["output_sha256"]}


def _inverse_stage(config_path: Path) -> dict[str, Any]:
    from .inverse_stream import ImatrixSource, Spill, create_matrix_group, refine_streamed, residual_streamed, schur_inverse_streamed
    config, inputs, output = read_config(config_path, permit_existing_output=True)
    output_h5 = output / "vegetable-oil.h5"
    build_receipt = check_build_receipt(output, inputs, output_h5)
    expected_pre_hash = build_receipt["output_sha256"]
    required_free = config.get("inverse_minimum_free_bytes", 47_000_000_000)
    _free_space(output, required_free, field="inverse_minimum_free_bytes")
    split = config.get("split")
    backend = config["backend"]
    if backend == "cupy-managed":
        xp = _gpu_backend()
        pool = xp.cuda.MemoryPool(xp.cuda.malloc_managed)
        previous = xp.cuda.get_allocator()
        xp.cuda.set_allocator(pool.malloc)
        def free():
            xp.cuda.Stream.null.synchronize()
            pool.free_all_blocks()
    else:
        xp, pool, previous = np, None, None
        def free():
            return None
    try:
        scratch = output / "scratch"
        if scratch.exists():
            raise FileExistsError("inverse scratch directory already exists")
        scratch.mkdir()
        from .inverse_stream import ImatrixSource, Spill, create_matrix_group, refine_streamed, residual_streamed, schur_inverse_streamed
        report: dict[str, Any] = {"pass": True, "backend": backend, "pre_inverse_sha256": expected_pre_hash,
                                  "rows_per_block": _positive_int(config, "rows_per_block", 512)}
        with h5py.File(output_h5, "r+") as handle:
            data = handle["mrio_data"]
            dim = data["A/values"].shape[0]
            chosen_split = dim // 2 if split is None else split
            if type(chosen_split) is not int or chosen_split < 1 or chosen_split >= dim:
                raise ValueError("split must be a native integer strictly between zero and matrix dimension")
            if dim > 1024:
                fraction = chosen_split / dim
                min_split = float(config.get("minimum_split_fraction", 0.1))
                max_split = float(config.get("maximum_split_fraction", 0.9))
                if not 0 < min_split < max_split < 1 or not min_split <= fraction <= max_split:
                    raise ValueError("split is outside the configured bounded split fractions")
            zero_fraction = float(np.mean(np.asarray(data["x/values"][:]).reshape(-1) <= OUTPUT_FLOOR))
            max_zero = float(config.get("maximum_zero_fraction", 1.0))
            min_zero = float(config.get("minimum_zero_fraction", 0.0))
            if not 0 <= min_zero <= max_zero <= 1 or not min_zero <= zero_fraction <= max_zero:
                raise ValueError("output zero fraction is outside configured validation guards")
            report.update({"split": chosen_split, "zero_fraction": zero_fraction,
                           "zero_fraction_guard": {"minimum": min_zero, "maximum": max_zero}})
            for name, coefficient in (("L", "A"), ("G", "B")):
                if name in data:
                    raise FileExistsError(f"inverse group already exists: {name}")
                inverse = create_matrix_group(handle, name, like=coefficient)
                source = ImatrixSource(data[f"{coefficient}/values"], xp, band=report["rows_per_block"])
                schur = schur_inverse_streamed(source, inverse, chosen_split,
                                                Spill(scratch / name, xp, band=report["rows_per_block"]), xp,
                                                free=free, log=lambda _: None)
                handle.flush()
                residual = residual_streamed(source, inverse, chosen_split, xp, free=free,
                                             band=report["rows_per_block"])
                refinements = []
                while residual["max_abs_residual"] >= 1e-8 and len(refinements) < 2:
                    refinement = refine_streamed(
                        source, inverse, chosen_split,
                        Spill(scratch / (name + "_refine"), xp, band=report["rows_per_block"]),
                        xp, free=free, log=lambda _: None, band=report["rows_per_block"],
                    )
                    handle.flush()
                    residual = residual_streamed(source, inverse, chosen_split, xp, free=free,
                                                 band=report["rows_per_block"])
                    refinement["residual_after"] = residual["max_abs_residual"]
                    refinements.append(refinement)
                sums = residual["column_sums"] if name == "L" else residual["row_sums"]
                passed = bool(np.isfinite(residual["max_abs_residual"])
                              and residual["max_abs_residual"] < 1e-8
                              and residual["min_inverse"] >= -1e-12
                              and sums["max"] < 1e6)
                report[name] = {"schur": schur, "residual": residual,
                                "refinements": refinements, "pass": passed}
                report["pass"] = report["pass"] and passed
                if not passed:
                    break
        if not report["pass"]:
            raise ValueError("revised inverse acceptance failed")
        post_hash = sha256_file(output_h5)
        inverse_receipt = {"receipt_schema": "revised-inverse-run-1", "pre_inverse_sha256": expected_pre_hash,
                           "post_inverse_sha256": post_hash, "split": report["split"],
                           "rows_per_block": report["rows_per_block"], "backend": backend,
                           "result": report, "legacy_production_schema": False}
        write_json(output / "inverse-receipt.json", inverse_receipt)
        return {"stage": "inverses", "pass": True, "output_sha256": post_hash}
    finally:
        if backend == "cupy-managed":
            free()
            xp.cuda.set_allocator(previous)
            pool.free_all_blocks()


def _validate_stage(config_path: Path) -> dict[str, Any]:
    config, inputs, output = read_config(config_path, permit_existing_output=True)
    output_h5 = output / "vegetable-oil.h5"
    build_receipt = json.loads((output / "revised-build-receipt.json").read_text(encoding="utf-8"))
    if build_receipt.get("receipt_schema") != "revised-scenario-run-1" or build_receipt.get("legacy_production_schema") is not False:
        raise ValueError("build receipt is not the revised-scenario schema")
    for name, input_path in inputs.items():
        if build_receipt.get("input_sha256", {}).get(name) != sha256_file(input_path):
            raise ValueError(f"build input hash differs from receipt: {name}")
    inverse_path = output / "inverse-receipt.json"
    if not inverse_path.is_file():
        raise ValueError("inverse stage must finish before final validation")
    inverse_receipt = json.loads(inverse_path.read_text(encoding="utf-8"))
    if inverse_receipt.get("pre_inverse_sha256") != build_receipt.get("output_sha256"):
        raise ValueError("inverse receipt is not bound to the accepted pre-inverse build")
    if inverse_receipt.get("post_inverse_sha256") != sha256_file(output_h5):
        raise ValueError("inverse HDF5 hash differs from inverse receipt")
    if inverse_receipt.get("result", {}).get("pass") is not True:
        raise ValueError("inverse receipt does not record a passing inverse stage")
    old_tensor = read_tensor(inputs["old_tensor_npz"])
    axes = _validate_output_axes(inputs["source_h5"], output_h5)
    band = _positive_int(config, "rows_per_block", 512)
    allocation = _cultivation_allocation(inputs, band=band)
    accounts = _validate_coefficients_accounts(inputs["source_h5"], output_h5, old_tensor,
                                               cultivation_allocation=allocation, band=band)
    inverse_checks = _independent_inverse_checks(output_h5, inverse_receipt)
    report = {
        "receipt_schema": "revised-scenario-validation-1",
        "input_sha256": {name: sha256_file(path) for name, path in inputs.items()},
        "output_sha256": sha256_file(output_h5),
        "legacy_production_schema": False,
        "axes": axes,
        "accounts": accounts,
        "inverses": inverse_checks,
        "pass": bool(axes["pass"] and accounts["status"] == "PASS" and all(v["pass"] for v in inverse_checks.values())),
    }
    write_json(output / "revised-validation-report.json", report)
    if not report["pass"]:
        raise ValueError("revised independent validation failed")
    return {"stage": "validate", "pass": True, "output_sha256": report["output_sha256"]}


def _independent_inverse_checks(output_h5: Path, receipt: dict[str, Any]) -> dict[str, Any]:
    from .inverse_stream import ImatrixSource, residual_streamed
    split = receipt.get("split")
    band = receipt.get("rows_per_block", 512)
    if type(split) is not int or type(band) is not int:
        raise ValueError("inverse receipt lacks valid streamed calculation controls")
    checks = {}
    with h5py.File(output_h5, "r") as handle:
        data = handle["mrio_data"]
        for name, source_name in (("L", "A"), ("G", "B")):
            if name not in data:
                raise ValueError(f"inverse output missing {name}")
            source = ImatrixSource(data[f"{source_name}/values"], np, band=band)
            residual = residual_streamed(source, data[f"{name}/values"], split, np, band=band)
            sums = residual["column_sums"] if name == "L" else residual["row_sums"]
            passed = bool(np.isfinite(residual["max_abs_residual"])
                          and residual["max_abs_residual"] < 1e-8
                          and residual["min_inverse"] >= -1e-12
                          and sums["max"] < 1e6)
            checks[name] = {"residual": residual, "pass": passed}
    return checks


def run(config_path: Path, stage: str = "build") -> dict[str, Any]:
    """Run build, inverses or independent validation using an explicit input config."""
    if stage == "build":
        return _build_stage(Path(config_path))
    if stage == "inverses":
        return _inverse_stage(Path(config_path))
    if stage == "validate":
        return _validate_stage(Path(config_path))
    raise ValueError("stage must be build, inverses or validate")
