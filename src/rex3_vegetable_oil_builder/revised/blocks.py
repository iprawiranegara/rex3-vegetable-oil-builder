"""Country-local build and child-routing blocks."""

from __future__ import annotations

from typing import Any

import numpy as np

from .projection import OILS, S5, S39
from .reconstruction import run_country
from .routing import route_processing_inputs, size_processing_children, tag_floored_column_targets

FREE_SPLIT = "feedstock_first"
EPSILON = 0.1


def type_oilseed_rows(projection: Any, tensor: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Allocate source oilseed sales over oilseed child rows by supplied weights."""
    n, ns = len(projection.country_labels), len(projection.parent_sector_labels)
    weights = np.asarray(tensor["W_s5"], dtype=np.float64).copy()
    weights[np.arange(n), np.arange(n)] = tensor["D_s5"]
    raw = projection.source_rows_Z.reshape(n, 2, n, ns)[:, 0]
    rows = (raw[:, None, :, :] * weights.transpose(0, 2, 1)[:, :, :, None]).reshape(n, 5, n * ns)
    y = projection.source_rows_Y[:, 0][:, None, :] * weights.transpose(0, 2, 1)
    return rows, y


def _size_result(inp: Any, result: Any, position: int, reference: dict[str, Any], tensor: dict[str, np.ndarray],
                 projection: Any) -> tuple[Any, np.ndarray, float]:
    n = len(inp.origin_labels)
    parent = inp.s39_parent_index
    new_output = float(inp.baseline_x[parent] + result.delta_x.sum())
    free_domestic = float(reference["home"][position] - result.V_diag.sum())
    if -1e-9 < free_domestic < 0.0:
        free_domestic = 0.0
    raw_sales = projection.source_rows_Z.reshape(n, 2, n, len(inp.parent_sector_labels))[position, 1]
    sizing = size_processing_children(
        result.phi_prime, reference["exports"][position], result.k, free_domestic, new_output,
        "c_r1_export_floor", physical_shares=tensor["D_s39"][position], free_split=FREE_SPLIT,
        pool_transactions=np.r_[inp.source_z_s39[np.arange(n) != position, :, parent].ravel(), result.V_diag, result.A],
        sales_transactions=np.r_[raw_sales.ravel(), projection.source_rows_Y[position, 1].ravel()],
    )
    if sizing.output is not None and sizing.realized_shares is not None:
        return sizing, np.asarray(sizing.realized_shares, dtype=np.float64), new_output
    fallback = size_processing_children(np.ones(5), reference["exports"][position], result.k,
                                        free_domestic, new_output, "a_physical",
                                        physical_shares=tensor["D_s39"][position])
    shares = fallback.realized_shares if fallback.realized_shares is not None else np.zeros(5)
    return sizing, np.asarray(shares, dtype=np.float64), new_output


def country_block(inp: Any, position: int, projection: Any, tensor: dict[str, np.ndarray],
                  reference: dict[str, Any], oilseed_rows: np.ndarray) -> dict[str, Any]:
    """Run reconstruction, unchanged child sizing and fixed-tag IPF for one country."""
    result = run_country(inp, nu_scenario="S-E", mu_case="build")
    sizing, shares, new_output = _size_result(inp, result, position, reference, tensor, projection)
    n = len(inp.origin_labels)
    parent = inp.s39_parent_index
    post = np.asarray(result.post_source_z_s39, dtype=np.float64).copy()
    post_y = np.asarray(result.post_source_y_s39, dtype=np.float64).copy()
    markup = np.asarray(inp.markup_by_oil, dtype=np.float64)
    neutral, reconstruction = result.neutral, result.reconstruction
    if markup.ndim == 2:
        committed_z = neutral.x_diag_z.sum(axis=0) + (reconstruction.a_z * (1.0 + markup[:, :, None])).sum(axis=0)
        committed_y = neutral.x_diag_y.sum(axis=0) + (reconstruction.a_y * (1.0 + markup)).sum(axis=0)
    else:
        committed_z = neutral.x_diag_z.sum(axis=0) + reconstruction.a_z.sum(axis=0) * (1.0 + markup[:, None])
        committed_y = neutral.x_diag_y.sum(axis=0) + reconstruction.a_y.sum(axis=0) * (1.0 + markup)
    free_z = post[position].sum(axis=0) - committed_z.sum(axis=0)
    free_y = float(post_y[position].sum() - committed_y.sum())
    if free_z.min(initial=0.0) < -1e-8 or free_y < -1e-8:
        raise ValueError(f"committed input exceeds available source purchases for {inp.country}")
    domestic = (np.asarray(sizing.domestic_shares, dtype=np.float64)
                if sizing.domestic_shares is not None and sizing.output is not None
                else np.asarray(tensor["D_s39"][position], dtype=np.float64))
    post[position] = committed_z + domestic[:, None] * free_z[None, :]
    post_y[position] = committed_y + domestic * free_y
    oilseed_parent = projection.parent_sector_labels.index(S5)
    source_parent_rows = projection.source_rows_Z.reshape(n, 2, n, len(inp.parent_sector_labels))
    s5_by_origin = source_parent_rows[:, 0, position, parent][:, None] * reference["weights"][0][:, position]
    s39_by_origin = post[:, :, parent].copy()
    combined_rows = np.r_[s5_by_origin.reshape(-1), s39_by_origin.reshape(-1)]
    tags = np.zeros((len(combined_rows), 5), dtype=np.float64)
    moved = (neutral.x_exch_z.sum(axis=2) + neutral.x_exch_y
             + neutral.x_diag_z.sum(axis=2) + neutral.x_diag_y
             + reconstruction.a_z.sum(axis=2) + reconstruction.a_y)
    for origin in range(n):
        for oil in range(5):
            tags[n * 5 + origin * 5 + oil, oil] = moved[origin, oil]
    labels = np.tile(np.arange(5), 2 * n)
    route_cells = None
    route_status = "NOT_ROUTED_ZERO_OUTPUT_PARENT"
    target_record = {"status": route_status, "targets": [0.0] * 5}
    if new_output > 0 and sizing.status != "ZERO_OUTPUT_WITH_SELECTED_INPUTS":
        target_record = tag_floored_column_targets(shares, float(combined_rows.sum()), tags.sum(axis=0))
        if target_record["status"] == "INCOMPATIBLE_TAGGED_ROUTE":
            raise ValueError(f"fixed crude tags make processing route infeasible for {inp.country}")
        route = route_processing_inputs(
            combined_rows, target_record["targets"], tags, labels, controls={
                "epsilon": EPSILON, "tolerance": 1e-13, "max_iterations": 10000,
            },
        )
        route_status = route.status
        if route.status != "PASS":
            raise ValueError(f"processing row routing failed for {inp.country}: {route.status}")
        route_cells = route.cells
    return {
        "country": inp.country,
        "position": position,
        "s39_rows": post,
        "s39_y": post_y,
        "route_cells": route_cells,
        "shares": shares,
        "output_positive": new_output > 0,
        "recipe_alloc": np.asarray(reconstruction.energy_allocations, dtype=np.float64),
        "delta_va": np.asarray(result.delta_va, dtype=np.float64),
        "result": result,
        "sizing_status": sizing.status,
        "route_status": route_status,
        "targets": target_record,
    }


def materialize(inputs: list[Any], projection: Any, tensor: dict[str, np.ndarray],
                reference: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Materialize source-space child rows and routing cells using the fixed build method."""
    n, ns = len(projection.country_labels), len(projection.parent_sector_labels)
    oilseed_rows, oilseed_y = type_oilseed_rows(projection, tensor)
    arrays: dict[str, Any] = {
        "rows_parent": np.zeros((n, 2, 5, n * ns), dtype=np.float64),
        "y_parent": np.zeros((n, 2, 5, n), dtype=np.float64),
        "s39_shares": np.zeros((n, 5), dtype=np.float64),
        "s39_output_positive": np.zeros(n, dtype=bool),
        "route_cells": [],
        "recipe_alloc": np.zeros((n, ns), dtype=np.float64),
        "delta_va": np.zeros((n, ns), dtype=np.float64),
    }
    arrays["rows_parent"][:, 0] = oilseed_rows
    arrays["y_parent"][:, 0] = oilseed_y
    records = []
    for position, inp in enumerate(inputs):
        record = country_block(inp, position, projection, tensor, reference, oilseed_rows)
        arrays["rows_parent"][:, 1, :, position * ns:(position + 1) * ns] = record["s39_rows"]
        arrays["y_parent"][:, 1, :, position] = record["s39_y"]
        arrays["route_cells"].append(record["route_cells"])
        arrays["s39_shares"][position] = record["shares"]
        arrays["s39_output_positive"][position] = record["output_positive"]
        arrays["recipe_alloc"][position] = record["recipe_alloc"]
        arrays["delta_va"][position] = record["delta_va"]
        result = record.pop("result")
        record["ledger"] = {name: np.asarray(getattr(result, name), dtype=np.float64).tolist()
                             for name in ("M", "V_exch", "V_diag", "A", "U", "phi_prime", "j_in", "k", "delta_x")}
        records.append({key: value for key, value in record.items()
                        if key not in {"s39_rows", "s39_y", "route_cells"}})
    return arrays, records
