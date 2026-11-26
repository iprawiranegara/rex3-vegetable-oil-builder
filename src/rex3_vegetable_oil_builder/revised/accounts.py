"""HDF5 materialization and account/coefficient construction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .projection import OILS, S5, S39, decode, expanded_sectors
from .policies import scale_direct_accounts

OUTPUT_FLOOR = 1e-3
ACCOUNT_ATOL = 1e-8
ACCOUNT_RTOL = 1e-12


def source_account_gaps(source: Path, projection: Any) -> dict[str, np.ndarray]:
    """Compute independent source-native F and Q gaps before allocating children."""
    n = len(projection.country_labels)
    ns = len(projection.parent_sector_labels)
    fsu = projection.country_labels.index("Former USSR")
    result: dict[str, np.ndarray] = {}
    with h5py.File(source, "r") as handle:
        for name in ("F", "Q"):
            group = handle[f"mrio_data/{name}"]
            labels = [json.loads(value) for value in decode(group["row_labels"][:])]
            va = next(index for index, label in enumerate(labels) if label[0] == "Value added [Mio Euro]")
            values = np.asarray(group["values"][va], dtype=np.float64).reshape(n, ns).copy()
            values[fsu] = 0.0
            result[name] = projection.baseline_x - projection.column_sum_Z - values
    return result


def close_child_value_added(source: Path, projection: Any, assembled: dict[str, Any]) -> dict[str, Any]:
    """Set child VA to output minus routed purchases and its own allocated source gap."""
    gaps = source_account_gaps(source, projection)
    n = len(projection.country_labels)
    ns = len(projection.parent_sector_labels)
    children = assembled["child"]
    purchases = assembled["cc"].sum(axis=0)
    report: dict[str, Any] = {}
    for name in ("F", "Q"):
        with h5py.File(source, "r") as handle:
            labels = [json.loads(value) for value in decode(handle[f"mrio_data/{name}/row_labels"][:])]
        va = next(index for index, label in enumerate(labels) if label[0] == "Value added [Mio Euro]")
        before = assembled["fq"][name][va, children].reshape(-1, 2, 5).sum(axis=2)
        expected_gap = np.zeros(len(children), dtype=np.float64)
        for country in range(n):
            for group_index, parent_name in enumerate((S5, S39)):
                parent_index = projection.parent_sector_labels.index(parent_name)
                child_slice = slice(country * 10 + group_index * 5, country * 10 + group_index * 5 + 5)
                expected_gap[child_slice] = gaps[name][country, parent_index] * assembled["shares"][country, group_index]
        assembled["fq"][name][va, children] = assembled["x"][children] - purchases - expected_gap
        after = assembled["fq"][name][va, children].reshape(-1, 2, 5).sum(axis=2)
        report[name] = {"max_abs_parent_va_change": float(np.abs(after - before).max(initial=0.0)),
                        "basis": "child output minus routed inputs minus allocated source-native account discrepancy"}
    assembled["source_gaps"] = gaps
    return report


def _sector_parent(name: str, parents: list[str]) -> str:
    for candidate in (S5, S39):
        prefix = candidate + " - "
        if name.startswith(prefix):
            return candidate
    if name not in parents:
        raise ValueError(f"expanded sector has no parent mapping: {name}")
    return name


def assemble_accounts(source: Path, projection: Any, tensor: dict[str, np.ndarray], arrays: dict[str, Any],
                      *, satellite_policy_fn, manifest: list[dict[str, Any]]) -> dict[str, Any]:
    """Expand typed parent accounts without historical satellite injection."""
    countries = list(projection.country_labels)
    parents = list(projection.parent_sector_labels)
    n, ns = len(countries), len(parents)
    expanded = expanded_sectors(parents)
    nc = len(expanded)
    dimension = n * nc
    local = np.array([parents.index(_sector_parent(name, parents)) for name in expanded], dtype=int)
    parent_columns = np.arange(dimension) // nc * ns + local[np.arange(dimension) % nc]
    children = np.array([
        i * nc + expanded.index(parent + " - " + oil)
        for i in range(n) for parent in (S5, S39) for oil in OILS
    ], dtype=int)
    mask = np.zeros(dimension, dtype=bool)
    mask[children] = True
    keep = np.flatnonzero(~mask)
    fsu = countries.index("Former USSR")
    p5, p39 = parents.index(S5), parents.index(S39)
    rows = arrays["rows_parent"].reshape(n * 10, n * ns)
    yd = arrays["y_parent"].reshape(n * 10, n)
    shares = np.zeros((n, 2, 5), dtype=np.float64)
    fallbacks: list[dict[str, Any]] = []
    for i, country in enumerate(countries):
        s5_rows = rows[i * 10:i * 10 + 5]
        s5_y = yd[i * 10:i * 10 + 5]
        s5_output = s5_rows.sum(axis=1) + s5_y.sum(axis=1)
        shares[i, 0] = s5_output / s5_output.sum() if s5_output.sum() > 0 else tensor["D_s5"][i]
        active = arrays["route_cells"][i] is not None and bool(arrays["s39_output_positive"][i])
        shares[i, 1] = arrays["s39_shares"][i] if active else tensor["D_s39"][i]
        for group_index, is_active in enumerate((s5_output.sum() > 0, active)):
            if not is_active:
                fallbacks.append({"country": country, "parent": ("oilseed", "processing")[group_index],
                                  "basis": "retained domestic composition; parent split inactive or not routed",
                                  "shares": shares[i, group_index].tolist()})
    child_rows = np.zeros((n * 10, dimension), dtype=np.float64)
    child_rows[:, keep] = rows[:, parent_columns[keep]]
    route_index = np.array([(c // 10) * 5 + c % 5 + (c % 10 // 5) * 5 * n for c in range(n * 10)])
    for i in range(n):
        child_rows[:, children[i * 10:i * 10 + 5]] = rows[:, i * ns + p5, None] * shares[i, 0]
        if arrays["route_cells"][i] is None:
            child_rows[:, children[i * 10 + 5:i * 10 + 10]] = rows[:, i * ns + p39, None] * shares[i, 1]
        else:
            child_rows[:, children[i * 10 + 5:i * 10 + 10]] = np.asarray(arrays["route_cells"][i])[route_index]
    child_cols = np.zeros((dimension, n * 10), dtype=np.float64)
    old_purchases = np.zeros(dimension, dtype=np.float64)
    source_cols = np.concatenate([[i * ns + p5, i * ns + p39] for i in range(n)])
    with h5py.File(source, "r") as handle:
        data = handle["mrio_data"]
        for first in range(0, n * ns, 512):
            slab = np.asarray(data["Z/values"][first:first + 512, :], dtype=np.float64)[:, source_cols]
            slab[:, 2 * fsu:2 * fsu + 2] = 0.0
            selected = keep[(parent_columns[keep] >= first) & (parent_columns[keep] < first + len(slab))]
            values = slab[parent_columns[selected] - first].reshape(len(selected), n, 2)
            values[selected // nc == fsu] = 0.0
            old_purchases[selected] = values.sum(axis=(1, 2))
            for i in range(n):
                own = selected // nc == i
                if own.any():
                    values[own, i, 1] += arrays["recipe_alloc"][i, local[selected[own] % nc]]
            child_cols[selected] = (values[:, :, :, None] * shares[None]).reshape(len(selected), n * 10)
        child_cols[children] = child_rows[:, children]
        x = projection.baseline_x.reshape(-1)[parent_columns].copy()
        x[keep] += child_cols[keep].sum(axis=1) - old_purchases[keep]
        x[children] = child_rows.sum(axis=1) + yd.sum(axis=1)
        fq: dict[str, np.ndarray] = {}
        for name in ("F", "Q"):
            raw = np.asarray(data[f"{name}/values"][:], dtype=np.float64)
            raw[:, fsu * ns:(fsu + 1) * ns] = 0.0
            expanded_accounts = raw[:, parent_columns].copy()
            labels = [json.loads(value) for value in decode(data[f"{name}/row_labels"][:])]
            va = next(index for index, label in enumerate(labels) if label[0] == "Value added [Mio Euro]")
            expanded_accounts[va, keep] += arrays["delta_va"].reshape(-1)[parent_columns[keep]]
            for i in range(n):
                for group_index, parent_index in enumerate((p5, p39)):
                    selected_children = children[i * 10 + group_index * 5:i * 10 + group_index * 5 + 5]
                    column = raw[:, i * ns + parent_index].copy()
                    column[va] += arrays["delta_va"][i, parent_index]
                    expanded_accounts[:, selected_children] = column[:, None] * shares[i, group_index]
            fq[name] = expanded_accounts
    fq, dispositions = satellite_policy_fn(fq, manifest)
    # Use realized child output for residual VA and the matching activity baseline.
    realized_shares = np.zeros_like(shares)
    old_output = projection.baseline_x.reshape(-1)[parent_columns].copy()
    for i in range(n):
        for group_index, parent_index in enumerate((p5, p39)):
            selected = children[i * 10 + group_index * 5:i * 10 + group_index * 5 + 5]
            total = x[selected].sum()
            realized_shares[i, group_index] = x[selected] / total if total > 0 else tensor[("D_s5", "D_s39")[group_index]][i]
            old_output[selected] = projection.baseline_x[i, parent_index] * realized_shares[i, group_index]
    assembled = {"child": children, "cc": child_cols, "x": x, "fq": fq, "shares": realized_shares}
    close_child_value_added(source, projection, assembled)
    with h5py.File(source, "r") as handle:
        for name in ("F", "Q"):
            labels = [json.loads(value) for value in decode(handle[f"mrio_data/{name}/row_labels"][:])]
            va = next(index for index, label in enumerate(labels) if label[0] == "Value added [Mio Euro]")
            fq[name] = scale_direct_accounts(fq[name], old_output, x, va)
    shares = realized_shares
    return {"child": children, "po": parent_columns, "shares": shares, "cr": child_rows,
            "cc": child_cols, "yr": yd, "x": x, "fq": fq, "fallbacks": fallbacks,
            "satellite_dispositions": dispositions, "expanded_sectors": expanded,
            "recipe_alloc": arrays["recipe_alloc"]}


def add_coefficients(path: Path, *, band: int = 512) -> dict[str, Any]:
    """Write B and S from stored accounts, leaving inverse construction to its stage."""
    with h5py.File(path, "r+") as handle:
        data = handle["mrio_data"]
        z = data["Z/values"]
        x = np.asarray(data["x/values"][:], dtype=np.float64).reshape(-1)
        inverse = np.divide(1.0, x, out=np.zeros_like(x), where=x > OUTPUT_FLOOR)
        for name in ("A", "B"):
            if name in data:
                raise FileExistsError(f"coefficient group already exists: {name}")
            group = data.create_group(name)
            for key, item in data["Z"].items():
                if key != "values":
                    handle.copy(item, group, name=key)
            values = group.create_dataset("values", shape=z.shape, dtype="float64",
                                          chunks=(min(band, z.shape[0]), min(band, z.shape[1])),
                                          compression="gzip", compression_opts=1)
            values.attrs["shape"] = np.asarray(z.shape)
        a_error = b_error = 0.0
        for first in range(0, z.shape[0], band):
            slab = np.asarray(z[first:first + band, :], dtype=np.float64)
            new_a = slab * inverse[None, :]
            data["A/values"][first:first + len(slab)] = new_a
            data["B/values"][first:first + len(slab)] = inverse[first:first + len(slab), None] * slab
            a_error = max(a_error, float(np.max(np.abs(new_a - new_a))))
            if not np.isfinite(new_a).all():
                raise ValueError("A contains nonfinite values")
        f = data["F"]
        if "S" in data:
            raise FileExistsError("coefficient group already exists: S")
        group = data.create_group("S")
        for key, item in f.items():
            if key != "values":
                handle.copy(item, group, name=key)
        s_values = group.create_dataset("values", shape=f["values"].shape, dtype="float64",
                                        chunks=(min(64, f["values"].shape[0]), min(band, f["values"].shape[1])),
                                        compression="gzip", compression_opts=1)
        for first in range(0, f["values"].shape[0], 64):
            last = min(first + 64, f["values"].shape[0])
            s_values[first:last] = np.asarray(f["values"][first:last], dtype=np.float64) * inverse[None, :]
        handle.flush()
        return {"output_floor": OUTPUT_FLOOR, "A_B_written": True, "S_written": True}


def write_accounts(source: Path, destination: Path, projection: Any, assembled: dict[str, Any], *, band: int = 512) -> None:
    """Write source-derived Z/Y/x/F/Q and axis labels to a new HDF5."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("revised output file already exists")
    countries = list(projection.country_labels)
    n, ns = len(countries), len(projection.parent_sector_labels)
    expanded = assembled["expanded_sectors"]
    nc, dimension = len(expanded), len(countries) * len(expanded)
    parent_columns = assembled["po"]
    children = assembled["child"]
    child_positions = {int(index): row for row, index in enumerate(children)}
    x = assembled["x"]
    inverse = np.divide(1.0, x, out=np.zeros_like(x), where=x > OUTPUT_FLOOR)
    string = h5py.string_dtype("utf-8")
    with h5py.File(source, "r") as src, h5py.File(destination, "x") as dst:
        data = dst.create_group("mrio_data")
        groups = {}
        shapes = {"Z": (dimension, dimension), "Y": (dimension, n), "x": (dimension, 1),
                  "F": assembled["fq"]["F"].shape, "Q": assembled["fq"]["Q"].shape}
        for name, shape in shapes.items():
            group = data.create_group(name)
            groups[name] = group
            group.attrs["shape"] = shape
            group.attrs["dtype"] = "float64"
            group.create_dataset("values", shape=shape, dtype="float64",
                                 chunks=(min(band, shape[0]), min(2048, shape[1])),
                                 compression="gzip", compression_opts=1)
            if name in ("Z", "Y", "x"):
                group.create_dataset("index_level_0_values", data=countries, dtype=string)
                group.create_dataset("index_level_1_values", data=expanded, dtype=string)
                row_codes = np.repeat(np.arange(n), nc)
                sector_codes = np.tile(np.arange(nc), n)
                group.create_dataset("index_level_0_codes", data=row_codes)
                group.create_dataset("index_level_1_codes", data=sector_codes)
                labels = [json.dumps([countries[i], expanded[j]], separators=(",", ":"))
                          for i, j in zip(row_codes, sector_codes)]
                group.create_dataset("row_labels", data=labels, dtype=string)
            if name in ("Z", "F", "Q"):
                group.create_dataset("columns_level_0_values", data=countries, dtype=string)
                group.create_dataset("columns_level_1_values", data=expanded, dtype=string)
                col_codes = np.repeat(np.arange(n), nc)
                sector_codes = np.tile(np.arange(nc), n)
                group.create_dataset("columns_level_0_codes", data=col_codes)
                group.create_dataset("columns_level_1_codes", data=sector_codes)
                labels = [json.dumps([countries[i], expanded[j]], separators=(",", ":"))
                          for i, j in zip(col_codes, sector_codes)]
                group.create_dataset("col_labels", data=labels, dtype=string)
            if name == "Y":
                group.create_dataset("columns_level_0_values", data=countries, dtype=string)
                group.create_dataset("columns_level_1_values", data=["FinalDemand_Total"], dtype=string)
                group.create_dataset("columns_level_0_codes", data=np.arange(n))
                group.create_dataset("columns_level_1_codes", data=np.zeros(n, dtype=int))
                group.create_dataset("col_labels", data=[json.dumps([country, "FinalDemand_Total"]) for country in countries], dtype=string)
            if name == "x":
                group.create_dataset("col_labels", data=['["Total Output","value"]'], dtype=string)
                group.create_dataset("columns_values", data=["value"], dtype=string)
            if name in ("F", "Q"):
                for key, item in src[f"mrio_data/{name}"].items():
                    if key.startswith("index") or key == "row_labels":
                        src.copy(item, group, name=key)
        with h5py.File(source, "r") as src:
            old_z = src["mrio_data/Z/values"]
            for first in range(0, dimension, band):
                last = min(first + band, dimension)
                source_rows = parent_columns[first:last]
                low, high = int(source_rows.min()), int(source_rows.max()) + 1
                block = np.asarray(old_z[low:high, :], dtype=np.float64)[source_rows - low][:, parent_columns]
                block[:, parent_columns // ns == countries.index("Former USSR")] = 0.0
                block[source_rows // ns == countries.index("Former USSR")] = 0.0
                block[:, children] = assembled["cc"][first:last]
                for row in range(first, last):
                    if row in child_positions:
                        block[row - first] = assembled["cr"][child_positions[row]]
                groups["Z"]["values"][first:last] = block
            y = projection.y_collapsedrows[parent_columns].copy()
            y[children] = assembled["yr"]
            groups["Y"]["values"][:] = y
            groups["x"]["values"][:] = x[:, None]
            for name in ("F", "Q"):
                groups[name]["values"][:] = assembled["fq"][name]
        metadata = dst.create_group("metadata")
        metadata.attrs["status"] = "REVISED_SCENARIO_NOT_PRODUCTION"
        metadata.attrs["satellite_policy"] = "source-parent account allocation; incompatible replacements withheld"
        metadata.attrs["output_floor"] = OUTPUT_FLOOR
        dst.flush()


def validate_accounts(path: Path, projection: Any, assembled: dict[str, Any], *, band: int = 512) -> dict[str, Any]:
    """Check row identity and separate source-native F/Q discrepancies."""
    with h5py.File(path, "r") as handle:
        data = handle["mrio_data"]
        x = np.asarray(data["x/values"][:], dtype=np.float64).reshape(-1)
        row_sums = np.zeros_like(x)
        column_sums = np.zeros_like(x)
        finite = True
        z = data["Z/values"]
        for first in range(0, len(x), band):
            block = np.asarray(z[first:first + band], dtype=np.float64)
            row_sums[first:first + len(block)] = block.sum(axis=1)
            column_sums += block.sum(axis=0)
            finite = finite and bool(np.isfinite(block).all())
        y = np.asarray(data["Y/values"][:], dtype=np.float64)
        row_error = np.abs(row_sums + y.sum(axis=1) - x)
        failed_rows = int(np.count_nonzero(row_error > ACCOUNT_ATOL + ACCOUNT_RTOL * np.abs(x)))
        checks: dict[str, Any] = {
            "row_identity": {"max_abs": float(row_error.max(initial=0)), "failed_cells": failed_rows},
            "finite_accounts": finite and bool(np.isfinite(x).all()) and bool(np.isfinite(y).all()),
            "account_gaps": {},
        }
        n, ns = len(projection.country_labels), len(projection.parent_sector_labels)
        parent_columns = assembled["po"]
        children = assembled["child"]
        shares = assembled["shares"]
        gaps = assembled.get("source_gaps") or source_account_gaps(Path(assembled["source_path"]), projection)
        for name in ("F", "Q"):
            group = data[name]
            labels = [json.loads(value) for value in decode(group["row_labels"][:])]
            va = next(index for index, label in enumerate(labels) if label[0] == "Value added [Mio Euro]")
            observed = np.asarray(group["values"][va], dtype=np.float64)
            expected_gap = gaps[name].reshape(-1)[parent_columns].copy()
            for i in range(n):
                for group_index, parent in enumerate((S5, S39)):
                    parent_index = projection.parent_sector_labels.index(parent)
                    selected = children[i * 10 + group_index * 5:i * 10 + group_index * 5 + 5]
                    expected_gap[selected] = gaps[name][i, parent_index] * shares[i, group_index]
            error = np.abs(x - column_sums - observed - expected_gap)
            failed = int(np.count_nonzero(error > ACCOUNT_ATOL + ACCOUNT_RTOL * np.abs(x)))
            checks["account_gaps"][name] = {"max_abs": float(error.max(initial=0)), "failed_cells": failed}
            finite = finite and bool(np.isfinite(group["values"][:]).all())
        checks["finite_accounts"] = finite
        checks["pass"] = bool(finite and failed_rows == 0 and all(item["failed_cells"] == 0 for item in checks["account_gaps"].values()))
        return checks
