"""Source-native projection helpers for the revised calculation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
import pandas as pd

from .reconstruction import R3CountryInput

S5 = "Cultivation of oil seeds"
S39 = "Processing vegetable oils and fats"
OILS = ("palm", "soybean", "sunflower", "rapeseed", "other")


def decode(values: Any) -> list[str]:
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def read_tensor(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.asarray(archive[name]).copy() for name in archive.files}


def project_source(path: Path, tensor: dict[str, np.ndarray], *, band: int = 512) -> SimpleNamespace:
    """Read source axes and project the two disaggregated parent rows."""
    with h5py.File(path, "r") as handle:
        data = handle["mrio_data"]
        countries = decode(data["Z/index_level_0_values"][:])
        sectors = decode(data["Z/index_level_1_values"][:])
        n, ns = len(countries), len(sectors)
        if n == 0 or ns == 0 or len(set(countries)) != n or len(set(sectors)) != ns:
            raise ValueError("source country and parent-sector axes must be unique and nonempty")
        expected = (n * ns, n * ns)
        if data["Z/values"].shape != expected or data["Y/values"].shape != (n * ns, n):
            raise ValueError("source Z and Y shapes do not match their declared axes")
        if "Former USSR" not in countries or S5 not in sectors or S39 not in sectors:
            raise ValueError("source axes lack required country or parent sectors")
        p5, p39 = sectors.index(S5), sectors.index(S39)
        fsu = countries.index("Former USSR")
        retired = slice(fsu * ns, (fsu + 1) * ns)
        y = np.asarray(data["Y/values"][:], dtype=np.float64)
        y[retired] = 0.0
        y[:, fsu] = 0.0
        source_z = np.zeros((n, 2, n * ns), dtype=np.float64)
        source_y = np.zeros((n, 2, n), dtype=np.float64)
        child_z = np.zeros((n, 5, n * ns), dtype=np.float64)
        child_y = np.zeros((n, 5, n), dtype=np.float64)
        processing = np.zeros((n * ns, n), dtype=np.float64)
        column_sums = np.zeros(n * ns, dtype=np.float64)
        row_sums = np.zeros(n * ns, dtype=np.float64)
        selected = {i * ns + p: (i, k) for i in range(n) for k, p in enumerate((p5, p39))}
        for first in range(0, n * ns, band):
            block = np.asarray(data["Z/values"][first:first + band, :], dtype=np.float64)
            block[:, retired] = 0.0
            lo, hi = max(first, retired.start), min(first + len(block), retired.stop)
            if lo < hi:
                block[lo - first:hi - first] = 0.0
            if not np.isfinite(block).all():
                raise ValueError("source Z contains nonfinite values")
            row_sums[first:first + len(block)] = block.sum(axis=1)
            column_sums += block.sum(axis=0)
            processing[first:first + len(block)] = block[:, np.arange(n) * ns + p39]
            for row in range(first, first + len(block)):
                if row not in selected:
                    continue
                country, parent_kind = selected[row]
                source_z[country, parent_kind] = block[row - first]
                source_y[country, parent_kind] = y[row]
                if parent_kind == 1:
                    weights = np.asarray(tensor["W_s39"][country], dtype=float).copy()
                    weights[country] = tensor["D_s39"][country]
                    child_z[country] = (
                        block[row - first].reshape(n, ns)[:, None, :] * weights[:, :, None]
                    ).transpose(1, 0, 2).reshape(5, n * ns)
                    child_y[country] = (y[row, :, None] * weights).T
        direct_labels = decode(data["F/row_labels"][:])
        f_labels = [json.loads(value) for value in direct_labels]
        va_row = next(index for index, label in enumerate(f_labels) if label[0] == "Value added [Mio Euro]")
        direct_f = np.asarray(data["F/values"][:], dtype=np.float64)
        direct_f[:, retired] = 0.0
        x = (row_sums + y.sum(axis=1)).reshape(n, ns)
        value_added = direct_f[va_row].reshape(n, ns)
        return SimpleNamespace(
            country_labels=tuple(countries), parent_sector_labels=tuple(sectors),
            source_rows_Z=source_z, source_rows_Y=source_y, y_collapsedrows=y,
            baseline_x=x, baseline_value_added=value_added,
            column_sum_Z=column_sums.reshape(n, ns),
            column_gap=x - column_sums.reshape(n, ns) - value_added,
            processing_columns_Z=processing, baseline_source_oil_rows_Z=child_z,
            baseline_source_oil_rows_Y=child_y,
            baseline_child_output_s39=child_z.sum(axis=2) + child_y.sum(axis=2),
        )


def expanded_sectors(sectors: tuple[str, ...] | list[str]) -> list[str]:
    return [child for sector in sectors for child in
            ([sector + " - " + oil for oil in OILS] if sector in (S5, S39) else [sector])]


def native_source_gaps(path: Path, projection: SimpleNamespace) -> dict[str, np.ndarray]:
    """Compute the source-native column discrepancy separately for F and Q."""
    n = len(projection.country_labels)
    ns = len(projection.parent_sector_labels)
    fsu = projection.country_labels.index("Former USSR")
    gaps: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as handle:
        for name in ("F", "Q"):
            group = handle[f"mrio_data/{name}"]
            labels = [json.loads(value) for value in decode(group["row_labels"][:])]
            va_row = next(index for index, label in enumerate(labels) if label[0] == "Value added [Mio Euro]")
            value_added = np.asarray(group["values"][va_row], dtype=np.float64).reshape(n, ns).copy()
            value_added[fsu] = 0.0
            gaps[name] = projection.baseline_x - projection.column_sum_Z - value_added
    return gaps


def energy_indices(labels: tuple[str, ...] | list[str], expected_count: int = 17) -> list[int]:
    selected = [index for index, name in enumerate(labels)
                if name.startswith("Production of electricity")
                or name.startswith('"Manufacture of gas')
                or name.startswith("Manufacture of gas")
                or name in ("Petroleum Refinery", "Transmission of electricity",
                            "Distribution and trade of electricity", "Steam and hot water supply")]
    if expected_count is not None and len(selected) != expected_count:
        raise ValueError(f"expected {expected_count} energy rows; found {len(selected)}")
    return selected


def typed_reference(projection: SimpleNamespace, tensor: dict[str, np.ndarray]) -> dict[str, Any]:
    """Derive processing input, export and home-sale references from parent sales."""
    n, ns = len(projection.country_labels), len(projection.parent_sector_labels)
    parent = projection.parent_sector_labels.index(S39)
    raw = projection.source_rows_Z.reshape(n, 2, n, ns)
    weights = []
    for suffix in ("s5", "s39"):
        vector = np.asarray(tensor[f"W_{suffix}"], dtype=float).copy()
        vector[np.arange(n), np.arange(n)] = tensor[f"D_{suffix}"]
        weights.append(vector)
    phi = np.einsum("abo,ab->bo", weights[0], raw[:, 0, :, parent])
    foreign = raw[:, 1, :, parent].copy()
    foreign[np.arange(n), np.arange(n)] = 0.0
    phi += np.einsum("abo,ab->bo", weights[1], foreign)
    sales = raw[:, 1].sum(axis=2) + projection.source_rows_Y[:, 1]
    foreign_sales = sales.copy()
    foreign_sales[np.arange(n), np.arange(n)] = 0.0
    exports = np.einsum("abo,ab->ao", weights[1], foreign_sales)
    home = np.diag(sales)
    output = projection.baseline_x[:, parent]
    if not np.allclose(exports.sum(axis=1) + home, output, atol=1e-8, rtol=1e-11):
        raise ValueError("typed sales do not reconstruct source processing output")
    return {"phi": phi, "exports": exports, "home": home, "x": output, "weights": weights}


def make_country_inputs(projection: SimpleNamespace, tensor: dict[str, np.ndarray], form_bridge: pd.DataFrame,
                        country_mapping: pd.DataFrame, trade: pd.DataFrame, crosswalk: pd.DataFrame,
                        markup_by_country: dict[str, np.ndarray], recipe_by_country: dict[str, dict[str, Any]],
                        world_records: pd.DataFrame) -> list[R3CountryInput]:
    """Build one country-local operator input on the supplied source axes."""
    n = len(projection.country_labels)
    ns = len(projection.parent_sector_labels)
    parent = projection.parent_sector_labels.index(S39)
    rows = projection.source_rows_Z.reshape(n, 2, n, ns)
    weights = []
    for suffix in ("s5", "s39"):
        vector = np.asarray(tensor[f"W_{suffix}"], dtype=float).copy()
        vector[np.arange(n), np.arange(n)] = tensor[f"D_{suffix}"]
        weights.append(vector)
    mapping = country_mapping.set_index("rex3_country_name")
    codes = tuple(str(int(mapping.loc[name, "m49_code"])).zfill(3)
                  if name in mapping.index and pd.notna(mapping.loc[name, "m49_code"]) else ""
                  for name in projection.country_labels)
    cross = crosswalk.copy()
    code_field = next((name for name in ("hs6", "hs_code", "cmdCode") if name in cross), None)
    if code_field is None:
        raise ValueError("oil crosswalk lacks HS6 identities")
    if not {"parent_sector", "disposition", "hs_nomenclature", "oil_type"}.issubset(cross.columns):
        raise ValueError("oil crosswalk is missing required classification columns")
    included = cross.parent_sector.eq("S39") & cross.disposition.eq("include")
    crude_codes = set(cross.loc[included & cross.hs_nomenclature.astype(str).str.strip().str.startswith("Crude"), code_field].astype(str).str.zfill(6))
    bilateral = trade.copy()
    for column in ("reporter_m49", "partner_m49"):
        bilateral[column] = bilateral[column].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(3)
    bilateral["hs6"] = bilateral["hs6"].astype(str).str.zfill(6)
    importer_reporters = set(bilateral.loc[bilateral.flow.eq("import"), "reporter_m49"])
    bridge = form_bridge.copy()
    bridge["importer_m49"] = bridge.importer_m49.astype(str).str.zfill(3)
    bridge["exporter_m49"] = bridge.exporter_m49.astype(str).str.zfill(3)
    grouped_bridge = {code: group.to_dict("records") for code, group in bridge.groupby("importer_m49")}
    world = world_records.copy()
    world["reporter_m49"] = world.reporter_m49.astype(str).str.zfill(3)
    world["hs6"] = world.hs6.astype(str).str.zfill(6)
    world_imports = world[world.flow.eq("import") & world.hs6.isin(crude_codes)]
    imports = world_imports.groupby("reporter_m49").primary_value_usd.sum()
    crude = bilateral[bilateral.hs6.isin(crude_codes)]
    mirrors = crude[crude.flow.eq("export")].groupby("partner_m49").primary_value_usd.sum()
    energy = energy_indices(projection.parent_sector_labels, expected_count=None)
    result: list[R3CountryInput] = []
    for b, name in enumerate(projection.country_labels):
        local_z = rows[:, 1, b, :][:, None, :] * weights[1][:, b, :, None]
        local_y = projection.source_rows_Y[:, 1, b][:, None] * weights[1][:, b, :]
        phi = (rows[:, 0, b, parent][:, None] * weights[0][:, b]).sum(axis=0)
        foreign = local_z[:, :, parent].copy()
        foreign[b] = 0.0
        phi += foreign.sum(axis=0)
        raw_imports = imports.get(codes[b]) if codes[b] in importer_reporters else mirrors.get(codes[b])
        crude_imports = None if raw_imports is None else float(raw_imports) / 1.053 / 1_000_000
        recipe = recipe_by_country[name]
        coefficients = np.asarray(recipe["coefficients"], dtype=float)
        result.append(R3CountryInput(
            country=name, importer_m49=codes[b], origin_labels=tuple(projection.country_labels),
            origin_m49=codes, parent_sector_labels=tuple(projection.parent_sector_labels),
            form_rows=grouped_bridge.get(codes[b], []), source_z_s39=local_z, source_y_s39=local_y,
            baseline_x=projection.baseline_x[b], baseline_va=projection.baseline_value_added[b],
            column_gap=projection.column_gap[b], s39_parent_index=parent,
            s39_child_output=projection.baseline_child_output_s39[b], phi_base=phi,
            domestic_energy_purchases=coefficients,
            energy_row_indices=tuple(int(i) for i in np.flatnonzero(coefficients)),
            nu=float(recipe["intermediate_share"]), markup_by_oil=markup_by_country[name],
            crude_imports_mio_eur=crude_imports,
            t1_source_status="observed_subtotal" if raw_imports is not None else "no_returned_crude_records",
        ))
    return result
