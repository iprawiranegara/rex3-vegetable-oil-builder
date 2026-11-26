"""Scenario-specific allocation policies with explicit omitted-data handling."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

OIL_ORDER = ("palm", "soybean", "sunflower", "rapeseed", "other")

# Each link is numerator item/element followed by denominator item/element.
CHAINS: dict[str, tuple[tuple[str, str, str, str], ...]] = {
    "groundnut": (("244", "5510", "242", "5023"),),
    "coconut": (("251", "5510", "249", "5023"), ("252", "5510", "251", "5023")),
    "soybean": (("237", "5510", "236", "5023"),),
    "sunflower": (("268", "5510", "267", "5023"),),
    "rapeseed": (("271", "5510", "270", "5023"),),
    "cottonseed": (("331", "5510", "329", "5023"),),
    "olive": (("261", "5510", "260", "5023"),),
    "castor": (("266", "5510", "265", "5023"),),
    "sesame": (("290", "5510", "289", "5023"),),
    "linseed": (("334", "5510", "333", "5023"),),
    "safflower": (("281", "5510", "280", "5023"),),
    "mustard": (("293", "5510", "292", "5023"),),
    "palm": (("257", "5510", "254", "5510"),),
}


def correct_extraction_tensor(
    tensor: Mapping[str, np.ndarray],
    countries: Sequence[str],
    corrected_weights: Mapping[str, Sequence[float]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Update only foreign L4, domestic L4 and inherited foreign L3 branches."""
    result = {key: np.asarray(value).copy() for key, value in tensor.items()}
    required = {"W_s5", "D_s5", "lvl_s5", "Dlvl_s5"}
    if not required.issubset(result):
        raise ValueError("extraction tensor is missing required cultivation arrays")
    n = len(countries)
    if result["W_s5"].shape != (n, n, 5) or result["D_s5"].shape != (n, 5):
        raise ValueError("cultivation tensor dimensions do not match the country axis")
    if result["lvl_s5"].shape != (n, n) or result["Dlvl_s5"].shape != (n,):
        raise ValueError("cultivation tensor fallback levels do not match the country axis")
    positions = {name: index for index, name in enumerate(countries)}
    changes: list[dict[str, Any]] = []
    for name, raw_weights in corrected_weights.items():
        if name not in positions:
            raise ValueError(f"extraction weight names an unknown country: {name}")
        vector = np.asarray(raw_weights, dtype=float)
        if vector.shape != (5,) or not np.isfinite(vector).all() or (vector < 0).any() or not np.isclose(vector.sum(), 1.0):
            raise ValueError("invalid corrected extraction composition")
        i = positions[name]
        selected = result["lvl_s5"][i] == 4
        if result["Dlvl_s5"][i] == 4:
            selected |= result["lvl_s5"][i] == 3
        if selected.any():
            result["W_s5"][i, selected] = vector
            changes.append({"country": name, "branch": "foreign L4 or inherited domestic L4", "vectors": int(selected.sum())})
        if result["Dlvl_s5"][i] == 4:
            result["D_s5"][i] = vector
            changes.append({"country": name, "branch": "domestic L4", "vectors": 1})
    return result, {"changes": changes, "changed_vectors": sum(row["vectors"] for row in changes)}


def extraction_ratio(observations: Sequence[Mapping[str, Any]], country: str, crop: str) -> dict[str, Any]:
    """Regenerate a country-first, then World accounting-ratio proxy."""
    if crop not in CHAINS:
        raise ValueError(f"no declared extraction-ratio chain for {crop}")
    index: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for record in observations:
        if int(record.get("year", 2022)) != 2022:
            continue
        key = (str(record["area"]), str(record["item_code"]), str(record["element_code"]))
        if key in index:
            raise ValueError(f"duplicate extraction source observation {key}")
        index[key] = record
    links: list[dict[str, Any]] = []
    factor = 1.0
    for numerator_item, numerator_element, denominator_item, denominator_element in CHAINS[crop]:
        selected = None
        for area in dict.fromkeys((country, "World")):
            numerator = index.get((area, numerator_item, numerator_element))
            denominator = index.get((area, denominator_item, denominator_element))
            if numerator is None or denominator is None:
                continue
            if numerator.get("value") in (None, "") or denominator.get("value") in (None, ""):
                continue
            if numerator.get("unit") != "t" or denominator.get("unit") != "t":
                raise ValueError("extraction source observations must use tonnes")
            n, d = float(numerator["value"]), float(denominator["value"])
            if not np.isfinite([n, d]).all() or n <= 0 or d <= 0 or n > d:
                continue
            selected = {"area": area, "numerator": dict(numerator), "denominator": dict(denominator), "ratio": n / d}
            break
        if selected is None:
            raise ValueError(f"no physically bounded source ratio for {country}/{crop}")
        links.append(selected)
        factor *= selected["ratio"]
    uses_world = any(link["area"] == "World" and country != "World" for link in links)
    return {
        "factor": factor,
        "links": links,
        "observed_mill_yield": False,
        "basis": "World FAO-derived proxy" if uses_world else "country FAO-derived accounting ratio",
    }


def derive_extraction_weights(
    exposure: Sequence[Mapping[str, Any]],
    observations: Sequence[Mapping[str, Any]],
    countries: Sequence[str],
    tensor: Mapping[str, np.ndarray],
) -> tuple[dict[str, list[float]], list[dict[str, Any]]]:
    """Regenerate oil-equivalent compositions from supplied observations and exposure."""
    n = len(countries)
    levels = np.asarray(tensor["lvl_s5"])
    domestic_levels = np.asarray(tensor["Dlvl_s5"])
    if levels.shape != (n, n) or domestic_levels.shape != (n,):
        raise ValueError("cultivation tensor axes differ from the country axis")
    reachable = {countries[i] for i in range(n) if (levels[i] == 4).any() or domestic_levels[i] == 4}
    area_names: dict[str, str] = {}
    for row in observations:
        area = str(row.get("area", ""))
        area_names[area.casefold()] = area
    weights: dict[str, list[float]] = {}
    details: list[dict[str, Any]] = []
    for country in sorted(reachable):
        totals: defaultdict[str, float] = defaultdict(float)
        omissions: list[dict[str, Any]] = []
        components: list[dict[str, Any]] = []
        for row in exposure:
            if str(row.get("country", "")) != country:
                continue
            crop = str(row.get("crop", ""))
            oil = str(row.get("oil", ""))
            if oil not in OIL_ORDER:
                raise ValueError(f"exposure uses an unknown oil group: {oil}")
            if crop not in CHAINS:
                omissions.append({**dict(row), "status": "OMITTED_UNQUANTIFIED", "reason": "no declared extraction-ratio chain"})
                continue
            dataset = "QCL" if crop == "palm" else "SUA"
            faostat_country = str(row.get("faostat_country", country))
            area = area_names.get(faostat_country.casefold(), faostat_country)
            dataset_rows = [record for record in observations if str(record.get("dataset", "SUA")) == dataset]
            try:
                ratio = extraction_ratio(dataset_rows, area, crop)
            except ValueError as exc:
                omissions.append({**dict(row), "status": "OMITTED_UNQUANTIFIED", "reason": str(exc)})
                continue
            production = float(row["production_t"])
            transfer = float(row.get("seed_cotton_allocation", 1.0))
            if not np.isfinite([production, transfer]).all() or production < 0 or not 0 <= transfer <= 1:
                raise ValueError("crop exposure quantities or transfer must be finite and nonnegative")
            proxy = production * transfer * ratio["factor"]
            if proxy < 0 or not np.isfinite(proxy):
                raise ValueError("extraction component is nonfinite or negative")
            totals[oil] += proxy
            components.append({**dict(row), "revised_ratio": ratio, "oil_equivalent_proxy_t": proxy,
                               "transfer_basis": "declared seed allocation proxy" if transfer != 1 else "not applicable"})
        denominator = sum(totals.values())
        if denominator > 0:
            vector = [totals[oil] / denominator for oil in OIL_ORDER]
            weights[country] = vector
            status = "PARTIAL_COMPOSITION_PROXY" if omissions else "FAO_ACCOUNTING_COMPOSITION_PROXY"
        else:
            vector = None
            status = "RETAIN_EXISTING_NO_DATA_COMPOSITION_ASSUMPTION"
        details.append({
            "country": country,
            "status": status,
            "weights": vector,
            "base": "available 2022 crop-production tonnes multiplied by declared extraction-ratio chains",
            "components": components,
            "omissions": omissions,
            "missing_contributions_not_zero": True,
        })
    return weights, details


def satellite_policy(source_accounts: Mapping[str, np.ndarray], historical_manifest: Sequence[Mapping[str, Any]]) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Keep source-parent F/Q allocations and report every withheld replacement."""
    result = {name: np.asarray(values, dtype=float).copy() for name, values in source_accounts.items()}
    report: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    for entry in historical_manifest:
        key = (str(entry["target_matrix"]), int(entry["array_row_index"]), int(entry["array_column_index"]))
        if key in seen:
            raise ValueError(f"duplicate satellite disposition target {key}")
        seen.add(key)
        matrix, row, column = key
        if matrix not in result or row < 0 or column < 0 or row >= result[matrix].shape[0] or column >= result[matrix].shape[1]:
            raise ValueError("satellite disposition target is outside the supplied accounts")
        value = float(result[matrix][row, column])
        if not np.isfinite(value):
            raise ValueError("retained source-parent account is nonfinite")
        report.append({"target_matrix": matrix, "array_row_index": row, "array_column_index": column,
                       "action": "WITHHOLD_INCOMPATIBLE_REPLACEMENT", "historical_value": entry.get("value_to_write"),
                       "retained_value": value, "retained_basis": "allocated source-parent account",
                       "oil_specific_observation": False})
    return result, report


def incremental_recipe(domestic_purchases: Sequence[float], output: float, feedstock_indices: Sequence[int]) -> dict[str, Any]:
    """Compute the domestic non-feedstock purchase recipe for added activity."""
    purchases = np.asarray(domestic_purchases, dtype=float).copy()
    if purchases.ndim != 1 or not np.isfinite(purchases).all():
        raise ValueError("purchase recipe must be a finite vector")
    for index in feedstock_indices:
        if index < 0 or index >= len(purchases):
            raise ValueError("feedstock sector index is outside the recipe axis")
        purchases[index] = 0.0
    if (purchases < 0).any():
        raise ValueError("signed non-feedstock purchases require separate treatment")
    if not np.isfinite(output) or output <= 0:
        if purchases.any():
            raise ValueError("positive recipe purchases without positive output")
        coefficients = np.zeros_like(purchases)
    else:
        coefficients = purchases / output
    return {"coefficients": coefficients, "intermediate_share": float(coefficients.sum()),
            "basis": "domestic non-feedstock source-purchase recipe proxy",
            "omitted_foreign_inputs": "not added; domestic-supply scenario"}


def refining_assumptions() -> dict[str, dict[str, Any]]:
    """Return the named refining coefficients and process-transfer assumptions."""
    result: dict[str, dict[str, Any]] = {
        "151110": {"crude_per_refined": 1.055, "coproduct_t_per_t_refined": 0.04903,
                   "coproduct_price_ratio": 0.80496, "evidence_status": "surveyed palm process transferred to modeled year",
                   "source_url": "https://doi.org/10.21894/jopr.2020.0029"},
    }
    for code, value in (("150710", 1.0256), ("151211", 1.0256 * 1.0101), ("151411", 1.0246)):
        result[code] = {"crude_per_refined": value, "evidence_status": "INFERRED mass ratio under equal heating value",
                        "source_url": "https://doi.org/10.2760/69179"}
    transferred = {"151321": (1.055, "palm process"), "151311": (1.055, "palm process"),
                   "150810": (1.0256, "soybean process"), "151221": (1.0256, "soybean process"),
                   "151491": (1.0256, "soybean process"), "151511": (1.0256, "soybean process"),
                   "151521": (1.0256, "soybean process"), "151010": (1.0256, "soybean process")}
    for code, (value, donor) in transferred.items():
        result[code] = {"crude_per_refined": value, "coproduct_t_per_t_refined": 0.0,
                        "coproduct_price_ratio": 0.0, "evidence_status": "INFERRED process-transfer proxy",
                        "donor": donor, "scenario_range_crude_per_refined": [1.0246, 1.055],
                        "range_basis": "cross-process scenario envelope, not a confidence interval"}
    return result


def scale_direct_accounts(accounts: np.ndarray, old_output: Sequence[float], new_output: Sequence[float], value_added_row: int) -> np.ndarray:
    """Scale non-VA direct accounts by activity while leaving VA residual."""
    old, new = np.asarray(old_output, dtype=float), np.asarray(new_output, dtype=float)
    if old.ndim != 1 or new.shape != old.shape or not np.isfinite(old).all() or not np.isfinite(new).all():
        raise ValueError("direct-account output vectors must be finite and aligned")
    delta = new - old
    if np.any((old <= 0) & (delta > 1e-9)):
        raise ValueError("zero-output supplier cannot provide a direct-intensity proxy")
    ratio = np.divide(delta, old, out=np.zeros_like(delta), where=old > 0)
    out = np.asarray(accounts, dtype=float).copy()
    if out.ndim != 2 or out.shape[1] != len(old) or not 0 <= value_added_row < out.shape[0]:
        raise ValueError("direct-account matrix dimensions or value-added row are invalid")
    selected = np.arange(out.shape[0]) != value_added_row
    out[selected] *= 1.0 + ratio[None, :]
    return out
