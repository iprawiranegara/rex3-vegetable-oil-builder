"""Apply product coefficients before pair-basket crude-value weights."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .markup import (
    apply_refining_yields,
    crude_codes_by_oil,
    markup_matrix,
    pair_crude_values,
    product_markups,
)
from .policies import refining_assumptions


def derive_country_markups(
    crosswalk: pd.DataFrame,
    status: Mapping[str, Any],
    forms: pd.DataFrame,
    trade: pd.DataFrame,
    world: pd.DataFrame,
    country_codes: Mapping[str, str],
    countries: tuple[str, ...],
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    """Rebuild crude product markups, applying yields before product weighting."""
    crude = crude_codes_by_oil(crosswalk)
    assumptions = refining_assumptions()
    products = apply_refining_yields(
        product_markups(status, [code for values in crude.values() for code in values]), assumptions
    )
    pair_values = pair_crude_values(forms, trade, world, crude)
    by_country: dict[str, np.ndarray] = {}
    census: dict[str, Any] = {}
    origin_codes = tuple(country_codes[name] for name in countries)
    for country in countries:
        by_country[country], census[country] = markup_matrix(
            country_codes[country], origin_codes, "midpoint", pair_values, crude, products
        )
    details = {"crude_codes_by_oil": crude, "product_markups": products,
               "pair_weights_rebuilt": len(pair_values), "pair_census": census}
    return by_country, details, assumptions
