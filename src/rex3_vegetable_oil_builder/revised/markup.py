from __future__ import annotations
import math
from statistics import median
from typing import Any, Mapping
import numpy as np
import pandas as pd
OIL_ORDER = ('palm', 'soybean', 'sunflower', 'rapeseed', 'other')
SIDES = ('export', 'import')
CASES = ('lower_source_side', 'midpoint', 'higher_source_side')
AGGREGATION_METHOD = 'crude_value_weighted_by_pair'
CRUDE_REFINED = {'150710': '150790', '150810': '150890', '151010': '151090', '151110': '151190', '151211': '151219', '151221': '151229', '151311': '151319', '151321': '151329', '151411': '151419', '151491': '151499', '151511': '151519', '151521': '151529'}

class MarkupWeightError(ValueError):
    """Crude-value markup weights do not reconcile with their source basket."""

def _hs6(value: Any) -> str:
    text = str(value).strip()
    if text.endswith('.0'):
        text = text[:-2]
    return text.zfill(6)

def crude_codes_by_oil(crosswalk: pd.DataFrame) -> dict[str, tuple[str, ...]]:
    cw = crosswalk.copy()
    cw['hs6'] = cw['hs6'].map(_hs6)
    included = cw.parent_sector.astype(str).eq('S39') & cw.disposition.astype(str).eq('include')
    crude = cw.loc[included & cw.hs_nomenclature.astype(str).str.strip().str.startswith('Crude')]
    result = {oil: tuple(sorted(crude.loc[crude.oil_type.eq(oil), 'hs6'])) for oil in OIL_ORDER}
    unpaired = sorted(set(crude.hs6) - set(CRUDE_REFINED))
    if unpaired:
        raise MarkupWeightError(f'crude codes without a declared refined pair: {unpaired}')
    return result

def product_markups(status: Mapping[str, Any], codes: tuple[str, ...] | list[str]) -> dict[str, dict[str, Any]]:
    values = status.get('world_unit_values')
    if not isinstance(values, Mapping):
        raise MarkupWeightError('status lacks world_unit_values')
    out: dict[str, dict[str, Any]] = {}
    for crude in codes:
        refined = CRUDE_REFINED[crude]
        entry: dict[str, Any] = {'refined_hs6': refined}
        for side in SIDES:
            try:
                cv = float(values[crude][side]['value_usd'])
                cm = float(values[crude][side]['net_weight_kg'])
                rv = float(values[refined][side]['value_usd'])
                rm = float(values[refined][side]['net_weight_kg'])
            except (KeyError, TypeError, ValueError):
                entry[side] = {'available': False, 'reason': 'world_unit_value_missing'}
                continue
            if not all((math.isfinite(v) and v > 0 for v in (cv, cm, rv, rm))):
                entry[side] = {'available': False, 'reason': 'world_unit_value_nonpositive'}
                continue
            entry[side] = {'available': True, 'markup': rv / rm / (cv / cm) - 1.0, 'crude_value_usd': cv, 'crude_mass_kg': cm, 'refined_value_usd': rv, 'refined_mass_kg': rm}
        out[crude] = entry
    return out

def refining_yield_factor(spec: Mapping[str, Any]) -> float:
    c = float(spec['crude_per_refined'])
    g = float(spec.get('coproduct_t_per_t_refined', 0.0))
    r = float(spec.get('coproduct_price_ratio', 0.0))
    if not all((math.isfinite(v) for v in (c, g, r))) or g < 0 or r < 0:
        raise MarkupWeightError('refining yield inputs must be finite and nonnegative')
    if (g > 0) != (r > 0):
        raise MarkupWeightError('a co-product needs both a quantity and a price ratio')
    if c < 1.0 + g:
        raise MarkupWeightError('crude per refined tonne is below refined plus co-product mass')
    return (1.0 + g * r) / c

def apply_refining_yields(products: Mapping[str, Mapping[str, Any]], yields: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for code, entry in products.items():
        new = {key: dict(value) if isinstance(value, Mapping) else value for key, value in entry.items()}
        if code in yields:
            k = refining_yield_factor(yields[code])
            new['yield'] = {'status': 'sourced', 'factor': k, **dict(yields[code])}
        else:
            k = 1.0
            new['yield'] = {'status': 'not_sourced', 'factor': 1.0}
        for side in SIDES:
            if new[side].get('available'):
                price = float(new[side]['markup'])
                new[side]['price_markup'] = price
                new[side]['yield_factor'] = k
                new[side]['markup'] = k * (1.0 + price) - 1.0
        out[code] = new
    return out

def _level_sums(frame: pd.DataFrame, keys: list[str]) -> dict[tuple, dict[str, float]]:
    if frame.empty:
        return {}
    grouped = frame.groupby(keys + ['hs6'], sort=False).primary_value_usd.sum()
    result: dict[tuple, dict[str, float]] = {}
    for index, value in grouped.items():
        *key, code = index
        result.setdefault(tuple((str(k) for k in key)), {})[str(code)] = float(value)
    return result

def pair_crude_values(form_bridge: pd.DataFrame, trade: pd.DataFrame, world: pd.DataFrame, crude_codes: Mapping[str, tuple[str, ...]], *, rtol: float=1e-09, atol_usd: float=0.001) -> dict[tuple[str, str, str], dict[str, float]]:
    all_crude = {code for codes in crude_codes.values() for code in codes}
    tr = trade.copy()
    wd = world.copy()
    for frame in (tr, wd):
        frame['hs6'] = frame['hs6'].map(_hs6)
        for col in ('reporter_m49', 'partner_m49'):
            frame[col] = frame[col].astype(str).str.replace('\\.0$', '', regex=True).str.zfill(3)
    tr = tr.loc[tr.hs6.isin(all_crude) & tr.primary_value_usd.notna()]
    wd = wd.loc[wd.hs6.isin(all_crude) & wd.primary_value_usd.notna()]
    imports = tr.loc[tr.flow.eq('import')]
    exports = tr.loc[tr.flow.eq('export')]
    index = {'importer_pair': _level_sums(imports, ['reporter_m49', 'partner_m49']), 'mirror_pair': _level_sums(exports, ['reporter_m49', 'partner_m49']), 'importer_total': _level_sums(wd.loc[wd.flow.eq('import')], ['reporter_m49']), 'mirror_total': _level_sums(exports.loc[exports.reporter_m49.ne(exports.partner_m49)], ['partner_m49'])}
    fb = form_bridge.copy()
    fb['exporter_m49'] = fb.exporter_m49.astype(str).str.zfill(3)
    fb['importer_m49'] = fb.importer_m49.astype(str).str.zfill(3)
    out: dict[tuple[str, str, str], dict[str, float]] = {}
    mismatches = []
    for row in fb.itertuples(index=False):
        numerator = row.crude_numerator_usd
        if numerator is None or not np.isfinite(numerator) or numerator <= 0:
            continue
        level = str(row.fallback_level)
        if level == 'importer_pair':
            key = (row.importer_m49, row.exporter_m49)
        elif level == 'mirror_pair':
            key = (row.exporter_m49, row.importer_m49)
        elif level in ('importer_total', 'mirror_total'):
            key = (row.importer_m49,)
        else:
            raise MarkupWeightError(f'positive crude numerator on unknown level {level!r}')
        sums = index[level].get(key, {})
        values = {code: sums[code] for code in crude_codes[row.oil_type] if code in sums}
        total = float(sum(values.values()))
        if not math.isclose(total, float(numerator), rel_tol=rtol, abs_tol=atol_usd):
            mismatches.append((row.exporter_m49, row.importer_m49, row.oil_type, level, total, float(numerator)))
            continue
        out[row.exporter_m49, row.importer_m49, str(row.oil_type)] = values
    if mismatches:
        raise MarkupWeightError(f'{len(mismatches)} pairs do not reproduce the bridge crude numerator; first: {mismatches[:3]}')
    return out

def weighted_side_markups(values_by_code: Mapping[str, float], products: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, float], dict[str, Any]]:
    sides: dict[str, float] = {}
    record: dict[str, Any] = {'weights_usd': dict(values_by_code), 'excluded': {}}
    for side in SIDES:
        num = den = 0.0
        for code, value in values_by_code.items():
            entry = products[code][side]
            if not entry['available']:
                record['excluded'].setdefault(side, []).append(code)
                continue
            num += value * entry['markup']
            den += value
        if den <= 0:
            raise MarkupWeightError('no priced crude product carries weight on side ' + side)
        sides[side] = num / den
    return (sides, record)

def world_side_markups(oil_codes: tuple[str, ...], products: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    sides = {}
    for side in SIDES:
        priced = [(products[c][side]['crude_value_usd'], products[c][side]['markup']) for c in oil_codes if products[c][side]['available']]
        den = sum((v for v, _ in priced))
        if den <= 0:
            raise MarkupWeightError('no priced World crude product for an oil')
        sides[side] = sum((v * m for v, m in priced)) / den
    return sides

def case_value(sides: Mapping[str, float], case: str) -> float:
    numbers = [sides[s] for s in SIDES]
    return float({'lower_source_side': min(numbers), 'midpoint': median(numbers), 'higher_source_side': max(numbers)}[case])

def markup_matrix(importer_m49: str, origin_m49: tuple[str, ...], case: str, pair_values: Mapping[tuple[str, str, str], Mapping[str, float]], crude_codes: Mapping[str, tuple[str, ...]], products: Mapping[str, Mapping[str, Any]]) -> tuple[np.ndarray, dict[str, Any]]:
    if case not in CASES:
        raise MarkupWeightError(f'unknown case {case}')
    world = {oil: world_side_markups(crude_codes[oil], products) for oil in OIL_ORDER if crude_codes[oil]}
    for oil in OIL_ORDER:
        if not crude_codes[oil]:
            raise MarkupWeightError(f"crosswalk has no included crude records for oil {oil}")
    mu = np.empty((len(origin_m49), len(OIL_ORDER)))
    census: dict[str, Any] = {oil: {'pair_weighted': 0, 'world_fallback': 0, 'multi_product_pairs': 0, 'excluded_code_sides': {}} for oil in OIL_ORDER}
    for i, origin in enumerate(origin_m49):
        for o, oil in enumerate(OIL_ORDER):
            values = pair_values.get((str(origin), str(importer_m49), oil))
            if values and sum(values.values()) > 0:
                sides, rec = weighted_side_markups(values, products)
                census[oil]['pair_weighted'] += 1
                census[oil]['multi_product_pairs'] += int(sum((v > 0 for v in values.values())) > 1)
                for side, codes in rec['excluded'].items():
                    for code in codes:
                        k = f'{code}/{side}'
                        census[oil]['excluded_code_sides'][k] = census[oil]['excluded_code_sides'].get(k, 0) + 1
            else:
                sides = world[oil]
                census[oil]['world_fallback'] += 1
            mu[i, o] = case_value(sides, case)
    return (mu, census)
