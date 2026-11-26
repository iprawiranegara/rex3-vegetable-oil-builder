from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence
import numpy as np
OIL_ORDER = ('palm', 'soybean', 'sunflower', 'rapeseed', 'other')
NO_FORM = 'R3_NO_FORM_EVIDENCE'
SIGNED = 'SIGNED_R3_CELL'
INACTIVE = 'R3_INACTIVE_PARENT'
BUYER_LIMIT = 'R3_BUYER_VA_LIMIT'
COST_INFEASIBLE = 'COST_CONTRACT_INFEASIBLE'
FEED_BUYER_LABELS = frozenset({'Cattle farming', 'Pigs farming', 'Poultry farming', 'Meat animals nec', 'Animal products nec', 'Raw milk', '"Fishing, operating of fish hatcheries and fish farms; service activities incidental to fishing (05)"'})

class R3Error(ValueError):
    """Malformed or internally inconsistent country-local inputs."""

@dataclass(frozen=True)
class R3CountryInput:
    country: str
    importer_m49: str
    origin_labels: tuple[str, ...]
    origin_m49: tuple[str, ...]
    parent_sector_labels: tuple[str, ...]
    form_rows: Sequence[Mapping[str, Any]]
    source_z_s39: np.ndarray
    source_y_s39: np.ndarray
    baseline_x: np.ndarray
    baseline_va: np.ndarray
    column_gap: np.ndarray
    s39_parent_index: int
    s39_child_output: np.ndarray
    phi_base: np.ndarray
    domestic_energy_purchases: np.ndarray
    energy_row_indices: tuple[int, ...]
    nu: float
    markup_by_oil: np.ndarray | Mapping[str, float]
    crude_imports_mio_eur: float | None = None
    t1_source_status: str | None = None
    processing_regime_not_modelled: bool = False
    closure_tolerance: float = 0.01
    usd_per_eur: float = 1.053
    exemptions: tuple[int, ...] = ()
    cake_first: bool = False
    exception_priority: bool = False

@dataclass(frozen=True)
class FractionTable:
    crude: np.ndarray
    refined: np.ndarray
    cake: np.ndarray
    cake_available: np.ndarray
    available: np.ndarray
    fallback_level: np.ndarray
    status: np.ndarray

@dataclass(frozen=True)
class Assignment:
    m_z: np.ndarray
    m_y: np.ndarray
    M: np.ndarray
    fractions: FractionTable
    flags: tuple[dict[str, Any], ...]

@dataclass(frozen=True)
class NeutralResult:
    x_exch_z: np.ndarray
    x_diag_z: np.ndarray
    x_exch_y: np.ndarray
    x_diag_y: np.ndarray
    refined_out_z: np.ndarray
    refined_in_z: np.ndarray
    refined_in_y: np.ndarray
    refined_out_by_origin: np.ndarray
    V_exch: np.ndarray
    V_diag: np.ndarray
    refined_exchange_capacity: np.ndarray
    domestic_diagonal_before: float
    domestic_diagonal_removed: float
    domestic_diagonal_remaining: float

@dataclass(frozen=True)
class RegimeResult:
    regime: str
    reason: str | None
    regime_by_oil: tuple[str, ...]
    reasons: tuple[str | None, ...]
    t1_status: str
    t1_imports_mio_eur: float | None
    s39_output_mio_eur: float
    column_gap_mio_eur: float
    column_closes: bool
    effective_regime: str | None = None
    materiality_status: str = 'IN_SCOPE'
    eligibility_regime: str | None = None

@dataclass(frozen=True)
class ReconstructionResult:
    a_z: np.ndarray
    a_y: np.ndarray
    u_z: np.ndarray
    u_y: np.ndarray
    post_source_z_s39: np.ndarray
    post_source_y_s39: np.ndarray
    post_x: np.ndarray
    post_va: np.ndarray
    post_column_gap: np.ndarray
    buyer_charge: np.ndarray
    actual_buyer_charge: np.ndarray
    delta_x: np.ndarray
    delta_va: np.ndarray
    delta_fd: float
    N: float
    energy_allocations: np.ndarray
    cost_contract_infeasible: tuple[str, ...]
    flags: tuple[dict[str, Any], ...]
    nu_scenario: str
    mu_case: str
    reported_regime: str
    reported_reason: str | None

    @property
    def post_z_s39(self) -> np.ndarray:
        return self.post_source_z_s39

@dataclass(frozen=True)
class QuantityLedger:
    rows: tuple[dict[str, Any], ...]
    M: np.ndarray
    V_exch: np.ndarray
    V_diag: np.ndarray
    A: np.ndarray
    U: np.ndarray
    R_req: np.ndarray
    phi_eff: np.ndarray
    phi_prime: np.ndarray
    j_in: np.ndarray
    k: np.ndarray
    delta_x: np.ndarray
    delta_va: np.ndarray
    delta_fd: float
    refined_out_by_origin: np.ndarray

    @property
    def records(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.rows]

    def cell(self, origin: str, oil: str, buyer: str) -> dict[str, Any]:
        for row in self.rows:
            if row['origin'] == origin and row['oil'] == oil and (row['buyer'] == buyer):
                return dict(row)
        raise KeyError((origin, oil, buyer))

@dataclass(frozen=True)
class CountryR3Result:
    country: str
    fraction_table: FractionTable
    assignment: Assignment
    neutral: NeutralResult
    regime: RegimeResult
    reconstruction: ReconstructionResult
    ledger: QuantityLedger
    post_source_z_s39: np.ndarray
    post_source_y_s39: np.ndarray
    post_parent_purchases: np.ndarray
    refined_out_by_origin: np.ndarray
    domestic_source_to_parent_remaining: np.ndarray
    domestic_diagonal_before: float
    domestic_diagonal_removed: float
    domestic_diagonal_remaining: float
    domestic_retyping_required: bool
    M: np.ndarray
    V_exch: np.ndarray
    V_diag: np.ndarray
    A: np.ndarray
    U: np.ndarray
    phi_prime: np.ndarray
    j_in: np.ndarray
    k: np.ndarray
    delta_x: np.ndarray
    delta_va: np.ndarray
    delta_fd: float
    buyer_charge: np.ndarray
    post_x: np.ndarray
    post_va: np.ndarray
    post_column_gap: np.ndarray
    crude_intake_pre: float
    crude_intake_post: float
    reapplied_fraction_intake_diagnostic: float
    refined_exchange_capacity: np.ndarray
    cost_contract_infeasible: tuple[str, ...]

    @property
    def post_z_s39(self) -> np.ndarray:
        return self.post_source_z_s39

def replace_input(inp: R3CountryInput, **changes: Any) -> R3CountryInput:
    return replace(inp, **changes)

def _vector(values: Any, name: str, n: int, *, nonnegative: bool=False) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.shape != (n,) or not np.isfinite(result).all():
        raise R3Error(f'{name} must be a finite vector of length {n}')
    if nonnegative and (result < 0).any():
        raise R3Error(f'{name} must be nonnegative')
    return result.copy()

def _validate_input(inp: R3CountryInput) -> tuple[int, int, int]:
    if not isinstance(inp, R3CountryInput):
        raise TypeError('inp must be an R3CountryInput')
    n_origin = len(inp.origin_m49)
    n_sector = len(inp.parent_sector_labels)
    n_oil = len(OIL_ORDER)
    if not inp.country or not inp.importer_m49 or n_origin == 0 or (n_sector == 0):
        raise R3Error('country, importer and nonempty source axes are required')
    if len(inp.origin_labels) != n_origin or len(set(inp.origin_labels)) != n_origin:
        raise R3Error('origin labels must be unique and aligned with the M49 axis')
    if inp.importer_m49 not in inp.origin_m49:
        raise R3Error('the importer M49 must be present on the origin axis')
    if not 0 <= inp.s39_parent_index < n_sector:
        raise R3Error('S39 parent index is outside the parent-sector axis')
    if len(inp.exemptions) and any((not 0 <= i < n_sector for i in inp.exemptions)):
        raise R3Error('sensitivity exemption index is outside the parent-sector axis')
    z = np.asarray(inp.source_z_s39, dtype=float)
    y = np.asarray(inp.source_y_s39, dtype=float)
    if z.shape != (n_origin, n_oil, n_sector) or y.shape != (n_origin, n_oil):
        raise R3Error('source Z/Y arrays do not match origin, oil and local column axes')
    if not np.isfinite(z).all() or not np.isfinite(y).all():
        raise R3Error('source Z/Y arrays contain nonfinite values')
    for name, values in (('baseline_x', inp.baseline_x), ('baseline_va', inp.baseline_va), ('column_gap', inp.column_gap), ('domestic_energy_purchases', inp.domestic_energy_purchases)):
        _vector(values, name, n_sector)
    for name, values in (('s39_child_output', inp.s39_child_output), ('phi_base', inp.phi_base)):
        _vector(values, name, n_oil)
    if isinstance(inp.markup_by_oil, Mapping):
        if set(inp.markup_by_oil) != set(OIL_ORDER):
            raise R3Error('markup mapping must contain exactly the five oil names')
        mu = np.array([float(inp.markup_by_oil[oil]) for oil in OIL_ORDER])
    elif np.ndim(inp.markup_by_oil) == 2:
        mu = np.asarray(inp.markup_by_oil, dtype=float)
        if mu.shape != (n_origin, n_oil):
            raise R3Error('origin-specific markup_by_oil must have shape (origins, oils)')
    else:
        mu = _vector(inp.markup_by_oil, 'markup_by_oil', n_oil)
    if not np.isfinite([inp.nu, inp.closure_tolerance, inp.usd_per_eur]).all():
        raise R3Error('nu and regime thresholds must be finite')
    if inp.nu < 0 or inp.closure_tolerance < 0 or inp.usd_per_eur <= 0:
        raise R3Error('nu and closure tolerance must be nonnegative and FX positive')
    baseline_x = np.asarray(inp.baseline_x, dtype=float)
    if baseline_x[inp.s39_parent_index] < 0 or (np.asarray(inp.s39_child_output) < 0).any():
        raise R3Error('S39 receiving output and child outputs must be nonnegative')
    if (np.asarray(inp.domestic_energy_purchases) < 0).any():
        raise R3Error('energy-row allocation needs nonnegative recorded purchases')
    if any((not 0 <= i < n_sector for i in inp.energy_row_indices)):
        raise R3Error('energy row index is outside the local sector axis')
    return (n_origin, n_sector, n_oil)

def _domestic_index(inp: R3CountryInput) -> int:
    label_hits = [i for i, label in enumerate(inp.origin_labels) if str(label) == str(inp.country)]
    if len(label_hits) == 1:
        return label_hits[0]
    if len(label_hits) > 1:
        raise R3Error('domestic country label occurs more than once on the origin axis')
    code_hits = [i for i, code in enumerate(inp.origin_m49) if str(code) == str(inp.importer_m49)]
    if len(code_hits) != 1:
        raise R3Error('domestic source row is ambiguous without an exact country-label match')
    return code_hits[0]

def _form_map(inp: R3CountryInput) -> dict[tuple[str, str], Mapping[str, Any]]:
    result = {}
    for row in inp.form_rows:
        exporter = str(row.get('exporter_m49', '')).strip()
        importer = str(row.get('importer_m49', '')).strip()
        oil = str(row.get('oil_type', '')).strip()
        if importer != inp.importer_m49 or oil not in OIL_ORDER:
            continue
        key = (exporter, oil)
        if key in result:
            raise R3Error(f'duplicate form bridge row for origin/oil {key}')
        result[key] = row
    return result

def crude_fractions(form_rows: Sequence[Mapping[str, Any]] | R3CountryInput, origin_m49: Sequence[str] | None=None, importer_m49: str | None=None) -> FractionTable:
    cake_sensitive = isinstance(form_rows, R3CountryInput) and form_rows.cake_first
    if isinstance(form_rows, R3CountryInput):
        inp = form_rows
        origin_m49 = inp.origin_m49
        importer_m49 = inp.importer_m49
        rows = inp.form_rows
    else:
        rows = form_rows
    if origin_m49 is None or importer_m49 is None:
        raise TypeError('origin_m49 and importer_m49 are required')
    origins = tuple((str(v) for v in origin_m49))
    crude = np.zeros((len(origins), len(OIL_ORDER)), dtype=float)
    refined = np.zeros_like(crude)
    cake = np.zeros_like(crude)
    cake_available = np.zeros_like(crude, dtype=bool)
    available = np.zeros_like(crude, dtype=bool)
    fallback = np.full(crude.shape, 'no_form_evidence', dtype=object)
    status = np.full(crude.shape, 'missing', dtype=object)
    seen = set()
    origin_positions: dict[str, list[int]] = {}
    for i, value in enumerate(origins):
        origin_positions.setdefault(value, []).append(i)
    oil_position = {oil: i for i, oil in enumerate(OIL_ORDER)}
    for row in rows:
        if str(row.get('importer_m49', '')).strip() != str(importer_m49):
            continue
        exporter = str(row.get('exporter_m49', '')).strip()
        oil = str(row.get('oil_type', '')).strip()
        if exporter not in origin_positions or oil not in oil_position:
            continue
        key = (exporter, oil)
        if key in seen:
            raise R3Error(f'duplicate form bridge row for origin/oil {key}')
        seen.add(key)
        positions, o = (origin_positions[exporter], oil_position[oil])
        raw_crude, raw_refined = (row.get('s_crude'), row.get('s_refined'))
        raw_cake = row.get('s_cake', 0.0) if cake_sensitive else 0.0
        raw_other = row.get('s_other', 0.0) if cake_sensitive else 0.0
        level = str(row.get('fallback_level', 'no_form_evidence'))
        row_status = str(row.get('c_oil_status', 'available'))
        for i in positions:
            fallback[i, o] = level
            status[i, o] = row_status
        if raw_crude is None or raw_refined is None or raw_crude == '' or (raw_refined == ''):
            continue
        if isinstance(raw_crude, (float, np.floating)) and np.isnan(raw_crude):
            continue
        if isinstance(raw_refined, (float, np.floating)) and np.isnan(raw_refined):
            continue
        try:
            c, r, k, other = (float(raw_crude), float(raw_refined), float(raw_cake or 0.0), float(raw_other or 0.0))
        except (TypeError, ValueError) as exc:
            raise R3Error(f'form share is nonnumeric for {key}') from exc
        if not np.isfinite([c, r]).all() or c < 0 or r < 0 or (c + r > 1 + 1e-09) or (cake_sensitive and (not np.isfinite([k, other]).all() or min(k, other) < 0 or c + r + k + other > 1 + 1e-09)):
            raise R3Error(f'form shares are invalid for {key}')
        for i in positions:
            crude[i, o], refined[i, o], cake[i, o], available[i, o] = (c, r, k, True)
            cake_available[i, o] = cake_sensitive and raw_cake is not None and (raw_cake != '')
    return FractionTable(crude, refined, cake, cake_available, available, fallback, status)

def _buyer_records(inp: R3CountryInput, *, exempt_buyers: tuple[int, ...]=()):
    n_origin, n_sector, n_oil = _validate_input(inp)
    frac = crude_fractions(inp)
    z = np.asarray(inp.source_z_s39, dtype=float)
    y = np.asarray(inp.source_y_s39, dtype=float)
    domestic_i = _domestic_index(inp)
    excluded = set(inp.exemptions if exempt_buyers == () else exempt_buyers)
    return (n_origin, n_sector, n_oil, frac, z, y, domestic_i, excluded)

def assign_crude(inp: R3CountryInput, fractions: FractionTable | None=None, *, exempt_buyers: tuple[int, ...]=()) -> Assignment:
    n_origin, n_sector, n_oil, frac, z, y, domestic_i, excluded = _buyer_records(inp, exempt_buyers=exempt_buyers)
    if fractions is not None:
        frac = fractions
    m_z = np.zeros_like(z)
    m_y = np.zeros_like(y)
    flags: list[dict[str, Any]] = []
    active = float(np.asarray(inp.s39_child_output, dtype=float).sum()) > 0
    for i, origin in enumerate(inp.origin_m49):
        if i == domestic_i:
            continue
        for o, oil in enumerate(OIL_ORDER):
            sales = np.r_[z[i, o], y[i, o]]
            if not frac.available[i, o]:
                if np.any(sales != 0):
                    flags.append({'origin': inp.origin_labels[i], 'origin_m49': origin, 'oil': oil, 'cause': NO_FORM, 'fallback_level': str(frac.fallback_level[i, o])})
                continue
            c = float(frac.crude[i, o])
            if not active and c > 0 and np.any(sales != 0):
                flags.append({'origin': inp.origin_labels[i], 'origin_m49': origin, 'oil': oil, 'cause': INACTIVE, 'fallback_level': str(frac.fallback_level[i, o])})
                continue
            for j, value in enumerate(z[i, o]):
                if j == inp.s39_parent_index or j in excluded or value >= 0:
                    continue
                flags.append({'origin': inp.origin_labels[i], 'origin_m49': origin, 'oil': oil, 'buyer': inp.parent_sector_labels[j], 'cause': SIGNED})
            if y[i, o] < 0:
                flags.append({'origin': inp.origin_labels[i], 'origin_m49': origin, 'oil': oil, 'buyer': 'Final demand', 'cause': SIGNED})
            if inp.cake_first:
                eligible_z = np.array([j != inp.s39_parent_index and j not in excluded for j in range(n_sector)], dtype=bool)
                positive_z = np.where(eligible_z & (z[i, o] > 0), z[i, o], 0.0)
                positive_y = max(float(y[i, o]), 0.0)
                positive_total = float(positive_z.sum() + positive_y)
                if positive_total > 0 and (not frac.cake_available[i, o]):
                    raise R3Error(f'cake-first sensitivity requires an explicit s_cake share for {(origin, oil)}')
                cake_share = float(frac.cake[i, o])
                cake_amount = cake_share * positive_total
                feed_indices = np.array([j for j, label in enumerate(inp.parent_sector_labels) if eligible_z[j] and str(label) in FEED_BUYER_LABELS], dtype=int)
                feed_values = np.zeros(n_sector)
                feed_values[feed_indices] = positive_z[feed_indices]
                feed_total = float(feed_values.sum())
                cake_z = np.zeros(n_sector)
                cake_y = 0.0
                if cake_amount > 0 and feed_total > 0:
                    feed_allocation = min(cake_amount, feed_total)
                    cake_z += feed_values * (feed_allocation / feed_total)
                    cake_remainder = cake_amount - feed_allocation
                else:
                    cake_remainder = cake_amount
                if cake_remainder > 0:
                    other_z = positive_z - cake_z
                    other_y = max(positive_y - cake_y, 0.0)
                    other_total = float(other_z.sum() + other_y)
                    if other_total > 0:
                        spill = min(cake_remainder, other_total)
                        cake_z += other_z * (spill / other_total)
                        cake_y += other_y * (spill / other_total)
                residual_z = np.maximum(positive_z - cake_z, 0.0)
                residual_y = max(positive_y - cake_y, 0.0)
                noncake = 1.0 - cake_share
                crude_residual_share = 0.0 if noncake <= 1e-15 else c / noncake
                if crude_residual_share > 1.0 + 1e-09:
                    raise R3Error(f'crude share exceeds non-cake basket for {(origin, oil)}')
                m_z[i, o, :] = np.minimum(crude_residual_share, 1.0) * residual_z
                m_y[i, o] = min(crude_residual_share, 1.0) * residual_y
            else:
                for j, value in enumerate(z[i, o]):
                    if j == inp.s39_parent_index or j in excluded or value < 0:
                        continue
                    m_z[i, o, j] = c * value
                if y[i, o] >= 0:
                    m_y[i, o] = c * y[i, o]
    M = m_z.sum(axis=(0, 2)) + m_y.sum(axis=0)
    return Assignment(m_z, m_y, M, frac, tuple(flags))

def _proportional(values: np.ndarray, amount: float) -> np.ndarray:
    total = float(values.sum())
    if amount < -1e-10 or amount > total + 1e-08 * max(1.0, total):
        raise R3Error('proportional transfer exceeds its nonnegative source cells')
    return np.zeros_like(values) if amount == 0 or total == 0 else values * (amount / total)

def _refined_exchange_capacity(inp: R3CountryInput, frac: FractionTable, z: np.ndarray, domestic_i: int, oil_index: int) -> np.ndarray:
    pool = np.zeros(len(inp.origin_m49))
    parent = inp.s39_parent_index
    for i in range(len(inp.origin_m49)):
        if i != domestic_i and frac.available[i, oil_index] and (z[i, oil_index, parent] > 0):
            pool[i] = float(frac.refined[i, oil_index]) * z[i, oil_index, parent]
    return pool

def _priority_draw(m_z: np.ndarray, m_y: np.ndarray, amount: float, priority_buyers: set[int]) -> tuple[np.ndarray, np.ndarray]:
    total = float(m_z.sum() + m_y.sum())
    if amount < -1e-10 or amount > total + 1e-08 * max(1.0, total):
        raise R3Error('priority neutral draw exceeds assigned crude')
    out_z = np.zeros_like(m_z)
    out_y = np.zeros_like(m_y)
    if amount <= 0 or total <= 0:
        return (out_z, out_y)
    buyer_positions = np.arange(m_z.shape[1])
    preferred_mask = np.isin(buyer_positions, list(priority_buyers))
    preferred_z = m_z * preferred_mask[None, :]
    preferred_total = float(preferred_z.sum())
    preferred_take = min(amount, preferred_total)
    if preferred_take > 0:
        out_z += preferred_z * (preferred_take / preferred_total)
    remaining = amount - preferred_take
    if remaining > 0:
        other_z = np.maximum(m_z - out_z, 0.0)
        other_y = np.maximum(m_y - out_y, 0.0)
        other_total = float(other_z.sum() + other_y.sum())
        if other_total > 0:
            out_z += other_z * (remaining / other_total)
            out_y += other_y * (remaining / other_total)
    return (out_z, out_y)

def value_neutral(inp: R3CountryInput, assignment: Assignment, fractions: FractionTable | None=None) -> NeutralResult:
    n_origin, n_sector, n_oil = _validate_input(inp)
    frac = assignment.fractions if fractions is None else fractions
    domestic_i = _domestic_index(inp)
    z = np.asarray(inp.source_z_s39, dtype=float)
    y = np.asarray(inp.source_y_s39, dtype=float)
    x_exch_z = np.zeros_like(z)
    x_diag_z = np.zeros_like(z)
    x_exch_y = np.zeros_like(y)
    x_diag_y = np.zeros_like(y)
    refined_out_z = np.zeros_like(z)
    refined_in_z = np.zeros_like(z)
    refined_in_y = np.zeros_like(y)
    capacities = np.zeros(n_oil)
    exch = np.zeros(n_oil)
    diag = np.zeros(n_oil)
    parent = inp.s39_parent_index
    priority_buyers: set[int] = set()
    if inp.exception_priority:
        mu = _mu_vector(inp, 'build')
        baseline_inp = replace(inp, exception_priority=False)
        baseline_neutral = value_neutral(baseline_inp, assignment, frac)
        baseline_regime = classify_regimes(baseline_inp, assignment, baseline_neutral)
        requested = np.maximum(assignment.m_z - baseline_neutral.x_exch_z - baseline_neutral.x_diag_z, 0.0)
        requested[:, :, parent] = 0.0
        base_charge = np.zeros(n_sector)
        feasible = mu / (1.0 + mu) >= float(inp.nu)
        for o in range(n_oil):
            if mu.ndim == 2:
                if baseline_regime.regime != 'RECONSTRUCT' or baseline_regime.regime_by_oil[o] == 'FULL':
                    requested[:, o, :] = 0.0
                requested[~feasible[:, o], o, :] = 0.0
                base_charge += (mu[:, o, None] * requested[:, o, :]).sum(axis=0)
                continue
            if baseline_regime.regime != 'RECONSTRUCT' or baseline_regime.regime_by_oil[o] == 'FULL' or (not feasible[o]):
                requested[:, o, :] = 0.0
            base_charge += mu[o] * requested[:, o, :].sum(axis=0)
        has_request = requested.sum(axis=(0, 1)) > 0
        priority_buyers = set(np.flatnonzero(has_request & (base_charge > np.asarray(inp.baseline_va, dtype=float) + 1e-12)))
    for o in range(n_oil):
        refined_pool = _refined_exchange_capacity(inp, frac, z, domestic_i, o)
        capacities[o] = refined_pool.sum()
        exch[o] = min(float(assignment.M[o]), capacities[o])
        if exch[o] > 0:
            m_z = assignment.m_z[:, o, :]
            m_y = assignment.m_y[:, o]
            total_m = float(assignment.M[o])
            if total_m <= 0:
                continue
            if inp.exception_priority and priority_buyers:
                x_exch_z[:, o, :], x_exch_y[:, o] = _priority_draw(m_z, m_y, exch[o], priority_buyers)
            else:
                x_exch_z[:, o, :] = m_z * (exch[o] / total_m)
                x_exch_y[:, o] = m_y * (exch[o] / total_m)
            refined_out_z[:, o, parent] = _proportional(refined_pool, exch[o])
    remaining = np.maximum(assignment.M - exch, 0.0)
    domestic_diagonal = float(z[domestic_i, :, parent].sum())
    diagonal_cells = np.maximum(z[domestic_i, :, parent], 0.0)
    diagonal_capacity = float(diagonal_cells.sum())
    diagonal_total = min(float(remaining.sum()), diagonal_capacity)
    if diagonal_total > 0 and remaining.sum() > 0:
        diag = remaining * (diagonal_total / remaining.sum())
        for o, amount in enumerate(diag):
            total_m = float(assignment.M[o])
            if amount == 0 or total_m == 0:
                continue
            if inp.exception_priority and priority_buyers:
                x_diag_z[:, o, :], x_diag_y[:, o] = _priority_draw(assignment.m_z[:, o, :] - x_exch_z[:, o, :], assignment.m_y[:, o] - x_exch_y[:, o], amount, priority_buyers)
            else:
                x_diag_z[:, o, :] = assignment.m_z[:, o, :] * (amount / total_m)
                x_diag_y[:, o] = assignment.m_y[:, o] * (amount / total_m)
    for o in range(n_oil):
        recipient = np.r_[x_exch_z[:, o, :].sum(axis=0), x_exch_y[:, o].sum()]
        moved = float(recipient.sum())
        if moved <= 0:
            continue
        for i in range(n_origin):
            donor = float(refined_out_z[i, o, parent])
            if donor <= 0:
                continue
            refined_in_z[i, o, :] = donor * recipient[:-1] / moved
            refined_in_y[i, o] = donor * recipient[-1] / moved
    return NeutralResult(x_exch_z, x_diag_z, x_exch_y, x_diag_y, refined_out_z, refined_in_z, refined_in_y, refined_out_z[:, :, parent].copy(), exch, diag, capacities, domestic_diagonal, diagonal_total, domestic_diagonal - diagonal_total)

def classify_regimes(inp: R3CountryInput, assignment: Assignment, neutral: NeutralResult) -> RegimeResult:
    _validate_input(inp)
    x = float(np.asarray(inp.baseline_x)[inp.s39_parent_index])
    gap = float(np.asarray(inp.column_gap)[inp.s39_parent_index])
    closes = abs(gap) <= inp.closure_tolerance * abs(x)
    if inp.crude_imports_mio_eur is None:
        t1 = 'T1_no_evidence'
        imports = None
        t1_pass = False
    else:
        imports = float(inp.crude_imports_mio_eur)
        if not np.isfinite(imports) or imports < 0:
            raise R3Error('crude import total must be nonnegative or absent')
        t1 = 'T1_pass' if x >= imports else 'T1_fail'
        t1_pass = x >= imports
    regime_by_oil = []
    reasons = []
    for oil, M, V in zip(OIL_ORDER, assignment.M, neutral.V_exch + neutral.V_diag, strict=True):
        if M <= 0:
            regime_by_oil.append('NO_CRUDE')
            reasons.append(None)
        elif V >= M - 1e-10 * max(1.0, M):
            regime_by_oil.append('FULL')
            reasons.append(None)
        elif inp.processing_regime_not_modelled:
            regime_by_oil.append('LIMIT')
            reasons.append('PROCESSING_REGIME_NOT_MODELLED')
        elif not closes and (not t1_pass):
            regime_by_oil.append('LIMIT')
            reasons.append('column_not_closed_and_T1_fail' if inp.crude_imports_mio_eur is not None else 'column_not_closed_and_T1_no_evidence')
        elif not closes:
            regime_by_oil.append('LIMIT')
            reasons.append('column_not_closed')
        elif not t1_pass:
            regime_by_oil.append('LIMIT')
            reasons.append('T1_fail' if inp.crude_imports_mio_eur is not None else 'T1_no_evidence')
        else:
            regime_by_oil.append('RECONSTRUCT')
            reasons.append(None)
    total_m = float(assignment.M.sum())
    active = [i for i, amount in enumerate(assignment.M) if amount > 0]
    if not active:
        return RegimeResult('NO_CRUDE', None, tuple(regime_by_oil), tuple(reasons), t1, imports, x, gap, closes, 'NO_CRUDE', 'NO_CRUDE', 'NO_CRUDE')
    total_v = float((neutral.V_exch + neutral.V_diag).sum())
    if total_v >= total_m - 1e-10 * max(1.0, total_m):
        overall = 'FULL'
        reason = None
    elif inp.processing_regime_not_modelled:
        overall = 'LIMIT'
        reason = 'PROCESSING_REGIME_NOT_MODELLED'
    elif closes and t1_pass:
        overall = 'RECONSTRUCT'
        reason = None
    else:
        overall = 'LIMIT'
        if not closes and (not t1_pass):
            reason = 'column_not_closed_and_T1_fail' if inp.crude_imports_mio_eur is not None else 'column_not_closed_and_T1_no_evidence'
        elif not closes:
            reason = 'column_not_closed'
        else:
            reason = 'T1_fail' if inp.crude_imports_mio_eur is not None else 'T1_no_evidence'
    for o, amount in enumerate(assignment.M):
        if amount <= 0:
            regime_by_oil[o], reasons[o] = ('NO_CRUDE', None)
        elif neutral.V_exch[o] + neutral.V_diag[o] >= amount - 1e-10 * max(1.0, amount):
            regime_by_oil[o], reasons[o] = ('FULL', None)
        else:
            regime_by_oil[o], reasons[o] = (overall, reason)
    return RegimeResult(overall, reason, tuple(regime_by_oil), tuple(reasons), t1, imports, x, gap, closes, overall, 'IN_SCOPE' if total_m >= 1.0 else 'BELOW_THRESHOLD', overall)

def _mu_vector(inp: R3CountryInput, mu_case: str) -> np.ndarray:
    if isinstance(inp.markup_by_oil, Mapping):
        raw = [inp.markup_by_oil[oil] for oil in OIL_ORDER]
    else:
        raw = inp.markup_by_oil
    mu = np.asarray(raw, dtype=float)
    if mu.ndim == 2:
        if mu.shape != (len(inp.origin_m49), len(OIL_ORDER)) or not np.isfinite(mu).all() or (mu <= -1).any():
            raise R3Error('origin-specific markups must be finite, shaped (origins, oils), and greater than -1')
        return mu
    if mu.shape != (len(OIL_ORDER),) or not np.isfinite(mu).all() or (mu <= -1).any():
        raise R3Error('markup values must be finite, one per oil, and greater than -1')
    return mu

def reconstruct(inp: R3CountryInput, assignment: Assignment, neutral: NeutralResult, regime: RegimeResult, *, mu_case: str='build', nu_scenario: str='S-E') -> ReconstructionResult:
    n_origin, n_sector, n_oil = _validate_input(inp)
    mu = _mu_vector(inp, mu_case)
    z = np.asarray(inp.source_z_s39, dtype=float)
    y = np.asarray(inp.source_y_s39, dtype=float)
    parent = inp.s39_parent_index
    domestic_i = _domestic_index(inp)
    requested_z = np.maximum(assignment.m_z - neutral.x_exch_z - neutral.x_diag_z, 0.0)
    requested_y = np.maximum(assignment.m_y - neutral.x_exch_y - neutral.x_diag_y, 0.0)
    allowed_oil = np.array([regime.regime in ('RECONSTRUCT',) and regime.regime_by_oil[o] != 'FULL' for o in range(n_oil)])
    requested_z *= allowed_oil[None, :, None]
    requested_y *= allowed_oil[None, :]
    nu = float(inp.nu)
    feasible = mu / (1.0 + mu) >= nu
    by_origin = mu.ndim == 2
    if by_origin:
        carries = requested_z.sum(axis=2) + requested_y > 0
        cost_oils = tuple((OIL_ORDER[o] for o in range(n_oil) if allowed_oil[o] and bool((carries[:, o] & ~feasible[:, o]).any())))
        requested_z[~feasible] = 0.0
        requested_y[~feasible] = 0.0
        oil_feasible = np.array([bool((carries[:, o] & feasible[:, o]).any()) or not carries[:, o].any() for o in range(n_oil)])
    else:
        cost_oils = tuple((OIL_ORDER[o] for o in range(n_oil) if allowed_oil[o] and (not feasible[o])))
        for o in range(n_oil):
            if not feasible[o]:
                requested_z[:, o, :] = 0.0
                requested_y[:, o] = 0.0
        oil_feasible = feasible
    buyer_charge = np.zeros(n_sector)
    for o in range(n_oil):
        if by_origin:
            buyer_charge += (mu[:, o, None] * requested_z[:, o, :]).sum(axis=0)
        else:
            buyer_charge += mu[o] * requested_z[:, o, :].sum(axis=0)
    buyer_limited = buyer_charge > np.asarray(inp.baseline_va, dtype=float) + 1e-12
    a_z = requested_z.copy()
    a_y = requested_y.copy()
    for j in np.flatnonzero(buyer_limited):
        a_z[:, :, j] = 0.0
    u_z = np.maximum(assignment.m_z - neutral.x_exch_z - neutral.x_diag_z - a_z, 0.0)
    u_y = np.maximum(assignment.m_y - neutral.x_exch_y - neutral.x_diag_y - a_y, 0.0)
    flags: list[dict[str, Any]] = []
    for o, oil in enumerate(OIL_ORDER):
        if allowed_oil[o] and (not oil_feasible[o] if not by_origin else bool((~feasible[:, o]).any())):
            for i, origin in enumerate(inp.origin_m49):
                if by_origin and feasible[i, o]:
                    continue
                for j, buyer in enumerate(inp.parent_sector_labels):
                    moved = assignment.m_z[i, o, j] - neutral.x_exch_z[i, o, j] - neutral.x_diag_z[i, o, j]
                    if moved > 0:
                        flags.append({'origin': inp.origin_labels[i], 'origin_m49': origin, 'oil': oil, 'buyer': buyer, 'cause': COST_INFEASIBLE})
                moved_y = assignment.m_y[i, o] - neutral.x_exch_y[i, o] - neutral.x_diag_y[i, o]
                if moved_y > 0:
                    flags.append({'origin': inp.origin_labels[i], 'origin_m49': origin, 'oil': oil, 'buyer': 'Final demand', 'cause': COST_INFEASIBLE})
        for j in np.flatnonzero(buyer_limited):
            if requested_z[:, o, j].sum() > 0:
                flags.append({'oil': oil, 'buyer': inp.parent_sector_labels[j], 'cause': BUYER_LIMIT})
    crude_to_parent = neutral.x_exch_z + neutral.x_diag_z + a_z
    crude_to_parent_y = neutral.x_exch_y + neutral.x_diag_y + a_y
    post_z = z - crude_to_parent + neutral.refined_in_z
    post_y = y - crude_to_parent_y + neutral.refined_in_y
    post_z[:, :, parent] += crude_to_parent.sum(axis=2) + crude_to_parent_y
    post_z[:, :, parent] -= neutral.refined_out_z[:, :, parent]
    if by_origin:
        domestic_sales_z = neutral.x_diag_z.sum(axis=0) + (a_z * (1.0 + mu[:, :, None])).sum(axis=0)
        domestic_sales_y = neutral.x_diag_y.sum(axis=0) + (a_y * (1.0 + mu)).sum(axis=0)
    else:
        domestic_sales_z = neutral.x_diag_z.sum(axis=0) + a_z.sum(axis=0) * (1.0 + mu[:, None])
        domestic_sales_y = neutral.x_diag_y.sum(axis=0) + a_y.sum(axis=0) * (1.0 + mu)
    post_z[domestic_i] += domestic_sales_z
    post_y[domestic_i] += domestic_sales_y
    if neutral.domestic_diagonal_removed:
        domestic_row_by_oil = z[domestic_i, :, parent]
        positive = np.maximum(domestic_row_by_oil, 0.0)
        if positive.sum() <= 0:
            raise R3Error('pooled diagonal removal has no positive source composition')
        post_z[domestic_i, :, parent] -= positive * (neutral.domestic_diagonal_removed / positive.sum())
    A = a_z.sum(axis=(0, 2)) + a_y.sum(axis=0)
    if by_origin:
        delta_x = (a_z.sum(axis=2) * (1.0 + mu)).sum(axis=0) + (a_y * (1.0 + mu)).sum(axis=0)
    else:
        delta_x = A * (1.0 + mu)
    delta_x_total = float(delta_x.sum())
    n_total = float(nu * delta_x_total)
    energy = np.asarray(inp.domestic_energy_purchases, dtype=float)
    energy_index = np.asarray(inp.energy_row_indices, dtype=int)
    allocations = np.zeros(n_sector)
    energy_base = energy[energy_index].sum() if len(energy_index) else 0.0
    if n_total > 0 and energy_base <= 0:
        raise R3Error('positive non-feedstock purchases require positive recorded domestic energy rows')
    if n_total and energy_base:
        allocations[energy_index] = n_total * energy[energy_index] / energy_base
    delta_va = np.zeros(n_sector)
    delta_va[parent] += float(delta_x_total - A.sum() - n_total)
    delta_va[energy_index] += allocations[energy_index]
    actual_buyer_charge = np.zeros(n_sector)
    for o in range(n_oil):
        if by_origin:
            actual_buyer_charge += (mu[:, o, None] * a_z[:, o, :]).sum(axis=0)
        else:
            actual_buyer_charge += mu[o] * a_z[:, o, :].sum(axis=0)
    delta_va -= actual_buyer_charge
    if by_origin:
        delta_fd = float((mu * a_y).sum())
    else:
        delta_fd = float(sum((mu[o] * a_y[:, o].sum() for o in range(n_oil))))
    post_x = np.asarray(inp.baseline_x, dtype=float).copy()
    post_va = np.asarray(inp.baseline_va, dtype=float).copy()
    post_x[parent] += delta_x_total
    post_x[energy_index] += allocations[energy_index]
    post_va += delta_va
    delta_z = (post_z - z).sum(axis=(0, 1))
    delta_z[parent] += n_total
    delta_x_by_sector = post_x - np.asarray(inp.baseline_x, dtype=float)
    delta_account = delta_x_by_sector - delta_z - delta_va
    post_gap = np.asarray(inp.column_gap, dtype=float) + delta_account
    scale = max(1.0, float(np.abs(delta_x_by_sector).max()), float(np.abs(delta_z).max()), float(np.abs(delta_va).max()))
    if np.max(np.abs(post_gap - np.asarray(inp.column_gap, dtype=float))) > 1e-09 * scale:
        raise R3Error('R3 changes do not preserve inherited column gaps')
    if abs(float(delta_va.sum()) - delta_fd) > 1e-09 * max(1.0, abs(delta_va.sum()), abs(delta_fd)):
        raise R3Error('regional value-added change does not equal final-demand change')
    reported_regime = regime.regime
    reported_reason = regime.reason
    residual_request = np.maximum(assignment.M - neutral.V_exch - neutral.V_diag, 0.0)
    if regime.regime == 'RECONSTRUCT' and residual_request.sum() > 0 and all((not oil_feasible[o] or residual_request[o] == 0 for o in range(n_oil))):
        reported_regime = 'LIMIT'
        reported_reason = COST_INFEASIBLE
    return ReconstructionResult(a_z, a_y, u_z, u_y, post_z, post_y, post_x, post_va, post_gap, buyer_charge, actual_buyer_charge, delta_x, delta_va, delta_fd, n_total, allocations, cost_oils, tuple(flags), nu_scenario, mu_case, reported_regime, reported_reason)

def quantity_ledger(inp: R3CountryInput, assignment: Assignment, neutral: NeutralResult, reconstruction: ReconstructionResult) -> QuantityLedger:
    n_origin, n_sector, n_oil = _validate_input(inp)
    m_z, m_y = (assignment.m_z, assignment.m_y)
    a_z, a_y = (reconstruction.a_z, reconstruction.a_y)
    u_z, u_y = (reconstruction.u_z, reconstruction.u_y)
    rows: list[dict[str, Any]] = []
    for i, origin in enumerate(inp.origin_m49):
        for o, oil in enumerate(OIL_ORDER):
            for j, buyer in enumerate(inp.parent_sector_labels):
                if j == inp.s39_parent_index:
                    continue
                m = float(m_z[i, o, j])
                if m == 0:
                    continue
                x_exch = float(neutral.x_exch_z[i, o, j])
                x_diag = float(neutral.x_diag_z[i, o, j])
                a = float(a_z[i, o, j])
                u = float(u_z[i, o, j])
                cause = None
                for accepted_cause in (COST_INFEASIBLE, BUYER_LIMIT):
                    for flag in reconstruction.flags:
                        if flag.get('cause') == accepted_cause and flag.get('oil') == oil and (flag.get('buyer') == buyer) and (flag.get('origin') in (None, inp.origin_labels[i])):
                            cause = accepted_cause
                            break
                    if cause:
                        break
                if cause is None and u > 1e-12 and (reconstruction.reported_regime == 'LIMIT'):
                    cause = 'RECEIVING_ACCOUNT_LIMIT'
                rows.append({'origin': inp.origin_labels[i], 'origin_m49': origin, 'oil': oil, 'origin_index': i, 'oil_index': o, 'buyer': buyer, 'buyer_index': j, 'buyer_type': 'intermediate', 'm': m, 'x_exch': x_exch, 'x_diag': x_diag, 'a': a, 'u': u, 'cause': cause})
            my = float(m_y[i, o])
            if my:
                xe, xd = (float(neutral.x_exch_y[i, o]), float(neutral.x_diag_y[i, o]))
                aa, uu = (float(a_y[i, o]), float(u_y[i, o]))
                rows.append({'origin': inp.origin_labels[i], 'origin_m49': origin, 'oil': oil, 'origin_index': i, 'oil_index': o, 'buyer': 'Final demand', 'buyer_index': -1, 'buyer_type': 'final_demand', 'm': my, 'x_exch': xe, 'x_diag': xd, 'a': aa, 'u': uu, 'cause': next((flag['cause'] for flag in reconstruction.flags if flag.get('origin') == inp.origin_labels[i] and flag.get('oil') == oil and (flag.get('buyer') == 'Final demand')), 'RECEIVING_ACCOUNT_LIMIT' if uu > 1e-12 and reconstruction.reported_regime == 'LIMIT' else None)})
    A = a_z.sum(axis=(0, 2)) + a_y.sum(axis=0)
    U = u_z.sum(axis=(0, 2)) + u_y.sum(axis=0)
    V = neutral.V_exch + neutral.V_diag
    R_req = np.maximum(assignment.M - V, 0.0)
    phi_eff = np.divide(V + A, assignment.M, out=np.zeros(n_oil), where=assignment.M > 0)
    phi_prime = np.asarray(inp.phi_base, dtype=float) + neutral.V_diag + A
    j_in = neutral.V_exch + neutral.V_diag + A
    k = neutral.V_diag + reconstruction.delta_x
    if not np.allclose(assignment.M, neutral.V_exch + neutral.V_diag + A + U, atol=1e-08, rtol=1e-10):
        raise R3Error('regional quantity ledger does not close')
    for row in rows:
        if abs(row['m'] - row['x_exch'] - row['x_diag'] - row['a'] - row['u']) > 1e-08 * max(1.0, row['m']):
            raise R3Error('source cell quantity ledger does not close')
    return QuantityLedger(tuple(rows), assignment.M.copy(), neutral.V_exch.copy(), neutral.V_diag.copy(), A, U, R_req, phi_eff, phi_prime, j_in, k, reconstruction.delta_x.copy(), reconstruction.delta_va.copy(), reconstruction.delta_fd, neutral.refined_out_by_origin.copy())

def run_country(inp: R3CountryInput, *, nu_scenario: str='S-E', mu_case: str='build', exempt_buyers: tuple[int, ...] | None=None) -> CountryR3Result:
    fractions = crude_fractions(inp)
    assignment = assign_crude(inp, fractions, exempt_buyers=() if exempt_buyers is None else exempt_buyers)
    neutral = value_neutral(inp, assignment, fractions)
    regime = classify_regimes(inp, assignment, neutral)
    reconstruction = reconstruct(inp, assignment, neutral, regime, mu_case=mu_case, nu_scenario=nu_scenario)
    eligibility_regime = regime.eligibility_regime or regime.regime
    if reconstruction.reported_regime != regime.regime:
        regime = replace(regime, regime=reconstruction.reported_regime, reason=reconstruction.reported_reason, effective_regime=reconstruction.reported_regime, eligibility_regime=eligibility_regime)
    ledger = quantity_ledger(inp, assignment, neutral, reconstruction)
    parent = inp.s39_parent_index
    post_parent = reconstruction.post_source_z_s39[:, :, parent].copy()
    domestic_i = _domestic_index(inp)
    domestic_remaining = reconstruction.post_source_z_s39[domestic_i, :, parent].copy()
    crude_pre = 0.0
    for i in range(len(inp.origin_m49)):
        if i == domestic_i:
            continue
        crude_pre += float((fractions.crude[i] * np.asarray(inp.source_z_s39)[i, :, parent]).sum())
    crude_post = crude_pre + float(ledger.j_in.sum())
    reapply = float((fractions.crude * post_parent).sum())
    return CountryR3Result(inp.country, fractions, assignment, neutral, regime, reconstruction, ledger, reconstruction.post_source_z_s39, reconstruction.post_source_y_s39, post_parent, neutral.refined_out_by_origin.copy(), domestic_remaining, neutral.domestic_diagonal_before, neutral.domestic_diagonal_removed, neutral.domestic_diagonal_remaining, True, assignment.M.copy(), neutral.V_exch.copy(), neutral.V_diag.copy(), ledger.A.copy(), ledger.U.copy(), ledger.phi_prime.copy(), ledger.j_in.copy(), ledger.k.copy(), reconstruction.delta_x.copy(), reconstruction.delta_va.copy(), reconstruction.delta_fd, reconstruction.buyer_charge.copy(), reconstruction.post_x.copy(), reconstruction.post_va.copy(), reconstruction.post_column_gap.copy(), crude_pre, crude_post, reapply, neutral.refined_exchange_capacity.copy(), reconstruction.cost_contract_infeasible)
__all__ = ['OIL_ORDER', 'R3Error', 'R3CountryInput', 'FractionTable', 'Assignment', 'NeutralResult', 'RegimeResult', 'ReconstructionResult', 'QuantityLedger', 'CountryR3Result', 'replace_input', 'crude_fractions', 'assign_crude', 'value_neutral', 'classify_regimes', 'reconstruct', 'quantity_ledger', 'run_country']
