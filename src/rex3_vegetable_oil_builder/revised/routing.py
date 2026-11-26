from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

@dataclass
class SizingResult:
    status: str
    output: np.ndarray | None = None
    target_shares: np.ndarray | None = None
    realized_shares: np.ndarray | None = None
    domestic_shares: np.ndarray | None = None
    free_domestic_allocations: np.ndarray | None = None
    departure_l1: float | None = None
    kappa: float | None = None
    export_conflict: np.ndarray | None = None
    binding: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)

@dataclass
class RoutingResult:
    status: str
    cells: np.ndarray | None = None
    row_residual: float | None = None
    column_residual: float | None = None
    normalized_residual: float | None = None
    fixed_tag_residual: float | None = None
    iterations: int = 0
    mismatch: float | None = None
    minimum_mismatch: float | None = None
    diagnostics: dict = field(default_factory=dict)

def _vector(values, name):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not len(a):
        raise ValueError(f'{name} must be a nonempty vector')
    return a

def _signed(values):
    a = np.asarray(values, dtype=float)
    return [list(map(int, index)) for index in np.argwhere(a < 0)]

def size_processing_children(pool, exports, committed, free_domestic, parent_output, method, *, physical_shares=None, pool_transactions=None, sales_transactions=None, free_split='surplus'):
    if method not in ('c_r1_export_floor', 'a_physical'):
        raise ValueError('unsupported  sizing method')
    if free_split not in ('surplus', 'feedstock_first'):
        raise ValueError('unsupported  free-sales split')
    p, e, k = [_vector(v, n) for v, n in ((pool, 'pool'), (exports, 'exports'), (committed, 'committed'))]
    if not p.shape == e.shape == k.shape:
        raise ValueError('sizing vector shapes differ')
    h, x = (float(free_domestic), float(parent_output))
    if not np.isfinite([h, x]).all() or not np.isfinite(e).all() or (not np.isfinite(k).all()):
        raise ValueError('nonfinite sizing sales or output')
    for values in (p, [] if pool_transactions is None else pool_transactions):
        if _signed(values):
            return SizingResult('SIGNED_SIZING_POOL', diagnostics={'signed_cells': _signed(values)})
    for values in (e, k, [h], [] if sales_transactions is None else sales_transactions):
        if _signed(values):
            return SizingResult('SIGNED_SIZING_SALES', diagnostics={'signed_cells': _signed(values)})
    if x < 0:
        raise ValueError('negative parent output')
    if x == 0:
        if e.sum() + k.sum() + h != 0 or not np.isfinite(p).all():
            raise ValueError('zero-output parent violates source identity')
        if p.sum() > 0:
            return SizingResult('ZERO_OUTPUT_WITH_SELECTED_INPUTS', output=np.zeros_like(p), realized_shares=np.zeros_like(p), diagnostics={'selected_pool_mio_eur': float(p.sum()), 'selected_pool_by_oil': p.tolist(), 'treatment': 'not sized or routed; selected inputs kept at parent level'})
        return SizingResult('INACTIVE_PARENT', output=np.zeros_like(p))
    tol = max(1e-09, x * 1e-11)
    if abs(e.sum() + k.sum() + h - x) > tol:
        raise ValueError('post-R3 sales identity fails')
    if not np.isfinite(p).all():
        return SizingResult('PARTIAL_INPUT_POOL')
    pt = float(p.sum())
    if pt == 0:
        return SizingResult('NO_SELECTED_INPUT_POOL')
    sigma = p / pt
    target = sigma * x
    floor = e + k
    conflicts = np.maximum(e - target, 0)
    binding = [{'oil_index': int(o), 'target': float(target[o]), 'floor': float(floor[o]), 'cause_status': 'REQUIRES_CAUSE'} for o in np.flatnonzero(floor - target > tol)]
    split_used = 'not_applicable'
    if h == 0:
        d = sigma.copy() if physical_shares is None else _vector(physical_shares, 'physical_shares')
        status = 'NOT_USED_NO_DOMESTIC_SALES'
    elif method == 'a_physical':
        if physical_shares is None:
            raise ValueError('physical method requires its reference vector')
        d = _vector(physical_shares, 'physical_shares')
        status = 'PASS'
    else:
        surplus = np.maximum(target - floor, 0)
        if surplus.sum() < h - tol or surplus.sum() <= 0:
            raise ValueError('sizing surplus identity fails')
        d = surplus / surplus.sum()
        split_used = 'surplus'
        if free_split == 'feedstock_first':
            need = np.maximum(p - floor, 0)
            if need.sum() <= h + tol:
                rest = max(h - float(need.sum()), 0.0)
                d = (need + rest * surplus / surplus.sum()) / h
                d = d / d.sum()
                split_used = 'feedstock_first'
            else:
                split_used = 'surplus_feedstock_first_infeasible'
        status = 'PASS'
    if d.shape != p.shape or not np.isfinite(d).all() or (d < 0).any() or (abs(d.sum() - 1) > 1e-10):
        raise ValueError('invalid domestic allocation vector')
    allocation = d * h
    output = floor + allocation
    if abs(output.sum() - x) > tol:
        raise ValueError('realized children violate parent output identity')
    for record in binding:
        record['realized_output'] = float(output[record['oil_index']])
    return SizingResult(status, output, sigma, output / x, d, allocation, float(np.abs(output / x - sigma).sum()), pt / x, conflicts, binding, {'method': method, 'pool_total': pt, 'parent_output': x, 'free_domestic': h, 'free_split': split_used, 'pure_r1_status': 'EXPORT_TARGET_CONFLICT' if conflicts.any() else 'FEASIBLE'})

def tag_floored_column_targets(shares, pool_total, fixed_tags_by_child):
    s = _vector(shares, 'shares')
    j = _vector(fixed_tags_by_child, 'fixed_tags_by_child')
    m = float(pool_total)
    if s.shape != j.shape or not np.isfinite(np.r_[s, j, m]).all():
        raise ValueError('column-target inputs must be finite and aligned')
    if (s < 0).any() or (j < 0).any() or m < 0:
        raise ValueError('SIGNED_ROUTING_POOL')
    base = s * m
    scale = max(m, 1.0)
    result = {'share_targets': base.tolist(), 'fixed_tags': j.tolist(), 'pool_mio_eur': m}
    deficit = j - base
    if not (deficit > scale * 1e-12).any():
        return {**result, 'status': 'SHARE_TARGETS', 'targets': base.tolist(), 'binding': []}
    remainder = m - float(j.sum())
    if remainder < -scale * 1e-12:
        return {**result, 'status': 'INCOMPATIBLE_TAGGED_ROUTE', 'targets': base.tolist(), 'binding': [], 'tag_excess_mio_eur': -remainder}
    surplus = np.maximum(base - j, 0)
    if surplus.sum() > 0:
        targets = j + surplus / surplus.sum() * max(remainder, 0.0)
    else:
        targets = j.copy()
    binding = [{'oil_index': int(o), 'share_target_mio_eur': float(base[o]), 'fixed_tag_mio_eur': float(j[o]), 'target_mio_eur': float(targets[o]), 'lifted_by_mio_eur': float(targets[o] - base[o])} for o in np.flatnonzero(deficit > scale * 1e-12)]
    return {**result, 'status': 'TAG_FLOOR_BINDING', 'targets': targets.tolist(), 'binding': binding, 'moved_between_children_mio_eur': float(0.5 * np.abs(targets - base).sum())}

def route_processing_inputs(row_margins, child_margins, fixed_tags, oil_labels, support=None, controls=None):
    ctl = dict(controls or {})
    rows = _vector(row_margins, 'row_margins')
    cols = _vector(child_margins, 'child_margins')
    tags = np.asarray(fixed_tags, dtype=float)
    labels = np.asarray(oil_labels, dtype=int)
    shape = (len(rows), len(cols))
    if tags.shape != shape or labels.shape != rows.shape or (labels < 0).any() or (labels >= len(cols)).any():
        raise ValueError('routing labels or fixed-tag shape differs')
    for name, values in (('row_margins', rows), ('child_margins', cols), ('fixed_tags', tags), ('original_transactions', ctl.get('original_transactions', []))):
        if not np.isfinite(values).all():
            raise ValueError(f'nonfinite routing {name}')
        if _signed(values):
            return RoutingResult('SIGNED_ROUTING_POOL', diagnostics={'field': name, 'signed_cells': _signed(values)})
    total = float(rows.sum())
    scale = max(total, 1.0)
    if abs(total - cols.sum()) > scale * 1e-11:
        raise ValueError('routing margin totals differ')
    diag = {'child_targets': cols.tolist(), 'fixed_tags_by_child': tags.sum(axis=0).tolist(), 'source_rows': rows.tolist(), 'fixed_tags_by_row': tags.sum(axis=1).tolist()}
    rr, cc = (rows - tags.sum(axis=1), cols - tags.sum(axis=0))
    if (rr < -scale * 1e-12).any() or (cc < -scale * 1e-12).any():
        return RoutingResult('INCOMPATIBLE_TAGGED_ROUTE', diagnostics=diag)
    rr, cc = (np.maximum(rr, 0), np.maximum(cc, 0))
    allowed = np.ones(shape, dtype=bool) if support is None else np.asarray(support, dtype=bool)
    if allowed.shape != shape:
        raise ValueError('routing support shape differs')
    if (tags[~allowed] > 0).any():
        return RoutingResult('INFEASIBLE_SUPPORT', diagnostics=diag)
    epsilon = float(ctl.get('epsilon', 0.1))
    if not 0 < epsilon < 1:
        raise ValueError('epsilon must be strictly between zero and one')
    tolerance = float(ctl.get('tolerance', 1e-13))
    maximum = int(ctl.get('max_iterations', 10000))
    if tolerance <= 0 or maximum <= 0:
        raise ValueError('invalid IPF controls')
    prior = np.full(shape, epsilon / max(len(cols) - 1, 1))
    prior[np.arange(len(rows)), labels] = 1 - epsilon
    if 'prior' in ctl:
        prior = np.asarray(ctl['prior'], dtype=float)
        if prior.shape != shape or not np.isfinite(prior).all() or (prior < 0).any():
            raise ValueError('invalid routing prior')
    fit = np.where(allowed & (rr[:, None] > 0) & (cc[None, :] > 0), prior, 0.0)
    if ((rr > 0) & (fit.sum(axis=1) == 0)).any() or ((cc > 0) & (fit.sum(axis=0) == 0)).any():
        return RoutingResult('INFEASIBLE_SUPPORT', diagnostics=diag)
    unseen = set(np.flatnonzero(rr > 0).tolist())
    while unseen:
        component_rows = {unseen.pop()}
        component_cols = set()
        while True:
            new_cols = set(np.flatnonzero((fit[list(component_rows)] > 0).any(axis=0)).tolist())
            new_rows = set(np.flatnonzero((fit[:, list(new_cols)] > 0).any(axis=1)).tolist())
            if new_cols == component_cols and new_rows == component_rows:
                break
            component_cols, component_rows = (new_cols, new_rows)
        unseen -= component_rows
        if abs(rr[list(component_rows)].sum() - cc[list(component_cols)].sum()) > scale * 1e-11:
            return RoutingResult('INFEASIBLE_SUPPORT', diagnostics=diag)
    iterations = 0
    error = 0.0
    if rr.sum() > 0:
        nr, nc = (rr / scale, cc / scale)
        fit /= fit.sum()
        for iterations in range(1, maximum + 1):
            fit *= np.divide(nr, fit.sum(axis=1), out=np.zeros_like(nr), where=fit.sum(axis=1) > 0)[:, None]
            fit *= np.divide(nc, fit.sum(axis=0), out=np.zeros_like(nc), where=fit.sum(axis=0) > 0)[None, :]
            error = float(max(np.abs(fit.sum(axis=1) - nr).max(), np.abs(fit.sum(axis=0) - nc).max()))
            if error <= tolerance:
                break
        else:
            return RoutingResult('IPF_NOT_CONVERGED', iterations=iterations, normalized_residual=error, diagnostics=diag)
        fit *= scale
    else:
        fit[:] = 0
    cells = fit + tags
    row_residual = float(np.abs(cells.sum(axis=1) - rows).max())
    col_residual = float(np.abs(cells.sum(axis=0) - cols).max())
    if max(row_residual, col_residual) / scale > tolerance * 1.01:
        return RoutingResult('IPF_RESIDUAL_FAILURE', diagnostics=diag)
    q = np.bincount(labels, weights=rows, minlength=len(cols))
    lower = float(0.5 * np.abs(q - cols).sum())
    mismatch = float(cells[np.arange(len(cols))[None, :] != labels[:, None]].sum())
    return RoutingResult('PASS', cells, row_residual, col_residual, max(row_residual, col_residual) / scale, 0.0, iterations, mismatch, lower, diag)
