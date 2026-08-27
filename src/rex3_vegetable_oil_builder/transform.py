"""Typed, source-independent vegetable-oil matrix transformation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .errors import (
    AllocationError,
    InversionError,
    SourceInputError,
    TransformError,
    ValidationError,
)
from .inversion import (
    InverseMatrices,
    inverse_residuals,
    validate_backend_identity,
    validate_inverse_matrices,
)
from .layout import CHILD_COUNT, ExpansionLayout
from .schema import AxisSpec, BaseMatrices
from .source_metadata import validate_runtime_source_id
from .validation import (
    FallbackOutcome,
    ValidationReport,
    validate_portable_text,
    validate_transform,
)
from .weights import VegetableOilWeights, validate_weights


_REQUIRED_GROUPS = ("Z", "Y", "x", "A", "B", "L", "G", "F", "S", "Q")
_TARGET_GROUPS = ("oilseed", "vegetable_oil")
PUBLIC_OIL_TYPES = ("palm", "soybean", "sunflower", "rapeseed", "other")
OIL_TYPES = PUBLIC_OIL_TYPES
X_IDENTITY_TOLERANCE = 1e-8


@dataclass(frozen=True)
class AllocationFallback:
    """Caller-declared fallback shares with a portable source and policy."""

    shares: np.ndarray
    source: str
    policy: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "shares", np.asarray(self.shares))
        source = validate_portable_text(self.source, field="allocation fallback source")
        try:
            source = validate_runtime_source_id(
                source,
                field="allocation fallback source",
            )
        except SourceInputError as exc:
            raise ValidationError(str(exc)) from exc
        object.__setattr__(
            self,
            "source",
            source,
        )
        object.__setattr__(
            self,
            "policy",
            validate_portable_text(self.policy, field="allocation fallback policy"),
        )


class ExpandedMatrices(BaseMatrices):
    """BaseMatrices with convenient public matrix-group attributes.

    ``BaseMatrices`` intentionally stores arrays in a mapping.  The expanded
    result keeps that typed contract while exposing ``result.matrices.Z`` (and
    peers) as a convenience for analysis code.
    """

    def __getattr__(self, name: str) -> Any:
        arrays = object.__getattribute__(self, "arrays")
        if name in arrays:
            return arrays[name]
        raise AttributeError(name)


@dataclass(frozen=True)
class VegetableOilTransformResult:
    """Expanded arrays, axes, layout, weights, inverses, and validation."""

    matrices: ExpandedMatrices
    axes: Mapping[str, AxisSpec]
    layout: ExpansionLayout
    weights: VegetableOilWeights
    inverses: InverseMatrices
    validation: ValidationReport


def _array(matrices: BaseMatrices, name: str) -> np.ndarray:
    if not isinstance(matrices, BaseMatrices):
        raise TransformError("matrices must be a BaseMatrices instance")
    try:
        value = matrices.arrays[name]
    except KeyError as exc:
        raise TransformError(f"base matrices are missing required group {name!r}") from exc
    result = np.asarray(value)
    if name == "x" and result.ndim == 1:
        result = result[:, None]
    if not np.issubdtype(result.dtype, np.number):
        raise TransformError(f"base matrix {name} must have a numeric dtype")
    if not np.all(np.isfinite(result)):
        raise TransformError(f"base matrix {name} must contain only finite values")
    return np.asarray(result, dtype=float)


def _validate_axes(
    axes: Mapping[str, AxisSpec],
    *,
    layout: ExpansionLayout,
    matrices: BaseMatrices,
) -> tuple[dict[str, AxisSpec], int, int, int]:
    if not isinstance(axes, Mapping):
        raise TransformError("axes must be a mapping of typed AxisSpec values")
    required = ("sector_country", "final_demand", "stressor", "x_columns")
    normalized: dict[str, AxisSpec] = {}
    for name in required:
        if name not in axes:
            raise TransformError(f"axes are missing required axis {name!r}")
        axis = axes[name]
        if not isinstance(axis, AxisSpec):
            raise TransformError(f"axis {name!r} must be an AxisSpec instance")
        if axis.name != name:
            raise TransformError(f"axis key {name!r} has mismatched name {axis.name!r}")
        normalized[name] = axis
    if normalized["x_columns"].labels != ("Total Output",):
        raise TransformError("x_columns axis must be exactly ['Total Output']")
    old_dimension = layout.old_dimension
    if len(normalized["sector_country"].labels) != old_dimension:
        raise TransformError(
            "sector_country axis length must equal layout.old_dimension "
            f"({old_dimension})"
        )
    final_demand_count = len(normalized["final_demand"].labels)
    stressor_count = len(normalized["stressor"].labels)
    expected_shapes = {
        "Z": (old_dimension, old_dimension),
        "Y": (old_dimension, final_demand_count),
        "x": (old_dimension, 1),
        "A": (old_dimension, old_dimension),
        "B": (old_dimension, old_dimension),
        "L": (old_dimension, old_dimension),
        "G": (old_dimension, old_dimension),
        "F": (stressor_count, old_dimension),
        "S": (stressor_count, old_dimension),
        "Q": (stressor_count, old_dimension),
    }
    for name, expected in expected_shapes.items():
        value = _array(matrices, name)
        if tuple(value.shape) != expected:
            raise TransformError(
                f"base matrix {name} shape mismatch: expected {expected}, got {value.shape}"
            )
    return normalized, final_demand_count, stressor_count, old_dimension


def _expanded_axis(
    axis: AxisSpec,
    layout: ExpansionLayout,
) -> AxisSpec:
    """Expand sector-country labels while preserving untouched labels exactly."""

    labels = list(axis.labels)
    expanded: list[Any] = []
    oilseed_parent = layout.parent_index[layout.oilseed_child_start]
    vegetable_parent = layout.parent_index[layout.vegetable_oil_child_start]
    for country in range(layout.country_count):
        for child_position, parent_sector in enumerate(layout.parent_index):
            source_position = country * layout.parent_sector_count + parent_sector
            parent_label = labels[source_position]
            child_positions = layout.child_indices(parent_sector)
            if len(child_positions) == 1:
                expanded.append(parent_label)
                continue
            child_number = child_position - child_positions[0] + 1
            if parent_sector in {oilseed_parent, vegetable_parent}:
                term = PUBLIC_OIL_TYPES[child_number - 1]
                if isinstance(parent_label, (tuple, list)) and len(parent_label) == 2:
                    country_name, sector = parent_label
                    expanded.append((country_name, f"{sector}::{term}"))
                else:
                    expanded.append(f"{parent_label}::{term}")
            else:
                expanded.append(parent_label)
    return AxisSpec(axis.name, tuple(expanded))


def _target_name(parent_sector: int, layout: ExpansionLayout) -> str | None:
    if parent_sector == layout.parent_index[layout.oilseed_child_start]:
        return "oilseed"
    if parent_sector == layout.parent_index[layout.vegetable_oil_child_start]:
        return "vegetable_oil"
    return None


def _weight_vector(
    parent_sector: int,
    exporter: int,
    importer: int,
    *,
    layout: ExpansionLayout,
    weights: VegetableOilWeights,
    allow_zero: bool = False,
) -> np.ndarray:
    name = _target_name(parent_sector, layout)
    if name is None:
        return np.ones(1, dtype=float)
    if exporter < 0 or exporter >= layout.country_count:
        raise TransformError(f"exporter country index {exporter} is outside layout")
    if importer < 0 or importer >= layout.country_count:
        raise TransformError(f"importer country index {importer} is outside layout")
    if exporter == importer:
        vector = (
            weights.domestic_oilseed[exporter]
            if name == "oilseed"
            else weights.domestic_vegetable_oil[exporter]
        )
    else:
        vector = (
            weights.bilateral_oilseed[exporter, importer]
            if name == "oilseed"
            else weights.bilateral_vegetable_oil[exporter, importer]
        )
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (CHILD_COUNT,):
        raise AllocationError(f"{name} allocation vector must contain exactly five values")
    # validate_weights guarantees this, but normalising a tiny rounding error
    # gives deterministic closure for downstream matrix products.
    total = float(vector.sum())
    if total <= 0.0 or not np.isfinite(total):
        if allow_zero and total == 0.0 and np.all(np.isfinite(vector)):
            return vector
        raise AllocationError(f"{name} allocation vector has no positive mass")
    return vector / total


def _ipf(
    seed: np.ndarray,
    row_margins: np.ndarray,
    column_margins: np.ndarray,
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 500,
) -> np.ndarray:
    """Fit a nonnegative seed to row/column margins deterministically."""

    matrix = np.asarray(seed, dtype=float).copy()
    rows = np.asarray(row_margins, dtype=float)
    columns = np.asarray(column_margins, dtype=float)
    if matrix.shape != (len(rows), len(columns)):
        raise TransformError("IPF seed and margin dimensions do not agree")
    if np.any(rows < 0) or np.any(columns < 0):
        raise TransformError("IPF margins must be non-negative")
    total_rows = float(rows.sum())
    total_columns = float(columns.sum())
    if not np.isclose(total_rows, total_columns, atol=tolerance, rtol=0.0):
        raise TransformError("IPF row and column margins have different totals")
    if total_rows == 0.0:
        return np.zeros_like(matrix)

    # The outer-product seeds used by the transform have support wherever a
    # positive margin exists.  This check avoids a hidden uniform/epsilon
    # fallback when a caller supplies a malformed seed.
    if np.any((rows > 0) & (matrix.sum(axis=1) <= 0)):
        raise TransformError("IPF seed cannot satisfy a positive row margin")
    if np.any((columns > 0) & (matrix.sum(axis=0) <= 0)):
        raise TransformError("IPF seed cannot satisfy a positive column margin")

    for _ in range(max_iterations):
        row_totals = matrix.sum(axis=1)
        positive = row_totals > 0
        matrix[positive] *= (rows[positive] / row_totals[positive])[:, None]
        column_totals = matrix.sum(axis=0)
        positive = column_totals > 0
        matrix[:, positive] *= (columns[positive] / column_totals[positive])[None, :]
        error = max(
            float(np.max(np.abs(matrix.sum(axis=1) - rows))),
            float(np.max(np.abs(matrix.sum(axis=0) - columns))),
        )
        if error <= tolerance:
            break
    # Close the floating-point residual in one deterministic cell.  The
    # margins are preserved to machine precision without introducing a hidden
    # extra allocation rule.
    matrix[-1, -1] += total_rows - float(matrix.sum())
    return matrix


def _allocate_block(
    value: float,
    row_weights: np.ndarray,
    column_weights: np.ndarray,
    *,
    use_ipf: bool,
) -> np.ndarray:
    if value == 0.0:
        return np.zeros((len(row_weights), len(column_weights)), dtype=float)
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(float(value))
    seed = magnitude * np.outer(row_weights, column_weights)
    if not use_ipf or (len(row_weights) == 1 or len(column_weights) == 1):
        return sign * seed
    fitted = _ipf(
        seed,
        magnitude * np.asarray(row_weights),
        magnitude * np.asarray(column_weights),
    )
    return sign * fitted


def _expand_z(
    source_z: np.ndarray,
    *,
    layout: ExpansionLayout,
    weights: VegetableOilWeights,
) -> np.ndarray:
    result = np.zeros((layout.new_dimension, layout.new_dimension), dtype=float)
    parent_count = layout.parent_sector_count
    expanded_count = layout.expanded_sector_count
    for exporter in range(layout.country_count):
        for row_parent in range(parent_count):
            source_row = exporter * parent_count + row_parent
            row_children = layout.child_indices(row_parent)
            for importer in range(layout.country_count):
                row_country_pair = exporter
                column_country_pair = importer
                for column_parent in range(parent_count):
                    source_column = importer * parent_count + column_parent
                    value = float(source_z[source_row, source_column])
                    column_children = layout.child_indices(column_parent)
                    row_weights = _weight_vector(
                        row_parent,
                        row_country_pair,
                        column_country_pair,
                        layout=layout,
                        weights=weights,
                        allow_zero=value == 0.0,
                    )
                    column_weights = _weight_vector(
                        column_parent,
                        row_country_pair,
                        column_country_pair,
                        layout=layout,
                        weights=weights,
                        allow_zero=value == 0.0,
                    )
                    block = _allocate_block(
                        value,
                        row_weights,
                        column_weights,
                        use_ipf=(
                            _target_name(row_parent, layout) is not None
                            and _target_name(column_parent, layout) is not None
                        ),
                    )
                    row_positions = [exporter * expanded_count + child for child in row_children]
                    column_positions = [importer * expanded_count + child for child in column_children]
                    result[np.ix_(row_positions, column_positions)] = block
    return result


def _expand_y(
    source_y: np.ndarray,
    final_demand_country: np.ndarray,
    *,
    layout: ExpansionLayout,
    weights: VegetableOilWeights,
) -> np.ndarray:
    result = np.zeros((layout.new_dimension, source_y.shape[1]), dtype=float)
    for exporter in range(layout.country_count):
        for parent_sector in range(layout.parent_sector_count):
            source_row = exporter * layout.parent_sector_count + parent_sector
            children = layout.child_indices(parent_sector)
            for final_demand_index, importer in enumerate(final_demand_country.tolist()):
                vector = _weight_vector(
                    parent_sector,
                    exporter,
                    int(importer),
                    layout=layout,
                    weights=weights,
                    allow_zero=float(source_y[source_row, final_demand_index]) == 0.0,
                )
                positions = [exporter * layout.expanded_sector_count + child for child in children]
                result[positions, final_demand_index] = source_y[source_row, final_demand_index] * vector
    return result


def _coerce_fallback(
    value: object,
    *,
    parent_name: str,
    layout: ExpansionLayout,
) -> AllocationFallback:
    if isinstance(value, AllocationFallback):
        fallback = value
    elif isinstance(value, Mapping):
        shares = value.get("shares", value.get("fallback_shares"))
        source = value.get("source", value.get("source_id"))
        policy = value.get("policy", value.get("policy_id"))
        fallback = AllocationFallback(shares, source, policy)  # type: ignore[arg-type]
    else:
        raise ValidationError(
            f"allocation fallback for {parent_name} must provide shares, source, and policy"
        )
    source = validate_portable_text(fallback.source, field=f"{parent_name}.source")
    policy = validate_portable_text(fallback.policy, field=f"{parent_name}.policy")
    shares = np.asarray(fallback.shares)
    expected = (layout.country_count, CHILD_COUNT)
    if shares.shape != expected:
        raise ValidationError(
            f"allocation fallback for {parent_name} shares must have shape {expected}, got {shares.shape}"
        )
    if not np.issubdtype(shares.dtype, np.number) or not np.all(np.isfinite(shares)):
        raise ValidationError(f"allocation fallback for {parent_name} shares must be finite numeric values")
    if np.any(shares < 0.0):
        raise ValidationError(f"allocation fallback for {parent_name} shares must be non-negative")
    if not np.allclose(shares.sum(axis=1), 1.0, atol=X_IDENTITY_TOLERANCE, rtol=0.0):
        raise ValidationError(f"allocation fallback for {parent_name} shares must sum to one per country")
    return AllocationFallback(np.asarray(shares, dtype=float), source, policy)


def _validate_fallback_bundle(
    allocation_fallback: Mapping[str, Any] | None,
    *,
    layout: ExpansionLayout,
) -> dict[str, AllocationFallback]:
    if allocation_fallback is None:
        return {}
    if not isinstance(allocation_fallback, Mapping):
        raise ValidationError("allocation_fallback must be a mapping keyed by public parent sector")
    unknown = set(allocation_fallback) - set(_TARGET_GROUPS)
    if unknown:
        raise ValidationError(f"allocation_fallback contains unknown parent sector {sorted(unknown)[0]!r}")
    return {
        name: _coerce_fallback(allocation_fallback[name], parent_name=name, layout=layout)
        for name in allocation_fallback
    }


def _output_shares(
    x: np.ndarray,
    *,
    layout: ExpansionLayout,
    fallback_bundle: Mapping[str, AllocationFallback],
    fallbacks: list[FallbackOutcome],
    output_floor: float,
    inactive_parents: set[tuple[int, int]],
) -> np.ndarray:
    shares = np.zeros(layout.new_dimension, dtype=float)
    for country in range(layout.country_count):
        for parent_sector in range(layout.parent_sector_count):
            children = layout.child_indices(parent_sector)
            positions = np.asarray(
                [country * layout.expanded_sector_count + child for child in children],
                dtype=int,
            )
            if len(positions) == 1:
                shares[positions[0]] = 1.0
                continue
            values = np.asarray(x[positions], dtype=float)
            total = float(values.sum())
            # Only an exact all-zero parent is inactive.  Positive values that
            # fall below ``output_floor`` are active but unusable and therefore
            # require the caller-declared fallback policy.
            active = bool(np.any(values != 0.0) or not np.all(np.isfinite(values)))
            if not active:
                shares[positions] = 0.0
                inactive_parents.add((country, parent_sector))
                continue
            if (
                np.all(np.isfinite(values))
                and np.all(values >= 0.0)
                and total > output_floor
            ):
                shares[positions] = values / total
                # Normalize the final share explicitly to avoid a sum drift.
                shares[positions[-1]] = 1.0 - float(shares[positions[:-1]].sum())
                continue
            name = _target_name(parent_sector, layout) or "parent"
            if name not in fallback_bundle:
                raise ValidationError(
                    f"active parent {name!r} has unusable output shares and no caller-declared fallback"
                )
            fallback = fallback_bundle[name]
            shares[positions] = fallback.shares[country]
            fallbacks.append(
                FallbackOutcome(
                    name=f"{name}_output_shares",
                    status="fallback_used",
                    reason=(
                        "expanded output was non-finite, negative, or below "
                        f"the configured output floor {output_floor:g}; caller-declared fallback shares were used"
                    ),
                    backend=None,
                    source=fallback.source,
                    policy=fallback.policy,
                    evidence="validated finite non-negative unit fallback shares",
                )
            )
    return shares


def _expand_extensions(
    source: np.ndarray,
    output_shares: np.ndarray,
    *,
    layout: ExpansionLayout,
    inactive_parents: set[tuple[int, int]],
) -> np.ndarray:
    result = np.zeros((source.shape[0], layout.new_dimension), dtype=float)
    for country in range(layout.country_count):
        for parent_sector in range(layout.parent_sector_count):
            source_position = country * layout.parent_sector_count + parent_sector
            children = layout.child_indices(parent_sector)
            positions = [country * layout.expanded_sector_count + child for child in children]
            if (country, parent_sector) in inactive_parents:
                result[:, positions] = 0.0
                continue
            values = source[:, source_position, None] * output_shares[positions][None, :]
            result[:, positions] = values
            # Deterministic residual closure on the last child of each parent.
            result[:, positions[-1]] = source[:, source_position] - result[:, positions[:-1]].sum(axis=1)
    return result


def _safe_output_denominator(x: np.ndarray, output_floor: float) -> np.ndarray:
    values = np.asarray(x, dtype=float).reshape(-1)
    signs = np.where(values < 0.0, -1.0, 1.0)
    return np.where(np.abs(values) >= output_floor, values, signs * output_floor)


def _fallback_records(
    inverse_provider: Callable[..., InverseMatrices],
    inverses: InverseMatrices,
) -> list[FallbackOutcome]:
    records: list[FallbackOutcome] = []
    for source, label in ((inverse_provider, "inverse_provider"), (inverses, "inverse_backend")):
        for attr in ("fallback_outcome", "fallback_record", "fallback"):
            value = getattr(source, attr, None)
            if value is None:
                continue
            if isinstance(value, FallbackOutcome):
                records.append(value)
            elif isinstance(value, Mapping):
                records.append(
                    FallbackOutcome(
                        name=value.get("name", label),
                        status=value.get("status", "fallback_used"),
                        reason=value.get("reason", "explicit caller fallback"),
                        backend=value.get("backend"),
                        source=value.get("source"),
                        policy=value.get("policy"),
                        evidence=value.get("evidence"),
                    )
                )
            else:
                backend = getattr(source, "backend", None)
                records.append(
                    FallbackOutcome(
                        name=label,
                        status="fallback_used",
                        reason=str(value),
                        backend=backend,
                        evidence="explicit caller fallback metadata",
                    )
                )
    return records


def transform_vegetable_oil(
    matrices: BaseMatrices,
    axes: Mapping[str, AxisSpec],
    layout: ExpansionLayout,
    weights: VegetableOilWeights,
    final_demand_country: np.ndarray,
    *,
    inverse_provider: Callable[[np.ndarray, np.ndarray], InverseMatrices],
    output_floor: float = 1e-3,
    allocation_fallback: Mapping[str, Any] | None = None,
    fallback: Mapping[str, Any] | None = None,
    unavailable_country_indices: Sequence[int] = (),
) -> VegetableOilTransformResult:
    """Expand the two declared parent sectors into five vegetable-oil children.

    All source and output arrays are held in memory; this public transform does
    not open HDF5 files, resolve source paths, or select a hidden fallback.
    The source ``x`` identity is checked with ``X_IDENTITY_TOLERANCE`` before
    output reconstruction.  Active parents with unusable output shares require
    ``allocation_fallback`` (or its ``fallback`` alias), including portable
    source and policy text.
    """

    if inverse_provider is None or not callable(inverse_provider):
        raise InversionError(
            "a caller-supplied inverse_provider is required; no default inverse or hidden fallback is available"
        )
    if not isinstance(layout, ExpansionLayout):
        raise TransformError("layout must be an ExpansionLayout instance")
    if not isinstance(weights, VegetableOilWeights):
        raise AllocationError("weights must be a VegetableOilWeights instance")
    if not np.isfinite(output_floor) or output_floor <= 0.0:
        raise TransformError("output_floor must be a finite positive number")

    try:
        normalized_axes, final_demand_count, stressor_count, old_dimension = _validate_axes(
            axes,
            layout=layout,
            matrices=matrices,
        )
    except ValidationError:
        raise
    except TransformError as exc:
        raise ValidationError(str(exc)) from exc
    try:
        validate_weights(
            weights,
            unavailable_country_indices=unavailable_country_indices,
        )
    except AllocationError:
        raise
    if weights.bilateral_oilseed.shape[:2] != (layout.country_count, layout.country_count):
        raise AllocationError("allocation country axes do not match ExpansionLayout")
    if weights.domestic_oilseed.shape != (layout.country_count, CHILD_COUNT):
        raise AllocationError("domestic oilseed allocation axes do not match ExpansionLayout")

    fd_countries = np.asarray(final_demand_country)
    if fd_countries.ndim != 1 or len(fd_countries) != final_demand_count:
        raise TransformError(
            "final_demand_country must be a one-dimensional vector matching final_demand"
        )
    if np.issubdtype(fd_countries.dtype, np.bool_) or not np.issubdtype(fd_countries.dtype, np.integer):
        raise TransformError("final_demand_country must contain integer country indices")
    fd_countries = np.asarray(fd_countries, dtype=np.int64)
    if np.any(fd_countries < 0) or np.any(fd_countries >= layout.country_count):
        raise TransformError("final_demand_country contains an index outside the country axis")

    source = {name: _array(matrices, name) for name in _REQUIRED_GROUPS}
    source_output = source["Z"].sum(axis=1) + source["Y"].sum(axis=1)
    source_x = source["x"].reshape(-1)
    x_error = float(np.max(np.abs(source_x - source_output))) if source_x.size else 0.0
    if x_error > X_IDENTITY_TOLERANCE:
        raise ValidationError(
            "source x must equal Z.sum(axis=1) + Y.sum(axis=1) within "
            f"tolerance {X_IDENTITY_TOLERANCE:g}; observed maximum error {x_error:g}"
        )
    if allocation_fallback is not None and fallback is not None:
        raise ValidationError("provide only one of allocation_fallback or fallback")
    fallback_bundle = _validate_fallback_bundle(
        allocation_fallback if allocation_fallback is not None else fallback,
        layout=layout,
    )
    transformed_z = _expand_z(source["Z"], layout=layout, weights=weights)
    transformed_y = _expand_y(
        source["Y"],
        fd_countries,
        layout=layout,
        weights=weights,
    )
    # Output is recomputed from transformed intermediate and final-demand
    # values, not copied from the source x vector.
    transformed_x = (transformed_z.sum(axis=1) + transformed_y.sum(axis=1))[:, None]
    fallbacks: list[FallbackOutcome] = []
    inactive_parents: set[tuple[int, int]] = set()
    output_shares = _output_shares(
        transformed_x[:, 0],
        layout=layout,
        fallback_bundle=fallback_bundle,
        fallbacks=fallbacks,
        output_floor=float(output_floor),
        inactive_parents=inactive_parents,
    )
    transformed_f = _expand_extensions(
        source["F"], output_shares, layout=layout, inactive_parents=inactive_parents
    )
    transformed_q = _expand_extensions(
        source["Q"], output_shares, layout=layout, inactive_parents=inactive_parents
    )

    denominator = _safe_output_denominator(transformed_x[:, 0], float(output_floor))
    transformed_a = transformed_z / denominator[None, :]
    transformed_b = transformed_z / denominator[:, None]
    transformed_s = transformed_f / denominator[None, :]

    try:
        inverse_result = inverse_provider(transformed_a, transformed_b)
    except InversionError:
        raise
    except Exception as exc:
        raise InversionError("caller-supplied inverse_provider failed") from exc
    if not isinstance(inverse_result, InverseMatrices):
        raise InversionError(
            "caller-supplied inverse_provider must return an InverseMatrices instance"
        )
    validate_backend_identity(inverse_result.backend)
    # Keep a strict residual tolerance while validating the caller's result.
    residuals = validate_inverse_matrices(
        inverse_result,
        transformed_a,
        transformed_b,
        tolerance=1e-7,
    )
    fallbacks.extend(_fallback_records(inverse_provider, inverse_result))

    transformed_arrays = {
        "Z": transformed_z,
        "Y": transformed_y,
        "x": transformed_x,
        "A": transformed_a,
        "B": transformed_b,
        "L": np.asarray(inverse_result.leontief, dtype=float),
        "G": np.asarray(inverse_result.ghosh, dtype=float),
        "F": transformed_f,
        "S": transformed_s,
        "Q": transformed_q,
    }
    result_axes = dict(normalized_axes)
    result_axes["sector_country"] = _expanded_axis(
        normalized_axes["sector_country"], layout
    )
    transformed_matrices = ExpandedMatrices(transformed_arrays)
    report = validate_transform(
        BaseMatrices(source),
        transformed_matrices,
        layout,
        inverse_matrices=inverse_result,
        tolerance=1e-7,
        output_floor=float(output_floor),
        fallback_outcomes=tuple(fallbacks),
    )
    # The source x vector is required to agree with the reconstructed Z+Y
    # output.  A mismatch is an input inconsistency, not something to hide by
    # silently copying x or applying a uniform fallback.
    if not report.required_passed:
        raise ValidationError(
            "; ".join(check.name for check in report.required_failures)
            or "; ".join(report.errors)
            or "required transform validation failed"
        )
    # Preserve numerical details that are useful in a rebuild receipt.
    metrics = dict(report.metrics)
    metrics.update({f"inverse_{name}_residual": value for name, value in residuals.items()})
    report = ValidationReport(
        checks=report.checks,
        fallbacks=report.fallbacks,
        errors=report.errors,
        metrics=metrics,
        inversion_backend=report.inversion_backend,
    )
    return VegetableOilTransformResult(
        matrices=transformed_matrices,
        axes=result_axes,
        layout=layout,
        weights=weights,
        inverses=inverse_result,
        validation=report,
    )


__all__ = [
    "ExpandedMatrices",
    "AllocationFallback",
    "OIL_TYPES",
    "PUBLIC_OIL_TYPES",
    "VegetableOilTransformResult",
    "transform_vegetable_oil",
]
