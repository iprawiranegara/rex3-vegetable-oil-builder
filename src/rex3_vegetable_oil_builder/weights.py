"""Allocation-weight contracts for the vegetable-oil expansion."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .errors import AllocationError
from .layout import CHILD_COUNT


@dataclass(frozen=True)
class VegetableOilWeights:
    """Domestic and bilateral shares for the two expanded parent sectors.

    Bilateral tensors use ``(exporter, importer, parent_sector)`` order.  Each
    domestic country row and each off-diagonal bilateral country pair has a
    child-sector vector that sums to one.  The diagonal entries in each tensor
    are reserved for the domestic vector and therefore must be zero.
    """

    bilateral_oilseed: np.ndarray
    domestic_oilseed: np.ndarray
    bilateral_vegetable_oil: np.ndarray
    domestic_vegetable_oil: np.ndarray

    def __post_init__(self) -> None:
        for field in (
            "bilateral_oilseed",
            "domestic_oilseed",
            "bilateral_vegetable_oil",
            "domestic_vegetable_oil",
        ):
            object.__setattr__(self, field, np.asarray(getattr(self, field)))


def _numeric_array(value: np.ndarray, *, field: str) -> np.ndarray:
    if not np.issubdtype(value.dtype, np.number):
        raise AllocationError(f"{field} must have a numeric dtype")
    try:
        finite = np.isfinite(value)
    except TypeError as exc:
        raise AllocationError(f"{field} must contain finite numeric values") from exc
    if not np.all(finite):
        raise AllocationError(f"{field} must contain only finite values")
    if np.any(value < 0):
        raise AllocationError(f"{field} must contain non-negative values")
    return value


def _validate_allocation_pair(
    bilateral: np.ndarray,
    domestic: np.ndarray,
    *,
    name: str,
    tolerance: float,
    unavailable_country_indices: frozenset[int] = frozenset(),
) -> tuple[int, int]:
    bilateral = _numeric_array(bilateral, field=f"bilateral_{name}")
    domestic = _numeric_array(domestic, field=f"domestic_{name}")
    if bilateral.ndim != 3:
        raise AllocationError(
            f"bilateral_{name} must have shape (country, country, parent_sector)"
        )
    if domestic.ndim != 2:
        raise AllocationError(
            f"domestic_{name} must have shape (country, parent_sector)"
        )
    country_count, importer_count, parent_sector_count = bilateral.shape
    if country_count == 0 or parent_sector_count == 0:
        raise AllocationError(f"{name} allocation arrays must not be empty")
    if parent_sector_count != CHILD_COUNT:
        raise AllocationError(
            f"bilateral_{name} share vectors must contain exactly "
            f"{CHILD_COUNT} child values"
        )
    if importer_count != country_count:
        raise AllocationError(
            f"bilateral_{name} country axes must have equal lengths"
        )
    expected_domestic_shape = (country_count, CHILD_COUNT)
    if domestic.shape != expected_domestic_shape:
        raise AllocationError(
            f"domestic_{name} shape mismatch: expected {expected_domestic_shape}, "
            f"got {domestic.shape}"
        )

    diagonal = bilateral[np.arange(country_count), np.arange(country_count), :]
    if not np.allclose(diagonal, 0.0, atol=tolerance, rtol=0.0):
        raise AllocationError(f"bilateral_{name} diagonal entries must be zero")

    domestic_sums = domestic.sum(axis=1)
    domestic_expected = np.ones(country_count, dtype=float)
    if unavailable_country_indices:
        domestic_expected[list(unavailable_country_indices)] = 0.0
        unavailable_domestic = domestic[list(unavailable_country_indices)]
        if unavailable_domestic.size and np.any(unavailable_domestic != 0.0):
            raise AllocationError(f"{name} unavailable-country domestic shares must be zero")
    if not np.allclose(domestic_sums, domestic_expected, atol=tolerance, rtol=0.0):
        maximum_error = float(np.max(np.abs(domestic_sums - 1.0)))
        raise AllocationError(
            f"{name} domestic shares must sum to one across child sectors "
            f"(maximum error {maximum_error:g})"
        )
    off_diagonal = ~np.eye(country_count, dtype=bool)
    bilateral_sums = bilateral.sum(axis=2)
    bilateral_expected = np.ones((country_count, country_count), dtype=float)
    np.fill_diagonal(bilateral_expected, 0.0)
    if unavailable_country_indices:
        unavailable = sorted(unavailable_country_indices)
        bilateral_expected[unavailable, :] = 0.0
        bilateral_expected[:, unavailable] = 0.0
        unavailable_bilateral = bilateral[unavailable, :, :]
        unavailable_bilateral_reverse = bilateral[:, unavailable, :]
        if (
            (unavailable_bilateral.size and np.any(unavailable_bilateral != 0.0))
            or (unavailable_bilateral_reverse.size and np.any(unavailable_bilateral_reverse != 0.0))
        ):
            raise AllocationError(f"{name} unavailable-country bilateral shares must be zero")
    if off_diagonal.any() and not np.allclose(
        bilateral_sums[off_diagonal], bilateral_expected[off_diagonal], atol=tolerance, rtol=0.0
    ):
        maximum_error = float(np.max(np.abs(bilateral_sums[off_diagonal] - bilateral_expected[off_diagonal])))
        raise AllocationError(
            f"{name} off-diagonal bilateral shares must sum to one across child "
            f"sectors (maximum error {maximum_error:g})"
        )
    return country_count, parent_sector_count


def validate_weights(
    weights: VegetableOilWeights,
    *,
    tolerance: float = 1e-12,
    unavailable_country_indices: tuple[int, ...] | list[int] | frozenset[int] = (),
) -> None:
    """Validate all allocation-weight invariants.

    The function returns ``None`` on success and raises :class:`AllocationError`
    on the first violated public contract.  The two parent-sector bundles must
    describe the same country and parent-sector axes.
    """

    if not isinstance(weights, VegetableOilWeights):
        raise AllocationError("weights must be a VegetableOilWeights instance")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise AllocationError("tolerance must be a finite non-negative number")
    try:
        unavailable = frozenset(unavailable_country_indices)
    except TypeError as exc:
        raise AllocationError("unavailable country indices must be an integer sequence") from exc
    if any(type(index) is not int or index < 0 for index in unavailable):
        raise AllocationError("unavailable country indices must be non-negative integers")
    country_count = np.asarray(weights.domestic_oilseed).shape[0] if np.asarray(weights.domestic_oilseed).ndim >= 1 else 0
    if any(index >= country_count for index in unavailable):
        raise AllocationError("unavailable country index is outside the allocation axes")

    oilseed_shape = _validate_allocation_pair(
        weights.bilateral_oilseed,
        weights.domestic_oilseed,
        name="oilseed",
        tolerance=float(tolerance),
        unavailable_country_indices=unavailable,
    )
    vegetable_oil_shape = _validate_allocation_pair(
        weights.bilateral_vegetable_oil,
        weights.domestic_vegetable_oil,
        name="vegetable_oil",
        tolerance=float(tolerance),
        unavailable_country_indices=unavailable,
    )
    if oilseed_shape != vegetable_oil_shape:
        raise AllocationError(
            "oilseed and vegetable_oil allocation axes must have identical shapes"
        )
