import numpy as np
import pytest

from rex3_vegetable_oil_builder.errors import AllocationError
from rex3_vegetable_oil_builder.weights import (
    VegetableOilWeights,
    validate_weights,
)


def _valid_weights() -> VegetableOilWeights:
    bilateral_oilseed = np.zeros((2, 2, 5), dtype=float)
    bilateral_vegetable_oil = np.zeros((2, 2, 5), dtype=float)
    bilateral_oilseed[0, 1, :] = 0.2
    bilateral_oilseed[1, 0, :] = 0.2
    bilateral_vegetable_oil[0, 1, :] = 0.2
    bilateral_vegetable_oil[1, 0, :] = 0.2
    return VegetableOilWeights(
        bilateral_oilseed=bilateral_oilseed,
        domestic_oilseed=np.full((2, 5), 0.2),
        bilateral_vegetable_oil=bilateral_vegetable_oil,
        domestic_vegetable_oil=np.full((2, 5), 0.2),
    )


def test_validate_weights_accepts_finite_nonnegative_unit_allocations() -> None:
    assert validate_weights(_valid_weights()) is None


def test_validate_weights_rejects_non_unit_allocation() -> None:
    weights = VegetableOilWeights(
        bilateral_oilseed=np.zeros((2, 2, 5)),
        domestic_oilseed=np.full((2, 5), 0.2),
        bilateral_vegetable_oil=np.zeros((2, 2, 5)),
        domestic_vegetable_oil=np.full((2, 5), 0.2),
    )
    with pytest.raises(AllocationError):
        validate_weights(weights)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda value: value.__setitem__((0, 0, 0), 0.1),
        lambda value: value.__setitem__((0, 1, 0), -0.1),
        lambda value: value.__setitem__((0, 1, 0), np.nan),
    ],
)
def test_validate_weights_rejects_bad_bilateral_values(mutator) -> None:
    weights = _valid_weights()
    mutator(weights.bilateral_oilseed)
    with pytest.raises(AllocationError):
        validate_weights(weights)


def test_validate_weights_rejects_bad_shapes() -> None:
    weights = VegetableOilWeights(
        bilateral_oilseed=np.zeros((2, 2)),
        domestic_oilseed=np.full((2, 5), 0.2),
        bilateral_vegetable_oil=np.zeros((2, 2, 5)),
        domestic_vegetable_oil=np.full((2, 5), 0.2),
    )
    with pytest.raises(AllocationError, match="shape"):
        validate_weights(weights)


@pytest.mark.parametrize("width", [4, 6])
def test_validate_weights_rejects_non_five_child_share_vectors(width: int) -> None:
    weights = VegetableOilWeights(
        bilateral_oilseed=np.zeros((2, 2, width)),
        domestic_oilseed=np.full((2, width), 1.0 / width),
        bilateral_vegetable_oil=np.zeros((2, 2, width)),
        domestic_vegetable_oil=np.full((2, width), 1.0 / width),
    )
    with pytest.raises(AllocationError, match="exactly 5"):
        validate_weights(weights)
