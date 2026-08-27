import numpy as np
import pytest

from rex3_vegetable_oil_builder.errors import InversionError, ValidationError
from rex3_vegetable_oil_builder.inversion import InverseMatrices, numpy_inverse_provider
from rex3_vegetable_oil_builder.layout import ExpansionLayout
from rex3_vegetable_oil_builder.schema import AxisSpec, BaseMatrices
from rex3_vegetable_oil_builder.transform import (
    AllocationFallback,
    ExpandedMatrices,
    _expanded_axis,
    transform_vegetable_oil,
)
from rex3_vegetable_oil_builder.validation import collapse_to_parents, validate_transform
from rex3_vegetable_oil_builder.weights import VegetableOilWeights


def small_layout() -> ExpansionLayout:
    return ExpansionLayout(
        country_count=2,
        parent_sector_count=4,
        expanded_sector_count=12,
        parent_index=(0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3),
        oilseed_child_start=0,
        vegetable_oil_child_start=5,
    )


def small_axes() -> dict[str, AxisSpec]:
    labels = tuple(f"country{country}::parent{parent}" for country in range(2) for parent in range(4))
    return {
        "sector_country": AxisSpec("sector_country", labels),
        "final_demand": AxisSpec("final_demand", ("country0::fd", "country1::fd")),
        "stressor": AxisSpec("stressor", ("co2", "land")),
        "x_columns": AxisSpec("x_columns", ("Total Output",)),
    }


def valid_weights() -> VegetableOilWeights:
    domestic_oilseed = np.array(
        [[0.50, 0.20, 0.15, 0.10, 0.05], [0.10, 0.20, 0.30, 0.25, 0.15]],
        dtype=float,
    )
    domestic_vegetable_oil = np.array(
        [[0.05, 0.10, 0.20, 0.25, 0.40], [0.30, 0.25, 0.20, 0.15, 0.10]],
        dtype=float,
    )
    bilateral_oilseed = np.zeros((2, 2, 5), dtype=float)
    bilateral_vegetable_oil = np.zeros((2, 2, 5), dtype=float)
    bilateral_oilseed[0, 1] = [0.10, 0.20, 0.30, 0.25, 0.15]
    bilateral_oilseed[1, 0] = [0.20, 0.20, 0.20, 0.20, 0.20]
    bilateral_vegetable_oil[0, 1] = [0.40, 0.25, 0.15, 0.10, 0.10]
    bilateral_vegetable_oil[1, 0] = [0.15, 0.15, 0.20, 0.20, 0.30]
    return VegetableOilWeights(
        bilateral_oilseed=bilateral_oilseed,
        domestic_oilseed=domestic_oilseed,
        bilateral_vegetable_oil=bilateral_vegetable_oil,
        domestic_vegetable_oil=domestic_vegetable_oil,
    )


def small_base_matrices() -> BaseMatrices:
    z = np.array(
        [
            [0.20, 0.05, 0.10, 0.02, 0.06, 0.03, 0.07, 0.01],
            [0.04, 0.18, 0.08, 0.03, 0.02, 0.06, 0.03, 0.04],
            [0.05, 0.03, 0.15, 0.04, 0.01, 0.02, 0.04, 0.02],
            [0.02, 0.04, 0.05, 0.16, 0.03, 0.02, 0.01, 0.03],
            [0.07, 0.02, 0.03, 0.02, 0.21, 0.05, 0.06, 0.02],
            [0.03, 0.05, 0.02, 0.01, 0.06, 0.17, 0.04, 0.03],
            [0.04, 0.02, 0.03, 0.01, 0.05, 0.03, 0.14, 0.04],
            [0.02, 0.03, 0.02, 0.04, 0.02, 0.05, 0.03, 0.13],
        ],
        dtype=float,
    )
    y = np.array(
        [[0.40, 0.10], [0.30, 0.15], [0.20, 0.20], [0.10, 0.25],
         [0.35, 0.20], [0.25, 0.25], [0.15, 0.30], [0.10, 0.35]],
        dtype=float,
    )
    x = (z.sum(axis=1) + y.sum(axis=1))[:, None]
    zeros_square = np.zeros_like(z)
    f = np.array([[1.0, 0.8, 0.7, 0.5, 0.9, 0.6, 0.5, 0.4],
                  [0.4, 0.3, 0.2, 0.1, 0.35, 0.25, 0.2, 0.15]])
    q = 2.0 * f
    return BaseMatrices({
        "Z": z,
        "Y": y,
        "x": x,
        "A": zeros_square.copy(),
        "B": zeros_square.copy(),
        "L": np.eye(8),
        "G": np.eye(8),
        "F": f,
        "S": np.zeros_like(f),
        "Q": q,
    })


def test_transform_preserves_parent_totals_and_recomputes_identities() -> None:
    base = small_base_matrices()
    result = transform_vegetable_oil(
        matrices=base,
        axes=small_axes(),
        layout=small_layout(),
        weights=valid_weights(),
        final_demand_country=np.array([0, 1], dtype=np.int64),
        inverse_provider=numpy_inverse_provider,
    )

    for name in ("Z", "Y", "F", "Q"):
        expanded = getattr(result.matrices, name)
        collapsed = collapse_to_parents(
            collapse_to_parents(expanded, result.layout, axis=0),
            result.layout,
            axis=1,
        ) if name == "Z" else (
            collapse_to_parents(expanded, result.layout, axis=0)
            if name == "Y" else collapse_to_parents(expanded, result.layout, axis=1)
        )
        np.testing.assert_allclose(collapsed, base.arrays[name], atol=1e-9)
    np.testing.assert_allclose(
        collapse_to_parents(result.matrices.x, result.layout, axis=0),
        base.arrays["x"],
        atol=1e-9,
    )
    assert result.validation.required_passed
    assert result.validation.inversion_backend == "numpy"
    assert result.validation.to_dict()["inversion_backend"] == "numpy"
    np.testing.assert_allclose(result.matrices.A, result.matrices.Z / result.matrices.x.reshape(1, -1))
    np.testing.assert_allclose(result.matrices.B, result.matrices.Z / result.matrices.x.reshape(-1, 1))
    np.testing.assert_allclose(result.matrices.S, result.matrices.F / result.matrices.x.reshape(1, -1))
    np.testing.assert_allclose(
        result.matrices.x[:, 0],
        result.matrices.Z.sum(axis=1) + result.matrices.Y.sum(axis=1),
        atol=1e-12,
    )


def test_transform_accepts_zero_unavailable_gap_rows_with_explicit_indices() -> None:
    layout = small_layout()
    z = np.zeros((layout.old_dimension, layout.old_dimension), dtype=float)
    y = np.zeros((layout.old_dimension, 2), dtype=float)
    y[layout.parent_sector_count :, 1] = 1.0
    x = y.sum(axis=1, keepdims=True)
    base = BaseMatrices(
        {
            "Z": z,
            "Y": y,
            "x": x,
            "A": z.copy(),
            "B": z.copy(),
            "L": np.eye(layout.old_dimension),
            "G": np.eye(layout.old_dimension),
            "F": np.zeros((2, layout.old_dimension), dtype=float),
            "S": np.zeros((2, layout.old_dimension), dtype=float),
            "Q": np.zeros((2, layout.old_dimension), dtype=float),
        }
    )
    weights = valid_weights()
    for field in ("domestic_oilseed", "domestic_vegetable_oil"):
        getattr(weights, field)[0, :] = 0.0
    for field in ("bilateral_oilseed", "bilateral_vegetable_oil"):
        target = getattr(weights, field)
        target[0, :, :] = 0.0
        target[:, 0, :] = 0.0

    result = transform_vegetable_oil(
        matrices=base,
        axes=small_axes(),
        layout=layout,
        weights=weights,
        final_demand_country=np.array([0, 1], dtype=np.int64),
        inverse_provider=numpy_inverse_provider,
        unavailable_country_indices=(0,),
    )

    assert result.validation.required_passed
    np.testing.assert_allclose(result.matrices.x[: layout.expanded_sector_count], 0.0)


@pytest.mark.parametrize("inverse_group", ("L", "G"))
def test_validation_rejects_corrupted_serialized_inverse(
    inverse_group: str,
) -> None:
    base = small_base_matrices()
    result = transform_vegetable_oil(
        base,
        small_axes(),
        small_layout(),
        valid_weights(),
        np.array([0, 1]),
        inverse_provider=numpy_inverse_provider,
    )
    arrays = {name: np.array(value, copy=True) for name, value in result.matrices.arrays.items()}
    arrays[inverse_group][:] = 0.0
    report = validate_transform(
        base,
        ExpandedMatrices(arrays),
        result.layout,
        inverse_matrices=result.inverses,
        tolerance=1e-7,
    )
    assert not report.required_passed
    assert not report.check(f"serialized_{inverse_group}_matches_inverse").passed


@pytest.mark.parametrize("inverse_group", ("L", "G"))
def test_validation_rejects_wrong_shape_serialized_inverse(
    inverse_group: str,
) -> None:
    base = small_base_matrices()
    result = transform_vegetable_oil(
        base,
        small_axes(),
        small_layout(),
        valid_weights(),
        np.array([0, 1]),
        inverse_provider=numpy_inverse_provider,
    )
    arrays = {name: np.array(value, copy=True) for name, value in result.matrices.arrays.items()}
    arrays[inverse_group] = arrays[inverse_group][:-1]
    report = validate_transform(
        base,
        ExpandedMatrices(arrays),
        result.layout,
        inverse_matrices=result.inverses,
        tolerance=1e-7,
    )
    assert not report.required_passed
    assert not report.check(f"serialized_{inverse_group}_matches_inverse").passed


def test_validation_rejects_ragged_serialized_inverses_without_raw_value_error() -> None:
    base = small_base_matrices()
    result = transform_vegetable_oil(
        base,
        small_axes(),
        small_layout(),
        valid_weights(),
        np.array([0, 1]),
        inverse_provider=numpy_inverse_provider,
    )
    arrays = {name: np.array(value, copy=True) for name, value in result.matrices.arrays.items()}
    transformed = ExpandedMatrices(arrays)
    transformed.arrays["L"] = [[1.0, 2.0], [3.0]]
    transformed.arrays["G"] = [[1.0, 2.0], [3.0]]
    report = validate_transform(
        base,
        transformed,
        result.layout,
        inverse_matrices=result.inverses,
        tolerance=1e-7,
    )
    assert not report.required_passed
    for inverse_group in ("L", "G"):
        assert report.check(f"finite_{inverse_group}").status == "failed"
        assert report.check(f"serialized_{inverse_group}_matches_inverse").status == "failed"


def test_validation_rejects_ragged_primary_array_with_public_error() -> None:
    base = small_base_matrices()
    result = transform_vegetable_oil(
        base,
        small_axes(),
        small_layout(),
        valid_weights(),
        np.array([0, 1]),
        inverse_provider=numpy_inverse_provider,
    )
    arrays = {name: np.array(value, copy=True) for name, value in result.matrices.arrays.items()}
    transformed = ExpandedMatrices(arrays)
    transformed.arrays["Z"] = [[1.0, 2.0], [3.0]]
    with pytest.raises(ValidationError, match="matrix shape or group"):
        validate_transform(
            base,
            transformed,
            result.layout,
            inverse_matrices=result.inverses,
            tolerance=1e-7,
        )


def test_validation_records_serialized_inverse_failures_without_provider() -> None:
    base = small_base_matrices()
    result = transform_vegetable_oil(
        base,
        small_axes(),
        small_layout(),
        valid_weights(),
        np.array([0, 1]),
        inverse_provider=numpy_inverse_provider,
    )
    report = validate_transform(
        base,
        result.matrices,
        result.layout,
        inverse_matrices=None,
        tolerance=1e-7,
    )
    assert not report.required_passed
    for inverse_group in ("L", "G"):
        check = report.check(f"serialized_{inverse_group}_matches_inverse")
        assert check.status == "failed"
        assert "no supplied inverse" in check.message


@pytest.mark.parametrize("coefficient_group", ("A", "B", "S"))
def test_validation_rejects_nonnumeric_coefficient_arrays_publicly(
    coefficient_group: str,
) -> None:
    base = small_base_matrices()
    result = transform_vegetable_oil(
        base,
        small_axes(),
        small_layout(),
        valid_weights(),
        np.array([0, 1]),
        inverse_provider=numpy_inverse_provider,
    )
    arrays = {name: np.array(value, copy=True) for name, value in result.matrices.arrays.items()}
    arrays[coefficient_group] = np.full(arrays[coefficient_group].shape, "bad", dtype=object)
    with pytest.raises(ValidationError, match="numeric"):
        validate_transform(
            base,
            ExpandedMatrices(arrays),
            result.layout,
            inverse_matrices=result.inverses,
            tolerance=1e-7,
        )


def test_source_x_identity_is_required_before_transform() -> None:
    base = small_base_matrices()
    base.arrays["x"][0, 0] += 7.0
    with pytest.raises(ValidationError, match="source x"):
        transform_vegetable_oil(
            base,
            small_axes(),
            small_layout(),
            valid_weights(),
            np.array([0, 1]),
            inverse_provider=numpy_inverse_provider,
        )


def test_expanded_axis_uses_exact_public_oil_type_names() -> None:
    result = transform_vegetable_oil(
        small_base_matrices(),
        small_axes(),
        small_layout(),
        valid_weights(),
        np.array([0, 1]),
        inverse_provider=numpy_inverse_provider,
    )
    assert result.axes["sector_country"].labels[:5] == tuple(
        f"country0::parent0::{name}"
        for name in ("palm", "soybean", "sunflower", "rapeseed", "other")
    )
    assert result.axes["sector_country"].labels[5:10] == tuple(
        f"country0::parent1::{name}"
        for name in ("palm", "soybean", "sunflower", "rapeseed", "other")
    )


def test_expanded_axis_preserves_structured_country_sector_labels() -> None:
    layout = small_layout()
    labels = tuple(
        (f"country{country}", f"parent{parent}")
        for country in range(layout.country_count)
        for parent in range(layout.parent_sector_count)
    )
    expanded = _expanded_axis(AxisSpec("sector_country", labels), layout)
    assert expanded.labels[:5] == tuple(
        ("country0", f"parent0::{name}")
        for name in ("palm", "soybean", "sunflower", "rapeseed", "other")
    )
    assert all(not isinstance(label, str) or "(" not in label for label in expanded.labels)


def test_domestic_and_bilateral_routes_are_distinct() -> None:
    base = small_base_matrices()
    weights = valid_weights()
    result = transform_vegetable_oil(
        base, small_axes(), small_layout(), weights, np.array([0, 1]), inverse_provider=numpy_inverse_provider
    )
    layout = small_layout()
    # Parent oilseed row in country 0, to untouched parent 2 in country 0:
    domestic_value = base.arrays["Z"][0, 2]
    domestic_children = result.matrices.Z[0:5, 10]
    np.testing.assert_allclose(domestic_children, domestic_value * weights.domestic_oilseed[0])
    # The same row to country 1's untouched parent 2 uses bilateral weights.
    bilateral_value = base.arrays["Z"][0, 6]
    bilateral_children = result.matrices.Z[0:5, 12 + 10]
    np.testing.assert_allclose(bilateral_children, bilateral_value * weights.bilateral_oilseed[0, 1])
    # Final-demand routing follows the explicitly supplied final-demand country.
    np.testing.assert_allclose(result.matrices.Y[0:5, 0], base.arrays["Y"][0, 0] * weights.domestic_oilseed[0])
    np.testing.assert_allclose(result.matrices.Y[0:5, 1], base.arrays["Y"][0, 1] * weights.bilateral_oilseed[0, 1])


def test_untouched_sector_identity_and_target_parent_coupling() -> None:
    base = small_base_matrices()
    result = transform_vegetable_oil(
        base, small_axes(), small_layout(), valid_weights(), np.array([0, 1]), inverse_provider=numpy_inverse_provider
    )
    # Untouched parent 2 -> parent 3 is a one-to-one identity in each country.
    np.testing.assert_allclose(result.matrices.Z[10, 11], base.arrays["Z"][2, 3])
    np.testing.assert_allclose(result.matrices.Z[22, 23], base.arrays["Z"][6, 7])
    # A target-parent block is populated and its row/column margins conserve the
    # parent block total after IPF.
    block = result.matrices.Z[0:5, 5:10]
    assert np.isfinite(block).all()
    assert block.sum() > 0.0
    np.testing.assert_allclose(block.sum(), base.arrays["Z"][0, 1], atol=1e-9)


def test_inverse_provider_is_required_and_validated() -> None:
    with pytest.raises(InversionError, match="caller-supplied inverse_provider"):
        transform_vegetable_oil(
            small_base_matrices(), small_axes(), small_layout(), valid_weights(), np.array([0, 1]), inverse_provider=None
        )

    def bad_provider(a: np.ndarray, b: np.ndarray) -> InverseMatrices:
        return InverseMatrices(np.eye(a.shape[0]), np.eye(b.shape[0]), backend="numpy")

    with pytest.raises(InversionError, match="residual"):
        transform_vegetable_oil(
            small_base_matrices(), small_axes(), small_layout(), valid_weights(), np.array([0, 1]), inverse_provider=bad_provider
        )


def test_explicit_inverse_fallback_is_recorded() -> None:
    def fallback_provider(a: np.ndarray, b: np.ndarray) -> InverseMatrices:
        return InverseMatrices(
            numpy_inverse_provider(a, b).leontief,
            numpy_inverse_provider(a, b).ghosh,
            backend="numpy",
            fallback={"name": "gpu_inverse", "status": "fallback_used", "reason": "test backend"},
        )

    result = transform_vegetable_oil(
        small_base_matrices(), small_axes(), small_layout(), valid_weights(), np.array([0, 1]), inverse_provider=fallback_provider
    )
    assert result.validation.required_passed
    assert result.validation.fallbacks
    assert result.validation.fallbacks[0].status == "fallback_used"


def _active_output_fallback_base() -> BaseMatrices:
    base = small_base_matrices()
    # Keep source x internally consistent while making one active child
    # negative.  The parent then needs an explicit policy fallback.
    base.arrays["Z"][0, 0] = -1.0
    base.arrays["Y"][0, :] = 0.0
    base.arrays["x"][0, 0] = base.arrays["Z"][0].sum()
    return base


def _declared_output_fallback() -> dict[str, dict[str, object]]:
    return {
        "oilseed": {
            "shares": np.full((2, 5), 0.2),
            "source": "synthetic-policy-record",
            "policy": "owner-declared-output-share-fallback",
        }
    }


def test_active_invalid_output_shares_fail_without_declared_fallback() -> None:
    with pytest.raises(ValidationError, match="caller-declared fallback"):
        transform_vegetable_oil(
            _active_output_fallback_base(),
            small_axes(),
            small_layout(),
            valid_weights(),
            np.array([0, 1]),
            inverse_provider=numpy_inverse_provider,
        )


def test_active_invalid_output_shares_use_validated_declared_fallback() -> None:
    result = transform_vegetable_oil(
        _active_output_fallback_base(),
        small_axes(),
        small_layout(),
        valid_weights(),
        np.array([0, 1]),
        inverse_provider=numpy_inverse_provider,
        allocation_fallback=_declared_output_fallback(),
    )
    records = [item for item in result.validation.fallbacks if item.name == "oilseed_output_shares"]
    assert records
    assert records[0].source == "synthetic-policy-record"
    assert records[0].policy == "owner-declared-output-share-fallback"


@pytest.mark.parametrize("invalid_value", ("relative/private-source", "C:secret", "file:secret", "urn:secret"))
@pytest.mark.parametrize("field_name", ("source", "policy"))
def test_allocation_fallback_rejects_nonportable_source_or_policy(
    field_name: str,
    invalid_value: str,
) -> None:
    fallback = _declared_output_fallback()
    fallback["oilseed"][field_name] = invalid_value
    with pytest.raises(ValidationError, match="portable"):
        transform_vegetable_oil(
            _active_output_fallback_base(),
            small_axes(),
            small_layout(),
            valid_weights(),
            np.array([0, 1]),
            inverse_provider=numpy_inverse_provider,
            allocation_fallback=fallback,
        )


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_allocation_fallback_rejects_reference_only_source_id_at_construction(
    source_id: str,
) -> None:
    with pytest.raises(ValidationError, match="runtime source"):
        AllocationFallback(
            np.full((2, 5), 0.2),
            source_id,
            "owner-declared-output-share-fallback",
        )


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_allocation_fallback_mapping_rejects_reference_only_source_id(
    source_id: str,
) -> None:
    fallback = _declared_output_fallback()
    fallback["oilseed"]["source"] = source_id
    with pytest.raises(ValidationError, match="runtime source"):
        transform_vegetable_oil(
            _active_output_fallback_base(),
            small_axes(),
            small_layout(),
            valid_weights(),
            np.array([0, 1]),
            inverse_provider=numpy_inverse_provider,
            allocation_fallback=fallback,
        )


def test_inverse_provider_fallback_metadata_rejects_invalid_backend() -> None:
    def invalid_metadata_provider(a: np.ndarray, b: np.ndarray) -> InverseMatrices:
        valid = numpy_inverse_provider(a, b)
        return InverseMatrices(
            valid.leontief,
            valid.ghosh,
            backend="numpy",
            fallback={
                "name": "gpu_inverse",
                "status": "fallback_used",
                "reason": "test backend",
                "backend": "unknown",
            },
        )

    with pytest.raises(InversionError, match="backend identity"):
        transform_vegetable_oil(
            small_base_matrices(),
            small_axes(),
            small_layout(),
            valid_weights(),
            np.array([0, 1]),
            inverse_provider=invalid_metadata_provider,
        )


def test_inactive_zero_parent_has_zero_children_and_no_fallback_record() -> None:
    base = small_base_matrices()
    base.arrays["Z"][0:5, :] = 0.0
    base.arrays["Y"][0:5, :] = 0.0
    base.arrays["x"][0:5, 0] = 0.0
    base.arrays["F"][:, 0:5] = 0.0
    base.arrays["Q"][:, 0:5] = 0.0
    result = transform_vegetable_oil(
        base,
        small_axes(),
        small_layout(),
        valid_weights(),
        np.array([0, 1]),
        inverse_provider=numpy_inverse_provider,
    )
    assert np.all(result.matrices.x[0:5] == 0.0)
    assert not any(item.name == "oilseed_output_shares" for item in result.validation.fallbacks)


def test_unknown_inverse_backend_identity_is_rejected() -> None:
    def provider(a: np.ndarray, b: np.ndarray) -> InverseMatrices:
        valid = numpy_inverse_provider(a, b)
        return InverseMatrices(valid.leontief, valid.ghosh, backend="unknown")

    with pytest.raises(InversionError, match="backend identity"):
        transform_vegetable_oil(
            small_base_matrices(),
            small_axes(),
            small_layout(),
            valid_weights(),
            np.array([0, 1]),
            inverse_provider=provider,
        )


def test_malformed_base_shape_raises_public_validation_error() -> None:
    base = small_base_matrices()
    base.arrays["Z"] = base.arrays["Z"][:-1]
    with pytest.raises(ValidationError, match="shape"):
        transform_vegetable_oil(
            base,
            small_axes(),
            small_layout(),
            valid_weights(),
            np.array([0, 1]),
            inverse_provider=numpy_inverse_provider,
        )
