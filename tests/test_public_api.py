import rex3_vegetable_oil_builder as builder


def test_public_api_symbols_are_available_at_package_root() -> None:
    names = (
        "read_base_h5",
        "ExpansionLayout",
        "VegetableOilWeights",
        "validate_weights",
        "LayoutError",
        "AllocationError",
        "OutputValidationError",
        "OIL_TYPES",
        "PUBLIC_OIL_TYPES",
        "ValidationError",
        "transform_vegetable_oil",
        "numpy_inverse_provider",
        "ValidationReport",
    )

    for name in names:
        assert hasattr(builder, name)
        assert name in builder.__all__
