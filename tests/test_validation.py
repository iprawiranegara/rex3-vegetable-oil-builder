import numpy as np
import pytest

from rex3_vegetable_oil_builder.errors import InversionError, ValidationError
from rex3_vegetable_oil_builder.inversion import InverseMatrices
from rex3_vegetable_oil_builder.validation import (
    FallbackOutcome,
    ValidationCheck,
    ValidationReport,
    collapse_to_parents,
)


def test_validation_report_exposes_required_and_fallback_outcomes() -> None:
    report = ValidationReport(
        checks={
            "conservation": ValidationCheck("conservation", True),
            "comparison": ValidationCheck("comparison", False, required=False),
        },
        fallbacks=(FallbackOutcome("inverse", "fallback_used", "explicit test route"),),
    )
    assert report.required_passed
    assert report.passed
    assert report.failures[0].name == "comparison"
    assert report.fallback_outcomes[0].status == "fallback_used"
    payload = report.to_dict()
    assert payload["required_passed"] is True
    assert payload["fallbacks"][0]["reason"] == "explicit test route"
    assert payload["checks"]["conservation"]["status"] == "passed"
    assert "tolerance" in payload["checks"]["conservation"]
    assert payload["checks"]["conservation"]["evidence"]


def test_optional_not_run_requires_evidence_and_serializes_status() -> None:
    report = ValidationReport(
        checks={
            "comparison": ValidationCheck(
                "comparison",
                False,
                required=False,
                status="not_run",
                message="no permitted comparator was supplied",
            )
        }
    )
    assert report.required_passed
    payload = report.to_dict()
    assert payload["checks"]["comparison"]["status"] == "not_run"
    assert payload["checks"]["comparison"]["evidence"]
    with pytest.raises(ValidationError, match="cannot be not_run"):
        ValidationCheck("required", False, required=True, status="not_run", message="missing")
    with pytest.raises(ValidationError, match="reason or evidence"):
        ValidationCheck("optional", False, required=False, status="not_run")


def test_validation_report_rejects_required_failure() -> None:
    report = ValidationReport(
        checks={"conservation": ValidationCheck("conservation", False)},
    )
    assert not report.required_passed
    try:
        report.assert_valid()
    except Exception as exc:
        assert "conservation" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("required validation failure was not rejected")


@pytest.mark.parametrize(
    "field_name",
    ("name", "status", "reason", "evidence", "source", "policy"),
)
def test_fallback_outcome_rejects_nonportable_serializable_fields(field_name: str) -> None:
    values = {
        "name": "inverse",
        "status": "fallback_used",
        "reason": "explicit test route",
        "evidence": "synthetic evidence",
        "source": "synthetic-source",
        "policy": "synthetic-policy",
    }
    values[field_name] = "relative/private-source"
    with pytest.raises(ValidationError, match="portable"):
        FallbackOutcome(**values)


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_fallback_outcome_rejects_reference_only_source_id_at_construction(
    source_id: str,
) -> None:
    with pytest.raises(ValidationError, match="runtime source"):
        FallbackOutcome(
            name="inverse",
            status="fallback_used",
            reason="explicit test route",
            source=source_id,
        )


@pytest.mark.parametrize("source_id", ["usda-psd", "un-comtrade"])
def test_validation_report_fallback_mapping_rejects_reference_only_source_id(
    source_id: str,
) -> None:
    with pytest.raises(ValidationError, match="runtime source"):
        ValidationReport(
            fallbacks=(
                {
                    "name": "inverse",
                    "status": "fallback_used",
                    "reason": "explicit test route",
                    "source": source_id,
                },
            )
        )


def test_fallback_outcome_rejects_invalid_backend_and_report_mapping() -> None:
    with pytest.raises(InversionError, match="backend identity"):
        FallbackOutcome(
            name="inverse",
            status="fallback_used",
            reason="explicit test route",
            backend="unknown",
        )
    with pytest.raises(ValidationError, match="portable"):
        ValidationReport(
            fallbacks=(
                {
                    "name": "inverse",
                    "status": "fallback_used",
                    "reason": "file:private",
                },
            )
        )


def test_inverse_matrices_requires_explicit_recognized_backend() -> None:
    arrays = np.eye(1)
    with pytest.raises(InversionError, match="backend identity"):
        InverseMatrices(arrays, arrays)
    for identity in (None, "unknown", "", "custom", "relative/backend", "scheme:backend"):
        with pytest.raises(InversionError, match="backend identity"):
            InverseMatrices(arrays, arrays, backend=identity)
    assert InverseMatrices(arrays, arrays, backend="numpy").backend == "numpy"


@pytest.mark.parametrize(
    "identity",
    ("unknown", "", "custom", "relative/backend", "scheme:backend"),
)
def test_validation_report_requires_recognized_backend(identity: str) -> None:
    with pytest.raises(InversionError, match="backend identity"):
        ValidationReport(inversion_backend=identity)
    assert ValidationReport().inversion_backend is None


def test_collapse_to_parents_respects_country_runs() -> None:
    class Layout:
        # This test uses the public helper's sequence form to document the
        # one-country default and does not open a source file.
        pass

    values = np.arange(6.0).reshape(2, 3)
    collapsed = collapse_to_parents(values, (0, 0, 1), axis=1)
    np.testing.assert_array_equal(collapsed, np.array([[1.0, 2.0], [7.0, 5.0]]))


def test_collapse_to_parents_infers_country_count_for_two_step_matrix_collapse() -> None:
    expanded = np.arange(24 * 24.0).reshape(24, 24)
    parent_index = (0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3)
    collapsed = collapse_to_parents(
        collapse_to_parents(expanded, parent_index, axis=0),
        parent_index,
        axis=1,
    )
    assert collapsed.shape == (8, 8)
