"""Numerical validation for vegetable-oil expansion outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence
import re

import numpy as np

from .errors import SourceInputError, ValidationError
from .inversion import InverseMatrices, inverse_residuals, validate_backend_identity
from .layout import ExpansionLayout
from .schema import BaseMatrices
from .source_metadata import validate_runtime_source_id


_PORTABLE_TEXT_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def validate_portable_text(value: object, *, field: str) -> str:
    """Normalize a serializable identifier while rejecting local references."""

    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} must be a nonempty portable string")
    text = value.strip()
    if text in {".", ".."} or "/" in text or "\\" in text or _PORTABLE_TEXT_SCHEME.match(text):
        raise ValidationError(f"{field} must be a portable path-free identifier")
    return text


@dataclass(frozen=True)
class ValidationCheck:
    """One named numerical check retained in a validation report."""

    name: str
    passed: bool
    required: bool = True
    observed: Any = None
    expected: Any = None
    message: str = ""
    tolerance: float | None = None
    evidence: str = ""
    status: str | None = None

    def __post_init__(self) -> None:
        status = self.status
        if status is None:
            status = "passed" if self.passed else "failed"
        if status not in {"passed", "failed", "not_run"}:
            raise ValidationError(f"validation check {self.name!r} has an invalid status")
        if status == "not_run":
            if self.required:
                raise ValidationError(f"required validation check {self.name!r} cannot be not_run")
            if not self.message and not self.evidence:
                raise ValidationError(
                    f"optional validation check {self.name!r} needs a not_run reason or evidence"
                )
            object.__setattr__(self, "passed", False)
        else:
            expected_passed = status == "passed"
            if bool(self.passed) != expected_passed:
                object.__setattr__(self, "passed", expected_passed)
        object.__setattr__(self, "status", status)
        if self.tolerance is None:
            object.__setattr__(self, "tolerance", 0.0)
        elif not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValidationError(f"validation check {self.name!r} has an invalid tolerance")
        else:
            object.__setattr__(self, "tolerance", float(self.tolerance))
        if not self.evidence:
            object.__setattr__(self, "evidence", self.message or f"check status: {status}")

    @property
    def is_required(self) -> bool:
        return bool(self.required)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": bool(self.passed),
            "status": self.status,
            "required": bool(self.required),
            "observed": self.observed,
            "expected": self.expected,
            "message": self.message,
            "tolerance": self.tolerance,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class FallbackOutcome:
    """An explicit fallback or non-default route recorded by a transform."""

    name: str
    status: str
    reason: str
    backend: str | None = None
    source: str | None = None
    policy: str | None = None
    evidence: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("name", "status", "reason"):
            object.__setattr__(
                self,
                field_name,
                validate_portable_text(
                    getattr(self, field_name),
                    field=f"fallback {field_name}",
                ),
            )
        for field_name in ("source", "policy", "evidence"):
            value = getattr(self, field_name)
            if value is not None:
                normalized = validate_portable_text(
                    value,
                    field=f"fallback {field_name}",
                )
                if field_name == "source":
                    try:
                        normalized = validate_runtime_source_id(
                            normalized,
                            field="fallback source",
                        )
                    except SourceInputError as exc:
                        raise ValidationError(str(exc)) from exc
                object.__setattr__(
                    self,
                    field_name,
                    normalized,
                )
        if self.backend is not None:
            object.__setattr__(
                self,
                "backend",
                validate_backend_identity(self.backend),
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "reason": self.reason,
            "backend": self.backend,
            "source": self.source,
            "policy": self.policy,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class ValidationReport:
    """Serializable numerical validation and fallback outcomes.

    ``checks`` is a name-keyed mapping so callers can inspect a specific gate
    without depending on check order.  ``required_passed`` is intentionally a
    property: it always reflects the recorded checks and cannot become stale.
    """

    checks: Mapping[str, ValidationCheck] = field(default_factory=dict)
    fallbacks: tuple[FallbackOutcome, ...] = field(default_factory=tuple)
    errors: tuple[str, ...] = field(default_factory=tuple)
    metrics: Mapping[str, Any] = field(default_factory=dict)
    inversion_backend: str | None = None

    def __post_init__(self) -> None:
        normalized: dict[str, ValidationCheck] = {}
        for key, value in dict(self.checks).items():
            if not isinstance(value, ValidationCheck):
                raise TypeError("validation checks must be ValidationCheck instances")
            normalized[str(key)] = value
        object.__setattr__(self, "checks", normalized)
        normalized_fallbacks: list[FallbackOutcome] = []
        for value in self.fallbacks:
            if isinstance(value, FallbackOutcome):
                normalized_fallbacks.append(value)
            elif isinstance(value, Mapping):
                normalized_fallbacks.append(
                    FallbackOutcome(
                        name=value.get("name", "fallback"),
                        status=value.get("status", "recorded"),
                        reason=value.get("reason", ""),
                        backend=value.get("backend"),
                        source=value.get("source"),
                        policy=value.get("policy"),
                        evidence=value.get("evidence"),
                    )
                )
            else:
                raise ValidationError(
                    "fallback outcomes must be FallbackOutcome instances or mappings"
                )
        object.__setattr__(self, "fallbacks", tuple(normalized_fallbacks))
        object.__setattr__(self, "errors", tuple(str(error) for error in self.errors))
        object.__setattr__(self, "metrics", dict(self.metrics))
        if self.inversion_backend is not None:
            object.__setattr__(
                self,
                "inversion_backend",
                validate_backend_identity(self.inversion_backend),
            )

    @property
    def fallback_outcomes(self) -> tuple[FallbackOutcome, ...]:
        """Alias used by receipt writers and downstream callers."""

        return self.fallbacks

    @property
    def backend_identity(self) -> str | None:
        return self.inversion_backend

    @property
    def optional_checks(self) -> Mapping[str, ValidationCheck]:
        """Checks marked non-required, retained as explicit diagnostics."""

        return {
            name: check
            for name, check in self.checks.items()
            if not check.required
        }

    @property
    def required_failures(self) -> tuple[ValidationCheck, ...]:
        return tuple(
            check
            for check in self.checks.values()
            if check.required and not check.passed
        )

    @property
    def failures(self) -> tuple[ValidationCheck, ...]:
        return tuple(check for check in self.checks.values() if not check.passed)

    @property
    def required_passed(self) -> bool:
        return not self.errors and not self.required_failures

    @property
    def passed(self) -> bool:
        """Compatibility alias for callers that use a generic pass flag."""

        return self.required_passed

    def check(self, name: str) -> ValidationCheck:
        try:
            return self.checks[name]
        except KeyError as exc:
            raise KeyError(f"validation check is not recorded: {name}") from exc

    def assert_valid(self) -> "ValidationReport":
        if not self.required_passed:
            details = "; ".join(self.errors or tuple(c.name for c in self.required_failures))
            raise ValidationError(details or "required numerical validation failed")
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "required_passed": self.required_passed,
            "passed": self.passed,
            "checks": {name: check.to_dict() for name, check in self.checks.items()},
            "fallbacks": [item.to_dict() for item in self.fallbacks],
            "errors": list(self.errors),
            "metrics": dict(self.metrics),
            "inversion_backend": self.inversion_backend,
        }


_REQUIRED_GROUPS = ("Z", "Y", "F", "Q", "x")


def _as_matrix(matrices: BaseMatrices, name: str) -> np.ndarray:
    if not isinstance(matrices, BaseMatrices):
        raise TypeError("matrices must be a BaseMatrices instance")
    if name not in matrices.arrays:
        raise KeyError(f"matrices are missing {name}")
    array = np.asarray(matrices.arrays[name])
    if name == "x" and array.ndim == 1:
        array = array[:, None]
    return array


def _collapse_axis(
    values: np.ndarray,
    layout: ExpansionLayout,
    *,
    axis: int,
) -> np.ndarray:
    """Collapse one expanded sector axis to parent-sector positions."""

    array = np.asarray(values)
    if axis == 0:
        result = np.zeros((layout.old_dimension, *array.shape[1:]), dtype=array.dtype)
        for country in range(layout.country_count):
            for expanded_sector, parent_sector in enumerate(layout.parent_index):
                target = country * layout.parent_sector_count + parent_sector
                source = country * layout.expanded_sector_count + expanded_sector
                result[target] += array[source]
        return result
    if axis == 1:
        result = np.zeros((*array.shape[:1], layout.old_dimension, *array.shape[2:]), dtype=array.dtype)
        for country in range(layout.country_count):
            for expanded_sector, parent_sector in enumerate(layout.parent_index):
                target = country * layout.parent_sector_count + parent_sector
                source = country * layout.expanded_sector_count + expanded_sector
                result[:, target] += array[:, source]
        return result
    raise ValueError("axis must be 0 or 1")


def collapse_to_parents(
    values: np.ndarray,
    parent_index: Sequence[int] | ExpansionLayout,
    *,
    axis: int,
    country_count: int | None = None,
    parent_sector_count: int | None = None,
) -> np.ndarray:
    """Public helper for collapsing an expanded matrix axis.

    The preferred argument is an :class:`ExpansionLayout`.  For compatibility
    with small callers that pass only ``parent_index``, the optional country and
    parent-sector counts can be supplied; a one-country layout is inferred when
    omitted.
    """

    if isinstance(parent_index, ExpansionLayout):
        return _collapse_axis(np.asarray(values), parent_index, axis=axis)
    mapping = tuple(int(item) for item in parent_index)
    if not mapping:
        raise ValueError("parent_index must not be empty")
    if country_count is None:
        value_shape = np.asarray(values).shape
        expanded_axis_length = value_shape[axis]
        if expanded_axis_length % len(mapping) == 0:
            country_count = expanded_axis_length // len(mapping)
        elif len(value_shape) >= 2:
            # After collapsing one axis, the other sector-country axis still
            # carries the expanded country count.  This supports the common
            # two-step ``collapse rows; collapse columns`` idiom.
            other_axis = 1 - axis
            other_length = value_shape[other_axis]
            country_count = (
                other_length // len(mapping)
                if other_length % len(mapping) == 0
                else 1
            )
        else:
            country_count = 1
    if parent_sector_count is None:
        parent_sector_count = max(mapping) + 1
    expanded_sector_count = len(mapping)
    # This helper is intentionally permissive; the transform itself validates
    # the full ExpansionLayout contract before invoking it.
    layout = object.__new__(ExpansionLayout)
    object.__setattr__(layout, "country_count", int(country_count))
    object.__setattr__(layout, "parent_sector_count", int(parent_sector_count))
    object.__setattr__(layout, "expanded_sector_count", expanded_sector_count)
    object.__setattr__(layout, "parent_index", mapping)
    return _collapse_axis(np.asarray(values), layout, axis=axis)


def _check_conservation(
    source: np.ndarray,
    transformed: np.ndarray,
    layout: ExpansionLayout,
    *,
    name: str,
    tolerance: float,
) -> ValidationCheck:
    source_array = np.asarray(source)
    transformed_array = np.asarray(transformed)
    if name == "x":
        source_array = source_array.reshape((-1, 1))
        collapsed = _collapse_axis(transformed_array.reshape((-1, 1)), layout, axis=0)
    elif name in {"Z"}:
        collapsed = _collapse_axis(
            _collapse_axis(transformed_array, layout, axis=0), layout, axis=1
        )
    elif name == "Y":
        collapsed = _collapse_axis(transformed_array, layout, axis=0)
    elif name in {"F", "Q"}:
        collapsed = _collapse_axis(transformed_array, layout, axis=1)
    else:
        raise ValueError(name)
    if collapsed.shape != source_array.shape:
        return ValidationCheck(
            name=f"parent_collapse_{name}",
            passed=False,
            observed=str(collapsed.shape),
            expected=str(source_array.shape),
            message="collapsed shape differs from the parent array",
            tolerance=float(tolerance),
            evidence="expanded-to-parent shape comparison",
        )
    error = float(np.max(np.abs(collapsed - source_array))) if collapsed.size else 0.0
    return ValidationCheck(
        name=f"parent_collapse_{name}",
        passed=bool(error <= tolerance),
        observed=error,
        expected=float(tolerance),
        message="parent totals are conserved" if error <= tolerance else "parent totals differ",
        tolerance=float(tolerance),
        evidence="expanded-to-parent absolute residual comparison",
    )


def _check_serialized_inverse(
    serialized: object,
    supplied: object,
    *,
    name: str,
    tolerance: float,
) -> ValidationCheck:
    """Compare serialized output inverse values with the supplied inverse."""

    check_name = f"serialized_{name}_matches_inverse"
    try:
        actual = np.asarray(serialized)
        expected = np.asarray(supplied)
    except Exception as exc:
        return ValidationCheck(
            name=check_name,
            passed=False,
            message=f"{name} inverse arrays could not be read: {exc}",
            tolerance=float(tolerance),
            evidence="serialized inverse comparison",
        )
    if actual.ndim != 2 or expected.ndim != 2:
        return ValidationCheck(
            name=check_name,
            passed=False,
            observed=(str(actual.shape), str(expected.shape)),
            expected="two-dimensional inverse arrays",
            message=f"{name} inverse arrays must be two-dimensional",
            tolerance=float(tolerance),
            evidence="serialized inverse shape comparison",
        )
    if not np.issubdtype(actual.dtype, np.number) or not np.issubdtype(
        expected.dtype, np.number
    ):
        return ValidationCheck(
            name=check_name,
            passed=False,
            observed=(str(actual.dtype), str(expected.dtype)),
            expected="numeric inverse arrays",
            message=f"{name} inverse arrays must be numeric",
            tolerance=float(tolerance),
            evidence="serialized inverse dtype validation",
        )
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)):
        return ValidationCheck(
            name=check_name,
            passed=False,
            observed="non-finite inverse values",
            expected="finite inverse values",
            message=f"{name} inverse arrays must be finite",
            tolerance=float(tolerance),
            evidence="serialized inverse finite-value validation",
        )
    if actual.shape != expected.shape:
        return ValidationCheck(
            name=check_name,
            passed=False,
            observed=str(actual.shape),
            expected=str(expected.shape),
            message=f"serialized {name} shape differs from supplied inverse",
            tolerance=float(tolerance),
            evidence="serialized inverse shape comparison",
        )
    error = float(np.max(np.abs(actual - expected))) if actual.size else 0.0
    return ValidationCheck(
        name=check_name,
        passed=bool(error <= tolerance),
        observed=error,
        expected=float(tolerance),
        message=(
            f"serialized {name} matches supplied inverse"
            if error <= tolerance
            else f"serialized {name} differs from supplied inverse"
        ),
        tolerance=float(tolerance),
        evidence="serialized inverse absolute residual comparison",
    )


def validate_transform(
    source: BaseMatrices,
    transformed: BaseMatrices,
    layout: ExpansionLayout,
    *,
    inverse_matrices: InverseMatrices | None = None,
    tolerance: float = 1e-8,
    output_floor: float = 1e-3,
    fallback_outcomes: Sequence[FallbackOutcome] = (),
) -> ValidationReport:
    """Build a report for parent conservation and recomputed identities."""

    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    if not np.isfinite(output_floor) or output_floor <= 0:
        raise ValueError("output_floor must be finite and positive")
    checks: dict[str, ValidationCheck] = {}
    errors: list[str] = []

    required_names = ("Z", "Y", "x", "F", "Q", "A", "B", "S", "L", "G")
    for name in required_names:
        try:
            array = _as_matrix(transformed, name)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            checks[f"finite_{name}"] = ValidationCheck(
                name=f"finite_{name}",
                passed=False,
                message=str(exc),
                tolerance=float(tolerance),
                evidence="finite numeric array scan",
            )
            continue
        finite = bool(np.issubdtype(array.dtype, np.number) and np.all(np.isfinite(array)))
        checks[f"finite_{name}"] = ValidationCheck(
            name=f"finite_{name}",
            passed=finite,
            observed=str(array.dtype),
            expected="finite numeric array",
            message="finite" if finite else "non-finite or non-numeric output",
            tolerance=float(tolerance),
            evidence="finite numeric array scan",
        )

    for name in _REQUIRED_GROUPS:
        try:
            checks[f"parent_collapse_{name}"] = _check_conservation(
                _as_matrix(source, name),
                _as_matrix(transformed, name),
                layout,
                name=name,
                tolerance=float(tolerance),
            )
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            checks[f"parent_collapse_{name}"] = ValidationCheck(
                name=f"parent_collapse_{name}",
                passed=False,
                message=str(exc),
                tolerance=float(tolerance),
                evidence="expanded-to-parent conservation check",
            )

    # Recomputed coefficient/intensity identities are required and prevent a
    # transform from returning copied source A/B/S values.
    try:
        z = _as_matrix(transformed, "Z")
        x = _as_matrix(transformed, "x").reshape(-1)
        a = _as_matrix(transformed, "A")
        b = _as_matrix(transformed, "B")
        f = _as_matrix(transformed, "F")
        s = _as_matrix(transformed, "S")
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise ValidationError(f"malformed transformed matrix shape or group: {exc}") from exc
    if z.ndim != 2 or a.shape != z.shape or b.shape != z.shape:
        raise ValidationError("malformed transformed coefficient matrix shapes")
    if x.ndim != 1 or x.shape[0] != z.shape[0]:
        raise ValidationError("malformed transformed x shape")
    if f.ndim != 2 or s.shape != f.shape or f.shape[1] != z.shape[1]:
        raise ValidationError("malformed transformed stressor matrix shapes")
    for name, array in (("Z", z), ("A", a), ("B", b), ("F", f), ("S", s), ("x", x)):
        if not np.issubdtype(array.dtype, np.number):
            raise ValidationError(f"malformed transformed {name}: expected a numeric array")
    signs = np.where(x < 0.0, -1.0, 1.0)
    safe = np.where(np.abs(x) >= output_floor, x, signs * output_floor)
    expected_a = z / safe[None, :]
    expected_b = z / safe[:, None]
    expected_s = f / safe[None, :]
    for name, actual, expected in (
        ("A_identity", a, expected_a),
        ("B_identity", b, expected_b),
        ("S_identity", s, expected_s),
    ):
        error = float(np.max(np.abs(actual - expected))) if actual.size else 0.0
        checks[name] = ValidationCheck(
            name=name,
            passed=bool(error <= tolerance),
            observed=error,
            expected=float(tolerance),
            message="recomputed identity holds" if error <= tolerance else "identity mismatch",
            tolerance=float(tolerance),
            evidence="recomputed coefficient/intensity formula comparison",
        )

    if inverse_matrices is None:
        checks["inverse_provider"] = ValidationCheck(
            name="inverse_provider",
            passed=False,
            message="no caller-supplied inverse matrices were provided",
            tolerance=float(tolerance),
            evidence="inverse backend output was absent",
        )
        for name in ("L", "G"):
            checks[f"serialized_{name}_matches_inverse"] = ValidationCheck(
                name=f"serialized_{name}_matches_inverse",
                passed=False,
                message=(
                    f"no supplied inverse made serialized {name} agreement impossible"
                ),
                tolerance=float(tolerance),
                evidence="serialized inverse agreement was not available without a supplied inverse",
            )
    else:
        backend_valid = False
        try:
            backend = validate_backend_identity(inverse_matrices.backend)
            backend_valid = True
            checks["inverse_backend_identity"] = ValidationCheck(
                name="inverse_backend_identity",
                passed=True,
                observed=backend,
                expected="recognized portable backend identity",
                message="inverse backend identity is recognized",
                tolerance=float(tolerance),
                evidence="portable backend identity validation",
            )
        except Exception as exc:
            checks["inverse_backend_identity"] = ValidationCheck(
                name="inverse_backend_identity",
                passed=False,
                message=str(exc),
                tolerance=float(tolerance),
                evidence="portable backend identity validation",
            )
            checks["inverse_provider"] = ValidationCheck(
                name="inverse_provider",
                passed=False,
                message=str(exc),
                tolerance=float(tolerance),
                evidence="inverse shape/finiteness/residual validation",
            )

        try:
            serialized_l = _as_matrix(transformed, "L")
        except (KeyError, TypeError, ValueError, IndexError):
            serialized_l = None
        try:
            serialized_g = _as_matrix(transformed, "G")
        except (KeyError, TypeError, ValueError, IndexError):
            serialized_g = None
        checks["serialized_L_matches_inverse"] = _check_serialized_inverse(
            serialized_l,
            getattr(inverse_matrices, "leontief", None),
            name="L",
            tolerance=float(tolerance),
        )
        checks["serialized_G_matches_inverse"] = _check_serialized_inverse(
            serialized_g,
            getattr(inverse_matrices, "ghosh", None),
            name="G",
            tolerance=float(tolerance),
        )

        if backend_valid:
            try:
                residuals = inverse_residuals(inverse_matrices, a, b)
                for name, value in residuals.items():
                    checks[f"inverse_residual_{name}"] = ValidationCheck(
                        name=f"inverse_residual_{name}",
                        passed=bool(value <= tolerance),
                        observed=value,
                        expected=float(tolerance),
                        message="inverse identity holds" if value <= tolerance else "inverse residual too large",
                        tolerance=float(tolerance),
                        evidence="left/right identity residual calculation",
                    )
            except Exception as exc:
                checks["inverse_provider"] = ValidationCheck(
                    name="inverse_provider",
                    passed=False,
                    message=str(exc),
                    tolerance=float(tolerance),
                    evidence="inverse shape/finiteness/residual validation",
                )

    report_backend = None
    if inverse_matrices is not None:
        try:
            report_backend = validate_backend_identity(
                getattr(inverse_matrices, "backend", None)
            )
        except Exception:
            report_backend = None
    report = ValidationReport(
        checks=checks,
        fallbacks=tuple(fallback_outcomes),
        errors=tuple(errors),
        metrics={
            "max_parent_conservation_error": max(
                (
                    float(check.observed)
                    for name, check in checks.items()
                    if name.startswith("parent_collapse_") and isinstance(check.observed, (int, float))
                ),
                default=0.0,
            )
        },
        inversion_backend=report_backend,
    )
    return report


# Aliases make the intent discoverable without forcing downstream callers to
# depend on one spelling.
validate_transformed_matrices = validate_transform


__all__ = [
    "FallbackOutcome",
    "ValidationCheck",
    "ValidationReport",
    "collapse_to_parents",
    "validate_portable_text",
    "validate_transform",
    "validate_transformed_matrices",
]
