"""Independent block-wise validation for disk-backed rebuild outputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .base_h5 import inspect_base_h5
from .errors import OutputValidationError, ValidationError
from .inversion import validate_backend_identity
from .layout import ExpansionLayout
from .matrix_store import iter_row_slices
from .streamed_inverse import sample_hdf5_inverse_residuals
from .transform import _expanded_axis, _safe_output_denominator
from .validation import ValidationCheck, ValidationReport


@dataclass(frozen=True)
class StreamedValidationOptions:
    """Bounded validation settings; the base path is optional at CLI time."""

    rows_per_block: int = 256
    inverse_residual_sample_count: int = 16
    tolerance: float = 1e-7
    output_floor: float = 1e-3
    base_path: Path | None = None
    layout: ExpansionLayout | None = None
    conservation_pair_sample_count: int = 16
    release_dir: Path | None = None

    def __post_init__(self) -> None:
        for field in (
            "rows_per_block",
            "inverse_residual_sample_count",
            "conservation_pair_sample_count",
        ):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
                raise ValidationError(f"{field} must be a positive integer")
            object.__setattr__(self, field, int(value))
        if not np.isfinite(self.tolerance) or float(self.tolerance) < 0.0:
            raise ValidationError("tolerance must be a finite non-negative number")
        if not np.isfinite(self.output_floor) or float(self.output_floor) <= 0.0:
            raise ValidationError("output_floor must be a finite positive number")
        if (self.base_path is None) != (self.layout is None):
            raise ValidationError("base_path and layout must be provided together for conservation validation")
        if self.base_path is not None:
            object.__setattr__(self, "base_path", Path(self.base_path))
        if self.layout is not None and not isinstance(self.layout, ExpansionLayout):
            raise ValidationError("layout must be an ExpansionLayout instance")
        if self.release_dir is not None:
            object.__setattr__(self, "release_dir", Path(self.release_dir))


def _sample_indices(dimension: int, requested: int) -> tuple[int, ...]:
    count = min(dimension, requested)
    if count == 1:
        return (0,)
    return tuple(sorted({int(round(index * (dimension - 1) / (count - 1))) for index in range(count)}))


def _check(
    name: str,
    passed: bool,
    *,
    observed: Any = None,
    expected: Any = None,
    message: str,
    tolerance: float,
    required: bool = True,
    evidence: str,
    status: str | None = None,
) -> ValidationCheck:
    return ValidationCheck(
        name=name,
        passed=passed,
        observed=observed,
        expected=expected,
        message=message,
        tolerance=tolerance,
        required=required,
        evidence=evidence,
        status=status,
    )


def _formula_errors(
    handle: h5py.File,
    *,
    rows_per_block: int,
    output_floor: float,
) -> tuple[float, float, float, float]:
    data = handle["mrio_data"]
    z = data["Z/values"]
    y = data["Y/values"]
    x = data["x/values"]
    a = data["A/values"]
    b = data["B/values"]
    f = data["F/values"]
    s = data["S/values"]
    x_values = np.asarray(x[:, 0], dtype=np.float64)
    denominator = _safe_output_denominator(x_values, output_floor)
    x_error = a_error = b_error = 0.0
    for row_slice in iter_row_slices(z.shape[0], rows_per_block):
        z_rows = np.asarray(z[row_slice, :], dtype=np.float64)
        expected_x = z_rows.sum(axis=1) + np.asarray(y[row_slice, :], dtype=np.float64).sum(axis=1)
        x_error = max(x_error, float(np.max(np.abs(x_values[row_slice] - expected_x))))
        a_error = max(
            a_error,
            float(
                np.max(
                    np.abs(
                        np.asarray(a[row_slice, :], dtype=np.float64)
                        - z_rows / denominator.reshape(1, -1)
                    )
                )
            ),
        )
        b_error = max(
            b_error,
            float(
                np.max(
                    np.abs(
                        np.asarray(b[row_slice, :], dtype=np.float64)
                        - z_rows / denominator[row_slice].reshape(-1, 1)
                    )
                )
            ),
        )
    s_error = 0.0
    for row_slice in iter_row_slices(f.shape[0], rows_per_block):
        s_error = max(
            s_error,
            float(
                np.max(
                    np.abs(
                        np.asarray(s[row_slice, :], dtype=np.float64)
                        - np.asarray(f[row_slice, :], dtype=np.float64)
                        / denominator.reshape(1, -1)
                    )
                )
            ),
        )
    return x_error, a_error, b_error, s_error


def _collapse_z_block(values: np.ndarray, layout: ExpansionLayout) -> np.ndarray:
    collapsed = np.zeros(
        (layout.parent_sector_count, layout.parent_sector_count), dtype=np.float64
    )
    for row_parent in range(layout.parent_sector_count):
        rows = list(layout.child_indices(row_parent))
        for column_parent in range(layout.parent_sector_count):
            columns = list(layout.child_indices(column_parent))
            collapsed[row_parent, column_parent] = values[np.ix_(rows, columns)].sum()
    return collapsed


def _conservation_error(
    base_path: Path,
    output_path: Path,
    layout: ExpansionLayout,
    *,
    sample_count: int,
) -> float:
    base = inspect_base_h5(base_path)
    output = inspect_base_h5(output_path)
    if len(base.axes["sector_country"].labels) != layout.old_dimension:
        raise OutputValidationError("base HDF5 does not match supplied layout")
    if len(output.axes["sector_country"].labels) != layout.new_dimension:
        raise OutputValidationError("output HDF5 does not match supplied layout")
    if output.axes["sector_country"].labels != _expanded_axis(
        base.axes["sector_country"], layout
    ).labels:
        raise OutputValidationError("output sector-country axis does not match the supplied layout")
    countries = _sample_indices(layout.country_count, max(1, int(np.sqrt(sample_count))))
    maximum = 0.0
    parent_count = layout.parent_sector_count
    expanded_count = layout.expanded_sector_count
    with h5py.File(base_path, "r") as base_handle, h5py.File(output_path, "r") as output_handle:
        base_data = base_handle["mrio_data"]
        output_data = output_handle["mrio_data"]
        for exporter in countries:
            base_rows = slice(exporter * parent_count, (exporter + 1) * parent_count)
            output_rows = slice(exporter * expanded_count, (exporter + 1) * expanded_count)
            for importer in countries:
                base_columns = slice(importer * parent_count, (importer + 1) * parent_count)
                output_columns = slice(importer * expanded_count, (importer + 1) * expanded_count)
                collapsed = _collapse_z_block(
                    np.asarray(output_data["Z/values"][output_rows, output_columns], dtype=np.float64),
                    layout,
                )
                maximum = max(
                    maximum,
                    float(
                        np.max(
                            np.abs(
                                collapsed
                                - np.asarray(
                                    base_data["Z/values"][base_rows, base_columns],
                                    dtype=np.float64,
                                )
                            )
                        )
                    ),
                )
            for name in ("Y", "F", "Q", "x"):
                if name == "Y":
                    source = np.asarray(base_data["Y/values"][base_rows, :], dtype=np.float64)
                    expanded = np.asarray(output_data["Y/values"][output_rows, :], dtype=np.float64)
                    collapsed = np.zeros_like(source)
                    for parent in range(parent_count):
                        collapsed[parent, :] = expanded[list(layout.child_indices(parent)), :].sum(axis=0)
                elif name in {"F", "Q"}:
                    source = np.asarray(base_data[f"{name}/values"][:, base_rows], dtype=np.float64)
                    expanded = np.asarray(output_data[f"{name}/values"][:, output_rows], dtype=np.float64)
                    collapsed = np.zeros_like(source)
                    for parent in range(parent_count):
                        collapsed[:, parent] = expanded[:, list(layout.child_indices(parent))].sum(axis=1)
                else:
                    source = np.asarray(base_data["x/values"][base_rows, :], dtype=np.float64)
                    expanded = np.asarray(output_data["x/values"][output_rows, :], dtype=np.float64)
                    collapsed = np.zeros_like(source)
                    for parent in range(parent_count):
                        collapsed[parent, 0] = expanded[list(layout.child_indices(parent)), 0].sum()
                maximum = max(maximum, float(np.max(np.abs(collapsed - source))))
    return maximum


def _receipt_check(
    path: Path,
    receipt: object,
    *,
    release_dir: Path | None,
) -> ValidationCheck:
    try:
        from .receipt import validate_rebuild_receipt

        result = validate_rebuild_receipt(  # type: ignore[arg-type]
            path,
            receipt,
            release_dir=release_dir,
        )
        return _check(
            "receipt_binding",
            bool(result.accepted),
            observed=len(result.errors),
            expected=0,
            message="rebuild receipt matches the selected HDF5" if result.accepted else "rebuild receipt does not match the selected HDF5",
            tolerance=0.0,
            evidence="independent receipt and HDF5 identity validation",
        )
    except Exception:
        return _check(
            "receipt_binding",
            False,
            observed="rejected",
            expected="accepted",
            message="rebuild receipt could not be independently validated",
            tolerance=0.0,
            evidence="independent receipt and HDF5 identity validation",
        )


def validate_streamed_build(
    path: str | Path,
    receipt: object | None = None,
    *,
    options: StreamedValidationOptions | None = None,
) -> ValidationReport:
    """Validate one output through HDF5 blocks without materializing matrices."""

    selected_options = options if options is not None else StreamedValidationOptions()
    if not isinstance(selected_options, StreamedValidationOptions):
        raise ValidationError("streamed validation options are invalid")
    output_path = Path(path)
    checks: dict[str, ValidationCheck] = {}
    errors: list[str] = []
    try:
        inspection = inspect_base_h5(
            output_path,
            rows_per_block=selected_options.rows_per_block,
        )
    except Exception:
        checks["hdf5_contract"] = _check(
            "hdf5_contract",
            False,
            observed="rejected",
            expected="valid HDF5 groups, axes, finite values, and checksums",
            message="HDF5 contract inspection failed",
            tolerance=selected_options.tolerance,
            evidence="block-wise HDF5 schema and checksum inspection",
        )
        errors.append("HDF5 contract inspection failed")
        return ValidationReport(checks=checks, errors=tuple(errors), inversion_backend=None)
    checks["hdf5_contract"] = _check(
        "hdf5_contract",
        True,
        observed=len(inspection.shapes),
        expected=len(inspection.shapes),
        message="HDF5 contract inspection passed",
        tolerance=selected_options.tolerance,
        evidence="block-wise HDF5 schema and checksum inspection",
    )
    try:
        with h5py.File(output_path, "r") as handle:
            backend = handle.attrs.get("backend_identity")
            if isinstance(backend, bytes):
                backend = backend.decode("utf-8")
            backend = validate_backend_identity(backend)
            checks["inverse_backend_identity"] = _check(
                "inverse_backend_identity",
                backend == "hdf5-schur-cupy",
                observed=backend,
                expected="hdf5-schur-cupy",
                message="disk-backed inverse backend is recorded" if backend == "hdf5-schur-cupy" else "output did not record the disk-backed inverse backend",
                tolerance=0.0,
                evidence="HDF5 backend identity attribute",
            )
            x_error, a_error, b_error, s_error = _formula_errors(
                handle,
                rows_per_block=selected_options.rows_per_block,
                output_floor=float(selected_options.output_floor),
            )
            for name, error in (
                ("x_identity", x_error),
                ("A_identity", a_error),
                ("B_identity", b_error),
                ("S_identity", s_error),
            ):
                checks[name] = _check(
                    name,
                    error <= selected_options.tolerance,
                    observed=error,
                    expected=float(selected_options.tolerance),
                    message="recomputed identity holds" if error <= selected_options.tolerance else "recomputed identity differs",
                    tolerance=float(selected_options.tolerance),
                    evidence="block-wise recomputation from serialized HDF5 values",
                )
            samples = _sample_indices(
                int(handle["mrio_data/Z/values"].shape[0]),
                selected_options.inverse_residual_sample_count,
            )
            residuals = {
                "L": sample_hdf5_inverse_residuals(
                    handle["mrio_data/A/values"], handle["mrio_data/L/values"], samples
                ),
                "G": sample_hdf5_inverse_residuals(
                    handle["mrio_data/B/values"], handle["mrio_data/G/values"], samples
                ),
            }
            maximum_residual = max(value for item in residuals.values() for value in item.values())
            checks["inverse_residual_samples"] = _check(
                "inverse_residual_samples",
                maximum_residual <= selected_options.tolerance,
                observed=maximum_residual,
                expected=float(selected_options.tolerance),
                message="sampled inverse residuals passed" if maximum_residual <= selected_options.tolerance else "sampled inverse residuals exceed tolerance",
                tolerance=float(selected_options.tolerance),
                evidence="deterministic left and right inverse residual samples",
            )
    except Exception:
        checks["numerical_contract"] = _check(
            "numerical_contract",
            False,
            observed="rejected",
            expected="valid formulas and inverse samples",
            message="block-wise numerical validation failed",
            tolerance=float(selected_options.tolerance),
            evidence="independent formula and inverse-residual validation",
        )
        errors.append("block-wise numerical validation failed")
        backend = None
    else:
        if selected_options.base_path is None:
            checks["parent_collapse_samples"] = _check(
                "parent_collapse_samples",
                False,
                observed="not run",
                expected="base HDF5 supplied for sampled conservation checks",
                message="no base HDF5 was supplied for parent-conservation samples",
                tolerance=float(selected_options.tolerance),
                required=False,
                evidence="optional base-to-output conservation validation",
                status="not_run",
            )
        else:
            try:
                error = _conservation_error(
                    selected_options.base_path,
                    output_path,
                    selected_options.layout,  # type: ignore[arg-type]
                    sample_count=selected_options.conservation_pair_sample_count,
                )
                checks["parent_collapse_samples"] = _check(
                    "parent_collapse_samples",
                    error <= selected_options.tolerance,
                    observed=error,
                    expected=float(selected_options.tolerance),
                    message="sampled parent totals are conserved" if error <= selected_options.tolerance else "sampled parent totals differ",
                    tolerance=float(selected_options.tolerance),
                    evidence="deterministic base-to-expanded country-block collapse samples",
                )
            except Exception:
                checks["parent_collapse_samples"] = _check(
                    "parent_collapse_samples",
                    False,
                    observed="rejected",
                    expected="valid sampled parent-conservation evidence",
                    message="sampled parent-conservation validation failed",
                    tolerance=float(selected_options.tolerance),
                    evidence="deterministic base-to-expanded country-block collapse samples",
                )
    if receipt is None:
        checks["receipt_binding"] = _check(
            "receipt_binding",
            False,
            observed="not run",
            expected="receipt supplied",
            message="no rebuild receipt was supplied",
            tolerance=0.0,
            required=False,
            evidence="optional independent receipt binding validation",
            status="not_run",
        )
    else:
        checks["receipt_binding"] = _receipt_check(
            output_path,
            receipt,
            release_dir=selected_options.release_dir,
        )
    metrics = {
        name: check.observed
        for name, check in checks.items()
        if name in {"x_identity", "A_identity", "B_identity", "S_identity", "inverse_residual_samples"}
    }
    return ValidationReport(
        checks=checks,
        errors=tuple(errors),
        metrics=metrics,
        inversion_backend=backend if isinstance(backend, str) else None,
    )


__all__ = [
    "StreamedValidationOptions",
    "validate_streamed_build",
]
