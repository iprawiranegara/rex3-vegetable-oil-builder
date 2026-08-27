"""Explicit inverse providers for the vegetable-oil transform.

The public transform deliberately receives an inverse provider from its caller.
This keeps the numerical backend visible in a rebuild receipt and prevents a
silent CPU/GPU choice (or an unrecorded fallback) from changing the result.
Only NumPy is required.  CuPy is imported lazily by the optional managed-memory
provider so that importing this package never makes CuPy a package dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
import re

import numpy as np

from .errors import InversionError


# These identities are part of the portable rebuild contract.  A caller can
# attach fallback metadata to a NumPy identity; it must not invent a backend
# name or serialize a machine path in its place.
PUBLIC_INVERSE_BACKENDS = frozenset({"numpy", "cupy-managed", "hdf5-schur-cupy"})
_URI_PREFIX = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


@dataclass(frozen=True)
class InverseMatrices:
    """Leontief and Ghosh inverse matrices returned by a selected backend.

    ``backend`` and ``fallback`` are metadata only.  They make explicit
    backend/fallback outcomes available to the transform validation report
    while retaining the two-array interface requested by the public contract.
    """

    leontief: np.ndarray
    ghosh: np.ndarray
    # ``None`` keeps the call signature backwards-readable while construction
    # still fails closed below; caller-created inverse arrays must state the
    # backend that actually produced them.
    backend: str | None = None
    fallback: Mapping[str, Any] | str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "leontief", np.asarray(self.leontief))
        object.__setattr__(self, "ghosh", np.asarray(self.ghosh))
        object.__setattr__(self, "backend", validate_backend_identity(self.backend))


def validate_backend_identity(identity: object) -> str:
    """Return a portable, recognized inverse-backend identity."""

    if not isinstance(identity, str) or not identity.strip():
        raise InversionError("inverse backend identity must be a nonempty string")
    value = identity.strip()
    if value not in PUBLIC_INVERSE_BACKENDS:
        raise InversionError(
            "inverse backend identity is not recognized; expected one of "
            + ", ".join(sorted(PUBLIC_INVERSE_BACKENDS))
        )
    if "/" in value or "\\" in value or _URI_PREFIX.match(value):
        raise InversionError("inverse backend identity must be portable and path-free")
    return value


def _coerce_square(values: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise InversionError(f"{name} must be a square two-dimensional array")
    if not np.issubdtype(array.dtype, np.number):
        raise InversionError(f"{name} must have a numeric dtype")
    if not np.all(np.isfinite(array)):
        raise InversionError(f"{name} must contain only finite values")
    return np.asarray(array, dtype=float)


def numpy_inverse_provider(
    A: np.ndarray,
    B: np.ndarray,
    *,
    backend: str = "numpy",
) -> InverseMatrices:
    """Compute ``(I-A)`` and ``(I-B)`` inverses using NumPy.

    The keyword-only ``backend`` is useful for an explicitly labelled caller
    wrapper, but the standard public provider reports ``"numpy"``.
    Singular systems fail visibly as :class:`InversionError`.
    """

    a = _coerce_square(A, name="A")
    b = _coerce_square(B, name="B")
    if a.shape != b.shape:
        raise InversionError(
            f"A and B must have identical shapes, got {a.shape} and {b.shape}"
        )
    identity = np.eye(a.shape[0], dtype=float)
    try:
        leontief = np.linalg.inv(identity - a)
        ghosh = np.linalg.inv(identity - b)
    except np.linalg.LinAlgError as exc:
        raise InversionError("selected NumPy inverse backend encountered a singular matrix") from exc
    return InverseMatrices(leontief, ghosh, backend=str(backend))


def managed_cupy_inverse_provider(
    A: np.ndarray,
    B: np.ndarray,
) -> InverseMatrices:
    """Compute inverses with CuPy and CUDA managed memory when available.

    CuPy remains an optional dependency.  If it is unavailable, this function
    raises a clear error; it never silently falls back to NumPy.
    """

    try:
        import cupy as cp  # type: ignore[import-not-found]
    except ImportError as exc:
        raise InversionError(
            "CuPy inverse backend was selected but CuPy is not installed; "
            "choose numpy_inverse_provider explicitly or install the optional GPU dependency"
        ) from exc

    a = _coerce_square(A, name="A")
    b = _coerce_square(B, name="B")
    if a.shape != b.shape:
        raise InversionError(
            f"A and B must have identical shapes, got {a.shape} and {b.shape}"
        )

    managed_pool = None
    previous_allocator = None
    identity = gpu_a = gpu_b = None
    leontief = ghosh = None
    try:
        # CUDA managed memory allows CuPy to spill to host memory for larger
        # matrices while keeping the backend explicit.
        previous_allocator = cp.cuda.get_allocator()
        managed_pool = cp.cuda.MemoryPool(cp.cuda.malloc_managed)
        cp.cuda.set_allocator(managed_pool.malloc)
        identity = cp.eye(a.shape[0], dtype=cp.float64)
        gpu_a = cp.asarray(a)
        gpu_b = cp.asarray(b)
        leontief = cp.asnumpy(cp.linalg.inv(identity - gpu_a))
        ghosh = cp.asnumpy(cp.linalg.inv(identity - gpu_b))
        cp.cuda.Stream.null.synchronize()
    except Exception as exc:  # CuPy exposes backend-specific exception types.
        raise InversionError(
            "managed-memory CuPy inverse backend failed; no implicit NumPy fallback was used"
        ) from exc
    finally:
        # Drop every GPU reference and synchronize before changing allocator
        # state.  Restore the caller's allocator before releasing the managed
        # pool so cleanup cannot route a later allocation through stale state.
        try:
            if managed_pool is not None:
                del gpu_a, gpu_b, identity
                cp.cuda.Stream.null.synchronize()
        except Exception:
            # Cleanup should not mask an already captured backend error.
            pass
        finally:
            if previous_allocator is not None:
                try:
                    cp.cuda.set_allocator(previous_allocator)
                except Exception:
                    pass
            if managed_pool is not None:
                try:
                    managed_pool.free_all_blocks()
                except Exception:
                    pass
    validate_backend_identity("cupy-managed")
    return InverseMatrices(leontief, ghosh, backend="cupy-managed")


# Friendly aliases used by callers that prefer the backend name in the symbol.
cupy_inverse_provider = managed_cupy_inverse_provider
managed_memory_cupy_inverse_provider = managed_cupy_inverse_provider


def inverse_residuals(
    inverses: InverseMatrices,
    A: np.ndarray,
    B: np.ndarray,
) -> dict[str, float]:
    """Return left/right identity residuals for both supplied inverses."""

    a = _coerce_square(A, name="A")
    b = _coerce_square(B, name="B")
    if a.shape != b.shape:
        raise InversionError(
            f"A and B must have identical shapes, got {a.shape} and {b.shape}"
        )
    if not isinstance(inverses, InverseMatrices):
        raise InversionError("inverse provider must return an InverseMatrices instance")
    L = _coerce_square(inverses.leontief, name="leontief inverse")
    G = _coerce_square(inverses.ghosh, name="ghosh inverse")
    if L.shape != a.shape or G.shape != a.shape:
        raise InversionError(
            "inverse matrices must have the same square shape as A and B "
            f"(expected {a.shape}, got {L.shape} and {G.shape})"
        )
    i_minus_a = np.eye(a.shape[0], dtype=float) - a
    i_minus_b = np.eye(b.shape[0], dtype=float) - b
    return {
        "leontief_left": float(np.max(np.abs(i_minus_a @ L - np.eye(a.shape[0])))),
        "leontief_right": float(np.max(np.abs(L @ i_minus_a - np.eye(a.shape[0])))),
        "ghosh_left": float(np.max(np.abs(i_minus_b @ G - np.eye(a.shape[0])))),
        "ghosh_right": float(np.max(np.abs(G @ i_minus_b - np.eye(a.shape[0])))),
    }


def validate_inverse_matrices(
    inverses: InverseMatrices,
    A: np.ndarray,
    B: np.ndarray,
    *,
    tolerance: float = 1e-8,
) -> dict[str, float]:
    """Validate inverse shape, finiteness, and identity residuals.

    Returns the four residuals on success and raises :class:`InversionError`
    on any required failure.  The transform records the returned residuals in
    its :class:`~rex3_vegetable_oil_builder.validation.ValidationReport`.
    """

    if not np.isfinite(tolerance) or tolerance < 0:
        raise InversionError("inverse residual tolerance must be finite and non-negative")
    validate_backend_identity(inverses.backend)
    residuals = inverse_residuals(inverses, A, B)
    maximum = max(residuals.values(), default=0.0)
    if maximum > float(tolerance):
        raise InversionError(
            "inverse residual exceeds tolerance "
            f"({maximum:g} > {float(tolerance):g})"
        )
    return residuals


__all__ = [
    "InverseMatrices",
    "PUBLIC_INVERSE_BACKENDS",
    "cupy_inverse_provider",
    "inverse_residuals",
    "managed_cupy_inverse_provider",
    "managed_memory_cupy_inverse_provider",
    "numpy_inverse_provider",
    "validate_inverse_matrices",
    "validate_backend_identity",
]
