"""Exceptions raised by the portable builder package."""


class BuilderError(Exception):
    """Base class for expected builder failures."""


class SourceInputError(BuilderError):
    """A declared source is missing, malformed, or has the wrong identity."""


class RawInputError(BuilderError):
    """A raw REX3 variable cannot be adapted under its declaration."""


class SchemaError(BuilderError):
    """An input array, axis, or serialized schema violates the contract."""


class BaseH5Error(BuilderError):
    """The base-H5 writer cannot produce a contract-compliant file."""


class LayoutError(BuilderError):
    """An expansion layout does not satisfy the public contract."""


class AllocationError(BuilderError):
    """Vegetable-oil allocation weights violate the public contract."""


class TransformError(BuilderError):
    """The vegetable-oil transform cannot construct a valid output."""


class InversionError(TransformError):
    """A selected inverse backend is absent or returned invalid matrices."""


class ValidationError(TransformError):
    """A required numerical transform check failed."""


class OutputValidationError(BaseH5Error):
    """A generated base-H5 output violates the public read contract."""
