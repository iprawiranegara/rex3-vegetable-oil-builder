"""Validated parent/child axis layout for vegetable-oil expansion."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .errors import LayoutError


CHILD_COUNT = 5


def _integer(value: object, *, name: str, minimum: int | None = None) -> int:
    """Return an integer field or raise a public layout error."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise LayoutError(f"{name} must be an integer")
    result = int(value)
    if minimum is not None and result < minimum:
        raise LayoutError(f"{name} must be at least {minimum}")
    return result


@dataclass(frozen=True)
class ExpansionLayout:
    """Mapping from the parent REX3 sector axis to expanded child sectors.

    ``parent_index`` is indexed by expanded-sector position and contains the
    parent-sector index for that position.  Parent runs must be contiguous so
    that an expanded axis has one unambiguous span per parent.  The two child
    starts identify the first positions of the oilseed and vegetable-oil
    parent runs; their parent indices are intentionally derived from the
    mapping rather than hard-coded to a particular REX3 sector numbering.
    """

    country_count: int
    parent_sector_count: int
    expanded_sector_count: int
    parent_index: tuple[int, ...]
    oilseed_child_start: int
    vegetable_oil_child_start: int

    def __post_init__(self) -> None:
        country_count = _integer(
            self.country_count, name="country_count", minimum=1
        )
        parent_sector_count = _integer(
            self.parent_sector_count, name="parent_sector_count", minimum=1
        )
        expanded_sector_count = _integer(
            self.expanded_sector_count, name="expanded_sector_count", minimum=1
        )
        expected_expanded_count = parent_sector_count + 2 * (CHILD_COUNT - 1)
        if expanded_sector_count != expected_expanded_count:
            raise LayoutError(
                "expanded_sector_count must equal parent_sector_count plus two "
                f"four-child expansions ({expected_expanded_count})"
            )

        try:
            raw_parent_index = tuple(self.parent_index)
        except TypeError as exc:
            raise LayoutError("parent_index must be an iterable of integers") from exc
        if len(raw_parent_index) != expanded_sector_count:
            raise LayoutError(
                "parent_index length must equal expanded_sector_count"
            )
        parent_index: list[int] = []
        for position, value in enumerate(raw_parent_index):
            parent = _integer(value, name=f"parent_index[{position}]", minimum=0)
            if parent >= parent_sector_count:
                raise LayoutError(
                    f"parent_index[{position}] {parent} is outside parent sector axis"
                )
            parent_index.append(parent)

        expected_parents = set(range(parent_sector_count))
        actual_parents = set(parent_index)
        missing = expected_parents - actual_parents
        if missing:
            missing_text = ", ".join(str(value) for value in sorted(missing))
            raise LayoutError(f"parent_index is missing parent mapping(s): {missing_text}")

        run_sequence = [parent_index[0]]
        for previous, current in zip(parent_index, parent_index[1:]):
            if current != previous:
                run_sequence.append(current)
        if tuple(run_sequence) != tuple(range(parent_sector_count)):
            raise LayoutError(
                "parent_index runs must preserve parent-sector order without omission"
            )

        # A parent may have several children, but those child positions must
        # form one contiguous span.  Otherwise a row/column expansion would
        # have duplicate, ambiguous spans for the same parent.
        for parent in range(parent_sector_count):
            positions = [
                position for position, mapped_parent in enumerate(parent_index)
                if mapped_parent == parent
            ]
            if positions != list(range(positions[0], positions[-1] + 1)):
                raise LayoutError(
                    f"parent {parent} has duplicate or non-contiguous mappings"
                )

        oilseed_start = _integer(
            self.oilseed_child_start, name="oilseed_child_start", minimum=0
        )
        vegetable_oil_start = _integer(
            self.vegetable_oil_child_start,
            name="vegetable_oil_child_start",
            minimum=0,
        )
        for field, start in (
            ("oilseed_child_start", oilseed_start),
            ("vegetable_oil_child_start", vegetable_oil_start),
        ):
            if start + CHILD_COUNT > expanded_sector_count:
                raise LayoutError(
                    f"{field} must define five positions within expanded sector axis"
                )

        oilseed_parent = parent_index[oilseed_start]
        vegetable_oil_parent = parent_index[vegetable_oil_start]
        if oilseed_parent == vegetable_oil_parent:
            raise LayoutError(
                "oilseed and vegetable-oil child spans must map to distinct parents"
            )
        for field, start, parent in (
            ("oilseed_child_start", oilseed_start, oilseed_parent),
            ("vegetable_oil_child_start", vegetable_oil_start, vegetable_oil_parent),
        ):
            first_position = parent_index.index(parent)
            if start != first_position:
                raise LayoutError(
                    f"{field} must identify the first child of parent {parent}"
                )

        oilseed_indices = tuple(
            position for position, mapped_parent in enumerate(parent_index)
            if mapped_parent == oilseed_parent
        )
        vegetable_oil_indices = tuple(
            position for position, mapped_parent in enumerate(parent_index)
            if mapped_parent == vegetable_oil_parent
        )
        expected_oilseed = tuple(
            range(oilseed_start, oilseed_start + CHILD_COUNT)
        )
        expected_vegetable_oil = tuple(
            range(vegetable_oil_start, vegetable_oil_start + CHILD_COUNT)
        )
        if oilseed_indices != expected_oilseed:
            raise LayoutError(
                "oilseed_child_start must identify exactly five contiguous children"
            )
        if vegetable_oil_indices != expected_vegetable_oil:
            raise LayoutError(
                "vegetable_oil_child_start must identify exactly five contiguous children"
            )
        if set(expected_oilseed).intersection(expected_vegetable_oil):
            raise LayoutError("oilseed and vegetable-oil child spans must not overlap")

        target_parents = {oilseed_parent, vegetable_oil_parent}
        for parent in range(parent_sector_count):
            positions = tuple(
                position for position, mapped_parent in enumerate(parent_index)
                if mapped_parent == parent
            )
            expected_count = CHILD_COUNT if parent in target_parents else 1
            if len(positions) != expected_count:
                raise LayoutError(
                    f"parent {parent} has an invalid child span: expected "
                    f"{expected_count}, got {len(positions)}"
                )

        object.__setattr__(self, "country_count", country_count)
        object.__setattr__(self, "parent_sector_count", parent_sector_count)
        object.__setattr__(self, "expanded_sector_count", expanded_sector_count)
        object.__setattr__(self, "parent_index", tuple(parent_index))
        object.__setattr__(self, "oilseed_child_start", oilseed_start)
        object.__setattr__(self, "vegetable_oil_child_start", vegetable_oil_start)

    @property
    def old_dimension(self) -> int:
        """Number of country-sector rows/columns in the parent database."""

        return self.country_count * self.parent_sector_count

    @property
    def new_dimension(self) -> int:
        """Number of country-sector rows/columns in the expanded database."""

        return self.country_count * self.expanded_sector_count

    def child_indices(self, parent_sector: int) -> tuple[int, ...]:
        """Return expanded-sector positions belonging to ``parent_sector``."""

        parent = _integer(parent_sector, name="parent_sector", minimum=0)
        if parent >= self.parent_sector_count:
            raise LayoutError(
                f"parent_sector {parent} is outside parent sector axis"
            )
        return tuple(
            position
            for position, mapped_parent in enumerate(self.parent_index)
            if mapped_parent == parent
        )
