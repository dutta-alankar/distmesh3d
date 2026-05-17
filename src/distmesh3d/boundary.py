"""Physical boundary conditions for the *global* array edges.

Each of the three axes has a low side and a high side.  Two conditions are
supported:

* ``PERIODIC`` -- the global array wraps around.  This is implemented for
  free by the MPI Cartesian communicator: if the axis is marked periodic
  when the communicator is created, ``MPI_Cart_shift`` returns a real
  neighbour rank at the wrap-around edge, so the ordinary ghost exchange
  already does the right thing.

* ``ZERO_GRADIENT`` -- a.k.a. Neumann / outflow.  There is no neighbour past
  the global edge, so the ghost cells are filled by copying the nearest
  interior plane (zero normal derivative).

The default for every side of every axis is ``PERIODIC``.
"""

from __future__ import annotations

import enum


class BoundaryCondition(enum.Enum):
    """Kind of physical boundary applied at a global edge."""

    PERIODIC = "periodic"
    ZERO_GRADIENT = "zero-gradient"


# A boundary is periodic *as a whole axis*: MPI's Cartesian topology takes a
# single per-axis ``periods`` flag, so periodicity cannot differ between the
# low and high side of the same axis.  Zero-gradient, by contrast, is applied
# independently per side after the exchange.
class AxisBoundary:
    """Boundary condition for a single axis (applies to both its ends)."""

    def __init__(
        self, condition: BoundaryCondition = BoundaryCondition.PERIODIC
    ):
        self.condition = condition

    @property
    def is_periodic(self) -> bool:
        return self.condition is BoundaryCondition.PERIODIC

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"AxisBoundary({self.condition.value!r})"


class BoundarySpec:
    """Boundary conditions for all three axes of a 3D global array.

    Parameters
    ----------
    x, y, z:
        Either a :class:`BoundaryCondition` or an :class:`AxisBoundary`.
        Any axis left as ``None`` defaults to ``PERIODIC`` (the library
        default requested for this project).
    """

    def __init__(self, x=None, y=None, z=None):
        self._axes = tuple(self._coerce(v) for v in (x, y, z))

    @staticmethod
    def _coerce(value) -> AxisBoundary:
        if value is None:
            return AxisBoundary(BoundaryCondition.PERIODIC)
        if isinstance(value, AxisBoundary):
            return value
        if isinstance(value, BoundaryCondition):
            return AxisBoundary(value)
        raise TypeError(
            "boundary must be None, BoundaryCondition or AxisBoundary, "
            f"got {type(value)!r}"
        )

    def axis(self, i: int) -> AxisBoundary:
        """Return the :class:`AxisBoundary` for axis ``i`` (0=x, 1=y, 2=z)."""
        return self._axes[i]

    def periods_tuple(self) -> tuple[bool, bool, bool]:
        """Per-axis periodicity flags to hand to ``Create_cart``.

        Periodic axes are wrapped by the communicator itself; non-periodic
        axes get their ghosts filled explicitly (zero-gradient).
        """
        return tuple(a.is_periodic for a in self._axes)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            "BoundarySpec("
            + ", ".join(
                f"{name}={a.condition.value!r}"
                for name, a in zip("xyz", self._axes)
            )
            + ")"
        )
