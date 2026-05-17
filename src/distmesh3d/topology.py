"""Thin object-oriented wrapper around an MPI Cartesian communicator.

The :class:`CartesianTopology` class hides the bookkeeping of
``MPI_Dims_create`` / ``MPI_Cart_create`` / ``MPI_Cart_shift`` behind a few
readable properties and methods.  Keeping it separate from
:class:`~distmesh3d.distarray.DistributedArray3D` makes the topology logic
easy to read and reuse.
"""

from __future__ import annotations

from mpi4py import MPI

from .boundary import BoundarySpec


class CartesianTopology:
    """A 3D Cartesian process grid built on top of a base communicator.

    Parameters
    ----------
    comm:
        Base communicator to remap (default ``MPI.COMM_WORLD``).
    boundary:
        :class:`BoundarySpec` whose per-axis periodicity is passed straight
        to ``Create_cart`` (periodic axes wrap automatically).
    dims:
        Optional explicit process-grid shape ``(px, py, pz)``.  Any zero or
        ``None`` entry is filled in by ``MPI.Compute_dims`` so the product
        equals ``comm.size``.
    """

    NDIM = 3

    def __init__(
        self, comm=None, boundary: BoundarySpec | None = None, dims=None
    ):
        self._base = comm if comm is not None else MPI.COMM_WORLD
        self._boundary = boundary if boundary is not None else BoundarySpec()

        size = self._base.Get_size()

        # MPI.Compute_dims picks a balanced factorisation of `size`.  A zero
        # entry is a wildcard it is free to choose; an explicit value is kept.
        requested = list(dims) if dims is not None else [0, 0, 0]
        self._dims = tuple(MPI.Compute_dims(size, requested))

        periods = self._boundary.periods_tuple()

        # reorder=False keeps ranks stable so the block decomposition lines
        # up with the user's expectation of MPI.COMM_WORLD ranks.
        self._cart = self._base.Create_cart(
            self._dims, periods=periods, reorder=False
        )

        self._rank = self._cart.Get_rank()
        self._coords = tuple(self._cart.Get_coords(self._rank))

    # --- basic properties -------------------------------------------------

    @property
    def comm(self):
        """The underlying Cartesian communicator."""
        return self._cart

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def size(self) -> int:
        return self._cart.Get_size()

    @property
    def dims(self) -> tuple[int, int, int]:
        """Process-grid shape ``(px, py, pz)``."""
        return self._dims

    @property
    def coords(self) -> tuple[int, int, int]:
        """This rank's coordinate in the process grid."""
        return self._coords

    @property
    def boundary(self) -> BoundarySpec:
        return self._boundary

    # --- neighbour lookup -------------------------------------------------

    def shift(self, axis: int, disp: int = 1) -> tuple[int, int]:
        """Return ``(source, dest)`` ranks for a shift along ``axis``.

        Thin wrapper over ``MPI_Cart_shift``.  At a non-periodic global edge
        the off-grid side is ``MPI.PROC_NULL`` (a no-op target for
        send/recv), which is exactly what we want so that physical boundary
        handling can take over there.
        """
        return self._cart.Shift(axis, disp)

    def coords_of(self, rank: int) -> tuple[int, int, int]:
        """Process-grid coordinate of an arbitrary rank."""
        return tuple(self._cart.Get_coords(rank))

    def rank_of(self, coords) -> int:
        """Rank that sits at the given process-grid coordinate."""
        return self._cart.Get_cart_rank(list(coords))

    # --- lifetime ---------------------------------------------------------

    def free(self) -> None:
        """Free the Cartesian communicator (idempotent)."""
        if self._cart != MPI.COMM_NULL:
            self._cart.Free()
            self._cart = MPI.COMM_NULL

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"CartesianTopology(dims={self._dims}, "
            f"rank={self._rank}, coords={self._coords})"
        )
