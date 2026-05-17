"""The main distributed 3D array class.

``DistributedArray3D`` block-decomposes a 3D global NumPy array over an MPI
Cartesian process grid.  Every rank stores its own contiguous sub-block
padded by a ghost (halo) region of configurable width.  The class provides:

* ``update_ghosts()``     -- synchronise halos with the six face neighbours
                             using the Cartesian communicator, then apply the
                             physical boundary condition where there is no
                             neighbour.
* ``fetch(gi, gj, gk)``   -- read *any* element of the global array by its
                             global index.  If it lives on another rank the
                             value is pulled with one-sided RMA
                             (``MPI_Win`` / ``MPI_Get``); an optional warning
                             flags that communication took place.
* ``global_to_local`` / ``is_local`` -- index translation helpers.

The implementation favours clarity over micro-optimisation: the halo
exchange copies face slabs into contiguous scratch buffers so the MPI calls
are easy to follow.
"""

from __future__ import annotations

import warnings

import numpy as np
from mpi4py import MPI

from .boundary import BoundaryCondition, BoundarySpec
from .decomposition import block_extent, global_index, owner_coord
from .topology import CartesianTopology


class DistributedArray3D:
    """A ghost-padded, block-distributed 3D array.

    Parameters
    ----------
    global_shape:
        ``(NX, NY, NZ)`` -- the logical shape of the whole array.
    ghost:
        Width of the ghost halo on every side of every axis (default 1).
    boundary:
        :class:`BoundarySpec`; defaults to periodic on all three axes.
    comm:
        Base communicator (default ``MPI.COMM_WORLD``).
    dtype:
        Element dtype (default ``float64``).
    dims:
        Optional explicit process-grid shape; auto-balanced otherwise.
    """

    def __init__(
        self,
        global_shape,
        ghost: int = 1,
        boundary: BoundarySpec | None = None,
        comm=None,
        dtype=np.float64,
        dims=None,
    ):
        if len(global_shape) != 3:
            raise ValueError("global_shape must have exactly 3 entries")
        if ghost < 1:
            raise ValueError("ghost width must be >= 1")

        self.global_shape = tuple(int(n) for n in global_shape)
        self.ghost = int(ghost)
        self.dtype = np.dtype(dtype)
        self.boundary = boundary if boundary is not None else BoundarySpec()

        # Build the Cartesian process grid (periodic axes wrap here).
        self.topo = CartesianTopology(
            comm=comm, boundary=self.boundary, dims=dims
        )

        # This rank's interior block: start index + size on each axis.
        self._starts = []
        self._counts = []
        for axis in range(3):
            start, count = block_extent(
                self.global_shape[axis],
                self.topo.dims[axis],
                self.topo.coords[axis],
            )
            self._starts.append(start)
            self._counts.append(count)
        self._starts = tuple(self._starts)
        self._counts = tuple(self._counts)

        g = self.ghost
        # Padded buffer: interior plus a ghost layer on each side per axis.
        self._buf = np.zeros(
            tuple(c + 2 * g for c in self._counts), dtype=self.dtype
        )

        # Interior view (no ghosts).  Writing through this view writes the
        # padded buffer in place, which is what the RMA window exposes.
        self._interior_slice = tuple(slice(g, g + c) for c in self._counts)

        # One-sided RMA window over the *whole* padded buffer.  Remote reads
        # target the owner's interior offset (ghost-shifted) inside it.
        self._win = MPI.Win.Create(
            self._buf, disp_unit=self._buf.itemsize, comm=self.topo.comm
        )

    # --- shape / view helpers --------------------------------------------

    @property
    def local(self) -> np.ndarray:
        """Mutable view of the interior block (ghosts excluded)."""
        return self._buf[self._interior_slice]

    @property
    def buffer(self) -> np.ndarray:
        """The full padded buffer (interior + ghosts)."""
        return self._buf

    @property
    def local_shape(self) -> tuple[int, int, int]:
        """Interior block shape on this rank."""
        return self._counts

    @property
    def starts(self) -> tuple[int, int, int]:
        """Global index of this rank's first interior element per axis."""
        return self._starts

    def __getitem__(self, idx):
        """Index the *interior* in local coordinates."""
        return self.local[idx]

    def __setitem__(self, idx, value):
        """Assign into the *interior* in local coordinates."""
        self.local[idx] = value

    # --- index translation -----------------------------------------------

    def owner_rank(self, gi: int, gj: int, gk: int) -> int:
        """Rank that owns global index ``(gi, gj, gk)``."""
        c = tuple(
            owner_coord(g, n, p)
            for g, n, p in zip((gi, gj, gk), self.global_shape, self.topo.dims)
        )
        return self.topo.rank_of(c)

    def is_local(self, gi: int, gj: int, gk: int) -> bool:
        """True iff ``(gi, gj, gk)`` is in this rank's interior."""
        for g, s, c in zip((gi, gj, gk), self._starts, self._counts):
            if not (s <= g < s + c):
                return False
        return True

    def global_to_local(self, gi: int, gj: int, gk: int):
        """Translate a global index to ``(owner_rank, local_index)``.

        ``local_index`` is the position **inside the owner's padded
        buffer** (ghost offset already added), suitable both for direct
        indexing when local and for computing an RMA target displacement.
        """
        owner = self.owner_rank(gi, gj, gk)
        ocoords = self.topo.coords_of(owner)
        g = self.ghost
        local = []
        for axis, gidx in enumerate((gi, gj, gk)):
            ostart, _ = block_extent(
                self.global_shape[axis],
                self.topo.dims[axis],
                ocoords[axis],
            )
            local.append((gidx - ostart) + g)
        return owner, tuple(local)

    def _block(self, rank):
        """Return ``(coords, starts, counts)`` for ``rank`` (or self)."""
        if rank is None:
            return self.topo.coords, self._starts, self._counts
        coords = self.topo.coords_of(rank)
        starts, counts = [], []
        for axis in range(3):
            s, c = block_extent(
                self.global_shape[axis],
                self.topo.dims[axis],
                coords[axis],
            )
            starts.append(s)
            counts.append(c)
        return coords, tuple(starts), tuple(counts)

    def block_start(self, rank: int | None = None):
        """Global index of the first interior element owned by ``rank``.

        ``rank=None`` (default) means this rank.  Together with
        :meth:`block_shape` this describes any rank's interior placement
        in the global array.
        """
        return self._block(rank)[1]

    def block_shape(self, rank: int | None = None):
        """Interior block shape owned by ``rank`` (``None`` = this rank)."""
        return self._block(rank)[2]

    def local_to_global(
        self,
        li: int,
        lj: int,
        lk: int,
        rank: int | None = None,
        ghost: bool = False,
    ):
        """Translate a local index on ``rank`` to its global index.

        This is the inverse of :meth:`global_to_local`.

        Parameters
        ----------
        li, lj, lk:
            The local index on ``rank``.
        rank:
            Which rank's local array the index refers to.  ``None``
            (default) means this rank.
        ghost:
            If ``False`` (default) ``(li, lj, lk)`` are *interior-local*
            coordinates (0-based, no ghost padding).  If ``True`` they are
            *padded-buffer* coordinates exactly as returned by
            :meth:`global_to_local` (ghost offset included); the cell must
            still be an interior cell -- a pure halo cell has no single
            unambiguous global index (it is a copy of another rank's cell,
            possibly periodically wrapped) and raises ``IndexError``.

        Returns
        -------
        (gi, gj, gk):
            The corresponding global index.
        """
        coords, _, _ = self._block(rank)
        g = self.ghost if ghost else 0
        result = []
        for axis, lidx in enumerate((li, lj, lk)):
            interior_off = lidx - g
            result.append(
                global_index(
                    interior_off,
                    self.global_shape[axis],
                    self.topo.dims[axis],
                    coords[axis],
                )
            )
        return tuple(result)

    # --- one-sided remote fetch ------------------------------------------

    def fetch(self, gi: int, gj: int, gk: int, warn_on_comm: bool = True):
        """Return the global element ``(gi, gj, gk)``.

        If the element is owned locally it is returned directly.  Otherwise
        it is pulled from its owner with a one-sided ``MPI_Get`` inside a
        shared lock.  When ``warn_on_comm`` is true (the default) a
        :class:`UserWarning` is emitted to make the hidden communication
        visible to the caller.
        """
        for gidx, n in zip((gi, gj, gk), self.global_shape):
            if not 0 <= gidx < n:
                raise IndexError(
                    f"global index {(gi, gj, gk)} out of range "
                    f"{self.global_shape}"
                )

        owner, (li, lj, lk) = self.global_to_local(gi, gj, gk)

        if owner == self.topo.rank:
            # Purely local read -- no MPI traffic.
            return self._buf[li, lj, lk]

        if warn_on_comm:
            warnings.warn(
                f"fetch({gi},{gj},{gk}) triggers MPI communication: "
                f"rank {self.topo.rank} -> owner rank {owner}",
                UserWarning,
                stacklevel=2,
            )

        # Owner's padded-buffer shape, needed to turn the 3D local index
        # into a flat element displacement for the RMA target.
        ocoords = self.topo.coords_of(owner)
        g = self.ghost
        obuf_shape = []
        for axis in range(3):
            _, ocount = block_extent(
                self.global_shape[axis],
                self.topo.dims[axis],
                ocoords[axis],
            )
            obuf_shape.append(ocount + 2 * g)
        _, ony, onz = obuf_shape
        target_disp = (li * ony + lj) * onz + lk

        result = np.empty(1, dtype=self.dtype)
        self._win.Lock(owner, lock_type=MPI.LOCK_SHARED)
        self._win.Get(result, owner, target=target_disp)
        self._win.Unlock(owner)
        return result[0]

    # --- ghost / halo synchronisation ------------------------------------

    def update_ghosts(self) -> None:
        """Synchronise the ghost halo with neighbours and apply BCs.

        For each axis the interior face slabs are exchanged with the two
        face neighbours via ``MPI_Sendrecv`` on the Cartesian communicator.
        Periodic axes get correct data automatically because the
        communicator wraps them.  For a non-periodic axis the off-grid
        neighbour is ``PROC_NULL`` (the exchange is a no-op there), so the
        zero-gradient condition is applied afterwards by copying the nearest
        interior plane into the ghost cells.
        """
        g = self.ghost
        buf = self._buf

        for axis in range(3):
            count = self._counts[axis]
            src, dst = self.topo.shift(axis, 1)

            # Slabs along `axis`; other axes are taken in full.
            def slab(lo, hi):
                s = [slice(None)] * 3
                s[axis] = slice(lo, hi)
                return tuple(s)

            lo_ghost = slab(0, g)
            hi_ghost = slab(g + count, g + count + g)
            lo_inner = slab(g, 2 * g)
            hi_inner = slab(count, count + g)

            # Sweep towards +axis: send my high interior slab to dst,
            # receive my low ghost from src.  Contiguous scratch buffers
            # keep the MPI buffer description trivial.
            send_hi = np.ascontiguousarray(buf[hi_inner])
            recv_lo = np.empty_like(send_hi)
            self.topo.comm.Sendrecv(
                sendbuf=send_hi,
                dest=dst,
                recvbuf=recv_lo,
                source=src,
            )
            if src != MPI.PROC_NULL:
                buf[lo_ghost] = recv_lo

            # Sweep towards -axis: send my low interior slab to src,
            # receive my high ghost from dst.
            send_lo = np.ascontiguousarray(buf[lo_inner])
            recv_hi = np.empty_like(send_lo)
            self.topo.comm.Sendrecv(
                sendbuf=send_lo,
                dest=src,
                recvbuf=recv_hi,
                source=dst,
            )
            if dst != MPI.PROC_NULL:
                buf[hi_ghost] = recv_hi

            # Physical boundary: only matters for non-periodic axes, and
            # only on the rank that actually sits on the global edge
            # (where MPI handed us PROC_NULL above).
            cond = self.boundary.axis(axis).condition
            if cond is BoundaryCondition.ZERO_GRADIENT:
                if src == MPI.PROC_NULL:
                    # Replicate the first interior plane into low ghosts.
                    first = buf[slab(g, g + 1)]
                    for layer in range(g):
                        buf[slab(layer, layer + 1)] = first
                if dst == MPI.PROC_NULL:
                    # Replicate the last interior plane into high ghosts.
                    last = buf[slab(g + count - 1, g + count)]
                    for layer in range(g):
                        pos = g + count + layer
                        buf[slab(pos, pos + 1)] = last

    # --- debug / verification helper -------------------------------------

    def gather_global(self, root: int = 0):
        """Reconstruct the full global interior array on ``root``.

        Returns the assembled ``np.ndarray`` on ``root`` and ``None``
        elsewhere.  Intended for tests and demos, not hot paths.
        """
        payload = (
            self._starts,
            self._counts,
            np.ascontiguousarray(self.local),
        )
        gathered = self.topo.comm.gather(payload, root=root)
        if self.topo.rank != root:
            return None
        out = np.zeros(self.global_shape, dtype=self.dtype)
        for starts, counts, block in gathered:
            sl = tuple(slice(s, s + c) for s, c in zip(starts, counts))
            out[sl] = block
        return out

    # --- lifetime ---------------------------------------------------------

    def free(self) -> None:
        """Release the RMA window and Cartesian communicator (idempotent)."""
        if getattr(self, "_win", None) is not None:
            self._win.Free()
            self._win = None
        self.topo.free()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.free()
        return False

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"DistributedArray3D(global_shape={self.global_shape}, "
            f"ghost={self.ghost}, dims={self.topo.dims}, "
            f"rank={self.topo.rank}, local_shape={self._counts})"
        )
