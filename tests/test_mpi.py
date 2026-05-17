"""MPI integration tests.

Launch with the MPI runner, e.g.::

    mpiexec -n 8 python -m pytest -q tests/test_mpi.py

Every rank runs the same test bodies; the assertions are written so that
they hold independently on each rank.
"""

import warnings

import numpy as np
import pytest
from mpi4py import MPI

from distmesh3d import BoundaryCondition, BoundarySpec, DistributedArray3D

SHAPE = (12, 12, 12)


def _field(i, j, k):
    """Unique, exactly-representable value per global cell.

    Works for both Python ints (assertions) and broadcast NumPy index
    arrays (filling the interior).
    """
    return i * 10000.0 + j * 100.0 + k


def _fill(arr):
    sx, sy, sz = arr.starts
    nx, ny, nz = arr.local_shape
    gi = (sx + np.arange(nx))[:, None, None]
    gj = (sy + np.arange(ny))[None, :, None]
    gk = (sz + np.arange(nz))[None, None, :]
    arr.local[...] = _field(gi, gj, gk)


def test_periodic_ghosts_wrap_around():
    """With all-periodic boundaries the halo holds wrapped global values."""
    with DistributedArray3D(SHAPE, ghost=1, boundary=BoundarySpec()) as arr:
        _fill(arr)
        arr.update_ghosts()

        b = arr.buffer
        nx, ny, nz = arr.local_shape
        sx, sy, sz = arr.starts
        Nx = SHAPE[0]

        # Low x-ghost plane should equal the global field one step below
        # the block start, wrapped periodically.
        for jj in range(ny):
            for kk in range(nz):
                gi = (sx - 1) % Nx
                gj = sy + jj
                gk = sz + kk
                assert b[0, 1 + jj, 1 + kk] == pytest.approx(
                    _field(gi, gj, gk)
                )
                # High x-ghost plane: one step past the block end.
                gi_hi = (sx + nx) % Nx
                assert b[nx + 1, 1 + jj, 1 + kk] == pytest.approx(
                    _field(gi_hi, gj, gk)
                )
    MPI.COMM_WORLD.Barrier()


def test_zero_gradient_replicates_edge():
    """Ranks on a non-periodic global edge get edge-replicated ghosts."""
    boundary = BoundarySpec(y=BoundaryCondition.ZERO_GRADIENT)
    with DistributedArray3D(SHAPE, ghost=1, boundary=boundary) as arr:
        _fill(arr)
        arr.update_ghosts()

        b = arr.buffer
        nx, ny, nz = arr.local_shape
        coords = arr.topo.coords
        dims = arr.topo.dims

        if coords[1] == 0:
            # Global low-y edge: low ghost == first interior plane.
            assert np.array_equal(b[:, 0, :], b[:, 1, :])
        if coords[1] == dims[1] - 1:
            # Global high-y edge: high ghost == last interior plane.
            assert np.array_equal(b[:, ny + 1, :], b[:, ny, :])
    MPI.COMM_WORLD.Barrier()


def test_remote_fetch_value_and_warning():
    """fetch() returns the owner's value; warns only when remote."""
    comm = MPI.COMM_WORLD
    if comm.Get_size() < 2:
        pytest.skip("remote-fetch test needs at least 2 ranks")

    with DistributedArray3D(SHAPE, ghost=1, boundary=BoundarySpec()) as arr:
        _fill(arr)
        arr.update_ghosts()

        # A local index: must not warn and must match the field.
        sx, sy, sz = arr.starts
        loc = (sx, sy, sz)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            v_local = arr.fetch(*loc, warn_on_comm=True)
        assert v_local == pytest.approx(_field(*loc))
        assert len(caught) == 0
        assert arr.is_local(*loc)

        # Find a global index this rank does NOT own and fetch it.
        target = None
        for gi in range(SHAPE[0]):
            for gj in range(SHAPE[1]):
                if not arr.is_local(gi, gj, 0):
                    target = (gi, gj, 0)
                    break
            if target:
                break
        assert target is not None

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            v_remote = arr.fetch(*target, warn_on_comm=True)
        assert v_remote == pytest.approx(_field(*target))
        assert len(caught) == 1
        assert issubclass(caught[0].category, UserWarning)

        # Same fetch with warnings suppressed.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            arr.fetch(*target, warn_on_comm=False)
        assert len(caught) == 0
    comm.Barrier()


def test_local_to_global_inverts_global_to_local():
    """local_to_global is the exact inverse of global_to_local, any rank."""
    comm = MPI.COMM_WORLD
    with DistributedArray3D(SHAPE, ghost=2, boundary=BoundarySpec()) as arr:
        # Every global cell -> (owner, padded-local) -> back to global,
        # for the owning rank (exercises arbitrary ranks, not just self).
        for gi in range(SHAPE[0]):
            for gj in range(SHAPE[1]):
                for gk in range(SHAPE[2]):
                    owner, (li, lj, lk) = arr.global_to_local(gi, gj, gk)
                    back = arr.local_to_global(
                        li, lj, lk, rank=owner, ghost=True
                    )
                    assert back == (gi, gj, gk)

        # Interior-local coords on THIS rank round-trip too.
        nx, ny, nz = arr.local_shape
        sx, sy, sz = arr.starts
        for li in range(nx):
            for lj in range(ny):
                gi, gj, gk = arr.local_to_global(li, lj, 0)
                assert (gi, gj, gk) == (sx + li, sy + lj, sz)
                # ...and is_local agrees for our own interior cells.
                assert arr.is_local(gi, gj, gk)

        # block_start / block_shape are consistent for every rank.
        for r in range(arr.topo.size):
            st = arr.block_start(r)
            sh = arr.block_shape(r)
            corner = arr.local_to_global(0, 0, 0, rank=r)
            assert corner == st
            far = arr.local_to_global(sh[0] - 1, sh[1] - 1, sh[2] - 1, rank=r)
            assert far == tuple(s + n - 1 for s, n in zip(st, sh))

        # A pure halo cell has no unambiguous global index.
        with pytest.raises(IndexError):
            arr.local_to_global(0, 0, 0, ghost=True)  # ghost corner
    comm.Barrier()
