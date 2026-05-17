"""End-to-end demonstration of :mod:`distmesh3d`.

Run it under the MPI launcher, e.g.::

    mpiexec -n 8 python examples/demo_cartesian.py

What it shows
-------------
1. Building a block-decomposed ``(16, 16, 16)`` array with a 2-cell ghost
   halo and *mixed* boundaries (periodic x, zero-gradient y, periodic z).
2. Filling each rank's interior from a known global function.
3. ``update_ghosts()`` synchronising halos over the Cartesian communicator.
4. A 7-point stencil (discrete Laplacian) that reads the halo -- proof the
   ghost data is correct.
5. ``fetch()`` of a deliberately *remote* global index, showing the
   communication warning.
6. Verifying the distributed stencil against a serial reference on rank 0.
"""

import warnings

import numpy as np
from mpi4py import MPI

from distmesh3d import BoundaryCondition, BoundarySpec, DistributedArray3D


def global_field(i, j, k, shape):
    """A smooth, fully-deterministic test field over global indices."""
    nx, ny, nz = shape
    return (
        np.sin(2.0 * np.pi * i / nx) + np.cos(2.0 * np.pi * k / nz) + (j / ny)
    )


def serial_laplacian(field, bc_y_zero_gradient):
    """Reference 7-point Laplacian with matching boundary handling."""
    # Pad: periodic on x/z (wrap), zero-gradient on y (edge replication).
    padded = np.pad(field, 1, mode="wrap")
    if bc_y_zero_gradient:
        padded[:, 0, :] = padded[:, 1, :]
        padded[:, -1, :] = padded[:, -2, :]
    c = padded[1:-1, 1:-1, 1:-1]
    lap = (
        padded[2:, 1:-1, 1:-1]
        + padded[:-2, 1:-1, 1:-1]
        + padded[1:-1, 2:, 1:-1]
        + padded[1:-1, :-2, 1:-1]
        + padded[1:-1, 1:-1, 2:]
        + padded[1:-1, 1:-1, :-2]
        - 6.0 * c
    )
    return lap


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    shape = (16, 16, 16)

    # Periodic x & z, zero-gradient y.  (Default would be all-periodic.)
    boundary = BoundarySpec(
        x=BoundaryCondition.PERIODIC,
        y=BoundaryCondition.ZERO_GRADIENT,
        z=BoundaryCondition.PERIODIC,
    )

    with DistributedArray3D(shape, ghost=2, boundary=boundary) as arr:
        if rank == 0:
            print(
                f"Process grid dims = {arr.topo.dims}, "
                f"size = {arr.topo.size}"
            )
        print(
            f"[rank {rank}] coords={arr.topo.coords} "
            f"local_shape={arr.local_shape} starts={arr.starts}"
        )

        # 1. Fill the interior from the global field using global indices.
        sx, sy, sz = arr.starts
        nx, ny, nz = arr.local_shape
        gi = (sx + np.arange(nx))[:, None, None]
        gj = (sy + np.arange(ny))[None, :, None]
        gk = (sz + np.arange(nz))[None, None, :]
        arr.local[...] = global_field(gi, gj, gk, shape)

        # 2. Exchange halos (Cartesian neighbours + physical BCs).
        arr.update_ghosts()

        # 3. 7-point stencil over the interior, reading the ghost halo.
        b = arr.buffer
        g = arr.ghost
        lap = (
            b[g + 1 : g + 1 + nx, g : g + ny, g : g + nz]
            + b[g - 1 : g - 1 + nx, g : g + ny, g : g + nz]
            + b[g : g + nx, g + 1 : g + 1 + ny, g : g + nz]
            + b[g : g + nx, g - 1 : g - 1 + ny, g : g + nz]
            + b[g : g + nx, g : g + ny, g + 1 : g + 1 + nz]
            + b[g : g + nx, g : g + ny, g - 1 : g - 1 + nz]
            - 6.0 * arr.local
        )

        # 4. Remote fetch demo: ask for a corner element that rank 0
        #    (usually) does not own, and show the warning.
        target = (shape[0] - 1, shape[1] - 1, shape[2] - 1)
        if rank == 0:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                value = arr.fetch(*target, warn_on_comm=True)
                local_hit = arr.is_local(*target)
            expected = global_field(*target, shape)
            print(
                f"[rank 0] fetch{target} = {value:.6f} "
                f"(expected {expected:.6f}, local={local_hit}, "
                f"warnings={len(caught)})"
            )
            assert np.isclose(value, expected), "remote fetch value wrong"

        # 5. Gather and verify against the serial reference on rank 0.
        gathered_lap = comm.gather(
            (arr.starts, arr.local_shape, np.ascontiguousarray(lap)), root=0
        )
        if rank == 0:
            full = np.zeros(shape)
            for st, sh, blk in gathered_lap:
                sl = tuple(slice(s, s + c) for s, c in zip(st, sh))
                full[sl] = blk
            i = (np.arange(shape[0]))[:, None, None]
            j = (np.arange(shape[1]))[None, :, None]
            k = (np.arange(shape[2]))[None, None, :]
            ref_field = global_field(i, j, k, shape)
            ref = serial_laplacian(ref_field, bc_y_zero_gradient=True)
            max_err = np.max(np.abs(full - ref))
            print(
                f"[rank 0] max stencil error vs serial reference "
                f"= {max_err:.3e}"
            )
            assert max_err < 1e-10, "distributed stencil disagrees!"
            print("DEMO VERIFICATION PASSED")


if __name__ == "__main__":
    main()
