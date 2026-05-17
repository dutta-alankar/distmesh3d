"""distmesh3d -- MPI Cartesian-communicator distributed 3D arrays.

Public API
----------
``DistributedArray3D``
    Ghost-padded, block-decomposed 3D array with halo exchange and
    one-sided remote element fetch.
``CartesianTopology``
    Object-oriented wrapper around the MPI Cartesian communicator.
``BoundarySpec`` / ``BoundaryCondition`` / ``AxisBoundary``
    Per-axis physical boundary configuration (default: periodic).
"""

from .boundary import AxisBoundary, BoundaryCondition, BoundarySpec
from .decomposition import (
    block_extent,
    global_index,
    local_offset,
    owner_coord,
)
from .distarray import DistributedArray3D
from .topology import CartesianTopology

__version__ = "0.1.0"

__all__ = [
    "DistributedArray3D",
    "CartesianTopology",
    "BoundarySpec",
    "BoundaryCondition",
    "AxisBoundary",
    "block_extent",
    "owner_coord",
    "local_offset",
    "global_index",
    "__version__",
]
