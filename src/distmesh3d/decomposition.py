"""Pure block-decomposition arithmetic.

This module deliberately contains **no MPI import**.  Everything here is
plain integer arithmetic so that the partitioning logic can be unit-tested
in a normal (serial, non-``mpiexec``) Python process.

The whole library uses a *block distribution*: a global axis of length
``global_n`` is split across ``nprocs`` ranks into contiguous blocks.  When
``global_n`` is not divisible by ``nprocs`` the remainder is spread one
extra element at a time across the first ``global_n % nprocs`` blocks, which
keeps the block sizes as balanced as possible (they differ by at most one).
"""

from __future__ import annotations


def block_extent(global_n: int, nprocs: int, coord: int) -> tuple[int, int]:
    """Return ``(start, count)`` for the block owned by ``coord``.

    Parameters
    ----------
    global_n:
        Number of elements along this axis in the *global* array.
    nprocs:
        Number of ranks the axis is divided over (the Cartesian dimension
        size for this axis).
    coord:
        Cartesian coordinate of the rank along this axis,
        ``0 <= coord < nprocs``.

    Returns
    -------
    (start, count):
        ``start`` is the global index of the first element owned by
        ``coord``; ``count`` is how many elements it owns.  The blocks tile
        ``[0, global_n)`` exactly with no gaps or overlaps.
    """
    if not 0 <= coord < nprocs:
        raise ValueError(f"coord {coord} out of range [0, {nprocs})")

    base = global_n // nprocs  # minimum block size every rank gets
    remainder = global_n % nprocs  # this many leading blocks get +1 element

    # Ranks with coord < remainder are "fat" (base + 1); the rest are "thin".
    if coord < remainder:
        count = base + 1
        start = coord * (base + 1)
    else:
        count = base
        # All `remainder` fat blocks first, then thin blocks.
        start = remainder * (base + 1) + (coord - remainder) * base

    return start, count


def owner_coord(global_idx: int, global_n: int, nprocs: int) -> int:
    """Return the Cartesian coordinate of the rank that owns ``global_idx``.

    Inverse of :func:`block_extent` along a single axis.  Used to locate the
    owner of an arbitrary global index for the one-sided remote fetch.
    """
    if not 0 <= global_idx < global_n:
        raise IndexError(
            f"global index {global_idx} out of range [0, {global_n})"
        )

    base = global_n // nprocs
    remainder = global_n % nprocs
    fat_region = remainder * (base + 1)  # indices [0, fat_region) are "fat"

    if global_idx < fat_region:
        # Inside the fat region every block is (base + 1) wide.
        return global_idx // (base + 1)
    # Past the fat region the blocks are `base` wide; offset accordingly.
    return remainder + (global_idx - fat_region) // base


def local_offset(global_idx: int, global_n: int, nprocs: int) -> int:
    """Return the *interior* local offset of ``global_idx`` on its owner.

    The returned value does **not** include the ghost padding; callers add
    the ghost width themselves when indexing the padded buffer.
    """
    coord = owner_coord(global_idx, global_n, nprocs)
    start, _ = block_extent(global_n, nprocs, coord)
    return global_idx - start


def global_index(
    local_off: int, global_n: int, nprocs: int, coord: int
) -> int:
    """Return the global index of an interior-local offset on ``coord``.

    Exact inverse of :func:`local_offset` along a single axis: given the
    block owned by ``coord`` and a 0-based offset ``local_off`` into that
    block's *interior* (no ghost padding), return the corresponding global
    index.  ``local_off`` must lie inside the block.
    """
    start, count = block_extent(global_n, nprocs, coord)
    if not 0 <= local_off < count:
        raise IndexError(
            f"local offset {local_off} out of range [0, {count}) "
            f"for coord {coord}"
        )
    return start + local_off
