"""Serial unit tests for the pure block-decomposition arithmetic.

These need no MPI runtime -- run with a plain ``pytest``.
"""

import pytest

from distmesh3d.decomposition import block_extent, local_offset, owner_coord


@pytest.mark.parametrize("nprocs", [1, 2, 3, 4, 5, 7, 8])
@pytest.mark.parametrize("global_n", [1, 7, 8, 16, 17, 100])
def test_blocks_tile_the_axis_exactly(global_n, nprocs):
    """Blocks must cover [0, global_n) with no gaps or overlaps."""
    if nprocs > global_n:
        pytest.skip("more ranks than elements is not a valid decomposition")

    expected_start = 0
    total = 0
    for coord in range(nprocs):
        start, count = block_extent(global_n, nprocs, coord)
        assert start == expected_start
        assert count >= 1
        expected_start += count
        total += count
    assert total == global_n


@pytest.mark.parametrize("nprocs", [1, 3, 4, 8])
@pytest.mark.parametrize("global_n", [8, 16, 17, 100])
def test_blocks_are_balanced(global_n, nprocs):
    """Block sizes differ by at most one element."""
    if nprocs > global_n:
        pytest.skip("invalid decomposition")
    counts = [block_extent(global_n, nprocs, c)[1] for c in range(nprocs)]
    assert max(counts) - min(counts) <= 1


@pytest.mark.parametrize("nprocs", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("global_n", [8, 17, 64, 100])
def test_owner_coord_inverts_block_extent(global_n, nprocs):
    """Every global index maps back to the block that contains it."""
    if nprocs > global_n:
        pytest.skip("invalid decomposition")
    for gidx in range(global_n):
        coord = owner_coord(gidx, global_n, nprocs)
        start, count = block_extent(global_n, nprocs, coord)
        assert start <= gidx < start + count
        assert local_offset(gidx, global_n, nprocs) == gidx - start


def test_block_extent_rejects_bad_coord():
    with pytest.raises(ValueError):
        block_extent(10, 4, 4)


def test_owner_coord_rejects_out_of_range():
    with pytest.raises(IndexError):
        owner_coord(10, 10, 4)
