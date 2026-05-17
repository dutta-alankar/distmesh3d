"""Serial unit tests for the boundary-condition configuration."""

import pytest

from distmesh3d.boundary import (
    AxisBoundary,
    BoundaryCondition,
    BoundarySpec,
)


def test_default_is_all_periodic():
    """The project default: every axis periodic when nothing is specified."""
    spec = BoundarySpec()
    assert spec.periods_tuple() == (True, True, True)
    for axis in range(3):
        assert spec.axis(axis).condition is BoundaryCondition.PERIODIC
        assert spec.axis(axis).is_periodic


def test_mixed_boundaries_map_to_periods():
    spec = BoundarySpec(
        x=BoundaryCondition.PERIODIC,
        y=BoundaryCondition.ZERO_GRADIENT,
        z=BoundaryCondition.PERIODIC,
    )
    assert spec.periods_tuple() == (True, False, True)
    assert not spec.axis(1).is_periodic


def test_accepts_axisboundary_instances():
    spec = BoundarySpec(x=AxisBoundary(BoundaryCondition.ZERO_GRADIENT))
    assert spec.periods_tuple() == (False, True, True)


def test_rejects_invalid_type():
    with pytest.raises(TypeError):
        BoundarySpec(x="periodic")
