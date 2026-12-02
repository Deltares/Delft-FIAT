import numpy as np

from fiat._core import Interp1D
from fiat.method import casualties
from fiat.method.casualties import fn_hazard, fn_impact
from fiat.util import CASUALTIES, VALUE


def test_attributes():
    # Assert the method definitions
    assert casualties.NAME == CASUALTIES
    assert casualties.NDATASETS == 2
    assert casualties.TYPES == ["water_depth", "velocity", "rising_velocity"]
    assert casualties.AXIS_TYPES == ["water_depth"]
    assert casualties.COLUMNS == []
    assert casualties.NEW_COLUMNS == [VALUE]


def test_fn_hazard_none():
    # Call the function
    (value,), red_f = fn_hazard(
        (np.array([0, 0], dtype=float),),
        method="mean",
    )

    # Assert the output
    assert np.isnan(value)
    assert np.isnan(red_f)


def test_fn_impact():
    # Call the function, per zone: 1 (flooded fast), 2 (rising fast), 3 (between)
    # and 4 (rising slow) of the casualty zones, the rising velocity is in m/s
    curves = (Interp1D([0, 5], [0, 1]), Interp1D([0, 5], [0, 0.5]))
    out = fn_impact(
        (
            np.array([4.0, 3.0, 3.0, 3.0]),
            np.array([2.0, 1.0, 1.0, 1.0]),
            np.array([0.0, 5.0, 2.25, 0.1]) / 3600,
        ),
        np.array([100.0, 100.0, 100.0, 100.0]),
        curves,
        1.0,
    )

    # Assert the output
    np.testing.assert_array_almost_equal(out, [100.0, 60.0, 45.0, 30.0], decimal=4)


def test_fn_impact_fact():
    # Call the function
    curves = (Interp1D([0, 5], [0, 1]), Interp1D([0, 5], [0, 0.5]))
    out = fn_impact(
        (np.array([3.0]), np.array([1.0]), np.array([0.0])),
        np.array([100.0]),
        curves,
        0.5,
    )

    # Assert the output
    np.testing.assert_array_almost_equal(out, [15.0], decimal=4)


def test_fn_impact_nan():
    # Call the function with no data in the depth
    curves = (Interp1D([0, 5], [0, 1]), Interp1D([0, 5], [0, 0.5]))
    out = fn_impact(
        (np.array([np.nan]), np.array([1.0]), np.array([0.0])),
        np.array([100.0]),
        curves,
        1.0,
    )

    # Assert the output
    assert np.isnan(out).all()
