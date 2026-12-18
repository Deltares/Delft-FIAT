import numpy as np

from fiat.method.flood import depth, level
from fiat.method.flood.level import fn_hazard


def test_attributes():
    # Assert the method definitions
    assert level.NDATASETS == 1
    assert level.TYPES == ["water_level"]
    assert level.AXIS_TYPES == ["water_depth"]
    assert level.COLUMNS == ["amsl", "agl"]
    assert level.fn_impact is depth.fn_impact


def test_fn_hazard():
    # Call the function
    (dmg,), red_f = fn_hazard(
        (np.array([2.5, 5, 10], dtype=float),),
        0.0,
        1.0,
        method="mean",
    )

    # Assert the output
    np.testing.assert_almost_equal(dmg, 4.83, decimal=2)
    np.testing.assert_almost_equal(red_f, 1.0)


def test_fn_hazard_none():
    # Call the function
    (dmg,), red_f = fn_hazard(
        (np.array([], dtype=float),),
        0.0,
        1.0,
        method="mean",
    )

    # Assert the output
    assert np.isnan(dmg)
    assert np.isnan(red_f)


def test_fn_hazard_red():
    # Call the function with a zero value added
    (dmg,), red_f = fn_hazard(
        (np.array([0, 2.5, 5, 10], dtype=float),),
        2.0,
        1.0,
        method="mean",
    )

    # Assert the output
    np.testing.assert_almost_equal(dmg, 2.83, decimal=2)
    np.testing.assert_almost_equal(red_f, 0.75)


def test_fn_hazard_high_agl():
    # Call the function with higher agl
    (dmg,), red_f = fn_hazard(
        (np.array([0, 2.5, 5, 10], dtype=float),),
        0.0,
        2.0,
        method="mean",
    )

    # Assert the output
    np.testing.assert_almost_equal(dmg, 3.83, decimal=2)
    np.testing.assert_almost_equal(red_f, 0.75)


def test_fn_hazard_high_amsl():
    # Call the function with higher amsl
    (dmg,), red_f = fn_hazard(
        (np.array([0, 2.5, 5, 10], dtype=float),),
        4.0,
        2.0,
        method="mean",
    )

    # Assert the output
    np.testing.assert_almost_equal(dmg, 1.5, decimal=2)
    np.testing.assert_almost_equal(red_f, 0.5)


def test_fn_hazard_high_agl_red():
    # Call the function with different input
    (dmg,), red_f = fn_hazard(
        (np.array([0, 0, 5, 10], dtype=float),),
        1.0,
        2.0,
        method="mean",
    )

    # Assert the output
    np.testing.assert_almost_equal(dmg, 4.5, decimal=2)
    np.testing.assert_almost_equal(red_f, 0.5)
