import pytest
from fiat.driver.raster import GridProfile

from fiat.error import FIATDataError


def test_profile_from_coords_2d(
    coords_rotated: tuple,
    hazard_event_transform_rotated: tuple,
):
    # Call the constructor
    profile = GridProfile.from_coords_2d(*coords_rotated)

    # Assert the output
    assert profile.is_rotated
    assert profile.shape == (10, 10)
    assert profile.transform == pytest.approx(hazard_event_transform_rotated)
    assert profile.xvals is None


def test_profile_from_coords_2d_fail(coords_rotated: tuple):
    # Move one cell, so the coordinates are not on a regular grid
    xc, yc = coords_rotated
    xc[5, 5] += 0.1

    # Assert the errors
    with pytest.raises(FIATDataError, match="affine"):
        GridProfile.from_coords_2d(xc, yc)
    with pytest.raises(FIATDataError, match="2D"):
        GridProfile.from_coords_2d(xc[0], yc[0])


def test_profile_from_coords_2d_fail_size(coords_rotated: tuple):
    # Assert the error for a grid with only one cell in a direction
    xc, yc = coords_rotated
    with pytest.raises(FIATDataError, match="at least 2 cells"):
        GridProfile.from_coords_2d(xc[:1], yc[:1])


def test_profile_from_transform(hazard_event_transform_rotated: tuple):
    # Call the constructor
    profile = GridProfile.from_transform(
        hazard_event_transform_rotated,
        (10, 10),
        crs_wkt="EPSG:4326",
    )

    # Assert the output
    assert profile.is_rotated
    assert profile.transform == hazard_event_transform_rotated
    assert profile.shape == (10, 10)
    assert profile.shape_xy == (10, 10)
    assert profile.res == pytest.approx((1.0, -1.0))
    assert profile.origin == hazard_event_transform_rotated[0::3]
    # The rotated square is larger than the original
    assert profile.bounds[2] - profile.bounds[0] > 10.0


def test_profile_from_transform_unrotated():
    # Call the constructor
    profile = GridProfile.from_transform((0.0, 2.0, 0.0, 10.0, 0.0, -2.0), (5, 4))

    # Assert the output
    assert not profile.is_rotated
    assert profile.res == (2.0, -2.0)
    assert profile.bounds == (0.0, 0.0, 8.0, 10.0)
