from typing import Callable

import numpy as np

from fiat.gis.util import (
    equal_transform,
    pixel2world,
    subtransform_from_pixel,
    world2pixel,
)


def test_equal_transform():
    # A transform is equal to itself
    gtf = (0.0, 1.0, 0.0, 10.0, 0.0, -1.0)
    shape = (10, 10)
    assert equal_transform(gtf, gtf, shape)

    # A deviation well below the tolerance of the cell size
    assert equal_transform(gtf, (1e-6, 1.0, 0.0, 10.0, 0.0, -1.0), shape)


def test_equal_transform_fail():
    gtf = (0.0, 1.0, 0.0, 10.0, 0.0, -1.0)
    shape = (10, 10)

    # A shift
    assert not equal_transform(gtf, (0.5, 1.0, 0.0, 10.0, 0.0, -1.0), shape)

    # A small rotation, which grows with the size of the grid
    assert not equal_transform(gtf, (0.0, 1.0, 0.05, 10.0, 0.05, -1.0), shape)


def test_pixel2world(geotransform: tuple):
    # Call the function
    p = pixel2world(gtf=geotransform, x=9, y=12)

    # Assert the output
    assert p == (4.5, 4.0)

    # Call the function
    p = pixel2world(gtf=geotransform, x=15, y=7)

    # Assert the output
    assert p == (7.5, 6.5)


def test_pixel2world_rotated(
    geotransform: tuple,
    rotate_gtf: Callable,
    rotate_xy: Callable,
):
    # Call the function for a rotated grid
    p = pixel2world(gtf=rotate_gtf(geotransform), x=9, y=12)

    # Assert the output, the rotated location of the unrotated result
    np.testing.assert_allclose(p, rotate_xy(4.5, 4.0))


def test_subtransform_from_pixel(geotransform: tuple):
    # Call the function
    gtf = subtransform_from_pixel(gtf=geotransform, ul=(4, 6), br=(10, 12))

    # Assert the output, origin of the upper left pixel
    assert gtf == (2.0, 0.5, 0.0, 7.0, 0.0, -0.5)

    # The pixel size is unchanged, so the sub transform is consistent
    assert pixel2world(gtf, 0, 0) == pixel2world(geotransform, 4, 6)

    # Call the function, with the origin in the lower left corner
    gtf = subtransform_from_pixel(
        gtf=(0, 0.5, 0.0, 0, 0.0, 0.5),
        ul=(4, 12),
        br=(10, 6),
    )

    # Assert the output, origin of the bottom right pixel
    assert gtf == (2.0, 0.5, 0.0, 3.0, 0.0, 0.5)


def test_subtransform_from_pixel_rotated(geotransform: tuple, rotate_gtf: Callable):
    # Call the function for a rotated grid
    gtf = rotate_gtf(geotransform)
    sub = subtransform_from_pixel(gtf=gtf, ul=(4, 6), br=(10, 12))

    # Assert the output, origin and cell steps
    assert sub[0::3] == pixel2world(gtf, 4, 6)
    assert sub[1:3] + sub[4:] == gtf[1:3] + gtf[4:]

    # Call the function, the corners can be in any order
    sub_other = subtransform_from_pixel(gtf=gtf, ul=(10, 12), br=(4, 6))

    # Assert the output
    assert sub_other == sub


def test_world2pixel(geotransform: tuple):
    # Call the function
    p = world2pixel(gtf=geotransform, x=3.4, y=7.7)

    # Assert the output
    assert p == (6, 4)

    # Call the function
    p = world2pixel(gtf=geotransform, x=8.6, y=2.2)

    # Assert the output
    assert p == (17, 15)


def test_world2pixel_rotated(
    geotransform: tuple,
    rotate_gtf: Callable,
    rotate_xy: Callable,
):
    # Call the function for a rotated grid, with the rotated point
    x, y = rotate_xy(3.4, 7.7)
    p = world2pixel(gtf=rotate_gtf(geotransform), x=x, y=y)

    # Assert the output, equal to the pixel of the unrotated case
    assert p == (6, 4)


def test_world2pixel_south_up():
    # Call the function with the origin in the lower left corner
    p = world2pixel(gtf=(0.0, 0.5, 0.0, 0.0, 0.0, 0.5), x=1.2, y=2.3)

    # Assert the output
    assert p == (2, 4)
