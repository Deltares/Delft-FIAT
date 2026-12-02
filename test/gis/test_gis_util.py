from fiat.gis.util import pixel2world, subtransform_from_pixel, world2pixel


def test_pixel2world(geotransform: tuple):
    # Call the function
    p = pixel2world(gtf=geotransform, x=9, y=12)

    # Assert the output
    assert p == (4.5, 4.0)

    # Call the function
    p = pixel2world(gtf=geotransform, x=15, y=7)

    # Assert the output
    assert p == (7.5, 6.5)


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


def test_world2pixel(geotransform: tuple):
    # Call the function
    p = world2pixel(gtf=geotransform, x=3.4, y=7.7)

    # Assert the output
    assert p == (6, 4)

    # Call the function
    p = world2pixel(gtf=geotransform, x=8.6, y=2.2)

    # Assert the output
    assert p == (17, 15)
