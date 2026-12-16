from pathlib import Path
from typing import Callable

import netCDF4 as nc4
import numpy as np
import pytest

from fiat.driver import NetcdfReader, fgb
from fiat.gis.overlay import (
    area_mask,
    centroid_mask,
    clip,
    clip_weighted,
    intersect_cell,
    point_mask,
)


def test_area_mask_linestring(
    feature_linestring,
    hazard_event_data: NetcdfReader,
):
    # Call the function
    m, w = area_mask(
        geom=feature_linestring.geometry,
        gtf=hazard_event_data.profile.transform,
        shape=hazard_event_data.profile.shape_xy,
    )

    # Assert the output
    assert m.shape == (2, 4)
    assert np.sum(m) == 6
    assert m[0, 0] == 0
    assert m[1, 3] == 0
    assert isinstance(w, tuple)
    assert w == (slice(7, 9), slice(1, 5))


def test_area_mask_polygon(
    feature_polygon,
    hazard_event_data: NetcdfReader,
):
    # Call the function
    m, w = area_mask(
        geom=feature_polygon.geometry,
        gtf=hazard_event_data.profile.transform,
        shape=hazard_event_data.profile.shape_xy,
    )

    # Assert the output
    assert m.shape == (2, 2)
    assert np.sum(m) == 4
    assert isinstance(w, tuple)
    assert w == (slice(7, 9), slice(1, 3))


def test_area_mask_polygon_complex(
    feature_polygon_complex,
    hazard_event_data: NetcdfReader,
):
    # Call the function
    m, w = area_mask(
        geom=feature_polygon_complex.geometry,
        gtf=hazard_event_data.profile.transform,
        shape=hazard_event_data.profile.shape_xy,
    )

    # Assert the output
    assert m.shape == (4, 3)
    assert np.sum(m) == 10
    assert m[0, 2] == 0
    assert m[1, 2] == 0
    assert isinstance(w, tuple)
    assert w == (slice(4, 8), slice(4, 7))


def test_area_mask_rotated(
    feature_polygon,
    hazard_event_data: NetcdfReader,
    hazard_event_rotated_data: NetcdfReader,
    rotate_xy: Callable,
):
    # Rotate the geometry with the grid
    xy = np.reshape(feature_polygon.geometry.xy, (-1, 2)).T
    xy = np.stack(rotate_xy(*xy), axis=1).ravel()
    geom = fgb.make_geometry(fgb.GT_POLYGON, xy, ends=[5])

    # Call the function
    m, w = area_mask(
        geom=geom,
        gtf=hazard_event_rotated_data.profile.transform,
        shape=hazard_event_rotated_data.profile.shape_xy,
    )
    m0, w0 = area_mask(
        geom=feature_polygon.geometry,
        gtf=hazard_event_data.profile.transform,
        shape=hazard_event_data.profile.shape_xy,
    )

    # Assert the output, the same cells (the window is larger for the rotated one)
    assert np.sum(m) == np.sum(m0) == 4
    np.testing.assert_array_equal(
        np.argwhere(m) + (w[0].start, w[1].start),
        np.argwhere(m0) + (w0[0].start, w0[1].start),
    )


def test_point_mask(
    feature_point,
    hazard_event_data: NetcdfReader,
):
    # Call the function
    geom = feature_point.geometry
    m, w = point_mask(
        point=tuple(geom.coords[0]),
        gtf=hazard_event_data.profile.transform,
        shape=hazard_event_data.profile.shape_xy,
    )

    # Assert the output
    np.testing.assert_array_equal(m, [[1]])
    np.testing.assert_array_equal(w, [slice(8, 9), slice(1, 2)])


def test_point_mask_rotated(
    feature_point,
    hazard_event_rotated_data: NetcdfReader,
    rotate_xy: Callable,
):
    # Rotate the point with the grid
    x, y = rotate_xy(*feature_point.geometry.coords[0])

    # Call the function
    m, w = point_mask(
        point=(x, y),
        gtf=hazard_event_rotated_data.profile.transform,
        shape=hazard_event_rotated_data.profile.shape_xy,
    )

    # Assert the output, the same cell as without rotation
    assert m.shape == (1, 1)
    assert w == (slice(8, 9), slice(1, 2))


def test_centroid_mask(
    feature_polygon,
    hazard_event_data: NetcdfReader,
):
    # Call the function
    geom = feature_polygon.geometry
    m, w = centroid_mask(
        geom=geom,
        gtf=hazard_event_data.profile.transform,
        shape=hazard_event_data.profile.shape_xy,
    )

    # Assert the output
    np.testing.assert_array_equal(m, [[1]])
    np.testing.assert_array_equal(w, [slice(8, 9), slice(2, 3)])


def test_clip_linestring(
    feature_linestring,
    hazard_event_data: NetcdfReader,
):
    # Mask first
    m, w = area_mask(
        geom=feature_linestring.geometry,
        gtf=hazard_event_data.profile.transform,
        shape=hazard_event_data.profile.shape_xy,
    )

    # Call the function
    c = clip(
        var=hazard_event_data[0],
        mask=m,
        window=w,
    )

    # Assert the output
    np.testing.assert_array_almost_equal(
        c,
        [1.8, 1.6, 1.4, 1.8, 1.6, 1.4],
    )


def test_clip_polygon(
    feature_polygon,
    hazard_event_data: NetcdfReader,
):
    # Mask first
    m, w = area_mask(
        geom=feature_polygon.geometry,
        gtf=hazard_event_data.profile.transform,
        shape=hazard_event_data.profile.shape_xy,
    )

    # Call the function
    c = clip(
        var=hazard_event_data[0],
        mask=m,
        window=w,
    )

    # Assert the output
    np.testing.assert_array_almost_equal(
        c,
        [2.0, 1.8, 1.8, 1.6],
    )


def test_clip_polygon_complex(
    feature_polygon_complex,
    hazard_event_data: NetcdfReader,
):
    # Mask first
    m, w = area_mask(
        geom=feature_polygon_complex.geometry,
        gtf=hazard_event_data.profile.transform,
        shape=hazard_event_data.profile.shape_xy,
    )

    # Call the function
    c = clip(
        var=hazard_event_data[0],
        mask=m,
        window=w,
    )

    # Assert the output
    np.testing.assert_array_almost_equal(
        c,
        [2.0, 1.8, 1.8, 1.6, 1.6, 1.4, 1.2, 1.4, 1.2, 1.0],
    )


def test_clip_point(
    feature_point,
    hazard_event_data: NetcdfReader,
):
    # Mask First
    geom = feature_point.geometry
    m, w = point_mask(
        point=tuple(geom.coords[0]),
        gtf=hazard_event_data.profile.transform,
        shape=hazard_event_data.profile.shape_xy,
    )

    # Call the function
    c = clip(
        var=hazard_event_data[0],
        mask=m,
        window=w,
    )

    # Assert the output
    np.testing.assert_array_almost_equal(c, [1.8])


def test_clip_int_nodata(
    feature_polygon,
    testdata_dir: Path,
    int16_nc_copy: Callable[[Path, str], Path],
):
    # Integer duration band with a nodata value in the polygon
    p = int16_nc_copy(Path(testdata_dir, "event_map_duration.nc"), "duration")
    ds = NetcdfReader(p)
    m, w = area_mask(
        geom=feature_polygon.geometry,
        gtf=ds.profile.transform,
        shape=ds.profile.shape_xy,
    )
    ds.close()
    rows, cols = np.nonzero(m == 1)
    with nc4.Dataset(p, "a") as nc:
        nc["duration"][w[0].start + rows[0], w[1].start + cols[0]] = -9999
    ds = NetcdfReader(p)
    ds.load()
    assert np.issubdtype(ds[1].data.dtype, np.integer)

    # Call the function
    c = clip(
        var=ds[1],
        mask=m,
        window=w,
    )
    ds.close()

    # Assert the output
    assert np.issubdtype(c.dtype, np.floating)
    np.testing.assert_array_equal(c, [np.nan, 3.0, 3.0, 3.0])


def test_clip_weighted_3(
    feature_polygon,
    hazard_event_data: NetcdfReader,
):
    # Call the function
    c, m = clip_weighted(
        ft=feature_polygon,
        var=hazard_event_data[0],
        gtf=hazard_event_data.profile.transform,
        upscale=3,
    )

    # Assert the output
    np.testing.assert_array_almost_equal(
        c,
        [2.0, 1.8, 1.8, 1.6],
    )
    # As a result of a square in the middle and upscaling a 2x2 3 times
    # 4 out of 9 cells are covered when upscaled, so 0.4444444
    np.testing.assert_array_almost_equal(
        m,
        [[0.44, 0.44], [0.44, 0.44]],
        decimal=2,
    )


def test_clip_weighted_rotated(
    feature_polygon,
    hazard_event_rotated_data: NetcdfReader,
):
    # Assert the error, weighted clipping is not supported for rotated grids
    with pytest.raises(NotImplementedError, match="rotated"):
        clip_weighted(
            ft=feature_polygon,
            var=hazard_event_rotated_data[0],
            gtf=hazard_event_rotated_data.profile.transform,
            upscale=3,
        )


def test_intersect_cell_true(feature_polygon):
    # Call the function
    b = intersect_cell(
        geom=feature_polygon.geometry,
        x=1,
        y=2,
        dx=1,
        dy=-1,
    )

    # Assert the output
    assert b


def test_intersect_cell_false(feature_polygon):
    # Call the function
    b = intersect_cell(
        geom=feature_polygon.geometry,
        x=1,
        y=4,  # End just above the polygon this way
        dx=1,
        dy=-1,
    )

    # Assert the output
    assert not b
