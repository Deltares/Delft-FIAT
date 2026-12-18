import pickle
from pathlib import Path

import netCDF4 as nc4
import numpy as np
import pytest
from pyproj.crs import CRS

from fiat.driver.netcdf import NetcdfReader, NetcdfWriter
from fiat.error import FIATDataError
from fiat.util import get_crs_repr


def test_netcdf(tmp_path: Path):
    # Open the dataset
    ds = NetcdfWriter(Path(tmp_path, "foo.nc"))

    # Assert some simple stuff
    assert ds.closed is False
    assert ds.size == 0


def test_netcdf_read(hazard_event_path: Path):
    # Open the dataset
    ds = NetcdfReader(hazard_event_path)

    # Assert that the properties return info and assert that the info is correct
    np.testing.assert_array_almost_equal(
        ds.profile.bounds,
        [0.0, 0.0, 10.0, 10.0],
    )
    assert ds.variables["data"].dtype == np.float32
    assert ds.profile.shape == (10, 10)
    assert ds.profile.shape_xy == (10, 10)  # Shocker
    assert get_crs_repr(ds.profile.crs) == "EPSG:4326"


def test_netcdf_read_crs(
    hazard_event_no_crs_path: Path,
    crs_4326: CRS,
):
    # Open a NetcdfReader
    ds = NetcdfReader(hazard_event_no_crs_path)

    # Assert some simple stuff
    assert ds.size == 1
    assert ds.reference is None  # Verify that there is no crs
    assert ds.profile.crs is None  # Cant induce from src and not set at reader level

    # Close the dataset
    ds.close()

    # Open with crs as input argument to set the crs at reader level
    ds = NetcdfReader(hazard_event_no_crs_path, crs="EPSG:4326")

    # Assert the crs
    assert isinstance(ds.profile.crs, CRS)
    assert get_crs_repr(ds.profile.crs) == "EPSG:4326"
    assert ds.reference is None  # Induces from layer still returns None

    # Or set directly on the profile
    ds.profile.crs_wkt = None
    assert ds.profile.crs is None
    ds.profile.crs_wkt = crs_4326.to_wkt()

    # Assert the crs
    assert get_crs_repr(ds.profile.crs) == "EPSG:4326"


def test_netcdf_read_transform(hazard_event_path: Path):
    # Open the dataset
    ds = NetcdfReader(hazard_event_path)

    # Assert default geotransform
    np.testing.assert_array_almost_equal(
        ds.profile.transform,
        (0.0, 1.0, 0.0, 10.0, 0.0, -1.0),
    )


def test_netcdf_read_no_fill_value(tmp_path: Path):
    # Create a dataset with a scalar and a spatial variable without a _FillValue
    p = Path(tmp_path, "foo.nc")
    src = nc4.Dataset(filename=p, mode="w")
    for name in ("lat", "lon"):
        src.createDimension(dimname=name, size=3)
        dim = src.createVariable(varname=name, datatype="f4", dimensions=(name,))
        dim[:] = np.arange(0.5, 3.0, 1.0)
    src.createVariable(varname="inp", datatype="i4", dimensions=())
    src.createVariable(varname="data", datatype="f4", dimensions=("lat", "lon"))
    src.createVariable(
        varname="filled", datatype="f4", dimensions=("lat", "lon"), fill_value=-1.0
    )
    src.close()

    # Without a fallback there is simply no nodata
    ds = NetcdfReader(p)
    assert ds.variables["inp"].nodata is None
    assert ds.variables["data"].nodata is None
    ds.close()

    # The fallback only applies to spatial variables without a fill value
    ds = NetcdfReader(p, nodata=-9999.0)
    assert ds.variables["inp"].nodata is None
    assert ds.variables["data"].nodata == -9999.0
    assert ds.variables["filled"].nodata == -1.0
    ds.close()


def test_netcdf_read_2d_xy_float32(tmp_path: Path):
    # A (SFINCS like) rotated grid: 2D x/y without dims of that name, float32
    # coordinates far from the origin and the crs only as an EPSG number
    p = Path(tmp_path, "foo.nc")
    src = nc4.Dataset(filename=p, mode="w")
    src.createDimension("n", 4)
    src.createDimension("m", 5)
    rows, cols = np.mgrid[0:4, 0:5] + 0.5
    for name, vals in (
        ("x", 486000 + 100 * cols - 6 * rows),
        ("y", 5642000 + 6 * cols + 100 * rows),
    ):
        var = src.createVariable(name, "f4", ("n", "m"), fill_value=-99999.0)
        var[:] = vals
    crs = src.createVariable("crs", "i4", ())
    crs.setncattr("epsg", np.int32(32630))
    zs = src.createVariable("zs", "f4", ("n", "m"), fill_value=-99999.0)
    zs.setncattr("coordinates", "x y")
    src.close()

    # Open the dataset
    ds = NetcdfReader(p)

    # Assert the profile, the crs and that the coordinates are not data
    assert ds.profile.shape == (4, 5)
    assert get_crs_repr(ds.profile.crs) == "EPSG:32630"
    assert ds.names == ["zs"]
    assert ds.variables["zs"].is_spatial
    ds.close()


@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        ({"crs_wkt": CRS.from_epsg(4326).to_wkt()}, "EPSG:4326"),
        ({"spatial_ref": CRS.from_epsg(4326).to_wkt()}, "EPSG:4326"),
        ({"epsg_code": "EPSG:3857"}, "EPSG:3857"),
        ({"epsg": 32630}, "EPSG:32630"),
        ({}, None),
    ],
)
def test_netcdf_read_crs_attrs(tmp_path: Path, attrs: dict, expected: str | None):
    # Create a dataset with a reference variable that holds the crs
    p = Path(tmp_path, "foo.nc")
    src = nc4.Dataset(filename=p, mode="w")
    for name in ("lat", "lon"):
        src.createDimension(dimname=name, size=3)
        dim = src.createVariable(varname=name, datatype="f4", dimensions=(name,))
        dim[:] = np.arange(0.5, 3.0, 1.0)
    src.createVariable(varname="spatial_ref", datatype="i4").setncatts(attrs)
    src.close()

    # Open the dataset
    ds = NetcdfReader(p)

    # Assert the crs, the first one that is available is used
    if expected is None:
        assert ds.profile.crs is None
    else:
        assert get_crs_repr(ds.profile.crs) == expected
    ds.close()


def test_netcdf_read_rotated(
    hazard_event_rotated_path: Path,
    hazard_event_transform_rotated: tuple,
):
    # Open the dataset, a grid with 2D coordinates
    ds = NetcdfReader(hazard_event_rotated_path)

    # Assert the profile and that the coordinates are not data
    assert ds.profile.is_rotated
    assert ds.profile.shape == (10, 10)
    np.testing.assert_allclose(ds.profile.transform, hazard_event_transform_rotated)
    assert get_crs_repr(ds.profile.crs) == "EPSG:4326"
    assert ds.names == ["data"]
    assert ds.variables["data"].is_spatial
    assert ds.spatial_dims == ("y", "x")
    ds.close()


def test_netcdf_read_rotated_fail(hazard_event_rotated_tmp_path: Path):
    # Move a cell, so the coordinates are not on a regular grid
    with nc4.Dataset(hazard_event_rotated_tmp_path, "r+") as ds:
        ds["xc"][5, 5] += 0.2

    # Assert the error
    with pytest.raises(FIATDataError, match="affine"):
        NetcdfReader(hazard_event_rotated_tmp_path)


def test_netcdf_read_rotated_dims_fail(tmp_path: Path):
    # Create a dataset with 2D coordinates that have a different dimension order
    p = Path(tmp_path, "foo.nc")
    with nc4.Dataset(filename=p, mode="w") as src:
        src.createDimension(dimname="y", size=3)
        src.createDimension(dimname="x", size=3)
        src.createVariable(varname="yc", datatype="f4", dimensions=("y", "x"))
        src.createVariable(varname="xc", datatype="f4", dimensions=("x", "y"))
        src.createVariable(varname="data", datatype="f4", dimensions=("y", "x"))

    # Assert the error
    with pytest.raises(FIATDataError, match="should have the same dimensions"):
        NetcdfReader(p)


def test_netcdf_load(hazard_event_path: Path):
    # Open the dataset
    ds = NetcdfReader(hazard_event_path)
    band = ds.variables["data"]

    # A windowed read returns only that window
    window = slice(0, 5), slice(0, 5)
    data = band.load(*window)
    assert data.shape == (5, 5)

    # Hold a window in memory and have it served from the cache
    held = band.load(*window)
    np.testing.assert_array_equal(band[*window], held)


def test_netcdf_load_non_spatial(exposure_grid_cat_path: Path):
    # Open the dataset
    ds = NetcdfReader(exposure_grid_cat_path)
    var = ds.variables["exposure_values"]

    # A non spatial variable is always read in full, a window is ignored
    data = var.load(slice(0, 2), slice(0, 2))
    np.testing.assert_array_equal(data, [0, 5000, 3000])
    np.testing.assert_array_equal(var.data, [0, 5000, 3000])


def test_netcdf_load_rotated(hazard_event_rotated_path: Path):
    # Load a window, also of a constant layer
    ds = NetcdfReader(hazard_event_rotated_path)
    ds.add_constant("dur", 3.0)
    ds.load(slice(1, 3), slice(2, 5))

    # Assert the shape of the windows
    assert ds.variables["data"].data.shape == (2, 3)
    assert ds.variables["dur"].data.shape == (2, 3)
    ds.close()


def test_netcdf_get_attr(tmp_path: Path):
    # Create a minimal dataset with a global attribute
    p = Path(tmp_path, "foo.nc")
    src = nc4.Dataset(filename=p, mode="w")
    for name in ("lat", "lon"):
        src.createDimension(dimname=name, size=3)
        dim = src.createVariable(varname=name, datatype="f4", dimensions=(name,))
        dim[:] = np.arange(0.5, 3.0, 1.0)
    src.setncattr("title", "foo")
    src.close()

    # Open the dataset
    ds = NetcdfReader(p)

    # Assert the attribute getters
    assert ds.get_attr("title") == "foo"
    assert ds.get_attr_lazy("title") == "foo"
    # The lazy getter is forgiving
    assert ds.get_attr_lazy("bar") is None


def test_netcdf_variable_attr(exposure_grid_cat_path: Path):
    # Open the dataset
    ds = NetcdfReader(exposure_grid_cat_path)
    var = ds.variables["exposure"]

    # Assert the attribute getters
    assert var.get_attr("type") == "categorized"
    assert var.get_attr_lazy("type") == "categorized"
    # The lazy getter is forgiving
    assert var.get_attr_lazy("foo") is None


def test_netcdf_variable_data(exposure_grid_cat_path: Path):
    # Open the dataset and load the data
    ds = NetcdfReader(exposure_grid_cat_path)
    var = ds.variables["exposure"]
    var.load()

    # Assert the loaded data
    assert var.nodata == 0
    assert var.data.shape == (10, 10)
    assert var[0, 1] == 1
    assert var[1, 5] == 2

    # Set new data of the same shape
    new = np.ones((10, 10), dtype=var.data.dtype)
    var.data = new
    assert var.data is new

    # Setting data of another shape is not allowed
    with pytest.raises(AssertionError):
        var.data = np.ones((5, 5), dtype=var.data.dtype)


def test_netcdf_variable_dim(exposure_grid_cat_path: Path):
    # Open the dataset
    ds = NetcdfReader(exposure_grid_cat_path)

    # Assert the dimensions of the variables
    assert ds.variables["exposure"].has_as_dim("lat")
    assert not ds.variables["exposure"].has_as_dim("exposure_cat")
    assert ds.variables["exposure_values"].has_as_dim("exposure_cat")
    assert not ds.variables["exposure_values"].has_as_dim("lat")


def test_netcdf_variable_is_spatial(exposure_grid_cat_path: Path):
    # Open the dataset
    ds = NetcdfReader(exposure_grid_cat_path)

    # Assert the spatial flag
    assert ds.names == ["exposure", "exposure_values", "exposure_values2"]
    assert ds.variables["exposure"].is_spatial
    assert not ds.variables["exposure_values"].is_spatial


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # all-nodata cell in expected
def test_netcdf_variable_reduce(hazard_time_path: Path):
    # Open the dataset
    ds = NetcdfReader(hazard_time_path)
    var = ds.variables["data"]
    raw = ds.src.variables["data"][:]
    raw = np.where(raw == -9999.0, np.nan, raw)

    # Without a reduction the variable is flagged and skipped on load
    assert var.extra_dims == ("time", "ens")
    assert var.needs_reduce
    ds.load()
    assert var.data is None

    # Loading it directly raises, as there is no reduction to apply
    with pytest.raises(FIATDataError, match="set 'reduce'"):
        var.load()

    # One reducer for all the dimensions, nodata ignored and kept where all nodata
    var.set_reduce("max")
    out = var.load()
    expected = np.nanmax(raw, axis=(0, 3))
    expected[0, 0] = -9999.0
    np.testing.assert_array_equal(out, expected)
    assert out.dtype == np.float32

    # A reducer or index per dimension, the index is negative here
    var.set_reduce({"time": "mean", "ens": -1})
    out = var.load()
    expected = np.nanmean(raw[..., -1], axis=0)
    expected[0, 0] = -9999.0
    np.testing.assert_allclose(out, expected)
    ds.close()


def test_netcdf_variable_reduce_plain(hazard_time_path: Path):
    # Open the dataset
    ds = NetcdfReader(hazard_time_path)
    var = ds.variables["plain"]

    # Nothing to reduce for a variable with only spatial dimensions
    var.set_reduce("max")
    assert not var.needs_reduce
    assert var.load().shape == (3, 3)
    ds.close()


def test_netcdf_variable_reduce_window(hazard_time_path: Path):
    # Open the dataset
    ds = NetcdfReader(hazard_time_path)
    var = ds.variables["data"]
    var.set_reduce({"time": 1, "ens": "sum"})

    # A window is applied on the spatial dimensions, not on the first dimensions
    full = var.load()
    out = var.load(slice(1, 3), slice(0, 2))
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(out, full[1:3, 0:2])
    ds.close()


def test_netcdf_state_error(hazard_event_path: Path):
    # Open the dataset
    ds = NetcdfReader(hazard_event_path)

    # The read driver has no write methods (reader/writer are now separate)
    assert not hasattr(ds, "create_spatial_dims")

    # Get e.g. the geotransform
    assert len(ds.profile.transform) == 6  # Affine
    # Now close the dataset
    ds.close()

    # Assert that asking for the size now errors
    with pytest.raises(ValueError, match="Invalid operation on a closed file"):
        _ = ds.size


def test_netcdf_write(tmp_path: Path, crs_4326: CRS):
    p = Path(tmp_path, "foo.nc")  # Make a path
    # Open the dataset
    ds = NetcdfWriter(p)

    # Assert the state
    assert ds.closed is False

    # Create the dimensions
    ds.create_spatial_dims(
        lats=np.arange(0.5, 2.6, 0.5),
        lons=np.arange(0.5, 3.6, 0.5),
    )

    # Assert the information
    assert ds.profile.shape == (5, 7)
    assert ds.profile.shape_xy == (7, 5)  # har
    assert ds.size == 0

    # Source crs is None
    assert ds.profile.crs is None
    ds.set_spatial_ref(crs_4326)

    # Assert the crs
    assert get_crs_repr(ds.profile.crs) == "EPSG:4326"
    # Close and assert the file is present
    ds.close()
    assert p.is_file()


def test_netcdf_write_window(tmp_path: Path, crs_4326: CRS):
    # write_window mirrors the GeoTIFF API and fans out across variables
    p = Path(tmp_path, "win.nc")
    ds = NetcdfWriter(p, compression="zlib", complevel=4)
    lats = np.arange(0.5, 4.5, 1.0)  # 4 rows
    lons = np.arange(0.5, 5.5, 1.0)  # 5 cols
    ds.create_spatial_dims(lats=lats, lons=lons)
    ds.set_spatial_ref(crs_4326)
    ds.create_spatial_variable("a")
    ds.create_spatial_variable("b")

    # Two bands written as one (bands, h, w) window
    ny, nx = len(lats), len(lons)
    data = np.stack(
        [np.arange(ny * nx, dtype="f4").reshape(ny, nx), np.ones((ny, nx), "f4")]
    )
    ds.write_window((0, 0), data)
    ds.close()

    with NetcdfReader(p) as r:
        np.testing.assert_array_equal(r.variables["a"].load(), data[0])
        np.testing.assert_array_equal(r.variables["b"].load(), data[1])


def test_netcdf_write_rotated(
    tmp_path: Path,
    crs_4326: CRS,
    hazard_event_transform_rotated: tuple,
):
    # Write a rotated grid
    p = Path(tmp_path, "rotated.nc")
    ds = NetcdfWriter(p)
    ds.create_rotated_dims(hazard_event_transform_rotated, (10, 10))
    ds.set_spatial_ref(crs_4326)
    ds.create_spatial_variable("data")
    ds.close()

    # Assert that it reads back as the same rotated grid
    with NetcdfReader(p) as r:
        assert r.profile.is_rotated
        np.testing.assert_allclose(r.profile.transform, hazard_event_transform_rotated)
        assert r.variables["data"].get_attr("coordinates") == "xc yc"


def test_netcdf_reduce(hazard_event_path: Path):
    # Open the dataset
    ds = NetcdfReader(hazard_event_path)

    # Assert some simple stuff
    assert ds.size == 1

    # Reduce/ dump using pickle
    dump = pickle.dumps(ds)
    assert isinstance(dump, bytes)

    # Rebuild using pickle
    obj = pickle.loads(dump)
    # Number of bands should be the same
    assert obj.size == 1


def test_reader_attrs_from_file(hazard_event_path: Path):
    # The attributes are those of the file
    ds = NetcdfReader(hazard_event_path)
    assert ds.variables["data"].get_attr("type") == "water_depth"
    assert ds.variables["data"].get_attr_lazy("type") == "water_depth"
    assert ds.variables["data"].get_attr_lazy("foo") is None


def test_reader_add_constant(hazard_event_path: Path):
    # Add a constant layer
    ds = NetcdfReader(hazard_event_path)
    ds.add_constant("dur", 3.0)

    # Assert the constant layer
    assert "dur" in ds.names
    assert ds.size == 2
    assert ds[1] is ds.variables["dur"]
    var = ds.variables["dur"]
    assert var.is_spatial
    assert var.nodata is None
    assert var.dims == (ds.ydim.name, ds.xdim.name)
    # A constant layer has no attributes
    assert var.get_attr_lazy("type") is None
    with pytest.raises(AttributeError):
        var.get_attr("type")
    assert not var.has_as_dim("y")
    np.testing.assert_array_equal(
        var.load(slice(0, 2), slice(0, 3)),
        np.full((2, 3), 3.0),
    )
    assert var.load().shape == (10, 10)
    assert var.load().dtype == np.float32


def test_reader_pickle_keeps_constants(hazard_event_path: Path):
    # Open the dataset with a constant layer
    ds = NetcdfReader(hazard_event_path)
    ds.add_constant("dur", 3.0)

    # Rebuild using pickle
    obj = pickle.loads(pickle.dumps(ds))

    # Assert the constant layer survived
    assert obj.names == ["data", "dur"]
    np.testing.assert_array_equal(
        obj.variables["dur"].load(slice(0, 2), slice(0, 2)),
        np.full((2, 2), 3.0),
    )


def test_reader_pickle_keeps_nodata(tmp_path: Path):
    # A spatial variable without a _FillValue, only the reader has a nodata value
    p = Path(tmp_path, "foo.nc")
    src = nc4.Dataset(filename=p, mode="w")
    for name in ("lat", "lon"):
        src.createDimension(dimname=name, size=3)
        dim = src.createVariable(varname=name, datatype="f4", dimensions=(name,))
        dim[:] = np.arange(0.5, 3.0, 1.0)
    src.createVariable(varname="data", datatype="f4", dimensions=("lat", "lon"))
    src.close()
    ds = NetcdfReader(p, nodata=-9999.0)

    # Rebuild using pickle
    obj = pickle.loads(pickle.dumps(ds))

    # Assert the nodata value is kept
    assert obj.variables["data"].nodata == -9999.0


def test_variable_set_nodata_pickle(hazard_time_path: Path):
    # The nodata is a fallback, a variable with a fill value keeps its own
    ds = NetcdfReader(hazard_time_path)
    ds.variables["plain"].set_nodata(-1.0)
    ds.variables["data"].set_nodata(-2.0)
    assert ds.variables["plain"].nodata == -1.0
    assert ds.variables["data"].nodata == -9999.0

    # Rebuild using pickle
    obj = pickle.loads(pickle.dumps(ds))

    # Assert the nodata values are kept
    assert obj.variables["plain"].nodata == -1.0
    assert obj.variables["data"].nodata == -9999.0


def test_reader_pickle_keeps_reduction(hazard_time_path: Path):
    # Set the reduction of a variable
    ds = NetcdfReader(hazard_time_path)
    ds.variables["data"].set_reduce({"time": "min", "ens": 0})

    # Rebuild using pickle
    obj = pickle.loads(pickle.dumps(ds))

    # Assert the reduction is kept
    assert obj.variables["data"].reduce == {"time": "min", "ens": 0}
    np.testing.assert_array_equal(
        obj.variables["data"].load(),
        ds.variables["data"].load(),
    )
    ds.close()
    obj.close()
