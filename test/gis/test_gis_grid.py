from pathlib import Path

import netCDF4 as nc4
import numpy as np
import pytest
from pyproj import Transformer

from fiat.driver import NetcdfReader
from fiat.gis.grid import default_transform, reproject, transform_bounds
from fiat.open import open_grid
from fiat.util import get_crs_repr


def test_default_transform(hazard_event_repr: NetcdfReader):
    # Assert the current transform
    shape = hazard_event_repr.profile.shape_xy
    transform = hazard_event_repr.profile.transform
    assert transform == (0.0, 1.0, 0.0, 10.0, 0.0, -1.0)

    # Call the function
    gtf, w, h = default_transform(
        transform=hazard_event_repr.profile.transform,
        width=shape[0],
        height=shape[1],
        transformer=Transformer.from_crs(
            hazard_event_repr.profile.crs,
            "EPSG:3857",
            always_xy=True,
        ),
        n_samples=21,
    )
    # Assert the output
    np.testing.assert_array_almost_equal(
        gtf,
        (0.0, 111605, 0.0, 1118890, 0.0, -111605),
        decimal=0,
    )
    assert w == 10  # Shocker
    assert h == 10


def test_default_transform_rotated(hazard_event_rotated_data: NetcdfReader):
    # Call the function for a rotated grid
    gtf, w, h = default_transform(
        transform=hazard_event_rotated_data.profile.transform,
        width=10,
        height=10,
        transformer=Transformer.from_crs("EPSG:4326", "EPSG:4326"),
    )

    # Assert the output, north-up and covering the rotated extent
    assert gtf[2] == 0.0
    assert gtf[4] == 0.0
    bounds = hazard_event_rotated_data.profile.bounds
    assert gtf[0] == pytest.approx(bounds[0])
    assert gtf[3] == pytest.approx(bounds[3])
    assert gtf[0] + gtf[1] * w == pytest.approx(bounds[2], abs=gtf[1])
    assert gtf[3] + gtf[5] * h == pytest.approx(bounds[1], abs=gtf[1])


def test_reproject(tmp_path: Path, hazard_event_repr: NetcdfReader):
    # Assert the current state
    assert get_crs_repr(hazard_event_repr.profile.crs) == "EPSG:4326"
    np.testing.assert_array_almost_equal(
        hazard_event_repr.profile.bounds,
        (0, 0, 10.0, 10.0),
    )

    # Call the function
    ds = reproject(hazard_event_repr, dst_crs="EPSG:3857", output_dir=tmp_path)

    # Assert the output
    assert get_crs_repr(ds.profile.crs) == "EPSG:3857"
    np.testing.assert_array_almost_equal(
        ds.profile.bounds,
        (7.275958e-12, 2.843901e03, 1.116046e06, 1.118890e06),
        decimal=1,
    )


def test_reproject_no_nodata(tmp_path: Path, hazard_event_path: Path):
    # Strip the _FillValue of the data variable
    src = Path(tmp_path, "no_fill.nc")
    with nc4.Dataset(hazard_event_path) as ds_in, nc4.Dataset(src, "w") as ds_out:
        ds_out.setncatts(ds_in.__dict__)
        for name, dim in ds_in.dimensions.items():
            ds_out.createDimension(name, len(dim))
        for name, var in ds_in.variables.items():
            attrs = {k: v for k, v in var.__dict__.items() if k != "_FillValue"}
            new = ds_out.createVariable(name, var.dtype, var.dimensions)
            new.setncatts(attrs)
            new[:] = var[:]
    reader = NetcdfReader(src)
    assert reader.variables["data"].nodata is None

    # Reprojecting works and keeps the data
    ds = reproject(reader, dst_crs="EPSG:3857", output_dir=tmp_path)
    assert ds.variables["data"].nodata is None
    assert np.isfinite(ds.variables["data"].load()).any()


def test_reproject_int_no_nodata(tmp_path: Path, hazard_event_path: Path):
    # Store the data variable as integers without a _FillValue
    src = Path(tmp_path, "int_no_fill.nc")
    with nc4.Dataset(hazard_event_path) as ds_in, nc4.Dataset(src, "w") as ds_out:
        ds_out.setncatts(ds_in.__dict__)
        for name, dim in ds_in.dimensions.items():
            ds_out.createDimension(name, len(dim))
        for name, var in ds_in.variables.items():
            attrs = {k: v for k, v in var.__dict__.items() if k != "_FillValue"}
            dtype = np.int16 if name == "data" else var.dtype
            new = ds_out.createVariable(name, dtype, var.dimensions)
            new.setncatts(attrs)
            new[:] = np.round(var[:]).astype(dtype) if name == "data" else var[:]
    reader = NetcdfReader(src)
    assert reader.variables["data"].nodata is None

    # Reprojecting keeps the integer data, without a nodata value
    ds = reproject(reader, dst_crs="EPSG:3857", output_dir=tmp_path)
    data = ds.variables["data"].load()
    assert ds.variables["data"].nodata is None
    assert data.dtype == np.int16
    assert data.min() >= 0


def test_reproject_from_rotated(
    tmp_path: Path,
    hazard_event_repr: NetcdfReader,
    hazard_event_rotated_data: NetcdfReader,
):
    # Call the function with the rotated grid as source
    ds = reproject(
        hazard_event_rotated_data,
        dst_crs="EPSG:4326",
        dst_gtf=hazard_event_repr.profile.transform,
        dst_height=10,
        dst_width=10,
        output_dir=tmp_path,
    )

    # Assert the output, a grid that is not rotated with the nearest values
    assert not ds.profile.is_rotated
    np.testing.assert_allclose(
        ds.variables["data"].load()[2:-2, 2:-2],
        hazard_event_repr.variables["data"].load()[2:-2, 2:-2],
        atol=0.7,
    )


def test_reproject_keeps_attributes(tmp_path: Path, hazard_event_repr: NetcdfReader):
    # Call the function
    ds = reproject(hazard_event_repr, dst_crs="EPSG:3857", output_dir=tmp_path)

    # Assert the attributes of the source variable are copied
    assert ds.variables["data"].get_attr("type") == "water_depth"
    assert ds.variables["data"].get_attr("grid_mapping") == "spatial_ref"


def test_reproject_keeps_attributes_risk(tmp_path: Path, hazard_risk_path: Path):
    # Call the function
    ds = reproject(
        open_grid(hazard_risk_path), dst_crs="EPSG:3857", output_dir=tmp_path
    )

    # Assert the attributes of every source variable are copied
    for name, rp in zip(ds.names, [2, 5, 10, 25]):
        assert ds.variables[name].get_attr("type") == "water_depth"
        assert int(ds.variables[name].get_attr("rp")) == rp


def test_reproject_skips_constants(tmp_path: Path, hazard_event_path: Path):
    # Open the dataset with a constant layer
    src = open_grid(hazard_event_path)
    src.add_constant("dur", 3.0)

    # Call the function
    ds = reproject(src, dst_crs="EPSG:3857", output_dir=tmp_path)

    # Assert the output, the constant layers are not part of the new reader
    assert ds.names == ["data"]
    assert "dur" not in ds.src.variables
    assert ds.variables["data"].get_attr("type") == "water_depth"


def test_reproject_skips_unreduced(tmp_path: Path, hazard_time_path: Path):
    # Open the dataset, the data variable has dimensions that are not reduced
    src = NetcdfReader(hazard_time_path)

    # Call the function
    ds = reproject(src, dst_crs="EPSG:3857", output_dir=tmp_path)

    # Assert the output, the variable that can not be used is not in the new reader
    assert ds.names == ["plain"]

    # Reduce the dimensions and call the function again
    src.variables["data"].set_reduce("max")
    output_dir = Path(tmp_path, "reduced")
    output_dir.mkdir()
    ds = reproject(src, dst_crs="EPSG:3857", output_dir=output_dir)

    # Assert the output
    assert ds.names == ["data", "plain"]
    assert ds.variables["data"].dims == ("lat", "lon")


def test_reproject_resample(tmp_path: Path, hazard_event_repr: NetcdfReader):
    # Assert the current state
    assert get_crs_repr(hazard_event_repr.profile.crs) == "EPSG:4326"
    np.testing.assert_array_almost_equal(
        hazard_event_repr.profile.bounds,
        (0, 0, 10.0, 10.0),
    )
    assert hazard_event_repr.profile.shape == (10, 10)

    # Setup the gtf
    gtf = list(hazard_event_repr.profile.transform)
    gtf[1] = 2.0
    gtf[5] = -2.0

    # Call the function
    ds = reproject(
        hazard_event_repr,
        dst_crs="EPSG:4326",
        dst_gtf=gtf,
        dst_height=5,
        dst_width=5,
        output_dir=tmp_path,
    )

    # Assert the output
    assert get_crs_repr(ds.profile.crs) == "EPSG:4326"
    np.testing.assert_array_almost_equal(
        ds.profile.bounds,
        (0, 0, 10.0, 10.0),
    )
    assert ds.profile.shape == (5, 5)


def test_reproject_to_rotated(
    tmp_path: Path,
    hazard_event_repr: NetcdfReader,
    hazard_event_rotated_data: NetcdfReader,
):
    # Call the function with the rotated grid as target
    ds = reproject(
        hazard_event_repr,
        dst_crs="EPSG:4326",
        dst_gtf=hazard_event_rotated_data.profile.transform,
        dst_height=10,
        dst_width=10,
        output_dir=tmp_path,
    )

    # Assert the output, a rotated grid with the nearest values
    assert ds.profile.is_rotated
    assert ds.variables["data"].get_attr("coordinates") == "xc yc"
    np.testing.assert_allclose(
        ds.profile.transform,
        hazard_event_rotated_data.profile.transform,
    )
    # (the corners of the rotated grid are outside the source)
    np.testing.assert_allclose(
        ds.variables["data"].load()[3:-3, 3:-3],
        hazard_event_rotated_data.variables["data"].load()[3:-3, 3:-3],
        atol=0.7,
    )


def test_transform_bounds(hazard_event_repr: NetcdfReader):
    # Call the function
    b = transform_bounds(
        bounds=hazard_event_repr.profile.bounds,
        transformer=Transformer.from_crs(
            hazard_event_repr.profile.crs,
            "EPSG:3857",
            always_xy=True,
        ),
    )

    # Assert the output
    np.testing.assert_array_almost_equal(
        # Last number should match the y-origin of the default transform test
        b,
        (0.0, 0.0, 1113195, 1118890),
        decimal=0,
    )
