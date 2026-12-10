"""Some helper functions for creating the test data."""

import re
from pathlib import Path

import netCDF4 as nc4
import numpy as np
from pyproj.crs import CRS

from fiat.driver import fgb

DATA_DIR = Path(__file__).parent

# Rotation (counter clockwise) of the rotated test data, around the centre of the
# (0, 10) test domain
ROTATION_DEG = 15.0
ROTATION_CENTER = 5.0

# Exposure attribute columns and their FlatGeobuf ColumnType codes.
fields = {
    "object_id": fgb.CT_INT,
    "object_name": fgb.CT_STRING,
    "elevation": fgb.CT_DOUBLE,
}


def _impact_fields(types: tuple[str, ...]) -> dict:
    """Create the curve and maximum value columns per impact type."""
    out = {}
    for t in types:
        out[f"fn_{t}_structure"] = fgb.CT_STRING
        out[f"max_{t}_structure"] = fgb.CT_DOUBLE
    return out


def _polygon_wkt_to_arrays(wkt: str):
    """Parse a POLYGON WKT into flat ``xy`` coords and ring ``ends``."""
    body = wkt[wkt.index("(") + 1 : wkt.rindex(")")]
    xy = []
    ends = []
    for ring in re.findall(r"\(([^()]*)\)", body):
        for pair in ring.split(","):
            x, y = pair.split()
            xy.append(float(x))
            xy.append(float(y))
        ends.append(len(xy) // 2)
    return xy, ends


def rotate_xy(x, y) -> tuple[np.ndarray, np.ndarray]:
    """Rotate coordinates around the centre of the test domain."""
    cos, sin = np.cos(np.radians(ROTATION_DEG)), np.sin(np.radians(ROTATION_DEG))
    x, y = np.asarray(x) - ROTATION_CENTER, np.asarray(y) - ROTATION_CENTER
    return ROTATION_CENTER + cos * x - sin * y, ROTATION_CENTER + sin * x + cos * y


def fgb_writer(
    path: Path,
    name: str,
    geoms,
    epsg: int | None = None,
    types: tuple[str, ...] = ("damage",),
    rotate: bool = False,
):
    """Write a set of polygon WKTs to a FlatGeobuf file.

    Every impact type gets its own curve and maximum value column; the maximum
    value of the n-th impact type is ``10**-n`` times that of the first. With
    ``rotate`` the geometries are rotated like the rotated grids.
    """
    # Parse the crs
    crs_wkt, crs_org, crs_code = "", "", 0
    if epsg is not None:
        crs = CRS.from_epsg(code=epsg)
        crs_wkt = crs.to_wkt()
        crs_org, crs_code = "EPSG", epsg

    # Setup the writer
    columns = fields | _impact_fields(types)
    writer = fgb.FlatGeobufWriter(
        path.as_posix(),
        col_names=list(columns.keys()),
        col_types=list(columns.values()),
        geom_type=fgb.GT_POLYGON,
        name=name,
        crs_wkt=crs_wkt,
        crs_org=crs_org,
        crs_code=crs_code,
    )

    # Loop through the geometries and translate them to arrays in order to write them
    for idx, wkt in enumerate(geoms):
        dmc = "struct_1" if (idx + 1) % 2 != 0 else "struct_2"
        xy, ends = _polygon_wkt_to_arrays(wkt)
        if rotate:
            xy = np.stack(rotate_xy(xy[::2], xy[1::2]), axis=1).ravel().tolist()
        values = [idx + 1, f"fp_{idx + 1}", 0.0]
        for n, _ in enumerate(types):
            values += [dmc, (idx + 1) * 1000.0 / 10**n]
        writer.add_feature(
            xy,
            ends,
            None,
            values,
        )

    # Wrap it up
    writer.finalize()


def netcdf_handle(
    fname: Path | str,
) -> nc4.Dataset:
    """Simply create netcdf files."""
    # Open the file
    ds = nc4.Dataset(
        filename=Path(DATA_DIR, fname),
        mode="w",
    )
    return ds


def netcdf_dimension(
    ds,
    name: str,
    values: np.ndarray | list,
    dtype: str = "f4",
) -> None:
    """Create a dimensions."""
    # Create the dimension
    ds.createDimension(dimname=name, size=len(values))
    # Setup the variable
    dim = ds.createVariable(
        varname=name,
        datatype=dtype,
        dimensions=(name,),
    )
    dim[:] = values


def netcdf_spatial_dimensions(
    ds: nc4.Dataset,
    lats: np.ndarray,
    lons: np.ndarray,
    crs: CRS | str | None = None,
    rotate: bool = False,
) -> None:
    """Create the spatial dimensions.

    With ``rotate`` the grid is rotated (see ``rotate_xy``): the dimensions are
    ``y`` and ``x`` with the 2D cell centre coordinates ``yc`` and ``xc``.
    """
    ydim_name, xdim_name = ("y", "x") if rotate else ("lat", "lon")
    ds.createDimension(ydim_name, len(lats))
    ds.createDimension(xdim_name, len(lons))
    lats, lons = np.sort(lats)[::-1], np.sort(lons)
    if rotate:
        for name, vals in zip(("xc", "yc"), rotate_xy(*np.meshgrid(lons, lats))):
            ds.createVariable(name, "f8", ("y", "x"))[:] = vals
    else:
        ds.createVariable("lat", "f4", ("lat",))[:] = lats
        ds.createVariable("lon", "f4", ("lon",))[:] = lons

    if crs is None:
        return ds

    # Ensure typing
    if not isinstance(crs, CRS):
        crs = CRS.from_user_input(crs)

    reference = ds.createVariable("spatial_ref", datatype="i4")
    reference.setncatts({"x_dim": xdim_name, "y_dim": ydim_name})
    reference.setncatts(
        {
            "crs_wkt": crs.to_wkt(),
            "spatial_ref": crs.to_wkt(),
        }
    )


def netcdf_spatial_variable(
    ds: nc4.Dataset,
    name: str,
    dtype: str = "f4",
    fill_value: float | int = -9999,
) -> nc4.Variable:
    """Simply create a spatial netcdf variable in a dataset."""
    rotated = "xc" in ds.variables
    data = ds.createVariable(
        varname=name,
        datatype=dtype,
        dimensions=("y", "x") if rotated else ("lat", "lon"),
        fill_value=fill_value,
    )
    if rotated:
        data.setncattr("coordinates", "xc yc")

    # Check if there is a spatial reference present
    if "spatial_ref" in ds.variables:
        data.setncattr("grid_mapping", "spatial_ref")
    return data


def netcdf_variable(
    ds: nc4.Dataset,
    name: str,
    dims: tuple[str, ...],
    dtype: str = "f4",
    fill_value: float | int = -9999,
) -> nc4.Variable:
    """Simply create a netcdf variable in a dataset."""
    data = ds.createVariable(
        varname=name,
        datatype=dtype,
        dimensions=dims,
        fill_value=fill_value,
    )
    # Return the variable
    return data
