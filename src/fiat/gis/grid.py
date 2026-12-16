"""Only raster methods for FIAT."""

import math
from pathlib import Path

import netCDF4 as nc4
import numpy as np
from pyproj import Transformer
from pyproj.crs import CRS
from scipy.interpolate import RegularGridInterpolator

from fiat.driver import ConstantVariable, NetcdfReader, NetcdfWriter
from fiat.util import is_rotated


def transform_bounds(
    bounds: tuple[float, float, float, float],
    transformer: Transformer,
) -> tuple[float, float, float, float]:
    """Calculate the bounds in another projection.

    Parameters
    ----------
    bounds : tuple[float, float, float, float]
        The current bounds.
    transformer : Transformer
        The coordinate transformer.

    Returns
    -------
    tuple[float, float, float, float]
        The resulting bounds.
    """
    # Create the corners
    x_c = [bounds[0], bounds[2], bounds[0], bounds[2]]
    y_c = [bounds[1], bounds[1], bounds[3], bounds[3]]
    # Transform the corners
    x_c, y_c = transformer.transform(x_c, y_c)
    # Return the max extent
    return min(x_c), min(y_c), max(x_c), max(y_c)


def default_transform(
    transform: tuple[float, ...],
    width: int,
    height: int,
    transformer: Transformer,
    n_samples: int = 21,
) -> tuple[tuple[float, ...], int, int]:
    """Create a suggestion for the default transform.

    The function is close but not the same as GDAL's SuggestedWarpOutput.

    Parameters
    ----------
    transform : tuple[float, ...]
        The geotransform of the source data, which may be rotated. The suggested
        geotransform is always north-up.
    width : int
        The width of the source data
    height : int
        The height of the source data.
    transformer : Transformer
        The coordinates transformer mapping one system to another.
    n_samples : int, optional
        The number of samples along the edges, by default 21

    Returns
    -------
    tuple[tuple[float, ...], int, int]
        The resulting geotransform, width & height in the targer coordinate system.
    """
    originx, dx, xrot, originy, yrot, dy = transform

    # Create the sample points along the axes (in pixel space)
    samples_lon = np.linspace(0, width, n_samples)
    samples_lat = np.linspace(0, height, n_samples)
    cols = np.concatenate(
        [
            samples_lon,  # Origin horizontal
            np.zeros_like(samples_lat),  # Origin vertical
            samples_lon,  # Opposed horizontal
            np.full_like(samples_lat, width),  # Opposed vertical
        ]
    )
    rows = np.concatenate(
        [
            np.zeros_like(samples_lon),
            samples_lat,
            np.full_like(samples_lon, height),
            samples_lat,
        ]
    )
    xs = originx + cols * dx + rows * xrot
    ys = originy + cols * yrot + rows * dy

    # Transform all the samples for possibly the full extent
    xt, yt = transformer.transform(xs, ys)
    # Get the maximum extend
    xmin = float(np.min(xt))
    xmax = float(np.max(xt))
    ymin = float(np.min(yt))
    ymax = float(np.max(yt))

    # The inner distance based on the origin and opposing corner diagonally
    origin_t = transformer.transform(originx, originy)
    opposed_t = transformer.transform(
        originx + width * dx + height * xrot,
        originy + width * yrot + height * dy,
    )
    dst_diag_inner = math.hypot(opposed_t[0] - origin_t[0], opposed_t[1] - origin_t[1])

    # Get the number of cells in diagonally (even though its not rounded)
    ncells = math.hypot(width, height)

    # First estimate of the destination resolution
    dst_res = dst_diag_inner / ncells
    # Get the first width and height estimate
    # dst_width = max(1, int((xmax - xmin) / dst_res + 0.5))
    # dst_height = max(1, int((ymax - ymin) / dst_res + 0.5))
    # # Get the resolution in both x and y direction
    # dst_res_x = (xmax - xmin) / dst_width
    # dst_res_y = (ymax - ymin) / dst_height
    # # Get max of the two as the final resolution
    # dst_res = max(dst_res_x, dst_res_y)

    # Set the output transform and the width and height
    dst_transform = (xmin, dst_res, 0.0, ymax, 0.0, -dst_res)
    dst_width = max(1, int((xmax - xmin) / dst_res + 0.5))
    dst_height = max(1, int((ymax - ymin) / dst_res + 0.5))

    return dst_transform, dst_width, dst_height


def reproject(
    ds: NetcdfReader,
    dst_crs: CRS | str,
    dst_gtf: list | tuple = None,
    dst_width: int = None,
    dst_height: int = None,
    method: str = "nearest",
    output_dir: Path | str = None,
) -> NetcdfReader:
    """Reproject (warp) a grid.

    Parameters
    ----------
    ds : NetcdfReader
        Input object.
    dst_crs : CRS | str
        Coodinates reference system (projection). An accepted format is: `EPSG:3857`.
    dst_gtf : list | tuple, optional
        The geotransform of the warped dataset. Must be defined in the same
        coordinate reference system as dst_crs. When defined, its only used when
        both 'dst_width' and 'dst_height' are defined.
    dst_width : int, optional
        The width of the warped dataset in pixels.
    dst_height : int, optional
        The height of the warped dataset in pixels.
    method : str, optional
        Resampling method during warping.
    output_dir : Path | str, optional
        Output directory. If not defined, if will be inferred from the input object.

    Returns
    -------
    NetcdfReader
        Output object. A lazy reading of the just creating raster file.
    """
    # Set the output path
    output_dir = Path(output_dir or ds.path.parent)
    write_path = Path(output_dir, f"{ds.path.stem}_repr.nc")

    # Setup the transformer
    transformer = Transformer.from_crs(ds.profile.crs, dst_crs, always_xy=True)
    inverse_transformer = Transformer.from_crs(dst_crs, ds.profile.crs, always_xy=True)

    # Calculate default transform if info is missing
    if any(item is None for item in [dst_gtf, dst_width, dst_height]):
        dst_gtf, dst_width, dst_height = default_transform(
            ds.profile.transform,
            *ds.profile.shape_xy,
            transformer,
            n_samples=21,
        )

    # Create the coordinates in the middle of the cells in the target projection
    dst_gtf = tuple(float(item) for item in dst_gtf)
    cols_grid, rows_grid = np.meshgrid(
        np.arange(dst_width) + 0.5,
        np.arange(dst_height) + 0.5,
    )
    xc = dst_gtf[0] + dst_gtf[1] * cols_grid + dst_gtf[2] * rows_grid
    yc = dst_gtf[3] + dst_gtf[4] * cols_grid + dst_gtf[5] * rows_grid

    # Transform the cell coordinates back the source projection
    x_src, y_src = inverse_transformer.transform(xc, yc)
    # And map them to fractional (row, column) indices of the source grid, where
    # the cell centres are at integer indices
    sx0, sa, sb, sy0, sd, se = ds.profile.transform
    sny, snx = ds.profile.shape
    det = sa * se - sb * sd
    cols_src = (se * (x_src - sx0) - sb * (y_src - sy0)) / det - 0.5
    rows_src = (sa * (y_src - sy0) - sd * (x_src - sx0)) / det - 0.5
    cols_src = cols_src.clip(min=0, max=snx - 1)
    rows_src = rows_src.clip(min=0, max=sny - 1)

    # Setup the output dataset
    write_ds = NetcdfWriter(write_path)
    if is_rotated(dst_gtf):
        write_ds.create_rotated_dims(transform=dst_gtf, shape=(dst_height, dst_width))
    else:
        write_ds.create_spatial_dims(lats=yc[:, 0], lons=xc[0])
    write_ds.set_spatial_ref(CRS.from_user_input(dst_crs))
    # Set the other dimensions as a well
    for dim in ds.dims.values():
        write_ds.create_dim(dim.name, values=dim[:])

    # Loop though the variables
    for var, var_obj in ds.variables.items():
        # Constant layers are added again by the model
        if isinstance(var_obj, ConstantVariable):
            continue
        # Variables with dimensions that are not reduced are not used
        if var_obj.needs_reduce:
            continue
        # If the variable is non spatial, just set it and continue
        if not var_obj.is_spatial:
            write_ds.create_variable(
                var=var,
                dims=var_obj.dims,
                dtype=var_obj.dtype,
                nodata=var_obj.nodata,
            )
            var_obj.load()
            write_ds.variables[var]._obj[:] = var_obj[:]
            continue
        # Create the spatial data variable
        write_ds.create_spatial_variable(
            var,
            dtype=var_obj.dtype,
            nodata=var_obj.nodata,
        )
        # Copy the attributes, the writer manages the nodata and grid mapping
        attrs = {
            key: value
            for key, value in ds.src.variables[var].__dict__.items()
            if key not in ("_FillValue", "grid_mapping", "coordinates")
        }
        write_ds.src.variables[var].setncatts(attrs)
        # Get the data
        data = var_obj.load()
        if np.issubdtype(data.dtype, np.floating) and var_obj.nodata is not None:
            data[data == var_obj.nodata] = np.nan
        # Out of bounds cells become nan, or the default fill of integer layers
        fill = var_obj.nodata
        if fill is None and not np.issubdtype(data.dtype, np.floating):
            fill = nc4.default_fillvals[data.dtype.str[1:]]

        # Set up the interpolator
        interpolator = RegularGridInterpolator(
            (np.arange(sny), np.arange(snx)),  # NOTE: order = (rows, columns)
            data,
            method=method,
            bounds_error=False,
            fill_value=np.nan if fill is None else fill,
        )

        # Resample the data to the new coordinates (in source index space)
        pts = np.stack([rows_src, cols_src], axis=-1)  # same order
        data_out: np.ndarray = interpolator(pts)
        if fill is not None:
            data_out[np.isnan(data_out)] = fill

        # Write the array to the dataset variable
        write_ds.variables[var].set(data_out, origin=[0, 0])

    # Close the writing dataset
    write_ds.close()
    write_ds = None

    return NetcdfReader(write_path)
