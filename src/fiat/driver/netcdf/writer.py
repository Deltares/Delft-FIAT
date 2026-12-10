"""NetCDF writer."""

from pathlib import Path

import netCDF4 as nc4
import numpy as np
from pyproj.crs import CRS

from fiat.driver.netcdf.reader import NetcdfVariable, check_state
from fiat.driver.raster import GridProfile
from fiat.util import NODATA_VALUE

__all__ = ["NetcdfWriter"]


class NetcdfWriter:
    """NetCDF grid write driver.

    Parameters
    ----------
    file : Path | str
        The path to the NetCDF file.
    crs : str, optional
        A user provided spatial reference system. By default None.
    """

    def __init__(
        self,
        file: Path | str,
        crs: str | None = None,
        compression: str = "zlib",
        complevel: int = 2,
    ):
        # State and pathing
        self._closed = False
        self.path = Path(file)

        # Load the source
        self.src = nc4.Dataset(filename=file, mode="w")
        self.src.set_auto_mask(False)
        self.src.set_auto_scale(False)

        # Attributes
        self._crs: str | None = crs
        # Compression is a dataset-wide setting (shared by all variables).
        self._compression: str = compression
        self._complevel: int = complevel
        self._variables: list[NetcdfVariable] = []
        self.profile: GridProfile | None = None
        self.reference: nc4.Variable | None = None
        self.xdim: nc4.Variable | None = None
        self.ydim: nc4.Variable | None = None
        self.spatial_dims: tuple[str, str] | None = None
        self.variables: dict[str, NetcdfVariable] = {}

    def __del__(self): ...

    def __getitem__(self, idx: int):
        return self._variables[idx]

    def __iter__(self):
        return iter(self._variables)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __reduce__(self):
        return self.__class__, (
            self.path,
            self._crs,
            self._compression,
            self._complevel,
        )

    # Properties
    @property
    def closed(self) -> bool:
        """Return whether the dataset has been closed."""
        return self._closed

    @property
    def names(self) -> list[str]:
        """Return the names of the data variables."""
        return list(self.variables.keys())

    @property
    def size(self) -> int:
        """Return the number of data variables."""
        return len(self.variables)

    # I/O related
    def close(self) -> None:
        """Close the dataset."""
        self.flush()
        self._closed = True
        if self.src is not None:
            self.src.close()
        self.src = None

    def flush(self) -> None:
        """Flush the data."""
        if self.src is not None:
            self.src.sync()

    # Mutating methods
    @check_state
    def create_dim(
        self,
        dim: str,
        values: np.ndarray,
        dtype: str = "f4",
    ) -> None:
        """Create a dimension.

        Parameters
        ----------
        dim : str
            The name of the dimension.
        values : np.ndarray
            The values of the dimension.
        dtype : str, optional
            The data type of the values.
        """
        self.src.createDimension(dimname=dim, size=len(values))
        dimvar = self.src.createVariable(
            varname=dim,
            datatype=dtype,
            dimensions=(dim,),
        )
        dimvar[:] = values

    @check_state
    def create_spatial_dims(
        self,
        lats: np.ndarray,
        lons: np.ndarray,
    ) -> None:
        """Create the spatial dimensions.

        Parameters
        ----------
        lats : np.ndarray
            The latitude values.
        lons : np.ndarray
            The longitude values.
        """
        self.src.createDimension(dimname="lat", size=len(lats))
        self.src.createDimension(dimname="lon", size=len(lons))
        self.ydim = self.src.createVariable(
            varname="lat",
            datatype="f8",
            dimensions=("lat",),
        )
        self.ydim[:] = lats
        self.xdim = self.src.createVariable(
            varname="lon",
            datatype="f8",
            dimensions=("lon",),
        )
        self.xdim[:] = lons
        self.spatial_dims = ("lat", "lon")
        self.profile = GridProfile(
            xvals=self.xdim[:],
            yvals=self.ydim[:],
            crs_wkt=self._crs,
        )

    @check_state
    def create_rotated_dims(
        self,
        transform: tuple[float, ...],
        shape: tuple[int, int],
    ) -> None:
        """Create the spatial dimensions of a rotated (affine) grid.

        The grid is stored with the index dimensions ``y`` and ``x`` and the 2D
        cell-centre coordinates ``yc`` and ``xc``.

        Parameters
        ----------
        transform : tuple[float, ...]
            The geotransform ``(x0, a, b, y0, d, e)``.
        shape : tuple[int, int]
            The shape of the grid as ``(ny, nx)``.
        """
        ny, nx = shape
        x0, a, b, y0, d, e = transform
        self.src.createDimension(dimname="y", size=ny)
        self.src.createDimension(dimname="x", size=nx)
        cols = np.arange(nx) + 0.5
        rows = (np.arange(ny) + 0.5)[:, np.newaxis]
        self.ydim = self.src.createVariable(
            varname="yc",
            datatype="f8",
            dimensions=("y", "x"),
        )
        self.ydim[:] = y0 + d * cols + e * rows
        self.xdim = self.src.createVariable(
            varname="xc",
            datatype="f8",
            dimensions=("y", "x"),
        )
        self.xdim[:] = x0 + a * cols + b * rows
        self.spatial_dims = ("y", "x")
        self.profile = GridProfile.from_transform(
            transform,
            (ny, nx),
            crs_wkt=self._crs,
        )

    @check_state
    def create_spatial_variable(
        self,
        var: str,
        dtype: str = "f4",
        nodata: float = NODATA_VALUE,
    ) -> None:
        """Create a spatial variable.

        Compression is a dataset-wide setting fixed on the writer (see the
        ``compression`` / ``complevel`` constructor arguments), not per variable.

        Parameters
        ----------
        var : str
            The name of the variable.
        dtype : str, optional
            The data type of the variable according to netCDF, by default "f4".
        nodata : float, optional
            The nodata value of the variable, by default -9999.
        """
        data = self.src.createVariable(
            varname=var,
            datatype=dtype,
            dimensions=self.spatial_dims,
            fill_value=nodata,
            compression=self._compression,
            complevel=self._complevel,
        )
        data.setncattr("grid_mapping", self.reference.name)
        if self.ydim.ndim == 2:
            data.setncattr("coordinates", f"{self.xdim.name} {self.ydim.name}")
        dv = NetcdfVariable._create(var=data, ref=self.src)
        self.variables[var] = dv
        self._variables.append(dv)

    @check_state
    def create_variable(
        self,
        var: str,
        dims: tuple[str, ...],
        dtype: str = "f4",
        nodata: float = NODATA_VALUE,
    ) -> None:
        """Create a variable.

        Compression is a dataset-wide setting fixed on the writer (see the
        ``compression`` / ``complevel`` constructor arguments), not per variable.

        Parameters
        ----------
        var : str
            The name of the variable.
        dims : tuple[str]
            The dimensions of the variable.
        dtype : str, optional
            The data type of the variable according to netCDF, by default "f4".
        nodata : float, optional
            The nodata value of the variable, by default -9999.
        """
        data = self.src.createVariable(
            varname=var,
            datatype=dtype,
            dimensions=dims,
            fill_value=nodata,
            compression=self._compression,
            complevel=self._complevel,
        )
        dv = NetcdfVariable._create(var=data, ref=self.src)
        self.variables[var] = dv
        self._variables.append(dv)

    @check_state
    def set_spatial_ref(
        self,
        crs: CRS,
    ) -> None:
        """Set the spatial reference system for the dataset.

        Parameters
        ----------
        crs : CRS
            The coordinate reference system (CRS) to set.
        """
        self.reference = self.src.createVariable("spatial_ref", datatype="i4")
        self.reference.setncatts(
            {"x_dim": self.spatial_dims[1], "y_dim": self.spatial_dims[0]}
        )
        self.reference.setncatts(
            {
                "crs_wkt": crs.to_wkt(),
                "spatial_ref": crs.to_wkt(),
            }
        )
        if self.profile is not None:
            self.profile.crs_wkt = crs.to_wkt()

    @check_state
    def write_window(
        self,
        origin: tuple[int, int],
        data: np.ndarray,
    ) -> None:
        """Write a multi-band window across all variables.

        Mirrors :meth:`fiat.driver.geotiff.GeotiffWriter.write_window` so the two
        drivers share a write surface. netCDF variables are stored independently
        and HDF5 streams chunks straight to disk, so this is a thin fan-out of the
        window to each variable (no whole-raster buffering).

        Parameters
        ----------
        origin : tuple[int, int]
            The ``(x, y)`` top-left pixel of the window.
        data : np.ndarray
            A ``(bands, h, w)`` (or ``(h, w)`` for a single variable) array; the
            band axis maps to the registered variables in creation order.
        """
        data = np.asarray(data)
        if data.ndim == 2:
            data = data[np.newaxis, ...]
        for i, dv in enumerate(self._variables):
            dv.set(data[i], origin=origin)
