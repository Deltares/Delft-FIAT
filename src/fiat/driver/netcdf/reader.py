"""NetCDF reader."""

import weakref
from pathlib import Path

import netCDF4 as nc4
import numpy as np

from fiat.driver.netcdf.reduce import build_index, reduce_data, resolve_reduce
from fiat.driver.raster import GridProfile
from fiat.error import FIATDataError

__all__ = ["ConstantVariable", "NetcdfReader", "NetcdfVariable"]

YDIMS = ["y", "lat", "latitude"]
XDIMS = ["x", "lon", "long", "longitude"]
YC = "yc"
XC = "xc"


def check_state(m):
    """Guard a method against being called on a closed driver."""

    def _inner(self, *args, **kwargs):
        if self.closed:
            raise ValueError("Invalid operation on a closed file")
        return m(self, *args, **kwargs)

    return _inner


class NetcdfVariable:
    """NetCDF variable wrapper with lazy, windowed reads."""

    def __init__(self):
        # Object itself
        self._obj_ref: weakref.ReferenceType | None = None
        self._obj: nc4.Variable | None = None

        # Attributes
        self._dims: list[str] = None
        self._nodata: float | None = None
        self._spatial: bool = False
        self._spatial_dims: tuple[str, ...] = ()
        self._reduce: dict[str, str | int] | None = None

        # Held data in memory
        self._data: np.ndarray | None = None
        raise AttributeError("No constructer defined")

    def __getitem__(
        self,
        select: slice | tuple[slice, slice],
    ):
        return self._data[select]

    def __repr__(self):
        return self._obj.__repr__()

    ## Private methods
    def _cleanup(self, weak_ref):
        self._obj = None

    def _discover_attributes(
        self,
        spatial_dims: tuple[str, str] | None = None,
        nodata: float | None = None,
    ):
        # The dimensions
        self._dims = self._obj.dimensions
        # Spatial flag and the spatial dimensions
        if spatial_dims is None:
            yflag = not set(YDIMS).isdisjoint(self._obj.dimensions)
            xflag = not set(XDIMS).isdisjoint(self._obj.dimensions)
            self._spatial_dims = tuple(
                dim for dim in self._dims if dim in YDIMS or dim in XDIMS
            )
        else:
            yflag = spatial_dims[0] in self._obj.dimensions
            xflag = spatial_dims[1] in self._obj.dimensions
            self._spatial_dims = tuple(spatial_dims)
        self._spatial = yflag and xflag
        # The nodata value: the file wins, the fallback only applies to spatial layers
        self._nodata = self._obj.__dict__.get("_FillValue")
        if self._nodata is None and self._spatial:
            self._nodata = nodata

    @classmethod
    def _create(
        cls,
        var: nc4.Variable,
        ref: nc4.Dataset,
        spatial_dims: tuple[str, str] | None = None,
        nodata: float | None = None,
    ):
        obj = NetcdfVariable.__new__(cls)
        obj._obj_ref = weakref.ref(ref, obj._cleanup)
        obj._obj = var
        obj._nodata = None
        obj._data = None
        obj._reduce = None

        obj._discover_attributes(spatial_dims, nodata)

        return obj

    def _extra_sizes(self) -> dict[str, int]:
        """Get the size per non-spatial dimension."""
        sizes = dict(zip(self._dims, self._obj.shape))
        return {dim: sizes[dim] for dim in self.extra_dims}

    def _window_by_dim(self, window: tuple[slice, ...]) -> dict[str, slice]:
        """Map the window (y, x) to the spatial dimensions of the variable."""
        ydim, xdim = self._spatial_dims
        return {
            ydim: window[0] if len(window) > 0 else slice(None),
            xdim: window[1] if len(window) > 1 else slice(None),
        }

    def _load_reduced(self, window: tuple[slice, ...]) -> np.ndarray:
        """Read a window of the variable, reducing its non-spatial dimensions."""
        # Raises when the reduction is not set
        if self._reduce is None:
            self.set_reduce(None)
        # The window is set by name: the non-spatial dimensions can be in front
        index, axes = build_index(
            self._dims,
            self._window_by_dim(window),
            self._reduce,
        )
        data = np.asarray(self._obj[index])
        # Only indexed (no reducers) leaves 2D data
        return reduce_data(data, axes, self._nodata) if axes else data

    ## Properties
    @property
    def dims(self) -> tuple[str, ...] | None:
        """Return the dimensions of the variable."""
        return self._dims

    @property
    def data(self) -> np.ndarray | None:
        """Return the in memory data."""
        return self._data

    @data.setter
    def data(self, values: np.ndarray) -> None:
        """Set the data when mutating it."""
        assert self._data.shape == values.shape
        self._data = values

    @property
    def dtype(self) -> str:
        """Return the data type of the variable."""
        return self._obj.datatype

    @property
    def name(self) -> str:
        """Return the name of the variable."""
        return self._obj.name

    @property
    def nodata(self) -> float | None:
        """Return the nodata value."""
        return self._nodata

    @property
    def is_spatial(self) -> bool:
        """Return whether the variable is a spatial one."""
        return self._spatial

    @property
    def extra_dims(self) -> tuple[str, ...]:
        """Return the non-spatial dimensions of a spatial variable."""
        if not self._spatial:
            return ()
        return tuple(dim for dim in self._dims if dim not in self._spatial_dims)

    @property
    def reduce(self) -> dict[str, str | int] | None:
        """Return the reduction (reducer or index) per non-spatial dimension."""
        return self._reduce

    @property
    def needs_reduce(self) -> bool:
        """Return whether non-spatial dimensions are left to be reduced."""
        return bool(self.extra_dims) and self._reduce is None

    ## I/O methods
    def clear(self) -> None:
        """Release data from memory."""
        self._data = None

    def load(
        self,
        *window: tuple[slice, ...],
    ) -> np.ndarray:
        """Load a window of data into memory.

        The non-spatial dimensions of a spatial variable are reduced
        (see `set_reduce`) while loading.

        Parameters
        ----------
        window : tuple[slice, ...], optional
            The window to read. When no extend is provided, the full variable is read.
        """
        select = (slice(None),) if not window else window
        if self.is_spatial and self.extra_dims:
            data = self._load_reduced(window)
        elif self.is_spatial:
            data = self._obj[*select]
        else:
            data = self._obj[:]
        self._data = data
        return self._data

    ## Get methods
    def get_attr(self, var: str):
        """Get an attribute from the netcdf variable."""
        return self._obj.getncattr(name=var)

    def get_attr_lazy(self, var: str):
        """Get an attribute in a forgiving manner."""
        return self._obj.__dict__.get(var, None)

    def has_as_dim(self, dim: str):
        """Return whether this var has a certain dimension."""
        return not set([dim]).isdisjoint(self._obj.dimensions)

    ## Mutating methods
    def set(
        self,
        data: np.ndarray,
        origin: tuple[float],
    ):
        """Set data in the variable."""
        shape = data.shape
        self._obj[
            origin[1] : origin[1] + shape[0],
            origin[0] : origin[0] + shape[1],
        ] = data

    def set_nodata(self, value: float | None) -> None:
        """Set the nodata value of a spatial variable that has none in the file.

        Parameters
        ----------
        value : float | None
            The nodata value. Ignored when the variable already has one (the file
            wins) and for non-spatial variables.
        """
        if self._nodata is None and self._spatial:
            self._nodata = value

    def set_reduce(self, spec: str | dict[str, str | int] | None) -> None:
        """Set how the non-spatial dimensions of the variable are reduced on load.

        Parameters
        ----------
        spec : str | dict[str, str | int] | None
            A reducer (one of ``max``, ``min``, ``mean``, ``sum`` or ``median``) for
            all the non-spatial dimensions, or a dictionary with a reducer or an
            index (negative counts from the end) per dimension. Nodata values are
            ignored by the reducers. Required when the variable has non-spatial
            dimensions.
        """
        reduce = resolve_reduce(self.name, self._extra_sizes(), spec)
        self._reduce = reduce or None


class ConstantVariable(NetcdfVariable):
    """Uniform spatial layer with a constant value, not present in the file."""

    def __repr__(self):
        return (
            f"<{self.__class__.__name__} '{self._name}' "
            f"value={self._value} shape={self._shape}>"
        )

    @classmethod
    def _create(
        cls,
        name: str,
        value: float,
        shape: tuple[int, int],
        dims: tuple[str, str] = ("y", "x"),
    ):
        """Create a constant variable.

        Parameters
        ----------
        name : str
            The name of the variable.
        value : float
            The constant value.
        shape : tuple[int, int]
            The shape of the full grid as (ny, nx).
        dims : tuple[str, str], optional
            The names of the spatial dimensions as (ydim, xdim).
        """
        obj = NetcdfVariable.__new__(cls)
        obj._obj_ref = None
        obj._obj = None
        obj._data = None
        obj._dims = tuple(dims)
        obj._spatial_dims = tuple(dims)
        obj._reduce = None
        obj._name = name
        obj._nodata = None
        obj._shape = tuple(shape)
        obj._spatial = True
        obj._value = value
        return obj

    ## Properties
    @property
    def dtype(self) -> np.dtype:
        """Return the data type of the variable."""
        return np.dtype(np.float32)

    @property
    def name(self) -> str:
        """Return the name of the variable."""
        return self._name

    @property
    def value(self) -> float:
        """Return the constant value."""
        return self._value

    ## I/O methods
    def load(
        self,
        *window: tuple[slice, ...],
    ) -> np.ndarray:
        """Create a window of the constant layer in memory.

        Parameters
        ----------
        window : tuple[slice, ...], optional
            The window to create. When no extend is provided, the full grid is created.
        """
        shape = tuple(
            len(range(*sl.indices(n)))
            for sl, n in zip(
                window + (slice(None),) * (len(self._shape) - len(window)),
                self._shape,
            )
        )
        self._data = np.full(shape, self._value, dtype=np.float32)
        return self._data

    ## Get methods
    def get_attr(self, var: str):
        """Raise, a constant variable has no attributes."""
        raise AttributeError(f"Attribute '{var}' not found for '{self._name}'")

    def get_attr_lazy(self, var: str):
        """Return None, a constant variable has no attributes."""
        return None

    def has_as_dim(self, dim: str):
        """Return whether this var has a certain dimension."""
        return False

    ## Mutating methods
    def set(
        self,
        data: np.ndarray,
        origin: tuple[float],
    ):
        """Not supported for a constant variable."""
        raise ValueError(f"Can't set data of constant variable '{self._name}'")


class NetcdfReader:
    """Read-only NetCDF grid driver.

    Parameters
    ----------
    file : Path | str
        The path to the NetCDF file.
    crs : str, optional
        A user provided spatial reference system if the dataset has none.
        By default None.
    mask : bool, optional
        Kept for API compatibility (netCDF4 auto-masking is disabled).
    nodata : float, optional
        The nodata value for spatial variables that have no ``_FillValue`` in the
        file. Variables that do have one keep it. By default None (no nodata).
    """

    def __init__(
        self,
        file: Path | str,
        crs: str | None = None,
        mask: bool = True,
        nodata: float | None = None,
    ):
        # State and pathing
        self._closed = False
        self.path = Path(file)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"{self.path.as_posix()} doesn't exist, can't read",
            )

        # Load the source
        self.src = nc4.Dataset(filename=file, mode="r")
        self.src.set_auto_mask(False)
        self.src.set_auto_scale(False)

        # Attributes
        self._crs: str | None = crs
        self._mask: bool = mask
        self._nodata: float | None = nodata
        self._variables: list[NetcdfVariable] = []
        self.dims: dict[str, nc4.Variable] = {}
        self.profile: GridProfile | None = None
        self.reference: nc4.Variable | None = None
        self.xdim: nc4.Variable | None = None
        self.ydim: nc4.Variable | None = None
        self.spatial_dims: tuple[str, str] | None = None
        self.variables: dict[str, NetcdfVariable] = {}

        # Close the dataset when the discovery or validation fails
        try:
            self._discover_reference()
            self._discover_spatial_dims()
            self._discover_variables()
            self._discover_dims()
        except BaseException:
            self.close()
            raise

    def __del__(self): ...

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __getitem__(self, idx: int):
        return self._variables[idx]

    def __iter__(self):
        return iter(self._variables)

    def __reduce__(self):
        # The constant layers, reductions and nodata are the only state not in the file
        constants = [
            item for item in self._variables if isinstance(item, ConstantVariable)
        ]
        reductions = {
            item.name: item.reduce
            for item in self._variables
            if not isinstance(item, ConstantVariable) and item.reduce is not None
        }
        nodata = {
            item.name: item.nodata
            for item in self._variables
            if not isinstance(item, ConstantVariable) and item.nodata is not None
        }
        args = (self.path, self._crs, self._mask, self._nodata)
        return self.__class__, args, (constants, reductions, nodata)

    def __setstate__(self, state: tuple[list["ConstantVariable"], dict, dict]):
        constants, reductions, nodata = state
        for item in constants:
            self._add_variable(item)
        for name, spec in reductions.items():
            self.variables[name].set_reduce(spec)
        for name, value in nodata.items():
            self.variables[name].set_nodata(value)

    def __repr__(self):
        return self.src.__repr__()

    # Internals
    def _add_variable(self, var: NetcdfVariable) -> None:
        """Add a variable to the reader."""
        self.variables[var.name] = var
        self._variables = list(self.variables.values())

    def _discover_reference(self) -> None:
        """Discover the spatial reference variable."""
        try:
            var = next(
                item for item in ["spatial_ref", "crs"] if item in self.src.variables
            )
            self.reference = self.src.variables[var]
        except StopIteration:
            ...

    def _resolve_crs_wkt(self) -> str | None:
        """Resolve the CRS as a WKT (or pyproj user-input) string."""
        if self.reference is not None:
            attrs = self.reference.__dict__
            for key in ("crs_wkt", "spatial_ref", "epsg_code"):
                if attrs.get(key):
                    return str(attrs[key])
            # Plain EPSG number (e.g. SFINCS output)
            if attrs.get("epsg"):
                return f"EPSG:{int(attrs['epsg'])}"
            return None
        return self._crs

    def _discover_dims(self) -> None:
        """Discover non spatial dimensions."""
        for dim in self.src.dimensions:
            # Dimensions without a coordinate variable (e.g. corner ones) are skipped
            if dim in (self.spatial_dims or ()) or dim not in self.src.variables:
                continue
            self.dims[dim] = self.src.variables[dim]

    def _discover_spatial_dims(self) -> None:
        """Discover the spatial dimensions of the dataset and build the profile."""
        # 2D cell centre coordinates (e.g. a rotated grid) win over 1D axes
        yc = next(
            (
                self.src.variables[item]
                for item in (YC, *YDIMS)
                if item in self.src.variables and self.src.variables[item].ndim == 2
            ),
            None,
        )
        xc = next(
            (
                self.src.variables[item]
                for item in (XC, *XDIMS)
                if item in self.src.variables and self.src.variables[item].ndim == 2
            ),
            None,
        )
        if yc is not None and xc is not None and yc.ndim == 2 and xc.ndim == 2:
            if yc.dimensions != xc.dimensions:
                raise FIATDataError(
                    f"Coordinates '{yc.name}' and '{xc.name}' should have the same \
dimensions"
                )
            self.ydim, self.xdim = yc, xc
            self.spatial_dims = tuple(yc.dimensions)
            self.profile = GridProfile.from_coords_2d(
                xc=xc[:],
                yc=yc[:],
                crs_wkt=self._resolve_crs_wkt(),
            )
            return

        try:
            yvar = next(item for item in YDIMS if item in self.src.dimensions)
            xvar = next(item for item in XDIMS if item in self.src.dimensions)
        except StopIteration:
            return

        # Set data and metadata
        self.ydim = self.src.variables[yvar]
        self.xdim = self.src.variables[xvar]
        self.spatial_dims = (yvar, xvar)
        self.profile = GridProfile(
            xvals=self.xdim[:],
            yvals=self.ydim[:],
            crs_wkt=self._resolve_crs_wkt(),
        )

    def _discover_variables(self) -> None:
        """Discover the dataset data variables."""
        crs_var = self.reference.name if self.reference is not None else None
        # The (2D) coordinates of data variables are not data themselves
        coords = {self.ydim.name, self.xdim.name} if self.ydim is not None else set()
        for var in self.src.variables.values():
            coords.update(str(var.__dict__.get("coordinates", "")).split())
        for var_name, var in self.src.variables.items():
            if (
                var_name in self.src.dimensions
                or var_name == crs_var
                or var_name in coords
            ):
                continue
            if var_name not in self.variables:
                self.variables[var_name] = NetcdfVariable._create(
                    var, self.src, self.spatial_dims, self._nodata
                )
        self._variables = list(self.variables.values())

    # Properties
    @property
    def names(self) -> list[str]:
        """Return the names of the data variables."""
        return list(self.variables.keys())

    @property
    @check_state
    def size(self) -> int:
        """Return the number of data variables."""
        return len(self.variables)

    # I/O related
    @property
    def closed(self) -> bool:
        """Return whether the dataset has been closed."""
        return self._closed

    def close(self) -> None:
        """Close the dataset."""
        self.flush()
        self._closed = True
        if self.src is not None:
            self.src.close()
        self.src = None

    def flush(self) -> None:
        """No-op for a read-only dataset."""

    def load(
        self,
        *window: tuple[slice, ...],
    ) -> None:
        """Load spatial variables into memory."""
        for var in self._variables:
            # Variables that are not set to be reduced can't be loaded
            if var.needs_reduce:
                continue
            _ = var.load(*window)

    def add_constant(self, name: str, value: float) -> None:
        """Add a uniform spatial layer with a constant value.

        Parameters
        ----------
        name : str
            The name of the layer.
        value : float
            The constant value.
        """
        self._add_variable(
            ConstantVariable._create(
                name=name,
                value=value,
                shape=self.profile.shape,
                dims=self.spatial_dims,
            )
        )

    ## Get methods
    def get_attr(self, var: str):
        """Get an attribute from the netcdf variable."""
        return self.src.getncattr(name=var)

    def get_attr_lazy(self, var: str):
        """Get an attribute in a forgiving manner."""
        return self.src.__dict__.get(var, None)
