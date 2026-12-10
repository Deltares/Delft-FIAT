# cython: language_level=3
"""Shared raster spatial-metadata structure."""

from math import copysign, hypot

import numpy as np
from pyproj.crs import CRS

from fiat.error import FIATDataError
from fiat.util import AFFINE_RTOL, is_rotated

# Supported file extensions
GRID_EXTENSIONS = {".nc", ".tif", ".tiff"}


def _fit_affine(xc, yc):
    """Fit the geotransform ``(x0, a, b, y0, d, e)`` to 2D cell-centre coordinates."""
    ny, nx = xc.shape
    # The cell steps along the columns (a, d) and the rows (b, e)
    a = float((xc[:, -1] - xc[:, 0]).mean() / (nx - 1))
    d = float((yc[:, -1] - yc[:, 0]).mean() / (nx - 1))
    b = float((xc[-1, :] - xc[0, :]).mean() / (ny - 1))
    e = float((yc[-1, :] - yc[0, :]).mean() / (ny - 1))
    # The origin from the mean of the cell centres
    x0 = float(xc.mean()) - a * nx / 2 - b * ny / 2
    y0 = float(yc.mean()) - d * nx / 2 - e * ny / 2
    return x0, a, b, y0, d, e


cdef class GridProfile:
    """Geospatial metadata of a raster.

    Parameters
    ----------
    xvals : array-like, optional
        The 1D x (longitude) coordinate values of the cell centres.
    yvals : array-like, optional
        The 1D y (latitude) coordinate values of the cell centres.
    crs_wkt : str, optional
        The coordinate reference system as a WKT (or any ``pyproj`` user-input) string.

    Attributes
    ----------
    crs_wkt : str | None
        The stored CRS string (WKT or other ``pyproj`` user input).
    xvals, yvals : np.ndarray | None
        The 1D coordinate values of the cell centres. Only set for grids defined by
        1D axes (``None`` for grids created from a transform or 2D coordinates).
    res : tuple[float, float] | None
        The cell resolution as ``(dx, dy)``. For a rotated grid these are the
        lengths of the cell sides.
    origin : tuple[float, float] | None
        The grid origin (top-left corner) as ``(x0, y0)``.
    transform : tuple[float, ...] | None
        The affine geotransform ``(x0, a, b, y0, d, e)``, with ``b == d == 0`` for
        a grid that is not rotated.
    bounds : tuple[float, ...] | None
        The spatial extent as ``(minx, miny, maxx, maxy)``.
    shape : tuple[int, int] | None
        The raster shape as ``(ny, nx)``.
    shape_xy : tuple[int, int] | None
        The raster shape as ``(nx, ny)``.
    """

    def __init__(self, xvals=None, yvals=None, crs_wkt=None):
        self.crs_wkt = crs_wkt
        self.xvals = None if xvals is None else np.asarray(xvals)
        self.yvals = None if yvals is None else np.asarray(yvals)
        self.res = None
        self.origin = None
        self.transform = None
        self.bounds = None
        self.shape = None
        self.shape_xy = None

        if self.xvals is not None and self.yvals is not None:
            self.derive_from_dims()

    def __repr__(self):
        _mem_loc = f"{id(self):#018x}".upper()
        return f"<{self.__class__.__name__} object at {_mem_loc}>"

    @property
    def crs(self):
        """Return the CRS as a :class:`pyproj.crs.CRS`, or ``None``."""
        if self.crs_wkt is None:
            return None
        return CRS.from_user_input(self.crs_wkt)

    @property
    def is_rotated(self):
        """Return whether the geotransform has a rotation (or shear) term."""
        return self.transform is not None and is_rotated(self.transform)

    @classmethod
    def from_transform(cls, transform, shape, crs_wkt=None):
        """Create a profile from an affine geotransform.

        Parameters
        ----------
        transform : tuple[float, ...]
            The geotransform ``(x0, a, b, y0, d, e)`` (GDAL order), where
            ``x = x0 + a * col + b * row`` and ``y = y0 + d * col + e * row``.
        shape : tuple[int, int]
            The raster shape as ``(ny, nx)``.
        crs_wkt : str, optional
            The coordinate reference system.
        """
        profile = cls(crs_wkt=crs_wkt)
        profile.derive_from_transform(transform, shape)
        return profile

    @classmethod
    def from_coords_2d(cls, xc, yc, crs_wkt=None, rtol=AFFINE_RTOL):
        """Create a profile from 2D cell-centre coordinates.

        The coordinates must describe an affine grid. This is verified for every
        cell, otherwise a :class:`~fiat.error.FIATDataError` is raised.

        Parameters
        ----------
        xc, yc : array-like
            The 2D x and y coordinates of the cell centres with shape ``(ny, nx)``.
        crs_wkt : str, optional
            The coordinate reference system.
        rtol : float, optional
            The maximum deviation of a cell centre from the fitted affine grid,
            relative to the cell size. For single precision coordinates, the
            rounding error of the values is allowed on top of that.
        """
        # Single precision coordinates carry a rounding error of their own
        xc, yc = np.asarray(xc), np.asarray(yc)
        atol = 0.0
        if xc.dtype == np.float32 or yc.dtype == np.float32:
            atol = 2 * float(np.finfo(np.float32).eps) * max(
                float(np.abs(xc).max()), float(np.abs(yc).max())
            )
        xc = xc.astype(np.float64)
        yc = yc.astype(np.float64)
        if xc.ndim != 2 or xc.shape != yc.shape:
            raise FIATDataError(
                "Coordinates 'xc' and 'yc' should be 2D and have the same shape"
            )
        ny, nx = xc.shape
        if nx < 2 or ny < 2:
            raise FIATDataError(
                "A grid defined by 2D coordinates should have at least 2 cells "
                "in both directions"
            )

        x0, a, b, y0, d, e = _fit_affine(xc, yc)

        # Verify that every cell centre is on the fitted grid
        cols = np.arange(nx, dtype=np.float64) + 0.5
        rows = (np.arange(ny, dtype=np.float64) + 0.5)[:, None]
        dev = max(
            float(np.abs(xc - (x0 + a * cols + b * rows)).max()),
            float(np.abs(yc - (y0 + d * cols + e * rows)).max()),
        )
        size = min(hypot(a, d), hypot(b, e))
        if not size > 0.0 or dev > rtol * size + atol:
            raise FIATDataError(
                "Coordinates 'xc' and 'yc' do not describe a regular (affine) grid, "
                "only affine (e.g. rotated) grids are supported"
            )

        return cls.from_transform((x0, a, b, y0, d, e), (ny, nx), crs_wkt)

    cpdef derive_from_transform(self, transform, shape):
        """Derive the spatial metadata from a geotransform and the shape."""
        x0, a, b, y0, d, e = [float(item) for item in transform]
        ny, nx = int(shape[0]), int(shape[1])
        self.transform = (x0, a, b, y0, d, e)
        self.origin = (x0, y0)
        self.shape = (ny, nx)
        self.shape_xy = (nx, ny)

        # The resolution, signed like the unrotated case
        if b == 0.0 and d == 0.0:
            self.res = (a, e)
        else:
            dx = hypot(a, d)
            dy = copysign(hypot(b, e), a * e - b * d)
            self.res = (dx, dy)

        # The bounds, over the four corners
        xs = [x0 + a * c + b * r for c in (0, nx) for r in (0, ny)]
        ys = [y0 + d * c + e * r for c in (0, nx) for r in (0, ny)]
        self.bounds = (min(xs), min(ys), max(xs), max(ys))

    cpdef derive_from_dims(self):
        """Derive the spatial metadata from the ``x``/``y`` coordinate arrays."""
        xs = self.xvals
        ys = self.yvals

        # The resolution
        dx = float(np.diff(xs).mean())
        dy = float(np.diff(ys).mean())
        self.res = (dx, dy)

        # The origin (top-left corner of the first cell)
        x0 = float(xs[0] - dx / 2)
        y0 = float(ys[0] - dy / 2)
        self.origin = (x0, y0)

        # The affine geotransform
        self.transform = (x0, dx, 0.0, y0, 0.0, dy)

        # The shape
        nx = int(xs.shape[0])
        ny = int(ys.shape[0])
        self.shape = (ny, nx)
        self.shape_xy = (nx, ny)

        # The bounds
        xmin, xmax = sorted([x0, x0 + dx * nx])
        ymin, ymax = sorted([y0 + dy * ny, y0])
        self.bounds = (xmin, ymin, xmax, ymax)
