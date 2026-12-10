"""Util of GIS module."""

from math import floor, hypot

from fiat.util import AFFINE_RTOL, is_rotated


def equal_transform(
    gtf1: tuple[float, ...],
    gtf2: tuple[float, ...],
    shape: tuple[int, int],
    rtol: float = AFFINE_RTOL,
) -> bool:
    """Compare two geotransforms (incl. rotation) relative to the cell size.

    The transforms are equal when the corners of a grid of the given shape
    deviate less than a fraction (``rtol``) of the cell size.

    Parameters
    ----------
    gtf1, gtf2 : tuple[float, ...]
        The geotransforms to compare.
    shape : tuple[int, int]
        The shape of the grid as ``(ny, nx)``.
    rtol : float, optional
        The maximum deviation relative to the cell size.

    Returns
    -------
    bool
        True when the transforms are equal.
    """
    cell = min(hypot(gtf1[1], gtf1[4]), hypot(gtf1[2], gtf1[5]))
    ny, nx = shape
    for col, row in ((0, 0), (nx, 0), (0, ny), (nx, ny)):
        for k in (0, 3):
            v1 = gtf1[k] + gtf1[k + 1] * col + gtf1[k + 2] * row
            v2 = gtf2[k] + gtf2[k + 1] * col + gtf2[k + 2] * row
            if abs(v1 - v2) > rtol * cell:
                return False
    return True


def world2pixel(
    gtf: tuple[float, ...],
    x: float | int,
    y: float | int,
) -> tuple[int, int]:
    """Calculate the pixel location based on coordinates.

    (Thanks to the [ogr cookbook]\
(https://pcjericks.github.io/py-gdalogr-cookbook/index.html)!)

    Parameters
    ----------
    gtf : tuple
        The geotransform of a grid dataset.
        Has the following shape: (left, xres, xrot, upper, yrot, yres).
    x : float | int
        The x coordinates of a point
    y : float | int
        The y coordinates of a point

    Returns
    -------
    tuple[int, int]
        Column and row indices. The grid may be rotated.

    Examples
    --------
    ```Python
    # Load a dataset
    gs = fiat.driver.NetcdfReader(<some raster file>)
    # Get the geotransform
    gtf = gs.geotransform
    # Calculate the indices
    row, col = world2pixel(gtf, <x>, <y>)
    ```
    """
    ulX = gtf[0]
    ulY = gtf[3]
    xDist = gtf[1]
    yDist = gtf[5]
    if not is_rotated(gtf):
        return (floor((x - ulX) / xDist), floor((y - ulY) / yDist))
    # Rotated: invert the 2x2 matrix of the affine transform
    det = xDist * yDist - gtf[2] * gtf[4]
    dx = x - ulX
    dy = y - ulY
    col = (yDist * dx - gtf[2] * dy) / det
    row = (xDist * dy - gtf[4] * dx) / det
    return (floor(col), floor(row))


def pixel2world(
    gtf: tuple[float, ...],
    x: int,
    y: int,
) -> tuple[float, float]:
    """Calculate coordinates based on pixel location.

    (Thanks to the [ogr cookbook]\
(https://pcjericks.github.io/py-gdalogr-cookbook/index.html)!)

    Parameters
    ----------
    gtf : tuple
        The geotransform of a grid dataset.
        Has the following shape: (left, xres, xrot, upper, yrot, yres).
    x : int
        Column number of the pixel
    y : int
        Row number of the pixel

    Returns
    -------
    tuple[float]
        Return the x, y coordinates of the upper left corner of the cell.
        The grid may be rotated.

    Examples
    --------
    ```Python
    # Load a dataset
    gs = fiat.driver.NetcdfReader(<some raster file>)
    # Get the geotransform
    gtf = gs.geotransform
    # Calculate the coordinates
    x, y = pixel2world(gtf, <column>, <row>)
    ```
    """
    ulX = gtf[0]
    ulY = gtf[3]
    xDist = gtf[1]
    yDist = gtf[5]
    return (ulX + (x * xDist) + (y * gtf[2]), ulY + (x * gtf[4]) + (y * yDist))


def subtransform_from_pixel(
    gtf: tuple[float, ...],
    ul: tuple[int, int],
    br: tuple[int, int],
) -> tuple[float, ...]:
    """Get the transform within the grid defined by a transform based on pixels.

    Parameters
    ----------
    gtf : tuple[float, ...]
        The total geotransform.
    ul : tuple[int, int]
        One corner of the window in indices (column, row).
    br : tuple[int, int]
        The opposite corner of the window in indices (column, row).
        The corners may be given in any order.

    Returns
    -------
    tuple[float, ...]
        The sub geotransform.
    """
    x, y = pixel2world(gtf, min(ul[0], br[0]), min(ul[1], br[1]))
    return (x, gtf[1], gtf[2], y, gtf[4], gtf[5])
