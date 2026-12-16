"""Reduction of the non-spatial dimensions of a netCDF variable."""

import numpy as np

from fiat.error import FIATDataError
from fiat.util import REDUCERS

__all__ = ["build_index", "reduce_data", "resolve_reduce"]


def _check_dims(
    name: str,
    dims: tuple[str, ...],
    spec: dict[str, str | int],
) -> None:
    """Check that the dimensions of the spec are the dimensions to reduce."""
    unknown = [dim for dim in spec if dim not in dims]
    if unknown:
        raise FIATDataError(
            f"'{name}': can't reduce {unknown}, not a non-spatial dimension of the \
variable"
        )
    missing = [dim for dim in dims if dim not in spec]
    if missing:
        raise FIATDataError(f"'{name}': no reduction set for {missing}")


def _check_item(
    name: str,
    dim: str,
    item: str | int,
    size: int,
) -> None:
    """Check a single reducer or index."""
    if isinstance(item, str):
        if item not in REDUCERS:
            raise FIATDataError(
                f"'{name}': reducer '{item}' invalid, chose from {REDUCERS} or an \
index"
            )
    # A boolean is an integer in python, but not an index
    elif isinstance(item, bool) or not -size <= item < size:
        raise FIATDataError(
            f"'{name}': index {item} out of range for dimension '{dim}' (size {size})"
        )


def resolve_reduce(
    name: str,
    sizes: dict[str, int],
    spec: str | dict[str, str | int] | None,
) -> dict[str, str | int]:
    """Resolve and check the reduction of the non-spatial dimensions.

    Parameters
    ----------
    name : str
        The name of the variable, for the error messages.
    sizes : dict[str, int]
        The size per non-spatial dimension of the variable.
    spec : str | dict[str, str | int] | None
        A reducer for all the dimensions, or a reducer or an index per dimension.

    Returns
    -------
    dict[str, str | int]
        The reducer or index per non-spatial dimension, empty when there are none.
    """
    dims = tuple(sizes)
    # Also checked when there is nothing to reduce, a typo should not go unseen
    if isinstance(spec, dict):
        _check_dims(name, dims, spec)
    if not dims:
        return {}
    if spec is None:
        raise FIATDataError(
            f"'{name}': non-spatial dimension(s) {list(dims)} have to be reduced, \
set 'reduce'"
        )
    if isinstance(spec, str):
        spec = dict.fromkeys(dims, spec)
    for dim, item in spec.items():
        _check_item(name, dim, item, sizes[dim])
    return {dim: spec[dim] for dim in dims}


def build_index(
    dims: tuple[str, ...],
    windowed: dict[str, slice],
    reduce: dict[str, str | int],
) -> tuple[tuple[slice | int, ...], dict[str, list[int]]]:
    """Build the index to read and the axes to reduce per reducer.

    Parameters
    ----------
    dims : tuple[str, ...]
        The dimensions of the variable.
    windowed : dict[str, slice]
        The window per spatial dimension.
    reduce : dict[str, str | int]
        The reducer or index per non-spatial dimension.

    Returns
    -------
    tuple[tuple[slice | int, ...], dict[str, list[int]]]
        The index (an integer drops the dimension) and the axes of the data that
        is read, per reducer.
    """
    index: list[slice | int] = []
    axes: dict[str, list[int]] = {}
    axis = 0
    for dim in dims:
        item = windowed.get(dim, reduce.get(dim))
        if isinstance(item, int):
            # A dimension that is indexed is gone from the data
            index.append(item)
            continue
        if isinstance(item, str):
            axes.setdefault(item, []).append(axis)
            item = slice(None)
        index.append(item)
        axis += 1
    return tuple(index), axes


def _mask_nodata(data: np.ndarray, nodata: float | None) -> np.ndarray:
    """Cast to floating point and set the nodata to nan."""
    if not np.issubdtype(data.dtype, np.floating):
        data = data.astype(np.float64)
    if nodata is not None:
        data = data.copy()
        data[data == nodata] = np.nan
    return data


def _shift(axes: list[int], gone: list[int]) -> tuple[int, ...]:
    """Shift axes for the axes that are already reduced."""
    return tuple(axis - sum(1 for item in gone if item < axis) for axis in axes)


def _reduce_axes(data: np.ndarray, name: str, axes: tuple[int, ...]) -> np.ndarray:
    """Reduce axes of the data with a reducer, ignoring nan."""
    # Slices without data are filled to never reduce an empty slice, which warns
    # (and the warning filter is not thread safe), and are set to nan afterwards
    valid = (~np.isnan(data)).any(axis=axes, keepdims=True)
    filled = np.where(valid, data, data.dtype.type(0))
    out = getattr(np, f"nan{name}")(filled, axis=axes)
    out[~valid.squeeze(axis=axes)] = np.nan
    return out


def reduce_data(
    data: np.ndarray,
    axes: dict[str, list[int]],
    nodata: float | None,
) -> np.ndarray:
    """Reduce axes of the data, ignoring nodata.

    Parameters
    ----------
    data : np.ndarray
        The data to reduce.
    axes : dict[str, list[int]]
        The axes to reduce per reducer.
    nodata : float | None
        The nodata value, ignored by the reducers.

    Returns
    -------
    np.ndarray
        The reduced data, with nodata (or nan) where all values are nodata.
    """
    data = _mask_nodata(data, nodata)
    gone: list[int] = []
    for name, item in axes.items():
        data = _reduce_axes(data, name, _shift(item, gone))
        gone.extend(item)
    if nodata is not None:
        data[np.isnan(data)] = nodata
    return data
