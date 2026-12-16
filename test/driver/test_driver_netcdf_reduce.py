import numpy as np
import pytest

from fiat.driver.netcdf.reduce import build_index, reduce_data, resolve_reduce
from fiat.error import FIATDataError


def test_build_index():
    # Call the function, the window is set per (spatial) dimension
    index, axes = build_index(
        ("time", "lat", "lon", "ens"),
        {"lat": slice(1, 3), "lon": slice(0, 2)},
        {"time": 1, "ens": "max"},
    )

    # Assert the output, an indexed dimension is gone from the data that is read
    assert index == (1, slice(1, 3), slice(0, 2), slice(None))
    assert axes == {"max": [2]}


def test_build_index_reducers():
    # Call the function, the axes are grouped per reducer
    index, axes = build_index(
        ("time", "lat", "lon", "ens"),
        {"lat": slice(None), "lon": slice(None)},
        {"time": "mean", "ens": "mean"},
    )

    # Assert the output
    assert index == (slice(None),) * 4
    assert axes == {"mean": [0, 3]}


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    ("reducer", "expected"),
    [
        ("max", [[5.0, 2.0], [7.0, -9999.0]]),
        ("min", [[1.0, 2.0], [3.0, -9999.0]]),
        ("mean", [[3.0, 2.0], [5.0, -9999.0]]),
        ("sum", [[6.0, 2.0], [10.0, -9999.0]]),
        ("median", [[3.0, 2.0], [5.0, -9999.0]]),
    ],
)
def test_reduce_data(reducer: str, expected: list):
    # Nodata is ignored, the cell that is nodata everywhere stays nodata
    data = np.array(
        [[[1, 2], [3, -9999]], [[5, -9999], [7, -9999]]],
        dtype=np.float32,
    )

    # Call the function
    out = reduce_data(data, {reducer: [0]}, -9999.0)

    # Assert the output
    np.testing.assert_array_equal(out, expected)
    assert out.dtype == np.float32


def test_reduce_data_int():
    # Call the function with integer data
    data = np.arange(8, dtype=np.int16).reshape(2, 2, 2)
    out = reduce_data(data, {"sum": [0]}, None)

    # Assert the output, reducing integers is done in floating point
    np.testing.assert_array_equal(out, [[4.0, 6.0], [8.0, 10.0]])
    assert out.dtype == np.float64


def test_reduce_data_multiple():
    # Call the function, the second axis shifts when the first one is reduced
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    out = reduce_data(data, {"max": [0], "sum": [1]}, None)

    # Assert the output
    np.testing.assert_array_equal(out, np.sum(np.max(data, axis=0), axis=0))


def test_reduce_data_no_nodata():
    # Without a nodata value, a cell without data is nan
    data = np.array([[[np.nan, 1.0]], [[np.nan, 3.0]]], dtype=np.float32)

    # Call the function
    out = reduce_data(data, {"mean": [0]}, None)

    # Assert the output
    np.testing.assert_array_equal(out, [[np.nan, 2.0]])


def test_resolve_reduce():
    sizes = {"time": 4, "ens": 2}

    # A reducer is set for all dimensions
    assert resolve_reduce("data", sizes, "max") == {"time": "max", "ens": "max"}

    # A reducer or an index per dimension, ordered like the dimensions
    spec = {"ens": -1, "time": "mean"}
    assert resolve_reduce("data", sizes, spec) == {"time": "mean", "ens": -1}


def test_resolve_reduce_no_dims():
    # Nothing to reduce
    assert resolve_reduce("data", {}, "max") == {}
    assert resolve_reduce("data", {}, None) == {}


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        (None, "have to be reduced"),
        ("foo", "invalid"),
        ({"time": "max"}, "no reduction set"),
        ({"time": "max", "ens": "bar"}, "invalid"),
        ({"time": 4, "ens": "max"}, "out of range"),
        ({"time": -5, "ens": "max"}, "out of range"),
        ({"time": True, "ens": "max"}, "out of range"),
        ({"time": "max", "ens": "max", "foo": "max"}, "not a non-spatial"),
    ],
)
def test_resolve_reduce_fail(spec: str | dict | None, match: str):
    # Assert the errors
    with pytest.raises(FIATDataError, match=match):
        resolve_reduce("data", {"time": 4, "ens": 2}, spec)


def test_resolve_reduce_fail_no_dims():
    # A dimension that is not there is an error, even with nothing to reduce
    with pytest.raises(FIATDataError, match="not a non-spatial"):
        resolve_reduce("data", {}, {"time": "max"})
