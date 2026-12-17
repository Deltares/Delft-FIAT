import netCDF4 as nc4
import numpy as np
import pytest

from fiat.driver import ConstantVariable, NetcdfReader
from fiat.error import FIATDataError
from fiat.model.util import (
    apply_constants,
    apply_nodata,
    apply_reductions,
    create_1d_chunks,
    create_2d_chunks,
    create_2d_windows,
)
from fiat.open import open_grid
from fiat.settings.hazard import HazardVariable
from fiat.settings.vulnerability import VulnerabilityVariable


def test_create_1d_chunks_few():
    # Call the function
    chunks = list(create_1d_chunks(500, 6))

    # Assert the output
    assert len(chunks) == 6
    assert chunks[0] == (1, 84)
    assert chunks[-1] == (421, 500)


def test_create_1d_chunks_many():
    # Call the function
    chunks = list(create_1d_chunks(500, 20))

    # Assert the output
    assert len(chunks) == 20
    assert chunks[0] == (1, 25)
    assert chunks[-1] == (476, 500)


def test_create_2d_chunks_few():
    # Call the function
    chunks = list(create_2d_chunks((500, 350), 2))

    # Assert the output
    assert len(chunks) == 2
    assert chunks[0] == (0, 0, 250, 350)
    assert chunks[1] == (250, 0, 250, 350)


def test_create_2d_chunks_many():
    # Call the function
    chunks = list(create_2d_chunks((500, 350), 10))

    # Assert the output
    assert len(chunks) == 10
    assert chunks[4] == (167, 105, 167, 105)
    assert chunks[7] == (125, 210, 125, 140)


def test_create_2d_windows_even():
    # Call the function
    windows = list(create_2d_windows((10, 10), (0, 0), (2, 2)))

    # Assert the output
    assert len(windows) == 25
    assert windows[0] == (slice(0, 2), slice(0, 2))
    assert windows[-1] == (slice(8, 10), slice(8, 10))  # Should nicely fit


def test_create_2d_windows_uneven():
    # Call the function
    windows = list(create_2d_windows((10, 10), (0, 0), (4, 4)))
    assert len(windows) == 9
    assert windows[0] == (slice(0, 4), slice(0, 4))
    assert windows[-1] == (slice(8, 10), slice(8, 10))
    # It's the same as it does not fit


def test_apply_constants_adds_layer(hazard_event_path):
    # Call the function with a listed file variable and a constant layer
    reader = NetcdfReader(hazard_event_path)
    apply_constants(
        reader,
        [
            HazardVariable(name="data", type="water_depth"),
            HazardVariable(name="dur", type="duration", value=3.0),
        ],
    )

    # Assert the constant layer, last in the reader
    assert reader.names == ["data", "dur"]
    var = reader.variables["dur"]
    assert isinstance(var, ConstantVariable)
    np.testing.assert_array_equal(var.load(), np.full((10, 10), 3.0))
    reader.close()


def test_apply_constants_ignores_unlisted(hazard_event_path):
    # Listing none of the file variables is fine, they are ignored
    reader = NetcdfReader(hazard_event_path)
    apply_constants(reader, [HazardVariable(name="dur", type="duration", value=3.0)])

    # Assert the file variable is still there
    assert reader.names == ["data", "dur"]
    reader.close()


def test_apply_constants_twice(hazard_event_path):
    # Applying the same constants again does not fail or duplicate
    reader = NetcdfReader(hazard_event_path)
    variables = [HazardVariable(name="dur", type="duration", value=3.0)]
    apply_constants(reader, variables)
    apply_constants(reader, variables)

    # Assert the output
    assert reader.names == ["data", "dur"]
    reader.close()


def test_apply_constants_missing(hazard_event_path):
    # A listed variable without a value that is not in the file
    reader = NetcdfReader(hazard_event_path)
    with pytest.raises(FIATDataError, match="not found"):
        apply_constants(reader, [HazardVariable(name="foo", type="water_depth")])


def test_apply_constants_value_existing(hazard_event_path):
    # A listed variable with a value that is in the file
    reader = NetcdfReader(hazard_event_path)
    with pytest.raises(FIATDataError, match="can't define it by a value"):
        apply_constants(
            reader,
            [HazardVariable(name="data", type="water_depth", value=1.0)],
        )


def test_apply_constants_no_spatial(vulnerability_path):
    # A constant layer on a dataset without spatial dimensions
    reader = NetcdfReader(vulnerability_path)
    with pytest.raises(FIATDataError, match="no spatial dimensions"):
        apply_constants(
            reader,
            [HazardVariable(name="dur", type="duration", value=3.0)],
        )


def test_apply_constants_vulnerability(vulnerability_path):
    # The variables without a value are only checked for existence
    reader = NetcdfReader(vulnerability_path)
    apply_constants(
        reader,
        [
            VulnerabilityVariable(
                name="default",
                method="flood.depth",
                types={"depth_default": "water_depth"},
            )
        ],
    )
    assert reader.names == ["default"]
    reader.close()


def test_apply_constants_error_closes_reader(
    monkeypatch: pytest.MonkeyPatch,
    hazard_event_path,
):
    # Keep track of the opened netcdf dataset
    opened = []
    dataset = nc4.Dataset

    def _dataset(*args, **kwargs):
        opened.append(dataset(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(nc4, "Dataset", _dataset)
    reader = NetcdfReader(hazard_event_path)

    # A failing check closes the reader before raising
    with pytest.raises(FIATDataError, match="not found"):
        apply_constants(reader, [HazardVariable(name="foo", type="water_depth")])
    assert len(opened) == 1
    assert reader.closed
    assert not opened[0].isopen()


def test_apply_nodata(hazard_time_path):
    reader = NetcdfReader(hazard_time_path)

    # Call the function, a constant layer and a missing variable are ignored
    apply_constants(reader, [HazardVariable(name="dur", type="duration", value=3.0)])
    apply_nodata(
        reader,
        [
            HazardVariable(name="plain", type="water_depth", nodata=-1.0),
            HazardVariable(name="data", type="water_depth", nodata=-2.0),
            HazardVariable(name="dur", type="duration", nodata=-3.0),
            HazardVariable(name="foo", type="water_depth", nodata=-4.0),
        ],
    )

    # Assert the output, the file wins over the setting
    assert reader.variables["plain"].nodata == -1.0
    assert reader.variables["data"].nodata == -9999.0
    assert reader.variables["dur"].nodata is None
    reader.close()


def test_apply_nodata_unset(hazard_time_path):
    reader = NetcdfReader(hazard_time_path)

    # Call the function without a nodata setting
    apply_nodata(reader, [HazardVariable(name="plain", type="water_depth")])

    # Assert the output
    assert reader.variables["plain"].nodata is None
    reader.close()


def test_apply_reductions(hazard_time_path):
    reader = NetcdfReader(hazard_time_path)

    # Call the function, the constant layer is ignored
    apply_reductions(
        reader,
        [
            HazardVariable(name="data", type="water_depth", reduce="max"),
            HazardVariable(name="dur", type="duration", value=3.0),
        ],
    )

    # Assert the output, the first cell is nodata everywhere
    var = reader.variables["data"]
    assert var.reduce == {"time": "max", "ens": "max"}
    out = var.load()
    assert out[0, 0] == -9999.0
    assert out[2, 2] == 71.0
    reader.close()


def test_apply_reductions_ignores_missing(hazard_time_path):
    reader = NetcdfReader(hazard_time_path)

    # Call the function, a missing variable is reported by apply_constants
    apply_reductions(reader, [HazardVariable(name="foo", type="water_depth")])

    # Assert the output
    assert reader.variables["data"].needs_reduce
    reader.close()


def test_apply_reductions_missing_reduce(hazard_time_path):
    reader = NetcdfReader(hazard_time_path)

    # A variable with non-spatial dimensions needs a reduction, the reader is closed
    with pytest.raises(FIATDataError, match="reduce"):
        apply_reductions(reader, [HazardVariable(name="data", type="water_depth")])
    assert reader.closed


def test_apply_reductions_not_supported(hazard_event_tif_path):
    # Without a reduction there is nothing to do for a GeoTIFF
    reader = open_grid(hazard_event_tif_path)
    apply_reductions(reader, [HazardVariable(name="data", type="water_depth")])

    # A reduction is an error, the reader is closed
    with pytest.raises(FIATDataError, match="not supported"):
        apply_reductions(
            reader,
            [HazardVariable(name="data", type="water_depth", reduce="max")],
        )
    assert reader.closed
