import io
import platform
import shutil
from multiprocessing import get_context
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Any, Callable
from unittest.mock import MagicMock

import netCDF4 as nc4
import numpy as np
import pytest
from pyproj.crs import CRS

from fiat.driver import FlatGeobufReader, NetcdfReader, Table
from fiat.driver.geotiff import GeotiffWriter
from fiat.log import Logger
from fiat.open import open_csv, open_geom, open_grid
from fiat.settings import GeomSettings, GridSettings, load_settings

TEST_MODULE = Path(__file__).parent
# Rotation of 15 degrees (counter clockwise), like the generated rotated data
ROTATION = np.array(
    [[np.cos(np.radians(15)), -np.sin(np.radians(15))],
     [np.sin(np.radians(15)), np.cos(np.radians(15))]],
)  # fmt: skip


## Globally defined fixtures (for easy access)
@pytest.fixture(scope="session")
def os_type() -> int:
    s = platform.system()
    if s.lower() == "linux":
        return 0
    elif s.lower() == "windows":
        return 1
    else:
        raise OSError("Non")


@pytest.fixture(scope="session")
def testdata_dir() -> Path:
    p = Path(TEST_MODULE, "..", "data").resolve()
    assert Path(p, "geom_event.toml").is_file()
    return p


## Path to key files
@pytest.fixture(scope="session")
def exposure_geom_path(testdata_dir: Path) -> Path:
    p = Path(testdata_dir, "exposure", "spatial.fgb")
    assert p.is_file()
    return p


@pytest.fixture
def exposure_geom_tmp_path(tmp_path: Path, exposure_geom_path: Path) -> Path:
    p = Path(tmp_path, "tmp.fgb")
    shutil.copy2(exposure_geom_path, p)
    assert p.is_file()
    return p


@pytest.fixture(scope="session")
def exposure_geom_rotated_path(testdata_dir: Path) -> Path:
    p = Path(testdata_dir, "exposure", "spatial_rotated.fgb")
    assert p.is_file()
    return p


@pytest.fixture(scope="session")
def exposure_grid_path(testdata_dir: Path) -> Path:
    p = Path(testdata_dir, "exposure", "spatial.nc")
    assert p.is_file()
    return p


@pytest.fixture(scope="session")
def exposure_grid_cat_path(testdata_dir: Path) -> Path:
    p = Path(testdata_dir, "exposure", "spatial_cat.nc")
    assert p.is_file()
    return p


@pytest.fixture(scope="session")
def hazard_event_path(testdata_dir: Path) -> Path:
    p = Path(testdata_dir, "event_map.nc")
    assert p.is_file()
    return p


@pytest.fixture
def hazard_event_tmp_path(tmp_path: Path, hazard_event_path: Path) -> Path:
    p = Path(tmp_path, "event_map.nc")
    shutil.copy2(hazard_event_path, p)
    assert p.is_file()
    return p


@pytest.fixture(scope="session")
def hazard_event_rotated_path(testdata_dir: Path) -> Path:
    p = Path(testdata_dir, "event_map_rotated.nc")
    assert p.is_file()
    return p


@pytest.fixture
def hazard_event_rotated_tmp_path(
    tmp_path: Path,
    hazard_event_rotated_path: Path,
) -> Path:
    p = Path(tmp_path, "event_map_rotated.nc")
    shutil.copy2(hazard_event_rotated_path, p)
    assert p.is_file()
    return p


@pytest.fixture
def hazard_event_tif_path(tmp_path: Path, crs_4326: CRS) -> Path:
    # A GeoTIFF hazard map (without non-spatial dimensions)
    p = Path(tmp_path, "event_map.tif")
    w = GeotiffWriter(p)
    w.set_block_size(16)
    w.set_transform((0.0, 1.0, 0.0, 10.0, 0.0, -1.0), (10, 10))
    w.set_spatial_ref(crs_4326)
    w.create_spatial_variable("data")
    w.variables["data"].set(np.ones((10, 10), dtype="f4"), origin=(0, 0))
    w.close()
    return p


@pytest.fixture
def hazard_time_path(tmp_path: Path) -> Path:
    # A hazard map with a leading (time) and a trailing (ens) non-spatial dimension
    p = Path(tmp_path, "event_map_time.nc")
    with nc4.Dataset(filename=p, mode="w") as ds:
        ds.createDimension("time", 4)
        ds.createDimension("ens", 2)
        for name in ("lat", "lon"):
            ds.createDimension(dimname=name, size=3)
            dim = ds.createVariable(varname=name, datatype="f4", dimensions=(name,))
            dim[:] = np.arange(0.5, 3.0, 1.0)
        ds.createVariable("spatial_ref", "i4").setncattr(
            "crs_wkt", CRS.from_epsg(4326).to_wkt()
        )
        data = ds.createVariable(
            "data", "f4", ("time", "lat", "lon", "ens"), fill_value=-9999.0
        )
        values = np.arange(4 * 3 * 3 * 2, dtype="f4").reshape(4, 3, 3, 2)
        values[:, 0, 0, :] = -9999.0  # nodata in every slice
        values[0, 1, 1, :] = -9999.0  # nodata in one slice
        data[:] = values
        ds.createVariable("plain", "f4", ("lat", "lon"))[:] = 1.0
    return p


@pytest.fixture
def int16_nc_copy(tmp_path: Path) -> Callable[[Path, str], Path]:
    # Copy a netcdf file with one variable stored as int16 (_FillValue=-9999)
    def _factory(src: Path, var: str) -> Path:
        dst = Path(tmp_path, f"{src.stem}_int16.nc")
        with nc4.Dataset(src) as ds_src, nc4.Dataset(dst, "w") as ds_dst:
            ds_src.set_auto_mask(False)
            for name, dim in ds_src.dimensions.items():
                ds_dst.createDimension(name, len(dim))
            for name, v in ds_src.variables.items():
                attrs = {k: v.getncattr(k) for k in v.ncattrs()}
                fill = attrs.pop("_FillValue", None)
                data = v[:]
                if name == var:
                    nodata = data == fill if fill is not None else False
                    data = np.round(data).astype(np.int16)
                    data[nodata] = -9999
                    dtype, fill = np.int16, np.int16(-9999)
                else:
                    dtype = v.datatype
                out = ds_dst.createVariable(name, dtype, v.dimensions, fill_value=fill)
                out.setncatts(attrs)
                out[:] = data
        return dst

    return _factory


## Rotated (affine) grids and geometries
@pytest.fixture(scope="session")
def rotate_xy() -> Callable[[Any, Any], tuple[np.ndarray, np.ndarray]]:
    # Rotate coordinates around the centre of the (0, 10) test domain
    def _rotate(x, y):
        x, y = np.asarray(x) - 5.0, np.asarray(y) - 5.0
        return (
            5.0 + ROTATION[0, 0] * x + ROTATION[0, 1] * y,
            5.0 + ROTATION[1, 0] * x + ROTATION[1, 1] * y,
        )

    return _rotate


@pytest.fixture(scope="session")
def rotate_gtf(
    rotate_xy: Callable[[Any, Any], tuple[np.ndarray, np.ndarray]],
) -> Callable[[tuple], tuple]:
    # Rotate a geotransform in the same way, the cell steps are vectors
    def _rotate(gtf: tuple) -> tuple:
        x0, y0 = rotate_xy(gtf[0], gtf[3])
        a, d = ROTATION @ np.array([gtf[1], gtf[4]])
        b, e = ROTATION @ np.array([gtf[2], gtf[5]])
        return tuple(float(v) for v in (x0, a, b, y0, d, e))

    return _rotate


@pytest.fixture(scope="session")
def hazard_event_transform_rotated(rotate_gtf: Callable[[tuple], tuple]) -> tuple:
    # The geotransform of the hazard event map, when rotated
    return rotate_gtf((0.0, 1.0, 0.0, 10.0, 0.0, -1.0))


@pytest.fixture(scope="session")
def hazard_event_highres_path(testdata_dir: Path) -> Path:
    p = Path(testdata_dir, "event_map_highres.nc")
    assert p.is_file()
    return p


@pytest.fixture(scope="session")
def hazard_risk_path(testdata_dir: Path) -> Path:
    p = Path(testdata_dir, "risk_map.nc")
    assert p.is_file()
    return p


@pytest.fixture(scope="session")
def csv_path(testdata_dir: Path) -> Path:
    p = Path(testdata_dir, "table.csv")
    assert p.is_file()
    return p


@pytest.fixture(scope="session")
def vulnerability_path(testdata_dir: Path) -> Path:
    p = Path(testdata_dir, "curves.nc")
    assert p.is_file()
    return p


@pytest.fixture(scope="session")
def vulnerability_cat_path(testdata_dir: Path) -> Path:
    p = Path(testdata_dir, "curves_cat.nc")
    assert p.is_file()
    return p


# Config file and settings factories
@pytest.fixture
def settings_files(testdata_dir: Path) -> Path:
    def _factory(file: Path | str):
        p = Path(testdata_dir, file)
        assert p.is_file()
        return p

    return _factory


@pytest.fixture
def model_settings(settings_files) -> GeomSettings | GridSettings:
    def _factory(file: Path | str):
        file = Path(file)
        if not file.is_absolute():
            file = settings_files(file)
        settings = load_settings(file)
        return settings

    return _factory


# Other data structures used globally
@pytest.fixture(scope="session")
def crs_4326() -> CRS:
    s = CRS.from_user_input("EPSG:4326")
    return s


@pytest.fixture(scope="session")
def crs_3857() -> CRS:
    s = CRS.from_user_input("EPSG:3857")
    return s


@pytest.fixture
def exposure_cols() -> dict:
    c = {
        "object_id": 0,
        "fn_damage_structure": 1,
        "fn_damage_content": 2,
        "max_damage_structure": 3,
        "max_damage_content": 4,
    }
    return c


@pytest.fixture(scope="session")
def exposure_geom_data(exposure_geom_path: Path) -> FlatGeobufReader:
    ds = open_geom(exposure_geom_path)  # Read only
    assert isinstance(ds, FlatGeobufReader)
    return ds


@pytest.fixture(scope="session")
def exposure_geom_rotated_data(exposure_geom_rotated_path: Path) -> FlatGeobufReader:
    ds = open_geom(exposure_geom_rotated_path)  # Read only
    assert isinstance(ds, FlatGeobufReader)
    return ds


@pytest.fixture
def exposure_grid_data(exposure_grid_path: Path) -> NetcdfReader:
    ds = open_grid(exposure_grid_path)  # Read only
    ds.load()
    assert isinstance(ds, NetcdfReader)
    return ds


@pytest.fixture
def exposure_grid_cat_data(exposure_grid_cat_path: Path) -> NetcdfReader:
    ds = open_grid(exposure_grid_cat_path)  # Read only
    ds.load()
    assert isinstance(ds, NetcdfReader)
    return ds


@pytest.fixture(scope="session")
def hazard_event_data(hazard_event_path: Path) -> NetcdfReader:
    ds = open_grid(hazard_event_path)  # Read only
    ds.load()
    assert isinstance(ds, NetcdfReader)
    return ds


@pytest.fixture
def hazard_event_highres_data(hazard_event_highres_path: Path) -> NetcdfReader:
    ds = open_grid(hazard_event_highres_path)  # Read only
    assert isinstance(ds, NetcdfReader)
    return ds


@pytest.fixture
def hazard_event_rotated_data(hazard_event_rotated_path: Path) -> NetcdfReader:
    ds = open_grid(hazard_event_rotated_path)  # Read only
    assert isinstance(ds, NetcdfReader)
    return ds


@pytest.fixture(scope="session")
def hazard_risk_data(hazard_risk_path: Path) -> NetcdfReader:
    ds = open_grid(hazard_risk_path)  # Read only
    ds.load()
    assert isinstance(ds, NetcdfReader)
    return ds


@pytest.fixture(scope="session")
def hazard_risk_data_subsets(hazard_risk_path: Path) -> NetcdfReader:
    ds = open_grid(hazard_risk_path)  # Read only
    assert isinstance(ds, NetcdfReader)
    return ds


@pytest.fixture
def mocked_exp_grid(
    crs_4326: CRS,
) -> MagicMock:
    grid = MagicMock()
    # Set attributes for practical use on the shared profile
    grid.profile = MagicMock()
    grid.profile.transform = (0, 1.0, 0.0, 10.0, 0.0, -1.0)
    grid.profile.crs = crs_4326
    grid.profile.shape = (10, 10)
    return grid


@pytest.fixture
def mocked_hazard_grid(
    crs_4326: CRS,
) -> MagicMock:
    grid = MagicMock()
    # Set attributes for practical use on the shared profile
    grid.profile = MagicMock()
    grid.profile.transform = (0, 1.0, 0.0, 10.0, 0.0, -1.0)
    grid.profile.crs = crs_4326
    grid.profile.shape = (10, 10)
    return grid


@pytest.fixture
def mp_queue() -> Queue:
    ctx = get_context()
    q = Queue(ctx=ctx, maxsize=2)
    return q


@pytest.fixture
def settings_dummy() -> dict[str, Any]:
    return {
        "hazard": {
            "file": "event_map.nc",
            "variables": [{"name": "data", "type": "water_depth"}],
        },
        "vulnerability": {
            "file": "curves.nc",
            "variables": [
                {
                    "name": "default",
                    "method": "flood.depth",
                    "types": {"depth_default": "water_depth"},
                }
            ],
        },
    }


@pytest.fixture(scope="session")
def vulnerability_data(csv_path: Path) -> Table:
    ds = open_csv(csv_path, index="depth")
    assert isinstance(ds, Table)
    return ds


## Capturing logging messages
class CapLogger(Logger):
    """Logging class for capturing texting logging."""

    @property
    def text(self) -> str:
        stream = self._handlers[0].stream
        stream.seek(0)
        return stream.read()


@pytest.fixture
def log_buffer() -> io.StringIO:
    buffer = io.StringIO()
    return buffer


@pytest.fixture
def caplog(log_buffer: io.StringIO) -> CapLogger:
    logger = CapLogger("fiat")
    logger._handlers = []
    logger.add_stream_handler(name="Capture", level=2, stream=log_buffer)
    return logger
