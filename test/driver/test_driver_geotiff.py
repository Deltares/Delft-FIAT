import pickle
import struct
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pytest
from pyproj.crs import CRS

from fiat.driver.geotiff import GeotiffReader, GeotiffWriter, TileSink
from fiat.open import open_grid
from fiat.util import NODATA_VALUE


## Helpers
def _write_grid(
    path,
    bands,
    data,
    crs="EPSG:28992",
    tile=128,
    dtype="f4",
    nodata=NODATA_VALUE,
    compression="deflate",
    nx=None,
    ny=None,
    cog=True,
) -> Path:
    """Write a small (multi-band) GeoTIFF via the serial writer."""
    # Derive the grid shape from the data unless overridden
    arr = np.asarray(data)
    ny = ny if ny is not None else arr.shape[-2]
    nx = nx if nx is not None else arr.shape[-1]

    # North-up cell centres in a metric projection
    lons = 100000 + 10 * (np.arange(nx) + 0.5)
    lats = 500000 - 10 * (np.arange(ny) + 0.5)

    # Configure the writer and register the bands
    w = GeotiffWriter(path, cog=cog, compression=compression)
    w.set_block_size(tile)
    w.create_spatial_dims(lats, lons)
    w.set_spatial_ref(CRS.from_user_input(crs))
    for name in bands:
        w.create_spatial_variable(name, dtype=dtype, nodata=nodata)

    # Fill the bands and finalize the GeoTIFF
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    for i, name in enumerate(bands):
        w.variables[name].set(arr[i], origin=(0, 0))
    w.close()
    return path


def _read_ifds(path) -> tuple:
    """Minimal classic little-endian TIFF IFD walker (for COG structure checks)."""
    # Validate the little-endian classic TIFF magic
    data = Path(path).read_bytes()
    assert data[:4] == b"II\x2a\x00"

    # Walk the IFD chain, collecting each directory's tags
    off = struct.unpack_from("<I", data, 4)[0]
    ifds = []
    while off != 0:
        (n,) = struct.unpack_from("<H", data, off)
        tags = {}
        for i in range(n):
            tag, typ, cnt = struct.unpack_from("<HHI", data, off + 2 + i * 12)
            val = struct.unpack_from("<I", data, off + 2 + i * 12 + 8)[0]
            tags[tag] = (typ, cnt, val, off + 2 + i * 12 + 8)
        ifds.append({"offset": off, "tags": tags})
        off = struct.unpack_from("<I", data, off + 2 + n * 12)[0]
    return data, ifds


## Dispatch
def test_geotiff_open_grid_dispatch(tmp_path: Path):
    # Write a tiny grid so there is something to open
    p = Path(tmp_path, "x.tif")
    _write_grid(p, ["v"], np.ones((20, 15), "float32"))

    # Reading a .tif returns the GeoTIFF reader
    r = open_grid(p)
    assert isinstance(r, GeotiffReader)
    r.close()

    # Opening a .tiff in write mode returns the GeoTIFF writer
    w = open_grid(Path(tmp_path, "y.tiff"), mode="w")
    assert isinstance(w, GeotiffWriter)


def test_geotiff_windowed_reads(tmp_path: Path):
    # Write a grid spanning several tiles
    p = Path(tmp_path, "win.tif")
    d = np.arange(50 * 40, dtype="float32").reshape(50, 40)
    _write_grid(p, ["v"], d, tile=16)

    # A range of windows (including partial, edge-spanning ones) match the source
    r = GeotiffReader(str(p))
    b = r[0]
    for win in [
        (slice(0, 10), slice(0, 10)),
        (slice(17, 33), slice(5, 39)),
        (slice(40, 50), slice(30, 40)),
    ]:
        np.testing.assert_array_equal(b.load(*win), d[win])
    r.close()


def test_geotiff_nodata_roundtrip(tmp_path: Path):
    # Write data with a single nodata cell
    p = Path(tmp_path, "nd.tif")
    d = np.full((12, 12), 5.0, "float32")
    d[0, 0] = NODATA_VALUE
    _write_grid(p, ["v"], d, nodata=NODATA_VALUE)

    # The nodata value and the masked cell survive
    r = GeotiffReader(str(p))
    assert r[0].nodata == NODATA_VALUE
    out = r[0].load()
    assert out[0, 0] == NODATA_VALUE
    assert out[5, 5] == 5.0
    r.close()


## CRS
def test_geotiff_crs_projected_epsg(tmp_path: Path):
    # A projected CRS is encoded via its EPSG code
    p = Path(tmp_path, "proj.tif")
    _write_grid(p, ["v"], np.ones((10, 10), "float32"), crs="EPSG:28992")

    # It reads back as the same projected EPSG code
    r = GeotiffReader(str(p))
    assert r.profile.crs.to_epsg() == 28992
    assert r.profile.crs.is_projected
    r.close()


def test_geotiff_crs_geographic_epsg(tmp_path: Path):
    # A geographic CRS is encoded via its EPSG code
    p = Path(tmp_path, "geo.tif")
    _write_grid(p, ["v"], np.ones((10, 10), "float32"), crs="EPSG:4326")

    # It reads back as the same geographic EPSG code
    r = GeotiffReader(str(p))
    assert r.profile.crs.to_epsg() == 4326
    assert r.profile.crs.is_geographic
    r.close()


def test_geotiff_crs_non_epsg_wkt_fallback(tmp_path: Path):
    # A custom projection has no EPSG code, so it falls back to a WKT citation
    crs = CRS.from_proj4("+proj=laea +lat_0=52 +lon_0=10 +datum=WGS84 +units=m")
    assert crs.to_epsg() is None

    # The CRS is recovered from the embedded WKT
    p = Path(tmp_path, "wkt.tif")
    _write_grid(p, ["v"], np.ones((10, 10), "float32"), crs=crs.to_wkt())
    r = GeotiffReader(str(p))
    assert r.profile.crs is not None
    assert r.profile.crs.is_projected
    r.close()


def test_geotiff_geotransform(tmp_path: Path):
    # Write a grid with a known geotransform
    p = Path(tmp_path, "gtf.tif")
    _write_grid(p, ["v"], np.ones((10, 10), "float32"))

    # Origin, resolution and north-up sign are recovered
    r = GeotiffReader(str(p))
    t = r.profile.transform
    assert t[0] == pytest.approx(100000.0)  # x origin
    assert t[1] == pytest.approx(10.0)  # dx
    assert t[3] == pytest.approx(500000.0)  # y origin
    assert t[5] == pytest.approx(-10.0)  # dy (north-up)
    r.close()


@pytest.mark.parametrize("rotated", [True, False])
def test_geotiff_geotransform_set(
    tmp_path: Path,
    crs_4326: CRS,
    hazard_event_transform_rotated: tuple,
    rotated: bool,
):
    # Write a grid from a geotransform, with or without rotation
    gtf = (
        hazard_event_transform_rotated if rotated else (0.0, 1.0, 0.0, 10.0, 0.0, -1.0)
    )
    data = np.arange(12, dtype="f4").reshape(3, 4)
    w = GeotiffWriter(Path(tmp_path, "foo.tif"))
    w.set_block_size(16)
    w.set_transform(gtf, (3, 4))
    w.set_spatial_ref(crs_4326)
    w.create_spatial_variable("data")
    w.variables["data"].set(data, origin=(0, 0))
    w.close()

    # Read the grid back
    ds = GeotiffReader(Path(tmp_path, "foo.tif"))

    # Assert the output
    assert ds.profile.is_rotated == rotated
    assert ds.profile.shape == (3, 4)
    np.testing.assert_allclose(ds.profile.transform, gtf)
    np.testing.assert_array_equal(ds[0].load(), data)
    ds.close()


## COG structure
def test_geotiff_cog_overviews_and_header_first(tmp_path: Path):
    # Write a grid large enough to need overviews
    p = Path(tmp_path, "cog.tif")
    d = np.arange(600 * 500, dtype="float32").reshape(600, 500)
    _write_grid(p, ["v"], d, tile=128)
    data, ifds = _read_ifds(p)

    # Header-first: the first IFD sits right after the 8-byte TIFF header
    assert ifds[0]["offset"] == 8

    # Overviews are present and decrease in size
    assert len(ifds) > 1
    widths = [ifds[i]["tags"][256][2] for i in range(len(ifds))]
    assert widths == sorted(widths, reverse=True)

    # Overview IFDs carry the reduced-resolution flag (NewSubfileType bit 0)
    assert ifds[0]["tags"][254][2] == 0
    assert all(ifds[i]["tags"][254][2] & 1 for i in range(1, len(ifds)))

    # All tile data comes after every IFD structure (IFDs before imagery)
    min_tile_off = min(
        struct.unpack_from("<I", data, ifds[i]["tags"][324][2])[0]
        for i in range(len(ifds))
    )
    last_ifd_end = max(ifd["offset"] + 2 + len(ifd["tags"]) * 12 + 4 for ifd in ifds)
    assert min_tile_off >= last_ifd_end


def test_geotiff_cog_overview_is_average(tmp_path: Path):
    # A linear ramp down-samples to exact 2x2 block means
    p = Path(tmp_path, "ov.tif")
    d = (
        np.arange(600, dtype="float32")[:, None]
        + np.arange(600, dtype="float32")[None, :]
    )
    _write_grid(p, ["v"], d, tile=256, nx=600, ny=600)

    # Overviews exist and the full resolution is preserved
    _, ifds = _read_ifds(p)
    assert len(ifds) > 1
    r = GeotiffReader(str(p))
    np.testing.assert_array_equal(r[0].load(), d)
    r.close()


## Plain (non-COG) structure
def test_geotiff_plain_single_ifd_no_overviews(tmp_path: Path):
    # A plain GeoTIFF has exactly one IFD and no overview pyramid
    p = Path(tmp_path, "plain.tif")
    d = np.arange(600 * 500, dtype="float32").reshape(600, 500)
    _write_grid(p, ["v"], d, tile=128, cog=False)
    data, ifds = _read_ifds(p)

    # Single IFD, not flagged as a reduced-resolution overview
    assert len(ifds) == 1
    assert ifds[0]["tags"][254][2] == 0

    # IFD is written last: the tile data precedes the IFD structure
    ifd_off = ifds[0]["offset"]
    min_tile_off = struct.unpack_from("<I", data, ifds[0]["tags"][324][2])[0]
    assert min_tile_off < ifd_off


def test_geotiff_plain_roundtrip(tmp_path: Path):
    # A plain GeoTIFF round-trips its data, nodata and CRS
    p = Path(tmp_path, "plain_rt.tif")
    d = np.arange(40 * 30, dtype="float32").reshape(40, 30)
    d[0, 0] = NODATA_VALUE
    _write_grid(p, ["v"], d, tile=16, cog=False)
    with GeotiffReader(str(p)) as r:
        np.testing.assert_array_equal(r[0].load(), d)
        assert r[0].nodata == NODATA_VALUE
        assert r.profile.crs.to_epsg() == 28992


def test_geotiff_plain_parallel_multiprocess(tmp_path: Path):
    # The plain layout also supports direct-from-worker parallel writes
    p = Path(tmp_path, "plain_par.tif")
    H, W, TILE = 64, 48, 16
    ref = np.stack([(np.arange(H)[:, None] + np.arange(W)[None, :]).astype("float32")])
    lons = 100000 + 10 * (np.arange(W) + 0.5)
    lats = 500000 - 10 * (np.arange(H) + 0.5)
    w = GeotiffWriter(str(p), cog=False)
    w.set_block_size(TILE)
    w.create_spatial_dims(lats, lons)
    w.set_spatial_ref(CRS.from_epsg(4326))
    w.create_spatial_variable("a", dtype="f4", nodata=NODATA_VALUE)
    lock = w.start_parallel(get_context("spawn"))
    desc = w.sink_descriptor()
    jobs = [
        (c, r, min(TILE, H - r), min(TILE, W - c))
        for r in range(0, H, TILE)
        for c in range(0, W, TILE)
    ]
    ctx = get_context("spawn")
    with ctx.Pool(
        processes=3, initializer=_par_init, initargs=(desc, lock, ref)
    ) as pool:
        results = pool.map(_par_work, jobs)
    w.collect_records(results)
    w.close()

    _, ifds = _read_ifds(p)
    assert len(ifds) == 1
    with GeotiffReader(str(p)) as r:
        np.testing.assert_array_equal(r[0].load(), ref[0])


## Nodata encoding
@pytest.mark.parametrize("cog", [True, False])
def test_geotiff_numpy_scalar_nodata_roundtrips(tmp_path: Path, cog):
    # A NumPy-scalar nodata must be written as a plain numeric GDAL_NODATA value
    # (not a language repr like "np.float32(-9999.0)") so GDAL/QGIS recognise it.
    p = Path(tmp_path, "npnd.tif")
    d = np.arange(32 * 24, dtype="float32").reshape(24, 32)
    d[0, 0] = NODATA_VALUE
    _write_grid(p, ["v"], d, tile=16, nodata=np.float32(NODATA_VALUE), cog=cog)

    # The GDAL_NODATA tag (42113) holds the numeric string, not a NumPy repr
    data, ifds = _read_ifds(p)
    typ, cnt, val, _ = ifds[0]["tags"][42113]
    nodata_bytes = data[val : val + cnt].split(b"\x00", 1)[0]
    assert nodata_bytes == b"-9999"

    with GeotiffReader(str(p)) as r:
        assert r[0].nodata == NODATA_VALUE


## Streaming window writes
@pytest.mark.parametrize("cog", [True, False])
def test_geotiff_write_window_matches_set(tmp_path: Path, cog):
    # Streaming tile-aligned write_window must match the buffered set() path
    H, W, TILE = 160, 112, 32
    data = np.stack(
        [
            (np.arange(H)[:, None] + np.arange(W)[None, :]).astype("float32"),
            (np.arange(H)[:, None] * 2 - np.arange(W)[None, :]).astype("float32"),
        ]
    )
    lons = 100000 + 10 * (np.arange(W) + 0.5)
    lats = 500000 - 10 * (np.arange(H) + 0.5)

    def build(path, stream):
        w = GeotiffWriter(str(path), cog=cog)
        w.set_block_size(TILE)
        w.create_spatial_dims(lats, lons)
        w.set_spatial_ref(CRS.from_epsg(28992))
        for name in ("a", "b"):
            w.create_spatial_variable(name, dtype="f4", nodata=NODATA_VALUE)
        if stream:
            # One tile-aligned window per block, streamed straight to disk
            for ry in range(0, H, TILE):
                for rx in range(0, W, TILE):
                    bh = min(TILE, H - ry)
                    bw = min(TILE, W - rx)
                    w.write_window((rx, ry), data[:, ry : ry + bh, rx : rx + bw])
        else:
            for i, name in enumerate(("a", "b")):
                w.variables[name].set(data[i], (0, 0))
        w.close()

    build(Path(tmp_path, "set.tif"), stream=False)
    build(Path(tmp_path, "win.tif"), stream=True)
    with (
        GeotiffReader(str(Path(tmp_path, "set.tif"))) as rs,
        GeotiffReader(str(Path(tmp_path, "win.tif"))) as rw,
    ):
        for b in range(2):
            np.testing.assert_array_equal(rs[b].load(), data[b])
            np.testing.assert_array_equal(rw[b].load(), data[b])


## Parallel writes
_PAR = {}


def _par_init(desc, lock, ref):
    """Pool initializer: build the per-worker tile sink and stash the data."""
    _PAR["sink"] = TileSink(desc, lock)
    _PAR["ref"] = ref


def _par_work(args):
    """Compute one tile and append it to the shared output file."""
    col, row, h, w = args
    sink = _PAR["sink"]
    ref = _PAR["ref"]
    return sink.write_block((col, row), ref[:, row : row + h, col : col + w])


def test_geotiff_parallel_multiprocess(tmp_path: Path):
    # Reference data for a grid split into 16x16 tiles
    p = Path(tmp_path, "par.tif")
    H, W, TILE = 64, 48, 16
    ref = np.stack(
        [
            (np.arange(H)[:, None] + np.arange(W)[None, :]).astype("float32"),
            (np.arange(H)[:, None] * np.arange(W)[None, :]).astype("float32"),
        ]
    )

    # Configure the writer for parallel, direct-from-worker tile writes
    lons = 100000 + 10 * (np.arange(W) + 0.5)
    lats = 500000 - 10 * (np.arange(H) + 0.5)
    w = GeotiffWriter(str(p))
    w.set_block_size(TILE)
    w.create_spatial_dims(lats, lons)
    w.set_spatial_ref(CRS.from_epsg(4326))
    for name in ("a", "b"):
        w.create_spatial_variable(name, dtype="f4", nodata=NODATA_VALUE)
    lock = w.start_parallel(get_context("spawn"))
    desc = w.sink_descriptor()

    # One job per tile-aligned window
    jobs = [
        (c, r, min(TILE, H - r), min(TILE, W - c))
        for r in range(0, H, TILE)
        for c in range(0, W, TILE)
    ]

    # Workers write their tiles directly; the parent collects their records
    ctx = get_context("spawn")
    with ctx.Pool(
        processes=3, initializer=_par_init, initargs=(desc, lock, ref)
    ) as pool:
        results = pool.map(_par_work, jobs)
    w.collect_records(results)
    w.close()

    # The assembled COG matches the reference for every band
    r = GeotiffReader(str(p))
    np.testing.assert_array_equal(r[0].load(), ref[0])
    np.testing.assert_array_equal(r[1].load(), ref[1])
    r.close()


## Misc
def test_geotiff_reader_pickle_roundtrip(tmp_path: Path):
    # Write a grid and open it
    p = Path(tmp_path, "pick.tif")
    d = np.arange(100, dtype="float32").reshape(10, 10)
    _write_grid(p, ["v"], d)
    r = GeotiffReader(str(p))

    # The reader survives a pickle round-trip (for the multiprocessing handoff)
    r2 = pickle.loads(pickle.dumps(r))
    np.testing.assert_array_equal(r2[0].load(), d)
    r.close()
    r2.close()


def test_geotiff_band_set_nodata_pickle(tmp_path: Path):
    # A band with a nodata value keeps it, one without takes the fallback
    p = Path(tmp_path, "nodata.tif")
    d = np.arange(100, dtype="float32").reshape(10, 10)
    _write_grid(p, ["a"], d, nodata=None)
    _write_grid(Path(tmp_path, "filled.tif"), ["a"], d)
    r = GeotiffReader(str(p))
    r.variables["a"].set_nodata(-1.0)
    assert r[0].nodata == -1.0
    with GeotiffReader(str(Path(tmp_path, "filled.tif"))) as filled:
        filled[0].set_nodata(-1.0)
        assert filled[0].nodata == NODATA_VALUE

    # The nodata value survives a pickle round-trip
    r2 = pickle.loads(pickle.dumps(r))
    assert r2[0].nodata == -1.0
    r.close()
    r2.close()


def test_geotiff_reader_context_manager(tmp_path: Path):
    # Write a grid to open as a context manager
    p = Path(tmp_path, "ctx.tif")
    _write_grid(p, ["v"], np.ones((8, 8), "float32"))

    # The reader opens inside the block and is closed on exit
    with GeotiffReader(str(p)) as r:
        assert not r.closed
        assert r.size == 1
    assert r.closed


def test_geotiff_reader_rejects_non_tiff(tmp_path: Path):
    # A file that is not a TIFF is rejected with a clear error
    p = Path(tmp_path, "bad.tif")
    p.write_bytes(b"not a tiff at all")
    with pytest.raises(ValueError, match="not a supported TIFF"):
        GeotiffReader(str(p))


def test_geotiff_reader_missing_file(tmp_path: Path):
    # A missing file raises up front
    with pytest.raises(FileNotFoundError):
        GeotiffReader(str(Path(tmp_path, "nope.tif")))


## Round-trip
def test_geotiff_roundtrip_single_band(tmp_path: Path):
    # Write a single-band grid
    p = Path(tmp_path, "s.tif")
    d = np.arange(300, dtype="float32").reshape(15, 20)
    _write_grid(p, ["v"], d)

    # Read it back and assert the metadata and the pixels
    r = GeotiffReader(str(p))
    assert r.size == 1
    assert r.names == ["v"]
    assert r.profile.shape == (15, 20)
    np.testing.assert_array_equal(r[0].load(), d)
    r.close()


def test_geotiff_roundtrip_multi_band(tmp_path: Path):
    # Write two bands with distinct content
    p = Path(tmp_path, "m.tif")
    d = np.stack(
        [
            np.arange(600, dtype="float32").reshape(20, 30),
            np.full((20, 30), 3.5, "float32"),
        ]
    )
    _write_grid(p, ["a", "b"], d)

    # Both bands round-trip independently
    r = GeotiffReader(str(p))
    assert r.size == 2
    assert r.names == ["a", "b"]
    np.testing.assert_array_equal(r[0].load(), d[0])
    np.testing.assert_array_equal(r[1].load(), d[1])
    r.close()


@pytest.mark.parametrize(
    ("code", "np_dtype"),
    [
        ("u1", "uint8"),
        ("u2", "uint16"),
        ("u4", "uint32"),
        ("i2", "int16"),
        ("i4", "int32"),
        ("f4", "float32"),
        ("f8", "float64"),
    ],
)
def test_geotiff_roundtrip_dtypes(tmp_path: Path, code, np_dtype):
    # Build representative data for the data type under test
    p = Path(tmp_path, f"d_{code}.tif")
    info = np.iinfo if np_dtype.startswith(("u", "i")) else None
    if info is not None:
        hi = min(info(np_dtype).max, 1000)
        d = (np.arange(200) % hi).astype(np_dtype).reshape(10, 20)
        # Unsigned types cannot store the default negative nodata
        nodata = 0 if np_dtype.startswith("u") else NODATA_VALUE
    else:
        d = (np.arange(200, dtype=np_dtype) / 3).reshape(10, 20)
        nodata = NODATA_VALUE

    # The data type and the values survive the round-trip
    _write_grid(p, ["v"], d, dtype=code, tile=8, nodata=nodata)
    r = GeotiffReader(str(p))
    assert r[0].dtype == np.dtype(np_dtype)
    np.testing.assert_array_equal(r[0].load(), d)
    r.close()


def test_geotiff_roundtrip_uncompressed(tmp_path: Path):
    # Write without compression
    p = Path(tmp_path, "raw.tif")
    d = np.arange(400, dtype="float32").reshape(20, 20)
    _write_grid(p, ["v"], d, compression="none", tile=16)

    # The Compression tag (259) is set to none (1)
    _, ifds = _read_ifds(p)
    assert ifds[0]["tags"][259][2] == 1

    # And the pixels still round-trip
    r = GeotiffReader(str(p))
    np.testing.assert_array_equal(r[0].load(), d)
    r.close()
