"""Base FIAT utility."""

import importlib
import io
import math
import os
import re
import sys
import time
from gc import get_referents
from itertools import product
from pathlib import Path
from types import FunctionType, ModuleType
from typing import Any, Callable, Generator

import numpy as np
import regex
from pyproj.crs import CRS

## Config entries
# Building blocks
AREA = "area"
CATEGORIZED = "categorized"
CENTROID = "centroid"
CHUNK = "chunk"
COMBINED = "combined"
CONFIG = "config"
CRSS = "crs"
CURVE = "curve"
BASE = "base"
BUFFERS = "buffers"
CASUALTIES = "casualties"
DAMAGE = "damage"
DEFAULT = "default"
DEPTH = "depth"
DURATION = "duration"
EAD = "ead"
EXPOSURE = "exposure"
FIAT = "fiat"
FILE = "file"
FLOOD = "flood"
FN = "fn"
FORCE = "force"
GENERIC = "generic"
GEOM = "geom"
GRID = "grid"
HAZARD = "hazard"
IMPACT = "impact"
INDEX = "index"
INPUT = "input"
LEADING = "leading"
LEVEL = "level"
LOG = "log"
MAX = "max"
MEAN = "mean"
META = "meta"
METHOD = "method"
MIN = "min"
MODEL = "model"
NAME = "name"
OUTPUT = "output"
PATH = "path"
PROJECTION = "projection"
REDUCE = "reduce"
RESALG = "resalg"
RISING = "rising"
RISK = "risk"
RP = "rp"
RUN = "run"
SETTINGS = "settings"
THREADS = "threads"
TOTAL = "total"
TYPE = "type"
TYPES = f"{TYPE}s"
VALUE = "value"
VALUES = f"{VALUE}s"
VARIABLES = "variables"
VELOCITY = "velocity"
VULNERABILITY = "vulnerability"
WATER = "water"
WINDOW = "window"
ZONAL = "zonal"
# Model settings
MODEL_GEOM_CHUNK = f"{MODEL}.{GEOM}.{CHUNK}"
MODEL_GRID_BASE = f"{MODEL}.{GRID}.{BASE}"
MODEL_GRID_BUFFERS = f"{MODEL}.{GRID}.{BUFFERS}"
MODEL_GRID_CHUNK = f"{MODEL}.{GRID}.{CHUNK}"
MODEL_LOGLEVEL = f"{MODEL}.{LOG}{LEVEL}"
MODEL_PROJECTION = f"{MODEL}.{PROJECTION}"
MODEL_PROJECTION_CRS = f"{MODEL}.{PROJECTION}.{CRSS}"
MODEL_PROJECTION_FORCE = f"{MODEL}.{PROJECTION}.{FORCE}"
MODEL_RISK = f"{MODEL}.{RISK}"
MODEL_THREADS = f"{MODEL}.{THREADS}"
MODEL_TYPE = f"{MODEL}.{TYPE}"
# Output
OUTPUT_PATH = f"{OUTPUT}.{PATH}"
OUTPUT_GEOM_FILE = f"{OUTPUT}.{GEOM}.{FILE}"
OUTPUT_GRID_FILE = f"{OUTPUT}.{GRID}.{FILE}"
# Input
AREA__METHOD = f"{AREA}_{METHOD}"
AREA__METHODS = [AREA, CENTROID]
EXPOSURE_GEOM = f"{EXPOSURE}.{GEOM}"
EXPOSURE_GEOM_FILE = f"{EXPOSURE_GEOM}.{FILE}"
EXPOSURE_GEOM_IMPACT__TYPES = f"{EXPOSURE}.{GEOM}.{IMPACT}_{TYPE}"
EXPOSURE_GEOM_SETTINGS = f"{EXPOSURE_GEOM}.{SETTINGS}"
EXPOSURE_GRID = f"{EXPOSURE}.{GRID}"
EXPOSURE_GRID_FILE = f"{EXPOSURE_GRID}.{FILE}"
EXPOSURE_GRID_RESALG = f"{EXPOSURE_GRID}.{RESALG}"
EXPOSURE_GRID_SETTINGS = f"{EXPOSURE_GRID}.{SETTINGS}"
HAZARD_FILE = f"{HAZARD}.{FILE}"
HAZARD_RESALG = f"{HAZARD}.{RESALG}"
HAZARD_SETTINGS = f"{HAZARD}.{SETTINGS}"
HAZARD_TYPE = f"{HAZARD}.{TYPE}"
IMPACT__TYPE = f"{IMPACT}_{TYPE}"
IMPACT__TYPES = f"{IMPACT}_{TYPES}"
VULNERABILITY_FILE = f"{VULNERABILITY}.{FILE}"
VULNERABILITY_SETTINGS = f"{VULNERABILITY}.{SETTINGS}"
ZONAL__METHOD = f"{ZONAL}_{METHOD}"
# Internal
EXPOSURE__META = f"{EXPOSURE}_{META}"
FIAT_METHOD = f"{FIAT}.{METHOD}"
FLOOD_DEPTH = f"{FLOOD}.{DEPTH}"
FLOOD_DEPTH_DURATION = f"{FLOOD}.{DEPTH}_{DURATION}"
FLOOD_DEPTH_DURATION_2D = f"{FLOOD_DEPTH_DURATION}_2d"
FLOOD_LEVEL = f"{FLOOD}.{LEVEL}"
FN__CURVE = f"{FN}_{CURVE}"
HAZARD__META = f"{HAZARD}_{META}"
OUTPUT__PATH = f"{OUTPUT}_{PATH}"
RUN__META = f"{RUN}_{META}"
VULNERABILITY__META = f"{VULNERABILITY}_{META}"

## Define other string variables
OBJECT_ID = "object_id"

## Define data values
NODATA_VALUE = -9999
# Maximum deviation of an affine grid, relative to the cell size
AFFINE_RTOL = 1e-3
# Available reducers
REDUCERS = ("max", "min", "mean", "sum", "median")

## Define function variables for FIAT
BLACKLIST = type, ModuleType, FunctionType
DD_NEED_IMPLEMENTED = "Dunder method needs to be implemented."
DD_NOT_IMPLEMENTED = "Dunder method not yet implemented."
FILE_ATTRIBUTE_HIDDEN = 0x02
MANDATORY_MODEL_ENTRIES = [
    HAZARD_FILE,
    VULNERABILITY_FILE,
]
MANDATORY_GEOM_ENTRIES = [EXPOSURE_GEOM_FILE]
MANDATORY_GRID_ENTRIES = [EXPOSURE_GRID_FILE]
NEWLINE_CHAR = os.linesep
NEED_IMPLEMENTED = "Method needs to be implemented."
NOT_IMPLEMENTED = "Method not yet implemented."

## Some widely used dictionaries
_dtypes = {
    0: 3,
    1: 2,
    2: 1,
}

_dtypes_reversed = {
    0: str,
    1: int,
    2: float,
    3: str,
}

_dtypes_from_string = {
    "float": float,
    "int": int,
    "str": str,
}

_fields_type_map = {
    "int": 7,  # FlatGeobuf ColumnType.Long
    "float": 10,  # FlatGeobuf ColumnType.Double
    "str": 11,  # FlatGeobuf ColumnType.String
}


## Patterns
def regex_pattern(
    delimiter: str,
    multi: bool = False,
    nchar: bytes = b"\n",
) -> regex.Pattern:
    """Create a regex pattern.

    Parameters
    ----------
    delimiter : str
        The delimiter of the text.
    multi : bool, optional
        Whether is spans multiple lines or not, by default False
    nchar : bytes, optional
        The newline character, by default b"\n"

    Returns
    -------
    regex.Pattern
        Compiled regex pattern.
    """
    nchar_str = nchar.decode()
    if not multi:
        return regex.compile(rf'"[^"]*"(*SKIP)(*FAIL)|{delimiter}'.encode())
    return regex.compile(rf'"[^"]*"(*SKIP)(*FAIL)|{delimiter}|{nchar_str}'.encode())


# Calculation
def mean(values: list[float]) -> float:
    """Very simple python mean."""
    return sum(values) / len(values)


# Chunking helper functions
def text_chunk_gen(
    h: io.IOBase,
    pattern: re.Pattern[bytes],
    chunk_size: int = 100000,
    nchar: bytes = b"\n",
) -> Generator[tuple[Any, list[bytes | Any]], None, None]:
    """Read and split text in chunks.

    Parameters
    ----------
    h : object
        A stream handler.
    pattern : re.Pattern
        Pattern on how to split the text.
    chunk_size : int, optional
        The chunk size in characters, by default 100000
    nchar : bytes, optional
        The newline character, by default b"\n"

    Returns
    -------
    tuple
        Number of lines, split text
    """
    _res = b""
    while True:
        t = h.read(chunk_size)
        if not t:
            if _res:
                _nlines = _res.count(nchar)
                yield _nlines, pattern.split(_res)
            break
        t = _res + t
        try:
            t, _res = t.rsplit(
                nchar,
                1,
            )
        except Exception:
            _res = b""
        _nlines = t.count(nchar)
        sd = pattern.split(t)
        del t
        yield _nlines, sd


def _load_diff(
    size: int,
    threads: int,
    diff: int,
    max_threads: int,
) -> float:
    """Difference in load by adding or removed threads."""
    cur = max(threads, 1)
    new = max(threads + diff, 1)
    # Cant take that single thread away, so infinite
    if cur == 1 and cur == new:
        return np.inf
    # Cant exceed system max
    if cur == max_threads and new >= max_threads:
        return 0
    # The difference in load
    diff_load = (size / cur) - (size / new)
    return abs(diff_load)


def _diff_table(
    sizes: list[int],
    threads_diss: list[int],
    max_threads: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a conditional table of load improvements."""
    # Setup the variables
    n = len(sizes)
    flags = np.zeros((n, n))
    diff = np.ones((n, n)) * np.inf
    multi = [item > 1 for item in threads_diss]
    # Loop through the coordinates
    for i, j in product(range(n), range(n)):
        if i == j:  # Diagonal (Cant take from self)
            continue
        if not multi[j]:  # No threads to take
            continue
        val = _load_diff(sizes[i], threads_diss[i], 1, max_threads) - _load_diff(
            sizes[j], threads_diss[j], -1, max_threads
        )
        if val > 0:  # We have a winner
            flags[i, j] = 1
            diff[i, j] = val
    return flags, diff


def distribute_threads(
    size: list[int],
    threads: int,
) -> list[int]:
    """Sort out the weight of the data on all the threads."""
    n = len(size)
    # First estimate of the thread weight
    thread_diss = [round((item / sum(size)) * threads) for item in size]

    # Check for sizes with no threads assigned
    while 0 in thread_diss:
        # Take the first
        idx = thread_diss.index(0)
        thread_diss[idx] = 1
        # Check if there are others with multiple threads
        multi = [i for i, item in enumerate(thread_diss) if item > 1]
        if len(multi) == 0:
            continue
        # See it there is benefit to taking on of those threads
        # For the one with zero threads
        extra = [_load_diff(size[i], thread_diss[i], -1, threads) for i in multi]
        benefit = [size[idx] > item for item in extra]
        if not any(benefit):
            continue
        # Extract one from the one with more than one, dawai
        idx = extra.index(min([item for i, item in enumerate(extra) if benefit[i]]))
        thread_diss[multi[idx]] -= 1

    # Check for at least all the available threads
    while sum(thread_diss) < threads:
        red = [
            _load_diff(item, thread_diss[i], 1, threads) for i, item in enumerate(size)
        ]
        idx = red.index(max(red))
        thread_diss[idx] += 1

    # Redistribute according to size
    while True:
        flags, diff = _diff_table(size, thread_diss, threads)
        if not np.any(flags):
            break
        idxmin = np.argmin(diff)
        thread_diss[idxmin // n] += 1
        thread_diss[idxmin % n] -= 1

    return thread_diss


# Config related stuff
def _flatten_dict_gen(
    d: dict[str, Any],
    parent_key: str,
    sep: str,
) -> Generator[tuple[str, Any], None, None]:
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if isinstance(v, dict):
            yield from flatten_dict(v, new_key, sep=sep).items()
        else:
            yield new_key, v


def flatten_dict(
    d: dict[str, Any],
    parent_key: str = "",
    sep: str = ".",
) -> dict[str, Any]:
    """Flatten a dictionary.

    Thanks to this post:
    (https://www.freecodecamp.org/news/how-to-flatten-a-dictionary-in-python-in-4-different-ways/).
    """
    return dict(_flatten_dict_gen(d, parent_key, sep))


# GIS related utility
def is_rotated(gtf: tuple[float, ...]) -> bool:
    """Return whether a geotransform has a rotation (or shear) term.

    Parameters
    ----------
    gtf : tuple[float, ...]
        The geotransform of a grid dataset.
        Has the following shape: (left, xres, xrot, upper, yrot, yres).

    Returns
    -------
    bool
        True when the grid is rotated.
    """
    return gtf[2] != 0 or gtf[4] != 0


def get_crs_repr(
    crs: CRS,
) -> str:
    """Get a representation of a spatial reference system object.

    Parameters
    ----------
    crs : CRS
        Spatial reference system.

    Returns
    -------
    str
        Representing string.
    """
    if crs is None:
        raise ValueError("'crs' can not be None.")
    auth = crs.to_authority()

    if auth is None:
        return crs.to_wkt()

    return ":".join(auth)


# Supported vector extensions and their FIAT driver (FlatGeobuf only).
GEOM_DRIVER_MAP = {
    ".fgb": "FlatGeobuf",
}


# I/O stuff
def generic_directory_check(
    path: Path | str,
    root: Path | str | None = None,
) -> Path:
    """Check if a directory exists, create when it does not yet exist.

    Parameters
    ----------
    path : Path | str
        Path to the directory.
    root : str
        Current root/ working directory.
    """
    root = root or Path.cwd()
    path = Path(path)
    if not path.is_absolute():
        path = Path(root, path)
    if not path.exists():
        path.mkdir(parents=True)
    return path


def generic_file_check(
    file: Path | str,
    root: Path | str | None = None,
    error: bool = True,
) -> Path:
    """Check whether a file exists.

    Parameters
    ----------
    file : Path | str
        Path to the file.
    root : Path | str, optional
        Current root/ working directory.
    error : bool, optional
        Whether to error when the file does not exist, by default True.

    Returns
    -------
    Path
        Absolute path to the file.
    """
    root = root or Path.cwd()
    path = Path(file)
    if not path.is_absolute():
        path = Path(root, path)
    if error and not path.is_file():
        raise FileNotFoundError(f"{path.as_posix()} is not a valid file")
    return path


# Misc.
def find_duplicates(elements: tuple[Any] | list[Any]) -> list[Any] | None:
    """Find duplicate elements in an iterable object."""
    uni = list(set(elements))
    counts = [elements.count(elem) for elem in uni]
    dup = [elem for _i, elem in enumerate(uni) if counts[_i] > 1]
    if not dup:
        return None
    return dup


def re_filter(values: list[str], pat: str) -> list[str]:
    """Quickly filter values based on a pattern match."""
    result = []
    pat = os.path.normcase(pat)
    match = re.compile(pat).match
    for val in values:
        if match(val):
            result.append(val)
    return result


def get_module_attr(module_name: str, attr: str) -> Any:
    """Quickly get attribute from a module dynamically."""
    module = importlib.import_module(module_name)
    out = getattr(module, attr)
    return out


def object_size(obj) -> int:  # pragma: no cover
    """Calculate the actual size of an object (bit overestimated).

    Thanks to this post on stackoverflow:
    (https://stackoverflow.com/questions/449560/how-do-i-determine-the-size-of-an-object-in-python).

    Just for internal and debugging uses
    """
    if isinstance(obj, BLACKLIST):
        raise TypeError("getsize() does not take argument of type: " + str(type(obj)))

    seen_ids = set()
    size = 0
    objects = [obj]

    while objects:
        need_referents = []
        for obj in objects:
            if not isinstance(obj, BLACKLIST) and id(obj) not in seen_ids:
                seen_ids.add(id(obj))
                size += sys.getsizeof(obj)
                need_referents.append(obj)
        objects = get_referents(*need_referents)

    return size


def timeit(n: int = 200000) -> Callable[[int], float]:  # pragma: no cover
    """Small timing decorater."""

    def timeit(fn):
        def inner(*args, **kwargs):
            time_array = []
            for _ in range(n):
                s = time.time()
                fn(*args, **kwargs)
                e = time.time() - s
                time_array.append(e)
            return sum(time_array)

        return inner

    return timeit


# Objects for dummy usage
class DummyLock:
    """Mimic Lock functionality while doing nothing."""

    def acquire(self):
        """Call dummy acquire."""
        ...

    def release(self):
        """Call dummy release."""
        ...


class DummyWriter:
    """Mimic the behaviour of an object that is capable of writing."""

    def __init__(self, *args, **kwargs): ...

    def close(self):
        """Call dummy close."""
        ...

    def add(self, *args):
        """Call dummy write."""
        ...

    def add_iterable(self, *args):
        """Call dummy write iterable."""
        ...


# Typing related stuff
def deter_type(
    e: bytes,
    l: int,
) -> int:
    """Detemine the type of a column of text.

    Parameters
    ----------
    e : bytes
        The bytes containing the text.
    l : int
        Number of occurances.

    Returns
    -------
    int
        Type of the column expressed by an integer.
    """
    f_p = rf"((^(-)?\d+(\.\d*)?(E(\+|\-)?\d+)?)$|^$)(\n((^(-)?\d+(\.\d*)?(E(\+|\-)?\d+)?)$|^$)){{{l}}}"  # noqa: E501
    f_c = re.compile(bytes(f_p, "utf-8"), re.MULTILINE | re.IGNORECASE)

    i_p = rf"((^(-)?\d+(E(\+|\-)?\d+)?)$)(\n((^(-)?\d+(E(\+|\-)?\d+)?)$)){{{l}}}"
    i_c = re.compile(bytes(i_p, "utf-8"), re.MULTILINE | re.IGNORECASE)

    v = (
        bool(f_c.match(e)),
        bool(i_c.match(e)),
    )
    return _dtypes[sum(v)]


def deter_dec(
    e: float,
    base: float = 10.0,
) -> int:
    """Detemine the number of decimals."""
    ndec = math.floor(math.log(e) / math.log(base))
    return abs(ndec)


def replace_empty(l: list[bytes]) -> list[str]:
    """Replace empty values by None in a string (i.e. between delimiters)."""
    return ["nan" if not e else e.decode() for e in l]
