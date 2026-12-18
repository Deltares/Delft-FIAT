# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""From-scratch 2D geometry predicates for FIAT (no GEOS / GDAL).

Operates directly on the flat coordinate representation produced by the
FlatGeobuf driver (:class:`fiat.driver.fgb.reader.Geometry`):

* ``xy``    - flat interleaved x, y coordinates (float64),
* ``ends``  - cumulative coordinate-pair counts per ring/line (uint32),
* ``parts`` - cumulative ring counts per polygon for MultiPolygon (uint32).

The predicates reproduce the subset of OGR/GEOS behaviour FIAT relies on:
point-in-polygon, polygon/cell intersection, and a representative interior
point (a replacement for ``OGRGeometry::PointOnSurface``).
"""

import numpy as np

cimport numpy as cnp
from libc.math cimport fabs, hypot

cnp.import_array()


# --- Low level helpers ----------------------------------------------------
cdef inline bint _point_in_rings(const double* xy, const unsigned int* ends,
                                 int ring_start, int ring_end,
                                 double x, double y) noexcept nogil:
    """Even-odd point-in-polygon test across rings [ring_start, ring_end)."""
    cdef bint inside = False
    cdef int r, i, j, seg_start, seg_end
    cdef double xi, yi, xj, yj
    # Cast a horizontal ray from (x, y) and count how many ring edges it crosses;
    # an odd count means the point is inside.
    for r in range(ring_start, ring_end):
        # Ring r spans coordinate pairs [seg_start, seg_end).
        seg_start = ends[r - 1] if r > 0 else 0
        seg_end = ends[r]
        # j trails i by one vertex so (j, i) is the current edge; start with the
        # wrap-around edge (last -> first).
        j = seg_end - 1
        for i in range(seg_start, seg_end):
            xi = xy[2 * i]
            yi = xy[2 * i + 1]
            xj = xy[2 * j]
            yj = xy[2 * j + 1]
            # Edge straddles the ray's y, and the crossing x is to the right.
            if ((yi > y) != (yj > y)) and \
               (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
    return inside


cdef bint _point_in_geom(const double* xy, const unsigned int* ends,
                         int n_ends, const unsigned int* parts, int n_parts,
                         double x, double y) noexcept nogil:
    """Point-in-geometry across a (multi)polygon."""
    cdef int p, ring_start, ring_end
    if n_ends == 0:
        return False
    # Simple polygon: all rings (exterior + holes) participate in one even-odd
    # test, so holes are handled naturally.
    if n_parts == 0:
        return _point_in_rings(xy, ends, 0, n_ends, x, y)
    # MultiPolygon: test each polygon's own ring range; inside any one wins.
    for p in range(n_parts):
        ring_start = parts[p - 1] if p > 0 else 0
        ring_end = parts[p]
        if _point_in_rings(xy, ends, ring_start, ring_end, x, y):
            return True
    return False


cdef inline bint _on_seg(double ax, double ay, double bx, double by,
                         double px, double py) noexcept nogil:
    """Return True if point P lies on segment AB (assuming collinear)."""
    # For collinear points, an inside-the-bbox test is sufficient.
    return (min(ax, bx) <= px <= max(ax, bx)) and \
           (min(ay, by) <= py <= max(ay, by))


cdef inline bint _seg_seg(double ax, double ay, double bx, double by,
                          double cx, double cy, double dx, double dy) noexcept nogil:
    """Return True if segment AB intersects segment CD."""
    # Orientation (2D cross product) of each endpoint against the other segment.
    cdef double d1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    cdef double d2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
    cdef double d3 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx)
    cdef double d4 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx)
    # Proper crossing: C and D are on opposite sides of AB and vice versa.
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return True
    # Collinear/touching cases treated as intersecting when overlapping.
    if d1 == 0 and _on_seg(ax, ay, bx, by, cx, cy):
        return True
    if d2 == 0 and _on_seg(ax, ay, bx, by, dx, dy):
        return True
    if d3 == 0 and _on_seg(cx, cy, dx, dy, ax, ay):
        return True
    if d4 == 0 and _on_seg(cx, cy, dx, dy, bx, by):
        return True
    return False


cdef inline bint _edge_hits_cell(double px, double py, double qx, double qy,
                                 double minx, double miny, double maxx,
                                 double maxy) noexcept nogil:
    """Return True if segment PQ intersects the cell boundary."""
    # Test the polygon edge against all four sides of the cell rectangle.
    return (_seg_seg(px, py, qx, qy, minx, miny, maxx, miny) or
            _seg_seg(px, py, qx, qy, maxx, miny, maxx, maxy) or
            _seg_seg(px, py, qx, qy, maxx, maxy, minx, maxy) or
            _seg_seg(px, py, qx, qy, minx, maxy, minx, miny))


cdef bint _intersect_cell(const double* xy, int n_xy, const unsigned int* ends,
                          int n_ends, const unsigned int* parts, int n_parts,
                          int geom_type, double minx, double miny, double maxx,
                          double maxy) noexcept nogil:
    """Return True if a geometry intersects an axis-aligned cell.

    Three cases are checked in order of cheapness: (1) a geometry vertex inside
    the cell, (2) for polygons, the cell centre inside the polygon (i.e. the
    cell is fully covered), (3) any geometry edge crossing a cell edge.
    """
    cdef int total_pairs, i, r, seg_start, seg_end, last
    cdef double px, py, qx, qy
    # Cell centre, used for the "cell covered by polygon" test.
    cdef double cx = 0.5 * (minx + maxx)
    cdef double cy = 0.5 * (miny + maxy)

    total_pairs = n_xy // 2
    if total_pairs == 0:
        return False

    # 1. Any geometry vertex inside the cell (covers points and partial overlap).
    for i in range(total_pairs):
        px = xy[2 * i]
        py = xy[2 * i + 1]
        if minx <= px <= maxx and miny <= py <= maxy:
            return True

    # Points (Point=1, MultiPoint=4): only the vertex test above applies.
    if geom_type == 1 or geom_type == 4:
        return False

    # Polygons (Polygon=3, MultiPolygon=6): cell centre inside the polygon means
    # the whole cell is covered even if no vertex/edge falls in it.
    if geom_type == 3 or geom_type == 6:
        if _point_in_geom(xy, ends, n_ends, parts, n_parts, cx, cy):
            return True

    # 3. Edges crossing a cell edge. Polygons close each ring; lines do not.
    cdef bint close = (geom_type == 3 or geom_type == 6)
    if n_ends == 0:
        # Single open sequence over all vertices (no ring boundaries given).
        for i in range(total_pairs - 1):
            px = xy[2 * i]
            py = xy[2 * i + 1]
            qx = xy[2 * i + 2]
            qy = xy[2 * i + 3]
            if _edge_hits_cell(px, py, qx, qy, minx, miny, maxx, maxy):
                return True
        return False

    # Walk each ring/line: test its consecutive-vertex edges against the cell.
    for r in range(n_ends):
        seg_start = ends[r - 1] if r > 0 else 0
        seg_end = ends[r]
        # A ring/line needs at least two vertices to have an edge.
        if seg_end - seg_start < 2:
            continue
        for i in range(seg_start, seg_end - 1):
            px = xy[2 * i]
            py = xy[2 * i + 1]
            qx = xy[2 * i + 2]
            qy = xy[2 * i + 3]
            if _edge_hits_cell(px, py, qx, qy, minx, miny, maxx, maxy):
                return True
        # Polygon rings also have the closing edge (last vertex -> first).
        if close:
            last = seg_end - 1
            px = xy[2 * last]
            py = xy[2 * last + 1]
            qx = xy[2 * seg_start]
            qy = xy[2 * seg_start + 1]
            if _edge_hits_cell(px, py, qx, qy, minx, miny, maxx, maxy):
                return True
    return False


# --- Array extraction -----------------------------------------------------
# Small helpers that turn a Geometry's numpy arrays into C-contiguous typed
# arrays (so we can take a raw pointer + memoryview into them).
cdef inline object _as_xy(object geom):
    return np.ascontiguousarray(geom.xy, dtype=np.float64)


cdef inline object _as_ends(object geom):
    return np.ascontiguousarray(geom.ends, dtype=np.uint32)


cdef inline object _as_parts(object geom):
    return np.ascontiguousarray(geom.parts, dtype=np.uint32)


# --- Public API -----------------------------------------------------------
def point_in_geometry(object geom, double x, double y):
    """Return whether point ``(x, y)`` lies inside a (multi)polygon geometry.

    Parameters
    ----------
    geom : Geometry
        Geometry with flat coordinate arrays.
    x : float
        The x-coordinate of the point.
    y : float
        The y-coordinate of the point.

    Returns
    -------
    bool
        Whether the point lies inside the geometry.
    """
    # Materialise the geometry arrays and hand pointers to the C routine.
    cdef double[::1] xy = _as_xy(geom)
    cdef unsigned int[::1] ends = _as_ends(geom)
    cdef unsigned int[::1] parts = _as_parts(geom)
    cdef int n_ends = <int>ends.shape[0]
    cdef int n_parts = <int>parts.shape[0]
    if n_ends == 0:
        return False
    return bool(_point_in_geom(&xy[0], &ends[0], n_ends,
                               &parts[0] if n_parts else <unsigned int*>0,
                               n_parts, x, y))


def intersect_cell(object geom, double x, double y, double dx, double dy):
    """Return whether ``geom`` intersects a cell.

    Parameters
    ----------
    geom : Geometry
        Geometry with flat coordinate arrays.
    x : float
        The x-coordinate of the cell origin.
    y : float
        The y-coordinate of the cell origin.
    dx : float
        The cell width.
    dy : float
        The cell height.

    Returns
    -------
    bool
        Whether the geometry intersects the cell.
    """
    # Normalise to min/max (dx, dy may be negative, e.g. a north-up raster).
    cdef double minx = min(x, x + dx)
    cdef double maxx = max(x, x + dx)
    cdef double miny = min(y, y + dy)
    cdef double maxy = max(y, y + dy)
    # Quick envelope reject: skip the full test if bounding boxes miss.
    if geom.maxx < minx or geom.minx > maxx or \
       geom.maxy < miny or geom.miny > maxy:
        return False
    cdef double[::1] xy = _as_xy(geom)
    cdef unsigned int[::1] ends = _as_ends(geom)
    cdef unsigned int[::1] parts = _as_parts(geom)
    cdef int n_xy = <int>xy.shape[0]
    cdef int n_ends = <int>ends.shape[0]
    cdef int n_parts = <int>parts.shape[0]
    cdef int geom_type = geom.type
    if n_xy == 0:
        return False
    return bool(_intersect_cell(&xy[0], n_xy,
                                &ends[0] if n_ends else <unsigned int*>0, n_ends,
                                &parts[0] if n_parts else <unsigned int*>0,
                                n_parts, geom_type, minx, miny, maxx, maxy))


cdef inline int _start(const unsigned int* ends, int r) noexcept nogil:
    """Return the first coordinate pair of ring/line ``r`` (``ends`` is cumulative)."""
    return ends[r - 1] if r > 0 else 0


cdef list _scan_crossings(const double* xy, const unsigned int* ends, int n_ends,
                          double c, bint horizontal):
    """Return the sorted crossings of all rings with the line ``y = c`` (or ``x = c``).

    The crossings are the x-values (or y-values) at which the line enters/leaves.
    """
    cdef list ts = []
    cdef int a = 1 if horizontal else 0  # The coordinate that is compared to c
    cdef int b = 1 - a
    cdef int r, i, j, end
    cdef double a0, a1, b0, b1
    for r in range(n_ends):
        end = ends[r]
        j = end - 1
        for i in range(_start(ends, r), end):
            a0 = xy[2 * i + a]
            a1 = xy[2 * j + a]
            if (a0 > c) != (a1 > c):
                b0 = xy[2 * i + b]
                b1 = xy[2 * j + b]
                ts.append((b1 - b0) * (c - a0) / (a1 - a0) + b0)
            j = i
    ts.sort()
    return ts


cdef list _span_points(const double* xy, const unsigned int* ends, int n_ends,
                       double c, bint horizontal, double cx, double cy):
    """Return the midpoints of the interior spans of a scanline.

    Every item is sortable as ``(squared distance to (cx, cy), -width, x, y)``.
    Pairing the crossings leaves the holes out of the spans.
    """
    cdef list ts = _scan_crossings(xy, ends, n_ends, c, horizontal)
    cdef list points = []
    cdef double mid, width, x, y
    cdef Py_ssize_t k
    for k in range(0, len(ts) - 1, 2):
        mid = 0.5 * (ts[k] + ts[k + 1])
        width = ts[k + 1] - ts[k]
        x, y = (mid, c) if horizontal else (c, mid)
        if width > 0.0:
            points.append(((x - cx) ** 2 + (y - cy) ** 2, -width, x, y))
    return points


cdef object _closest_interior(const double* xy, const unsigned int* ends, int n_ends,
                              const unsigned int* parts, int n_parts,
                              double cx, double cy, double sx, double sy):
    """Return the interior span midpoint closest to ``(cx, cy)``, or ``None``.

    The spans are those of the horizontal and vertical scanline through ``(sx, sy)``.
    """
    cdef list points = (
        _span_points(xy, ends, n_ends, sy, True, cx, cy)
        + _span_points(xy, ends, n_ends, sx, False, cx, cy)
    )
    cdef double x, y
    points.sort()
    for _, _, x, y in points:
        if _point_in_geom(xy, ends, n_ends, parts, n_parts, x, y):
            return (x, y)
    return None


cdef void _ring_moments(const double* xy, int start, int end, double ox, double oy,
                        double* a2, double* mx, double* my) noexcept nogil:
    """Set twice the signed area and the (unscaled) first moments of a ring.

    The coordinates are translated to ``(ox, oy)`` first: summing products of raw
    projected coordinates (~1e6 m) loses metres of accuracy to cancellation.
    """
    cdef int i, j = end - 1
    cdef double cross, xi, yi, xj, yj
    a2[0] = mx[0] = my[0] = 0.0
    for i in range(start, end):
        xi = xy[2 * i] - ox
        yi = xy[2 * i + 1] - oy
        xj = xy[2 * j] - ox
        yj = xy[2 * j + 1] - oy
        cross = xj * yi - xi * yj
        a2[0] += cross
        mx[0] += (xj + xi) * cross
        my[0] += (yj + yi) * cross
        j = i


cdef double _area_centroid(const double* xy, const unsigned int* ends, int n_ends,
                           const unsigned int* parts, int n_parts,
                           double ox, double oy,
                           double* cx, double* cy) noexcept nogil:
    """Set the area-weighted centroid of a (multi)polygon and return its area.

    Exterior rings add and holes subtract, over every part of a multipolygon.
    The area is ``0`` for a degenerate polygon (the centroid is then ``(ox, oy)``).
    """
    cdef int p, r, r0, r1
    cdef double a2 = 0.0, mx = 0.0, my = 0.0, w, total = 0.0, sx = 0.0, sy = 0.0
    for p in range(max(n_parts, 1)):
        r0 = _start(parts, p) if n_parts else 0
        r1 = parts[p] if n_parts else n_ends
        for r in range(r0, r1):
            _ring_moments(xy, _start(ends, r), ends[r], ox, oy, &a2, &mx, &my)
            if a2 == 0.0:
                continue
            # The first ring of a polygon is the exterior, the others are holes
            w = 0.5 * fabs(a2) * (1.0 if r == r0 else -1.0)
            total += w
            sx += w * mx / (3.0 * a2)
            sy += w * my / (3.0 * a2)
    if total <= 0.0:
        cx[0] = ox
        cy[0] = oy
        return 0.0
    cx[0] = ox + sx / total
    cy[0] = oy + sy / total
    return total


cdef tuple _polygon_point(const double* xy, const unsigned int* ends, int n_ends,
                          const unsigned int* parts, int n_parts):
    """Return the centroid of a (multi)polygon, or else the closest interior point.

    The point is only on the boundary for a polygon without interior.
    """
    cdef double cx = 0.0, cy = 0.0, sx, sy
    cdef double area = _area_centroid(
        xy, ends, n_ends, parts, n_parts, xy[0], xy[1], &cx, &cy
    )
    if area > 0.0 and _point_in_geom(xy, ends, n_ends, parts, n_parts, cx, cy):
        return (cx, cy)
    # Scanlines through the centroid first, then through the first vertex
    for sx, sy in ((cx, cy), (xy[0], xy[1])):
        point = _closest_interior(xy, ends, n_ends, parts, n_parts, cx, cy, sx, sy)
        if point is not None:
            return point
    return (xy[0], xy[1])


cdef double _path_length(const double* xy, int start, int end) noexcept nogil:
    """Return the length of the path through the coordinate pairs ``[start, end)``."""
    cdef int i
    cdef double length = 0.0
    for i in range(start, end - 1):
        length += hypot(xy[2 * i + 2] - xy[2 * i], xy[2 * i + 3] - xy[2 * i + 1])
    return length


cdef tuple _point_along(const double* xy, int start, int end, double dist):
    """Return the point ``dist`` along the path through ``[start, end)``."""
    cdef int i
    cdef double dx, dy, seg
    for i in range(start, end - 1):
        dx = xy[2 * i + 2] - xy[2 * i]
        dy = xy[2 * i + 3] - xy[2 * i + 1]
        seg = hypot(dx, dy)
        if seg > 0.0 and dist <= seg:
            return (xy[2 * i] + dx * dist / seg, xy[2 * i + 1] + dy * dist / seg)
        dist -= seg
    return (xy[2 * (end - 1)], xy[2 * (end - 1) + 1])


cdef tuple _line_midpoint(const double* xy, const unsigned int* ends, int n_ends,
                          int npts):
    """Return the point halfway along the longest line, which lies on the line."""
    cdef int r, start = 0, end = npts, s, e
    cdef double length, longest = -1.0
    for r in range(max(n_ends, 1)):
        s = _start(ends, r) if n_ends else 0
        e = ends[r] if n_ends else npts
        length = _path_length(xy, s, e)
        if length > longest:
            longest, start, end = length, s, e
    return _point_along(xy, start, end, 0.5 * longest)


def point_on_surface(object geom):
    """Return a representative point ``(x, y)`` inside a polygon or on a line.

    - Polygons: the area centroid (holes subtracted, all parts of a multipolygon
      weighted) when it lies inside the polygon. Otherwise (e.g. concave shapes)
      the interior point closest to that centroid, taken from the midpoints of the
      interior spans of a horizontal and a vertical scanline through it.
    - Lines: the point halfway along the longest line.
    - Points: the first coordinate.

    Parameters
    ----------
    geom : Geometry
        Geometry with flat coordinate arrays.

    Returns
    -------
    tuple[float, float]
        The representative x- and y-coordinate.
    """
    cdef double[::1] xy = _as_xy(geom)
    cdef unsigned int[::1] ends = _as_ends(geom)
    cdef unsigned int[::1] parts = _as_parts(geom)
    cdef int n_ends = <int>ends.shape[0]
    cdef int n_parts = <int>parts.shape[0]
    cdef int gtype = geom.type
    cdef int npts = <int>(xy.shape[0] // 2)
    cdef const unsigned int* pends = NULL
    cdef const unsigned int* pparts = NULL

    if npts == 0:
        return (0.0, 0.0)

    # Point geometries: return the first coordinate.
    if gtype == 1 or gtype == 4:
        return (xy[0], xy[1])

    if n_ends:
        pends = &ends[0]
    if n_parts:
        pparts = &parts[0]

    # Line geometries: return the point halfway along the longest line.
    if gtype == 2 or gtype == 5:
        return _line_midpoint(&xy[0], pends, n_ends, npts)

    if n_ends == 0 or npts < 2:
        return (xy[0], xy[1])

    return _polygon_point(&xy[0], pends, n_ends, pparts, n_parts)
