"""Grid geometry, station selection, and interpolation helpers."""

import numpy as np
import pandas
from pyproj import Proj

from .config import Grib2SqliteError, logger
from .grib import get_grid_values, get_gridinfo, get_proj4

# A grid point is land if its land/sea mask value is at least this.
LSM_THRESHOLD = 0.5
# Masked bilinear weights summing to less than this are not used (the station
# keeps its unmasked weights), so we never divide by (almost) zero.
_MIN_WEIGHT_SUM = 1e-6


def read_station_list(station_file):
    """Read a station file (csv).

    Args:
        station_file: name of a csv file

    Returns:
        A pandas table containing the parsed station list
    """
    try:
        station_list = pandas.read_csv(station_file, skipinitialspace=True)
    except OSError:
        logger.error("Can not read station file %s", station_file)
        raise
    return station_list


def station_land_flags(station_list):
    """Land/sea type of the stations, from the optional "lsm" column.

    1 means land, 0 means sea. An empty value, or no "lsm" column at all,
    means land.

    Args:
        station_list: pandas table (or dict of lists) with station info

    Returns:
        numpy array of bool (True for land), one per station

    Raises:
        ValueError: for any other value
    """
    if isinstance(station_list, dict):
        nstations = len(station_list["lat"])
        values = station_list.get("lsm")
    else:
        nstations = station_list.shape[0]
        values = station_list["lsm"] if "lsm" in station_list.columns else None
    flags = np.ones(nstations, dtype=bool)
    if values is None:
        return flags

    bad = []
    for k, (sid, value) in enumerate(zip(_station_ids(station_list), values)):
        if pandas.isna(value) or (isinstance(value, str) and value.strip() == ""):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = None
        if number == 1:
            continue
        if number == 0:
            flags[k] = False
        else:
            bad.append(f"{sid}: {value!r}")
    if bad:
        shown = ", ".join(bad[:5]) + (" ..." if len(bad) > 5 else "")
        raise ValueError(
            f"Invalid lsm value for {len(bad)} station(s) (use 1 for land, "
            f"0 for sea, or leave empty): {shown}"
        )
    return flags


def _station_ids(station_list):
    """Station identifiers for messages (SID if available, else 1, 2, ...)."""
    if isinstance(station_list, dict):
        sids = station_list.get("SID")
        nstations = len(station_list["lat"])
    else:
        sids = station_list["SID"] if "SID" in station_list.columns else None
        nstations = station_list.shape[0]
    return list(sids) if sids is not None else list(range(1, nstations + 1))


def get_grid_limits(gid):
    """Find bounding box (lat/lon) of a grid."""
    lons, lats = get_grid_boundary(gid)

    minlat = np.floor(np.min(lats)) - 1
    minlon = np.floor(np.min(lons)) - 1
    maxlat = np.ceil(np.max(lats)) + 1
    maxlon = np.ceil(np.max(lons)) + 1

    minlat = np.max([minlat, -90])
    minlon = np.max([minlon, -180])
    maxlat = np.min([maxlat, 90])
    maxlon = np.min([maxlon, 180])

    return minlon, maxlon, minlat, maxlat


def points_restrict(gid, plist):
    """Restrict the station list to points inside the current domain.

    NOTE: * eccodes returns distances in kilometer
          * store the list for use in next run? run this function seperately?

    Args:
        gid: grib handle
        plist: list of stations

    Returns:
        reduced station list that contains only stations inside the domain
    """
    # 1. Get the bounding box lat/lon values
    #    that is a fast way to eliminate most outside points

    minlon, maxlon, minlat, maxlat = get_grid_limits(gid)
    gridinfo = get_gridinfo(gid)
    nlon = gridinfo["nlon"]
    nlat = gridinfo["nlat"]

    # reduce the table to the bounding box
    # Make a copy! The original retains old row numbers and becomes hard to manage.
    # FIXME: for a global grid, this will delete points that are
    #        "between" the max and min longitude
    #        e.g. if the grid is [0,...,359.95], what about 359.99?
    #        the 0 meridian is pretty important, so we need to fix this
    # NOTE: minlon, maxlon are always according to [-180,180],
    #       even if the grid itself is [0,360] !!!
    if gridinfo["wrap_x"]:
        p1 = plist[(plist["lat"] >= minlat) & (plist["lat"] <= maxlat)].copy()
    else:
        p1 = plist[
            (plist["lat"] >= minlat)
            & (plist["lat"] <= maxlat)
            & (plist["lon"] >= minlon)
            & (plist["lon"] <= maxlon)
        ].copy()

    # 2. Now use grid index (requires projection)
    #    to decide which stations are inside the grid
    #    NOTE: we could skip step 1 and project all stations...

    lon = p1["lon"].tolist()
    lat = p1["lat"].tolist()

    i, j = get_gridindex(lon, lat, gid)
    if gridinfo["wrap_x"]:
        # if x wraps around the globe, don't restrict at all
        # BUT: make sure to take this into account when interpolating!
        # NOTE: Amundsen-Scott SP base has j==0 !
        # With current code, i, j == 0 are OK, but == nlat|nlon-1 needs work
        p2 = p1[(j >= 0) & (j < nlat - 1)].copy()
    else:
        p2 = p1[(i >= 0) & (i < nlon - 1) & (j >= 0) & (j < nlat - 1)].copy()
    return p2


def get_grid_points(gid):
    """Get all lat/lon co-ordinates of the grid points.

    Args:
        gid: GRIB handle
    Returns:
        Numpy arrays with all lat/lon values.
    """
    gridinfo = get_gridinfo(gid)
    p4 = get_proj4(gid)
    proj = Proj(p4)
    nlon = int(gridinfo["nlon"])
    nlat = int(gridinfo["nlat"])
    dx = gridinfo["dx"]
    dy = gridinfo["dy"]

    x0, y0 = proj(gridinfo["lon0"], gridinfo["lat0"])

    xxx = np.empty(nlon)
    yyy = np.empty(nlat)
    for i in range(nlon):
        xxx[i] = x0 + (float(i) * dx)
    for j in range(nlat):
        yyy[j] = y0 + (float(j) * dy)

    x_v, y_v = np.meshgrid(xxx, yyy)
    lons, lats = proj(x_v, y_v, inverse=True)
    # NOTE: the inverse projection of a "wrapped" latlong
    #       turns out to be [-180,180]
    return lons, lats


def get_grid_boundary(gid):
    """Get lat/lon co-ordinates of the grid boundary points.

    Args:
        gid: GRIB handle
    Returns:
        Numpy arrays with lat/lon values.
    """
    gridinfo = get_gridinfo(gid)
    p4 = get_proj4(gid)
    proj = Proj(p4)
    nlon = int(gridinfo["nlon"])
    nlat = int(gridinfo["nlat"])
    dx = gridinfo["dx"]
    dy = gridinfo["dy"]
    # get SW corner
    x0, y0 = proj(gridinfo["lon0"], gridinfo["lat0"])
    xxx = np.fromiter((x0 + i * dx for i in range(nlon)), float)
    yyy = np.fromiter((y0 + i * dy for i in range(nlat)), float)
    x_v = np.concatenate(
        (
            xxx,
            np.full(nlat - 2, xxx[nlon - 1]),
            xxx[::-1],
            np.full(nlat - 2, xxx[0]),
        )
    )
    y_v = np.concatenate(
        (
            np.full(nlon - 1, yyy[0]),
            yyy,
            np.full(nlon - 2, yyy[nlat - 1]),
            yyy[:0:-1],
        )
    )

    lons, lats = proj(x_v, y_v, inverse=True)
    # NOTE: the inverse projection of a "wrapped" latlong
    #       turns out to be [-180,180]
    return lons, lats


def get_gridindex(lon, lat, gid):
    """Convert lat/lon values to (zero-offset) grid indices.

    The SW corner has index (0,0). Points are projected on the grid
    and a (non-integer) index is calculated.

    Args:
        lon: single value or list of longitude values
        lat: single value of list of latitude values
        gid: grib handle

    Returns:
        two vectors with (non-integer) index values.
    """
    gridinfo = get_gridinfo(gid)
    p4 = get_proj4(gid)
    proj = Proj(p4)
    x0, y0 = proj(gridinfo["lon0"], gridinfo["lat0"])
    dx = gridinfo["dx"]
    dy = gridinfo["dy"]

    x, y = proj(np.array(lon), np.array(lat))
    i = (x - x0) / dx
    j = (y - y0) / dy
    return i, j


def train_weights(station_list, gid, lsm=None):
    """Train weights for bilinear and nearest neighbour interpolation.

    Without a land/sea mask, two weight sets are made: "bilin" and "nearest".
    With a mask, also "bilin_lsm" and "nearest_lsm", which only use grid
    points of the same type (land or sea) as the station (see
    _masked_weights and station_land_flags).

    Args:
        station_list: pandas table (or dict with "lat" and "lon" lists)
        gid: grib handle
        lsm: land/sea mask on the grid of gid, as decoded by get_grid_values
             (so in the same orientation as the data), or None.
             Missing values must be NaN.

    Returns:
        interpolation weights: a dict with one entry per weight set
    """
    if lsm is True:
        raise TypeError("train_weights: pass the land/sea mask array, not True.")
    if lsm is False:
        lsm = None
    # usually, station_list is a pandas table
    # but why not also allow dicts with 'lat' and 'lon' lists
    if isinstance(station_list, dict):
        lat = np.array(station_list["lat"])
        lon = np.array(station_list["lon"])
    else:
        lat = np.array(station_list["lat"].tolist())
        lon = np.array(station_list["lon"].tolist())

    nstations = len(lon)
    i, j = get_gridindex(lon, lat, gid)

    gridinfo = get_gridinfo(gid)
    # eccodes python interface only gives us distances
    # so we need to do some math for bilinear weights
    # assuming the 4 closest points are exactly what we need (OK if dx=dy)
    # NOTE: this assumes dx == dy !!!
    # otherwise, you have to check whether 2nd point is along X or Y axis from first
    # probably easy, just look at the index
    ic = np.round(i).astype("i4")
    jc = np.round(j).astype("i4")
    # FIXME: in rare cases, when i/j are exactly integer, floor==ceil
    # this happens e.g. with Amundsen-Scott South Pole base, j==0.
    # In such cases we should interpolate between only 2 points.
    i0 = np.floor(i).astype("i4")
    i1 = i0 + 1  # np.ceil(i)
    # In the very exceptional case that i0==nlon-1 (*exactly* on the outside border)
    # we may not use i0+1, but since the weights will be zero anyway, we can change to
    # any other value...
    # if i0 == nlon - 1:
    #    if i != i0:
    #        # The points were not correctly constrained to domain!
    j0 = np.floor(j).astype("i4")
    j1 = j0 + 1  # np.ceil(j)
    di = i - i0
    dj = j - j0
    w1 = (1 - di) * (1 - dj)
    w2 = (1 - di) * dj
    w3 = di * (1 - dj)
    w4 = di * dj
    if gridinfo["wrap_x"]:
        logger.info("The domain wraps around the globe.")
        ic[ic == gridinfo["nlon"]] = 0
        ic[ic == -1] = gridinfo["nlon"] - 1
        i1[i1 == gridinfo["nlon"]] = 0
        i0[i0 == -1] = gridinfo["nlon"] - 1

    # Weights per method as arrays of shape (nstations, npoints):
    # grid indices i, j and weights w, such that
    #     value[p] = sum_k data[i[p, k], j[p, k]] * w[p, k]
    weights = {
        "bilin": {
            "i": np.stack([i0, i0, i1, i1], axis=1),
            "j": np.stack([j0, j1, j0, j1], axis=1),
            "w": np.stack([w1, w2, w3, w4], axis=1),
        },
        "nearest": {
            "i": ic[:, np.newaxis],
            "j": jc[:, np.newaxis],
            "w": np.ones((nstations, 1)),
        },
    }

    if lsm is not None:
        lsm = np.asarray(lsm, dtype=float)
        shape = (int(gridinfo["nlon"]), int(gridinfo["nlat"]))
        if lsm.shape != shape:
            raise ValueError(
                f"Land/sea mask has shape {lsm.shape}, the grid is {shape}."
            )
        station_land = station_land_flags(station_list)
        masked, changed, fallback = _masked_weights(
            weights, di, dj, lsm, station_land
        )
        weights.update(masked)
        logger.info(
            "SQLITE: land/sea mask changes the weights of %i stations; "
            "%i have no neighbour of their own type (unmasked weights).",
            changed.sum(),
            fallback.sum(),
        )
        if fallback.any():
            sids = _station_ids(station_list)
            logger.debug(
                "SQLITE: no neighbour of the same land/sea type: %s",
                ", ".join(str(sids[k]) for k in np.flatnonzero(fallback)),
            )
    return weights


# Offsets (in grid units) of the 4 bilinear neighbours, in the order of
# weights["bilin"]: (i0, j0), (i0, j1), (i1, j0), (i1, j1).
_CORNER_DI = np.array([0.0, 0.0, 1.0, 1.0])
_CORNER_DJ = np.array([0.0, 1.0, 0.0, 1.0])


def _masked_weights(weights, di, dj, lsm, station_land):
    """Weights that only use grid points of the station's own type.

    bilin_lsm: the bilinear weights of neighbours of the other type (or with a
    missing mask value) are set to 0, and the others are rescaled to sum to 1.
    The indices of excluded neighbours are pointed to the retained neighbour
    with the largest weight. Their weight is 0, so this changes nothing, except
    that a NaN at an excluded point can not leak in (0 * NaN = NaN).

    nearest_lsm: the nearest point if it has the right type, otherwise the
    nearest of the 4 neighbours that has.

    Stations without any (weighted) neighbour of their own type keep the
    unmasked weights. Stations whose 4 neighbours all have the right type get
    exactly the unmasked weights.

    Args:
        weights: dict with the "bilin" and "nearest" weight sets
        di, dj: fractional position of the stations inside their grid cell
        lsm: land/sea mask (Nx, Ny), NaN for missing values
        station_land: bool array, True for land stations

    Returns:
        dict with "bilin_lsm" and "nearest_lsm", and two bool arrays: the
        stations whose bilinear weights changed, and the stations that keep
        the unmasked weights because no neighbour has their type.
    """
    bilin = weights["bilin"]
    nearest = weights["nearest"]
    i, j, w = bilin["i"], bilin["j"], bilin["w"]
    rows = np.arange(w.shape[0])

    def same_type(ii, jj, land):
        value = lsm[ii, jj]
        valid = np.isfinite(value)
        return valid & ((np.where(valid, value, 0.0) >= LSM_THRESHOLD) == land)

    ok = same_type(i, j, station_land[:, None])  # (nstations, 4)

    # bilinear
    w_ok = np.where(ok, w, 0.0)
    total = w_ok.sum(axis=1)
    usable = total > _MIN_WEIGHT_SUM
    fallback = ~usable
    # excluded neighbours: new indices; excluded weight > 0: new weights
    redirect = usable & ~ok.all(axis=1)
    changed = usable & (np.where(ok, 0.0, w) > 0).any(axis=1)

    keep = np.argmax(w_ok, axis=1)  # retained neighbour with the largest weight
    i_new = np.where(ok, i, i[rows, keep][:, None])
    j_new = np.where(ok, j, j[rows, keep][:, None])
    with np.errstate(invalid="ignore", divide="ignore"):
        w_new = w_ok / total[:, None]
    bilin_lsm = {
        "i": np.where(redirect[:, None], i_new, i),
        "j": np.where(redirect[:, None], j_new, j),
        "w": np.where(changed[:, None], w_new, w),
    }

    # nearest
    near_ok = same_type(nearest["i"][:, 0], nearest["j"][:, 0], station_land)
    dist2 = (di[:, None] - _CORNER_DI) ** 2 + (dj[:, None] - _CORNER_DJ) ** 2
    best = np.argmin(np.where(ok, dist2, np.inf), axis=1)
    use_corner = ~near_ok & ok.any(axis=1)
    nearest_lsm = {
        "i": np.where(use_corner, i[rows, best], nearest["i"][:, 0])[:, None],
        "j": np.where(use_corner, j[rows, best], nearest["j"][:, 0])[:, None],
        "w": nearest["w"].copy(),
    }
    return {"bilin_lsm": bilin_lsm, "nearest_lsm": nearest_lsm}, changed, fallback


def _weight_arrays(method_weights):
    """Return the (i, j, w) arrays of one interpolation method.

    Also accepts the old format (a list per station of [[i, j], w] pairs),
    for weights created outside this package.
    """
    if isinstance(method_weights, dict):
        return method_weights["i"], method_weights["j"], method_weights["w"]
    idx = np.array([[pt[0] for pt in st] for st in method_weights], dtype="i4")
    w = np.array([[pt[1] for pt in st] for st in method_weights], dtype=float)
    return idx[..., 0], idx[..., 1], w


def weight_key(param, weights):
    """Name of the weight set to use for a parameter.

    It is the "method" of the parameter (default "bilin"), with the suffix
    "_lsm" if the parameter has "lsm": true. The same rule chooses the model
    elevation written with T2m, so that data and elevation always match.

    Raises:
        Grib2SqliteError: if that weight set does not exist
    """
    method = param.get("method", "bilin")
    key = f"{method}_lsm" if param.get("lsm") else method
    if key not in weights:
        name = param.get("harp_param", "?")
        if method not in weights:
            raise Grib2SqliteError(
                f"Unknown interpolation method {method!r} for parameter {name}."
            )
        raise Grib2SqliteError(
            f"Parameter {name} requires a land/sea mask (lsm), but the "
            "interpolation weights have no land/sea mask weights."
        )
    return key


def apply_weights(values, method_weights):
    """Interpolate a decoded field to the stations.

    Args:
        values: decoded field (Nx, Ny), as returned by get_grid_values
        method_weights: one weight set, e.g. weights["bilin"]

    Returns:
        numpy array of interpolated values (one per station)
    """
    i, j, w = _weight_arrays(method_weights)
    return (values[i, j] * w).sum(axis=1)


def interp_from_weights(gid, weights, method):
    """Interpolate a GRIB field to points using the given weights.

    Args:
        gid: grib handle
        weights: interpolation weights (see train_weights)
        method: name of the weight set (bilin, nearest, bilin_lsm, nearest_lsm)

    Returns:
        numpy array of interpolated values (one per station)
    """
    # NOTE: this assumes all records in a file use the same grid representation
    return apply_weights(get_grid_values(gid), weights[method])
