"""Interpolation weights, with and without land/sea mask (synthetic grids)."""

import eccodes
import numpy as np
import pandas
import pytest

from grib2sqlite.config import Grib2SqliteError
from grib2sqlite.spatial import (
    apply_weights,
    interp_from_weights,
    station_land_flags,
    train_weights,
    weight_key,
)
from helpers import latlon_gid

NX, NY = 5, 4
LAND, SEA = 1.0, 0.0
# corner order of the bilinear weights
CORNERS = [(0, 0), (0, 1), (1, 0), (1, 1)]


@pytest.fixture
def grid():
    """A 5 x 4 lat/lon grid with 1 degree spacing, SW corner at (0, 0)."""
    gid = latlon_gid(np.zeros((NX, NY)))
    yield gid
    eccodes.codes_release(gid)


def stations(*points, lsm=None):
    """Station table from (lon, lat) points; lon = i and lat = j on this grid."""
    table = pandas.DataFrame(
        {
            "SID": range(1, len(points) + 1),
            "lon": [p[0] for p in points],
            "lat": [p[1] for p in points],
        }
    )
    if lsm is not None:
        table["lsm"] = lsm
    return table


def land_mask(sea=()):
    """All land, except the grid points in `sea`."""
    mask = np.full((NX, NY), LAND)
    for i, j in sea:
        mask[i, j] = SEA
    return mask


def cell_weights(di, dj):
    return np.array([(1 - di) * (1 - dj), (1 - di) * dj, di * (1 - dj), di * dj])


# --------------------------------------------------------------------- basics


def test_no_mask_gives_two_sets(grid):
    weights = train_weights(stations((1.25, 1.5)), grid)
    assert sorted(weights) == ["bilin", "nearest"]
    assert sorted(train_weights(stations((1.25, 1.5)), grid, lsm=False)) == [
        "bilin",
        "nearest",
    ]
    np.testing.assert_allclose(weights["bilin"]["w"][0], cell_weights(0.25, 0.5))


def test_lsm_true_is_rejected(grid):
    with pytest.raises(TypeError):
        train_weights(stations((1.25, 1.5)), grid, lsm=True)


def test_mask_shape_checked(grid):
    with pytest.raises(ValueError, match="shape"):
        train_weights(stations((1.25, 1.5)), grid, lsm=np.ones((NY, NX)))


def test_mask_gives_four_sets(grid):
    weights = train_weights(stations((1.25, 1.5)), grid, lsm=land_mask())
    assert sorted(weights) == ["bilin", "bilin_lsm", "nearest", "nearest_lsm"]


def test_all_land_cell_unchanged(grid):
    """Stations whose neighbours all have their type get exactly the plain sets."""
    st = stations((1.25, 1.5), (2.7, 0.2), (2.0, 1.0))
    weights = train_weights(st, grid, lsm=land_mask(sea=[(0, 0), (4, 3)]))
    for plain, masked in [("bilin", "bilin_lsm"), ("nearest", "nearest_lsm")]:
        for key in "ijw":
            assert np.array_equal(weights[plain][key], weights[masked][key])


def test_zero_weight_neighbour_of_other_type(grid, caplog):
    """On a grid point, a sea neighbour with weight 0 changes no weight.

    Its index is pointed to the station's grid point (NaN safety), but the
    weights stay exactly the same and the station is not counted as changed.
    """
    caplog.set_level("INFO", logger="grib2sqlite")
    weights = train_weights(stations((3.0, 2.0)), grid, lsm=land_mask([(4, 3)]))
    assert np.array_equal(weights["bilin"]["w"], weights["bilin_lsm"]["w"])
    assert weights["bilin"]["i"][0, 3] == 4
    assert (weights["bilin_lsm"]["i"][0, 3], weights["bilin_lsm"]["j"][0, 3]) == (3, 2)
    assert "changes the weights of 0 stations" in caplog.text


@pytest.mark.parametrize(
    "sea",
    [
        [(2, 2)],
        [(1, 2), (2, 2)],
        [(1, 1), (1, 2), (2, 2)],
    ],
)
def test_masked_bilinear_weights(grid, sea):
    di, dj = 0.25, 0.5
    weights = train_weights(stations((1 + di, 1 + dj)), grid, lsm=land_mask(sea))
    plain = cell_weights(di, dj)
    expected = np.array(
        [0.0 if (1 + a, 1 + b) in sea else w for (a, b), w in zip(CORNERS, plain)]
    )
    expected /= expected.sum()
    got = weights["bilin_lsm"]
    np.testing.assert_allclose(got["w"][0], expected)
    assert got["w"][0].sum() == pytest.approx(1.0)
    # a field that is 1 on land and 100 at sea: land station sees only land
    field = np.where(land_mask(sea) == LAND, 1.0, 100.0)
    assert apply_weights(field, got)[0] == pytest.approx(1.0)


def test_sea_station(grid):
    """A sea station (lsm=0 in the station list) uses only sea points."""
    sea = [(1, 2), (2, 2)]
    st = stations((1.25, 1.5), lsm=[0])
    weights = train_weights(st, grid, lsm=land_mask(sea))
    field = np.where(land_mask(sea) == LAND, 1.0, 100.0)
    assert apply_weights(field, weights["bilin_lsm"])[0] == pytest.approx(100.0)
    plain = cell_weights(0.25, 0.5)
    expected = np.array([0, plain[1], 0, plain[3]]) / (plain[1] + plain[3])
    np.testing.assert_allclose(weights["bilin_lsm"]["w"][0], expected)


def test_no_matching_neighbour_falls_back(grid, caplog):
    caplog.set_level("DEBUG", logger="grib2sqlite")
    sea = [(1, 1), (1, 2), (2, 1), (2, 2)]
    weights = train_weights(stations((1.25, 1.5)), grid, lsm=land_mask(sea))
    for plain, masked in [("bilin", "bilin_lsm"), ("nearest", "nearest_lsm")]:
        for key in "ijw":
            assert np.array_equal(weights[plain][key], weights[masked][key])
    assert "1 have no neighbour of their own type" in caplog.text


def test_station_on_masked_grid_point(grid):
    """Only weight on a point of the other type: finite, unmasked weights."""
    weights = train_weights(stations((2.0, 2.0)), grid, lsm=land_mask([(2, 2)]))
    w = weights["bilin_lsm"]["w"][0]
    assert np.isfinite(w).all()
    assert np.array_equal(w, weights["bilin"]["w"][0])


def test_station_on_grid_line(grid):
    """On a grid line, the remaining weighted neighbour takes all weight."""
    weights = train_weights(stations((1.0, 1.5)), grid, lsm=land_mask([(1, 1)]))
    w = weights["bilin_lsm"]["w"][0]
    assert np.isfinite(w).all()
    np.testing.assert_allclose(w, [0.0, 1.0, 0.0, 0.0])


def test_nearest_lsm(grid):
    # nearest point of station (1.2, 1.4) is (1, 1); next nearest is (1, 2)
    st = stations((1.2, 1.4))
    weights = train_weights(st, grid, lsm=land_mask([(1, 1)]))
    assert (weights["nearest"]["i"][0, 0], weights["nearest"]["j"][0, 0]) == (1, 1)
    near = weights["nearest_lsm"]
    assert (near["i"][0, 0], near["j"][0, 0]) == (1, 2)
    assert near["w"][0, 0] == 1.0
    # nearest point of the right type: unchanged
    weights = train_weights(st, grid, lsm=land_mask([(2, 2)]))
    assert (weights["nearest_lsm"]["i"][0, 0], weights["nearest_lsm"]["j"][0, 0]) == (
        1,
        1,
    )


def test_fractional_and_missing_mask_values(grid):
    mask = land_mask()
    mask[1, 1] = 0.297  # sea
    mask[1, 2] = 0.5  # land
    mask[2, 1] = np.nan  # missing: neither land nor sea
    weights = train_weights(stations((1.25, 1.5)), grid, lsm=mask)
    plain = cell_weights(0.25, 0.5)
    expected = np.array([0, plain[1], 0, plain[3]]) / (plain[1] + plain[3])
    np.testing.assert_allclose(weights["bilin_lsm"]["w"][0], expected)


def test_nan_at_excluded_neighbour(grid):
    """A NaN in the data at an excluded point does not reach the result."""
    sea = [(1, 1)]
    weights = train_weights(stations((1.25, 1.5)), grid, lsm=land_mask(sea))
    field = np.ones((NX, NY))
    field[1, 1] = np.nan
    assert np.isnan(apply_weights(field, weights["bilin"])[0])
    assert apply_weights(field, weights["bilin_lsm"])[0] == pytest.approx(1.0)


def test_wrapped_global_grid():
    """Station next to the seam of a global grid: neighbours at both sides."""
    nx, ny = 36, 5
    gid = latlon_gid(np.zeros((nx, ny)), lon0=0.0, lat0=-20.0, d=10.0)
    try:
        mask = np.full((nx, ny), LAND)
        mask[0, :] = SEA  # the column at 0E
        weights = train_weights(stations((-5.0, 5.0)), gid, lsm=mask)
    finally:
        eccodes.codes_release(gid)
    bilin = weights["bilin"]
    assert sorted(set(bilin["i"][0])) == [0, 35]
    masked = weights["bilin_lsm"]
    # all weight on the land column 35, none on the sea column 0
    assert masked["w"][0][masked["i"][0] == 35].sum() == pytest.approx(1.0)
    field = np.where(mask == LAND, 1.0, 100.0)
    assert apply_weights(field, masked)[0] == pytest.approx(1.0)


@pytest.mark.parametrize("i_neg", [0, 1])
@pytest.mark.parametrize("j_pos", [0, 1])
@pytest.mark.parametrize("j_consec", [0, 1])
def test_scan_directions(i_neg, j_pos, j_consec):
    """Mask and data decoded from any scanning mode stay aligned."""
    from grib2sqlite.grib import get_grid_values

    mask = land_mask(sea=[(1, 2), (2, 2), (3, 0)])
    field = np.where(mask == LAND, 1.0, 100.0) + np.arange(NX)[:, None] * 0.01
    data_gid = latlon_gid(field, i_neg=i_neg, j_pos=j_pos, j_consec=j_consec)
    mask_gid = latlon_gid(mask, i_neg=i_neg, j_pos=j_pos, j_consec=j_consec)
    try:
        decoded_mask = get_grid_values(mask_gid)
        weights = train_weights(stations((1.25, 1.5)), data_gid, lsm=decoded_mask)
        value = interp_from_weights(data_gid, weights, "bilin_lsm")[0]
    finally:
        eccodes.codes_release(data_gid)
        eccodes.codes_release(mask_gid)
    # only the land points (1, 1) and (2, 1) remain, with weights 0.75 and 0.25
    assert value == pytest.approx(1.0 + 0.75 * 0.01 + 0.25 * 0.02)


# ------------------------------------------------------------- station flags


def test_station_flags_no_column():
    assert station_land_flags(stations((1, 1), (2, 2))).tolist() == [True, True]


def test_station_flags_values():
    st = stations((1, 1), (2, 2), (3, 3), (1, 2), lsm=[1, 0, np.nan, "  "])
    assert station_land_flags(st).tolist() == [True, False, True, True]


def test_station_flags_from_csv(tmp_path):
    from grib2sqlite.spatial import read_station_list

    csv = tmp_path / "st.csv"
    csv.write_text("SID,lat,lon,lsm\n1,50,4,0\n2,51,5,\n3,52,6,1\n")
    st = read_station_list(str(csv))
    assert station_land_flags(st).tolist() == [False, True, True]


def test_station_flags_dict():
    st = {"lat": [1, 2], "lon": [1, 2], "lsm": [0, None]}
    assert station_land_flags(st).tolist() == [False, True]


@pytest.mark.parametrize("bad", [2, 0.5, "sea", -1])
def test_station_flags_invalid(bad):
    with pytest.raises(ValueError, match="Invalid lsm value"):
        station_land_flags(stations((1, 1), (2, 2), lsm=[1, bad]))


# --------------------------------------------------------------- weight_key


def test_weight_key():
    weights = {"bilin": None, "nearest": None, "bilin_lsm": None, "nearest_lsm": None}
    assert weight_key({}, weights) == "bilin"
    assert weight_key({"method": "nearest"}, weights) == "nearest"
    assert weight_key({"lsm": True}, weights) == "bilin_lsm"
    assert weight_key({"method": "nearest", "lsm": True}, weights) == "nearest_lsm"
    assert weight_key({"lsm": False}, weights) == "bilin"


def test_weight_key_errors():
    weights = {"bilin": None, "nearest": None}
    with pytest.raises(Grib2SqliteError, match="land/sea mask"):
        weight_key({"harp_param": "T2m", "lsm": True}, weights)
    with pytest.raises(Grib2SqliteError, match="Unknown interpolation method"):
        weight_key({"harp_param": "T2m", "method": "cubic"}, weights)


def test_interp_from_weights_is_apply_weights(grid):
    from grib2sqlite.grib import get_grid_values

    weights = train_weights(stations((1.25, 1.5), (3.5, 2.1)), grid, lsm=land_mask())
    eccodes.codes_set_values(grid, np.random.default_rng(1).normal(size=NX * NY))
    field = get_grid_values(grid)
    for method in weights:
        assert np.array_equal(
            interp_from_weights(grid, weights, method),
            apply_weights(field, weights[method]),
        )
