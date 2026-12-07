"""Clim file: orography, land/sea mask detection, grid checks."""

import eccodes
import numpy as np
import pytest

from grib2sqlite.config import Grib2SqliteError
from grib2sqlite.grib import get_grid_signature, get_keylist, same_grid
from grib2sqlite.pipeline import (
    GRAVITY,
    _decode_lsm,
    _is_lsm_record,
    check_clim_file,
    read_model_elevation,
)
from grib2sqlite.spatial import apply_weights, read_station_list
from helpers import (
    CLIM_FILE,
    TEST_STATIONS,
    clim_records,
    decode_field,
    release,
    write_clim_variant,
)


@pytest.fixture
def station_list():
    return read_station_list(str(TEST_STATIONS))


# ------------------------------------------------------------- grid signature


def test_grid_signature_includes_projection():
    z, lsm = clim_records()
    try:
        sig = get_grid_signature(z)
        assert same_grid(sig, get_grid_signature(lsm))
        eccodes.codes_set(lsm, "LoV", 5_900_000)  # microdegrees
        assert not same_grid(sig, get_grid_signature(lsm))
    finally:
        release([z, lsm])


def test_grid_signature_rotated_pole():
    g1 = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(g1, "gridType", "rotated_ll")
        g2 = eccodes.codes_clone(g1)
        eccodes.codes_set(g2, "latitudeOfSouthernPoleInDegrees", -40.0)
        assert not same_grid(get_grid_signature(g1), get_grid_signature(g2))
    finally:
        release([g1, g2])


# -------------------------------------------------------------- mask records


# the keys _is_lsm_record expects in its info argument
INFO_KEYS = ["shortName", "typeOfLevel"]


def test_is_lsm_record():
    z, lsm = clim_records()
    try:
        assert _is_lsm_record(lsm, get_keylist(lsm, INFO_KEYS, "string"))
        assert not _is_lsm_record(z, get_keylist(z, INFO_KEYS, "string"))
    finally:
        release([z, lsm])


def test_is_lsm_record_height_above_ground():
    """GRIB-2 2/0/0 at 0 m above ground (shortName "unknown")."""
    z, lsm = clim_records()
    try:
        eccodes.codes_set(lsm, "typeOfFirstFixedSurface", 103)
        eccodes.codes_set(lsm, "level", 0)
        info = get_keylist(lsm, INFO_KEYS, "string")
        assert info["typeOfLevel"] == "heightAboveGround"
        assert _is_lsm_record(lsm, info)
        eccodes.codes_set(lsm, "level", 2)
        assert not _is_lsm_record(lsm, get_keylist(lsm, INFO_KEYS, "string"))
    finally:
        release([z, lsm])


def test_is_lsm_record_grib1():
    gid = eccodes.codes_grib_new_from_samples("GRIB1")
    try:
        eccodes.codes_set(gid, "table2Version", 128)
        eccodes.codes_set(gid, "indicatorOfParameter", 172)
        eccodes.codes_set(gid, "indicatorOfTypeOfLevel", 1)
        info = get_keylist(gid, INFO_KEYS, "string")
        assert info["shortName"] == "lsm"
        assert _is_lsm_record(gid, info)
    finally:
        eccodes.codes_release(gid)


def test_decode_lsm_bitmap():
    z, lsm = clim_records()
    try:
        values = eccodes.codes_get_values(lsm)
        values[:10] = 9999.0
        eccodes.codes_set(lsm, "bitmapPresent", 1)
        eccodes.codes_set(lsm, "missingValue", 9999.0)
        eccodes.codes_set_values(lsm, values)
        decoded = _decode_lsm(lsm, "test")
        assert np.isnan(decoded).sum() == 10
        assert np.nanmin(decoded) >= 0 and np.nanmax(decoded) <= 1
    finally:
        release([z, lsm])


def test_decode_lsm_out_of_range():
    z, lsm = clim_records()
    try:
        eccodes.codes_set_values(lsm, eccodes.codes_get_values(lsm) * 2)
        with pytest.raises(Grib2SqliteError, match="outside"):
            _decode_lsm(lsm, "test")
    finally:
        release([z, lsm])


# ----------------------------------------------------------- check_clim_file


def test_check_clim_file():
    assert check_clim_file(str(CLIM_FILE)) is True
    assert check_clim_file(str(CLIM_FILE), need_lsm=True) is True


def test_check_clim_file_mask_first(tmp_path):
    path = write_clim_variant(tmp_path / "c.grib2", order=("lsm", "z"))
    assert check_clim_file(str(path), need_lsm=True) is True


def test_check_clim_file_without_mask(tmp_path):
    path = write_clim_variant(tmp_path / "c.grib2", order=("z",))
    assert check_clim_file(str(path)) is False
    with pytest.raises(Grib2SqliteError, match="land/sea mask"):
        check_clim_file(str(path), need_lsm=True)


def test_check_clim_file_without_orography(tmp_path):
    path = write_clim_variant(tmp_path / "c.grib2", order=("lsm",))
    with pytest.raises(Grib2SqliteError, match="orography"):
        check_clim_file(str(path))


def test_check_clim_file_missing(tmp_path):
    with pytest.raises(OSError):
        check_clim_file(str(tmp_path / "nothing.grib2"))


# ------------------------------------------------------- read_model_elevation


def test_elevation_without_mask(station_list):
    stations, weights, elevation, _ = read_model_elevation(str(CLIM_FILE), station_list)
    assert sorted(weights) == ["bilin", "nearest"]
    assert sorted(elevation) == ["bilin", "nearest"]
    z = decode_field(CLIM_FILE, "z") / GRAVITY
    for key in weights:
        np.testing.assert_allclose(elevation[key], apply_weights(z, weights[key]))


def test_elevation_with_mask(station_list):
    stations, weights, elevation, _ = read_model_elevation(
        str(CLIM_FILE), station_list, need_lsm=True
    )
    keys = ["bilin", "bilin_lsm", "nearest", "nearest_lsm"]
    assert sorted(weights) == keys
    assert sorted(elevation) == keys
    z = decode_field(CLIM_FILE, "z") / GRAVITY
    for key in keys:
        np.testing.assert_allclose(elevation[key], apply_weights(z, weights[key]))
    # the mask matters for some (coastal) stations only
    differs = ~np.isclose(elevation["bilin"], elevation["bilin_lsm"])
    assert 0 < differs.sum() < len(stations)


def test_elevation_mask_needed_but_missing(tmp_path, station_list):
    path = write_clim_variant(tmp_path / "c.grib2", order=("z",))
    with pytest.raises(Grib2SqliteError, match="land/sea mask"):
        read_model_elevation(str(path), station_list, need_lsm=True)
    # not needed: fine
    read_model_elevation(str(path), station_list)


def test_elevation_mask_on_other_grid(tmp_path, station_list):
    path = write_clim_variant(
        tmp_path / "c.grib2",
        modify_lsm=lambda gid: eccodes.codes_set(gid, "LoV", 5_900_000),
    )
    with pytest.raises(Grib2SqliteError, match="different grids"):
        read_model_elevation(str(path), station_list, need_lsm=True)
