"""parse_grib_file with land/sea mask, on the provided test files."""

import numpy as np
import pandas
import pytest

from grib2sqlite.config import Grib2SqliteError
from grib2sqlite.pipeline import GRAVITY, read_model_elevation
from grib2sqlite.spatial import read_station_list
from helpers import (
    BASELINE,
    CLIM_FILE,
    DET_PARAMS,
    FC_FILE,
    N_MEMBERS,
    TEST_STATIONS,
    decode_field,
    dump_output,
    load_dump,
    make_ensemble_file,
    make_maxt2m_file,
    run_pipeline,
    table_for,
    write_clim_variant,
)

PDT0 = {"productDefinitionTemplateNumber": "0"}
PDT1 = {"productDefinitionTemplateNumber": "1"}


def t2m(pdt=PDT0, **settings):
    return {"harp_param": "T2m", "grib_id": {"shortName": "2t", **pdt}, **settings}


def wind(name, function, pdt=PDT0, **settings):
    return {
        "harp_param": name,
        "grib_id": [{"shortName": "10u"}, {"shortName": "10v"}],
        "common": dict(pdt),
        "function": function,
        **settings,
    }


@pytest.fixture(scope="module")
def stations():
    return read_station_list(str(TEST_STATIONS))


@pytest.fixture(scope="module")
def clim(stations):
    """Weights, elevation, mask and bilinear weights on the test stations."""
    stations, weights, elevation, _ = read_model_elevation(
        str(CLIM_FILE), stations, need_lsm=True
    )
    mask = decode_field(CLIM_FILE, "lsm")
    return {"stations": stations, "weights": weights, "elev": elevation, "mask": mask}


def masked_by_hand(field, clim, station_land=None):
    """Bilinear interpolation using only points of the station's type.

    Computed directly from the bilinear weights and the mask, independently
    of _masked_weights. Stations without such a neighbour: plain bilinear.
    """
    b = clim["weights"]["bilin"]
    land_point = clim["mask"][b["i"], b["j"]] >= 0.5
    if station_land is None:
        station_land = np.ones(len(b["w"]), dtype=bool)
    ok = land_point == station_land[:, None]
    w = np.where(ok, b["w"], 0.0)
    total = w.sum(axis=1)
    plain = (field[b["i"], b["j"]] * b["w"]).sum(axis=1)
    with np.errstate(invalid="ignore"):
        masked = (field[b["i"], b["j"]] * w).sum(axis=1) / total
    return np.where(total > 1e-6, masked, plain), plain


# ------------------------------------------------------------- deterministic


def test_clim_without_mask_not_needed(tmp_path):
    """No lsm in the list, clim without mask: same output as with the mask."""
    clim = write_clim_variant(tmp_path / "clim.grib2", order=("z",))
    run_pipeline(
        tmp_path / "out",
        station_list=str(TEST_STATIONS),
        param_list=str(DET_PARAMS),
        clim_file=str(clim),
    )
    assert dump_output(tmp_path / "out") == load_dump(BASELINE / "det_clim")


def test_t2m_with_lsm(tmp_path, stations, clim):
    run_pipeline(
        tmp_path / "out",
        param_list=[t2m(lsm=True)],
        station_list=stations,
        clim_file=str(CLIM_FILE),
    )
    table = table_for(tmp_path / "out", "T2m")
    assert table["SID"].tolist() == sorted(clim["stations"]["SID"])
    field = decode_field(FC_FILE, "2t")
    # stations are sorted by SID in the table, and in the station list
    land = clim["stations"]["lsm"].fillna(1).astype(float).to_numpy() == 1
    expected, plain = masked_by_hand(field, clim, land)
    np.testing.assert_allclose(table["TEST_det"], expected, rtol=0, atol=1e-9)
    changed = ~np.isclose(expected, plain)
    assert changed.sum() >= 10  # the coastal stations
    # elevation from the same weights
    z = decode_field(CLIM_FILE, "z") / GRAVITY
    elev, _ = masked_by_hand(z, clim, land)
    np.testing.assert_allclose(table["model_elevation"], elev, atol=1e-9)


def test_sea_station_in_mixed_cell(tmp_path, stations, clim):
    """A station marked as sea uses the sea points of its cell."""
    # WIJK AAN ZEE AWS: 2 land and 2 sea neighbours
    sid = 6257
    st = stations[stations["SID"] == sid].copy()
    field = decode_field(FC_FILE, "2t")
    results = {}
    for flag in ("1", "0"):
        st["lsm"] = flag
        out = tmp_path / f"out{flag}"
        run_pipeline(
            out, param_list=[t2m(lsm=True)], station_list=st, clim_file=str(CLIM_FILE)
        )
        results[flag] = table_for(out, "T2m")["TEST_det"].iloc[0]
    row = np.flatnonzero(clim["stations"]["SID"].to_numpy() == sid)[0]
    b = clim["weights"]["bilin"]
    values = field[b["i"][row], b["j"][row]]
    is_land = clim["mask"][b["i"][row], b["j"][row]] >= 0.5
    w = b["w"][row]
    assert is_land.any() and (~is_land).any()
    for flag, sel in (("1", is_land), ("0", ~is_land)):
        expected = (values * w * sel).sum() / (w * sel).sum()
        assert results[flag] == pytest.approx(expected, abs=1e-9)


def test_elevation_follows_t2m_weights(tmp_path, stations, clim):
    """T2m (lsm) and MAXT2m (nearest): each its own model_elevation."""
    infile = make_maxt2m_file(tmp_path / "in.grib2")
    params = [
        t2m(lsm=True),
        {
            "harp_param": "MAXT2m",
            "method": "nearest",
            "grib_id": {"shortName": "max_2t"},
        },
    ]
    run_pipeline(
        tmp_path / "out",
        infile=infile,
        param_list=params,
        station_list=stations,
        clim_file=str(CLIM_FILE),
    )
    t = table_for(tmp_path / "out", "T2m")
    tmax = table_for(tmp_path / "out", "MAXT2m")
    np.testing.assert_allclose(t["model_elevation"], clim["elev"]["bilin_lsm"])
    np.testing.assert_allclose(tmax["model_elevation"], clim["elev"]["nearest"])
    assert not np.allclose(t["model_elevation"], tmax["model_elevation"])


def test_combined_fields_own_settings(tmp_path, stations, clim, caplog):
    """Direct 10u without lsm, S10m with lsm, D10m without: each its own."""
    caplog.set_level("INFO", logger="grib2sqlite")
    params = [
        {"harp_param": "U10m", "grib_id": {"shortName": "10u", **PDT0}},
        wind("S10m", "vector_norm", lsm=True),
        wind("D10m", "vector_angle"),
    ]
    run_pipeline(
        tmp_path / "out", param_list=params, station_list=stations, clim_file=str(CLIM_FILE)
    )
    u = decode_field(FC_FILE, "10u")
    v = decode_field(FC_FILE, "10v")
    u_lsm, u_plain = masked_by_hand(u, clim)
    v_lsm, v_plain = masked_by_hand(v, clim)
    np.testing.assert_allclose(
        table_for(tmp_path / "out", "U10m")["TEST_det"], u_plain, atol=1e-9
    )
    np.testing.assert_allclose(
        table_for(tmp_path / "out", "S10m")["TEST_det"], np.hypot(u_lsm, v_lsm), atol=1e-9
    )
    # D10m equals the D10m of a run without any lsm
    run_pipeline(
        tmp_path / "plain",
        param_list=[wind("D10m", "vector_angle")],
        station_list=stations,
        clim_file=str(CLIM_FILE),
    )
    np.testing.assert_array_equal(
        table_for(tmp_path / "out", "D10m")["TEST_det"],
        table_for(tmp_path / "plain", "D10m")["TEST_det"],
    )
    lines = [r.getMessage() for r in caplog.records if "re-interpolated" in r.getMessage()]
    assert sorted(lines) == [
        "SQLITE: 10u re-interpolated with bilin_lsm for S10m (also used with bilin).",
        "SQLITE: 10v re-interpolated with bilin for D10m (also used with bilin_lsm).",
    ]


def test_no_reinterpolation_without_conflict(tmp_path, stations, caplog):
    caplog.set_level("INFO", logger="grib2sqlite")
    params = [wind("S10m", "vector_norm", lsm=True), wind("D10m", "vector_angle", lsm=True)]
    run_pipeline(
        tmp_path / "out", param_list=params, station_list=stations, clim_file=str(CLIM_FILE)
    )
    assert "re-interpolated" not in caplog.text


# ------------------------------------------------------------------ ensemble


@pytest.mark.parametrize("drop", [(), ((N_MEMBERS - 1, "2t"),)], ids=["full", "partial"])
def test_ensemble_with_lsm(tmp_path, stations, clim, caplog, drop):
    caplog.set_level("INFO", logger="grib2sqlite")
    infile = make_ensemble_file(tmp_path / "ens.grib2", drop=drop)
    params = [
        t2m(pdt=PDT1, lsm=True),
        wind("S10m", "vector_norm", pdt=PDT1, lsm=True),
        wind("D10m", "vector_angle", pdt=PDT1),
    ]
    run_pipeline(
        tmp_path / "out",
        infile=infile,
        param_list=params,
        station_list=stations,
        clim_file=str(CLIM_FILE),
        ensemble=True,
    )
    table = table_for(tmp_path / "out", "T2m")
    expected, _ = masked_by_hand(decode_field(FC_FILE, "2t"), clim)
    members = N_MEMBERS - 1 if drop else N_MEMBERS
    for mbr in range(members):
        # members are the control + 0.5 * m (packing changes the last digits)
        np.testing.assert_allclose(
            table[f"TEST_mbr{mbr:03d}"], expected + 0.5 * mbr, atol=2e-3
        )
    if drop:
        # partial flush: the missing member has no column (or only NULL)
        name = f"TEST_mbr{N_MEMBERS - 1:03d}"
        assert name not in table or table[name].isna().all()
    np.testing.assert_allclose(table["model_elevation"], clim["elev"]["bilin_lsm"])
    # logged once per file, not once per member
    lines = [r for r in caplog.records if "re-interpolated" in r.getMessage()]
    assert len(lines) == 2


# --------------------------------------------------------------------- errors


def test_lsm_without_clim_file(tmp_path, stations):
    with pytest.raises(Grib2SqliteError, match="T2m.*clim file"):
        run_pipeline(tmp_path / "out", param_list=[t2m(lsm=True)], station_list=stations)
    assert not (tmp_path / "out").exists()


def test_lsm_without_mask(tmp_path, stations):
    clim = write_clim_variant(tmp_path / "clim.grib2", order=("z",))
    with pytest.raises(Grib2SqliteError, match="land/sea mask"):
        run_pipeline(
            tmp_path / "out",
            param_list=[t2m(lsm=True)],
            station_list=stations,
            clim_file=str(clim),
        )
    assert not (tmp_path / "out").exists()


def test_caller_weights_without_lsm_sets(tmp_path, stations):
    st, weights, _, _ = read_model_elevation(str(CLIM_FILE), stations)
    with pytest.raises(Grib2SqliteError, match="land/sea mask"):
        run_pipeline(
            tmp_path / "out",
            param_list=[t2m(lsm=True)],
            station_list=st,
            weights=weights,
        )


@pytest.mark.parametrize("bad", [{"lsm": "false"}, {"lsm": 1}, {"method": "cubic"}])
def test_invalid_settings(tmp_path, stations, bad):
    with pytest.raises(Grib2SqliteError, match="T2m"):
        run_pipeline(tmp_path / "out", param_list=[t2m(**bad)], station_list=stations)


def test_station_flags_column_kept(stations):
    """points_restrict keeps the lsm column (stations_test.csv has sea stations)."""
    assert (stations["lsm"] == 0).sum() == 5
    assert isinstance(stations, pandas.DataFrame)


# ---------------------------------------------------------------- harp_params


def test_harp_params(tmp_path, stations):
    run_pipeline(
        tmp_path / "out",
        param_list=str(DET_PARAMS),
        station_list=stations,
        harp_params=["T2m", "Pcp"],
    )
    names = sorted(f.name for f in (tmp_path / "out").rglob("*.sqlite"))
    assert [n.split("_")[1] for n in names] == ["Pcp", "T2m"]


def test_harp_params_unknown(tmp_path, stations):
    with pytest.raises(Grib2SqliteError, match="Unknown parameter.*T3m"):
        run_pipeline(
            tmp_path / "out",
            param_list=str(DET_PARAMS),
            station_list=stations,
            harp_params=["T3m"],
        )
