"""Command line: exit statuses and messages for the land/sea mask."""

import json

import pytest

from grib2sqlite.__main__ import EXIT_OK, EXIT_USAGE, main
from helpers import CLIM_FILE, FC_FILE, TEST_STATIONS, table_for, write_clim_variant

T2M_LSM = [
    {
        "harp_param": "T2m",
        "lsm": True,
        "grib_id": {"shortName": "2t", "productDefinitionTemplateNumber": "0"},
    }
]
T2M_PLAIN = [dict(T2M_LSM[0], lsm=False)]


@pytest.fixture
def logs(caplog):
    caplog.set_level("INFO", logger="grib2sqlite")
    return caplog


def write_json(path, data):
    path.write_text(json.dumps(data))
    return str(path)


def run(
    tmp_path, params, clim=None, stations=TEST_STATIONS, files=(FC_FILE,), extra=()
):
    argv = ["-d", "2", "-p", write_json(tmp_path / "p.json", params), *extra]
    argv += ["-s", str(stations), "-o", str(tmp_path / "out")]
    if clim is not None:
        argv += ["-c", str(clim)]
    return main(argv + [str(f) for f in files])


def outputs(tmp_path):
    return sorted((tmp_path / "out").rglob("*.sqlite"))


def test_lsm_ok(tmp_path, logs):
    assert run(tmp_path, T2M_LSM, clim=CLIM_FILE) == EXIT_OK
    assert len(outputs(tmp_path)) == 1
    assert "No land/sea mask" not in logs.text


def test_lsm_without_clim(tmp_path, logs):
    assert run(tmp_path, T2M_LSM) == EXIT_USAGE
    assert "T2m require a land/sea mask" in logs.text
    assert outputs(tmp_path) == []


def test_lsm_clim_without_mask(tmp_path, logs):
    clim = write_clim_variant(tmp_path / "clim.grib2", order=("z",))
    assert run(tmp_path, T2M_LSM, clim=clim, files=(FC_FILE, FC_FILE)) == EXIT_USAGE
    assert "requires a land/sea mask" in logs.text
    assert outputs(tmp_path) == []


def test_mask_not_needed_warns_once(tmp_path, logs):
    clim = write_clim_variant(tmp_path / "clim.grib2", order=("z",))
    # the same file twice: two parse_grib_file calls, but one warning
    assert run(tmp_path, T2M_PLAIN, clim=clim, files=(FC_FILE, FC_FILE)) == EXIT_OK
    warnings = [r for r in logs.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "No land/sea mask" in warnings[0].getMessage()


def test_clim_file_missing(tmp_path, logs):
    assert run(tmp_path, T2M_PLAIN, clim=tmp_path / "nothing.grib2") == EXIT_USAGE
    assert "Clim file" in logs.text


def test_clim_without_orography(tmp_path, logs):
    clim = write_clim_variant(tmp_path / "clim.grib2", order=("lsm",))
    assert run(tmp_path, T2M_PLAIN, clim=clim) == EXIT_USAGE
    assert "No model orography" in logs.text


@pytest.mark.parametrize("bad", [{"lsm": "false"}, {"method": "cubic"}])
def test_invalid_param_list(tmp_path, logs, bad):
    assert run(tmp_path, [dict(T2M_LSM[0], **bad)], clim=CLIM_FILE) == EXIT_USAGE
    assert "Invalid parameter or station list" in logs.text


def test_invalid_station_lsm(tmp_path, logs):
    stations = tmp_path / "st.csv"
    stations.write_text("SID,lat,lon,elev,lsm\n6210,52.1703,4.4294,1.38,land\n")
    assert run(tmp_path, T2M_PLAIN, stations=stations) == EXIT_USAGE
    assert "Invalid lsm value" in logs.text


# ---------------------------------------------------------------- macros

T_LEVELS = {
    "macros": {"$p_levels": [500, 925], "$pdtn": "0"},
    "parameters": [
        {
            "harp_param": "T",
            "grib_id": {
                "shortName": "t",
                "productDefinitionTemplateNumber": "$pdtn",
                "typeOfLevel": "isobaricInhPa",
                "level": "$p_levels",
            },
        }
    ],
}


def test_macros_from_file(tmp_path, logs):
    assert run(tmp_path, T_LEVELS) == EXIT_OK
    assert sorted(table_for(tmp_path / "out", "T")["p"].unique()) == [500, 925]


def test_macro_option(tmp_path, logs):
    # with and without the leading "$"
    extra = ["--macro", "p_levels=[925]", "--macro", "$pdtn=0"]
    assert run(tmp_path, T_LEVELS, extra=extra) == EXIT_OK
    assert list(table_for(tmp_path / "out", "T")["p"].unique()) == [925]


def test_macro_option_string_value(tmp_path, logs):
    # "1" is a string, as in the file: no template 1 records -> no output
    assert run(tmp_path, T_LEVELS, extra=["--macro", "pdtn=1"]) == EXIT_OK
    assert outputs(tmp_path) == []


@pytest.mark.parametrize("bad", ["p_levels", "=[1]", "p_levels=[1,"])
def test_macro_option_invalid(tmp_path, bad):
    with pytest.raises(SystemExit) as exc:
        run(tmp_path, T_LEVELS, extra=["--macro", bad])
    assert exc.value.code == EXIT_USAGE


def test_unknown_macro(tmp_path, logs):
    params = {"parameters": [dict(T2M_PLAIN[0], grib_id="$nope")]}
    assert run(tmp_path, params) == EXIT_USAGE
    assert "Unknown macro $nope" in logs.text


# ---------------------------------------------------------------- --params

T2M_S10M_PMSL = [
    T2M_LSM[0],
    {
        "harp_param": "S10m",
        "grib_id": [{"shortName": "10u"}, {"shortName": "10v"}],
        "common": {"productDefinitionTemplateNumber": "0"},
        "function": "vector_norm",
    },
    {"harp_param": "Pmsl", "grib_id": {"shortName": "msl", "productDefinitionTemplateNumber": "0"}},
]


def output_params(tmp_path):
    return sorted(f.name.split("_")[1] for f in outputs(tmp_path))


@pytest.mark.parametrize(
    "extra", [["--params", "T2m,S10m"], ["--params", "T2m", "--params", "S10m"]]
)
def test_params_option(tmp_path, logs, extra):
    assert run(tmp_path, T2M_S10M_PMSL, clim=CLIM_FILE, extra=extra) == EXIT_OK
    assert output_params(tmp_path) == ["S10m", "T2m"]


def test_params_unknown(tmp_path, logs):
    extra = ["--params", "T2m,T3m"]
    assert run(tmp_path, T2M_S10M_PMSL, clim=CLIM_FILE, extra=extra) == EXIT_USAGE
    assert "Unknown parameter(s): T3m" in logs.text
    assert outputs(tmp_path) == []


def test_params_empty(tmp_path, logs):
    assert run(tmp_path, T2M_S10M_PMSL, clim=CLIM_FILE, extra=["--params", ""]) == EXIT_USAGE
    assert "No parameters selected" in logs.text


def test_params_unselected_lsm_needs_no_clim(tmp_path, logs):
    # T2m has "lsm": true, but is not selected: no clim file needed
    assert run(tmp_path, T2M_S10M_PMSL, extra=["--params", "Pmsl"]) == EXIT_OK
    assert output_params(tmp_path) == ["Pmsl"]
