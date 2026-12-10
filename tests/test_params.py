"""Reading parameter lists: macros and selection."""

import json

import pytest

from grib2sqlite.config import default_parameter_list
from grib2sqlite.params import read_param_list, select_parameters, validate_param_list

LEVELS = [500, 850]
PCP_COMPONENTS = [{"parameterNumber": "65"}, {"parameterNumber": "66"}]


def write_json(path, data):
    path.write_text(json.dumps(data))
    return str(path)


def macro_file(tmp_path, parameters, macros=None):
    data = {"parameters": parameters}
    if macros is not None:
        data["macros"] = macros
    return write_json(tmp_path / "p.json", data)


def t_levels(levels):
    return {
        "harp_param": "T",
        "grib_id": {"shortName": "t", "typeOfLevel": "isobaricInhPa", "level": levels},
    }


def test_plain_list(tmp_path):
    params = [t_levels(LEVELS)]
    assert read_param_list(write_json(tmp_path / "p.json", params)) == params


def test_file_without_macros(tmp_path):
    params = [t_levels(LEVELS)]
    assert read_param_list(macro_file(tmp_path, params)) == params


def test_substitution(tmp_path):
    params = [
        t_levels("$levels"),
        {
            "harp_param": "Pcp",
            "grib_id": "$pcp",
            "common": {"productDefinitionTemplateNumber": "$pdtn"},
            "function": "sum",
        },
        {
            "harp_param": "S",
            # a macro inside a list of dicts
            "grib_id": [{"shortName": "u"}, {"shortName": "v", "level": "$levels"}],
            "function": "vector_norm",
        },
    ]
    macros = {"$levels": LEVELS, "$pcp": PCP_COMPONENTS, "$pdtn": "8"}
    result = read_param_list(macro_file(tmp_path, params, macros))
    assert result[0] == t_levels(LEVELS)
    assert result[1]["grib_id"] == PCP_COMPONENTS
    assert result[1]["common"] == {"productDefinitionTemplateNumber": "8"}
    assert result[2]["grib_id"][1]["level"] == LEVELS
    assert "$" not in json.dumps(result)


def test_substituted_values_are_copies(tmp_path):
    params = [t_levels("$levels"), t_levels("$levels")]
    result = read_param_list(macro_file(tmp_path, params, {"$levels": LEVELS}))
    result[0]["grib_id"]["level"].append(1000)
    assert result[1]["grib_id"]["level"] == LEVELS


def test_argument_overrides_file(tmp_path):
    path = macro_file(tmp_path, [t_levels("$levels")], {"$levels": LEVELS})
    result = read_param_list(path, {"$levels": [925]})
    assert result[0]["grib_id"]["level"] == [925]


def test_macro_only_from_argument(tmp_path):
    path = write_json(tmp_path / "p.json", [t_levels("$levels")])
    result = read_param_list(path, {"$levels": LEVELS})
    assert result[0]["grib_id"]["level"] == LEVELS


def test_not_inside_longer_strings(tmp_path):
    params = [dict(t_levels(LEVELS), harp_param="T$levels")]
    result = read_param_list(macro_file(tmp_path, params, {"$levels": LEVELS}))
    assert result[0]["harp_param"] == "T$levels"


def test_unknown_macro(tmp_path):
    path = macro_file(tmp_path, [t_levels("$nope")], {"$levels": LEVELS})
    with pytest.raises(ValueError, match=r"Unknown macro \$nope"):
        read_param_list(path)


def test_no_parameters_entry(tmp_path):
    path = write_json(tmp_path / "p.json", {"macros": {"$levels": LEVELS}})
    with pytest.raises(ValueError, match="no \"parameters\" entry"):
        read_param_list(path)


def test_default_list():
    params = read_param_list(default_parameter_list)
    validate_param_list(params)
    assert "$" not in json.dumps(params)


# ---------------------------------------------------------------- selection

SELECT_LIST = [
    {"harp_param": "Pmsl", "grib_id": {"shortName": "msl"}},
    {"harp_param": "T2m", "grib_id": {"shortName": "2t"}},
    {"harp_param": "S10m", "grib_id": [{"shortName": "10u"}, {"shortName": "10v"}]},
    {"harp_param": "T2m", "grib_id": {"shortName": "2t", "level": "3"}},
]


def test_select_keeps_order_and_duplicates():
    result = select_parameters(SELECT_LIST, ["S10m", "T2m", "T2m"])
    assert result == [SELECT_LIST[1], SELECT_LIST[2], SELECT_LIST[3]]


@pytest.mark.parametrize("names", [["T3m"], ["T2m", "T3m", "x", "T3m"]])
def test_select_unknown(names):
    with pytest.raises(ValueError, match=r"Unknown parameter\(s\): T3m(, x)?\. Available: Pmsl, T2m, S10m$"):
        select_parameters(SELECT_LIST, names)


def test_select_case_sensitive():
    with pytest.raises(ValueError, match="t2m"):
        select_parameters(SELECT_LIST, ["t2m"])


def test_select_empty():
    with pytest.raises(ValueError, match="No parameters selected"):
        select_parameters(SELECT_LIST, [])
