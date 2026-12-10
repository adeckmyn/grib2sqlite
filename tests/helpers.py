"""Shared helpers for the test suite (also used by make_baseline.py)."""

import gzip
import sqlite3
from contextlib import closing
from pathlib import Path

import eccodes
import numpy as np
import pandas

TESTS = Path(__file__).resolve().parent
DATA = TESTS / "data"
BASELINE = DATA / "baseline"
FC_FILE = DATA / "GRIBPFACRD+0003h00m00s"
CLIM_FILE = DATA / "clim_orography.grib2"
DET_PARAMS = DATA / "param_list_det.json"
ENS_PARAMS = DATA / "param_list_ens.json"
TEST_STATIONS = DATA / "stations_test.csv"

TEMPLATE = "{MODEL}/{YYYY}/{MM}/FCTABLE_{PP}_{YYYY}{MM}.sqlite"

# Ensemble test file: these records of FC_FILE, as members 0..N_MEMBERS-1.
ENS_SHORTNAMES = ("2t", "msl", "10u", "10v")
N_MEMBERS = 3


# ---------------------------------------------------------------- GRIB files


def read_messages(path, select=None):
    """Return (cloned) handles of the records of a GRIB file.

    Args:
        path: GRIB file
        select: optional function gid -> bool

    The caller must release the handles (see release).
    """
    out = []
    with open(path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            if select is None or select(gid):
                out.append(gid)
            else:
                eccodes.codes_release(gid)
    return out


def release(gids):
    for gid in gids:
        eccodes.codes_release(gid)


def write_messages(path, gids):
    with open(path, "wb") as f:
        for gid in gids:
            eccodes.codes_write(gid, f)
    return path


def short_name(gid):
    return eccodes.codes_get(gid, "shortName")


def make_ensemble_file(path, drop=((N_MEMBERS - 1, "msl"),)):
    """Write an ensemble file derived from FC_FILE.

    The instantaneous fields in ENS_SHORTNAMES are copied as members
    0..N_MEMBERS-1 (PDT 1). Member m gets the values + 0.5 * m. The records
    are written member by member. The (member, shortName) pairs in `drop` are
    left out, to test partial flushes.
    """

    def select(gid):
        return (
            short_name(gid) in ENS_SHORTNAMES
            and eccodes.codes_get(gid, "productDefinitionTemplateNumber") == 0
        )

    base = read_messages(FC_FILE, select)
    out = []
    try:
        for mbr in range(N_MEMBERS):
            for gid in base:
                if (mbr, short_name(gid)) in drop:
                    continue
                new = eccodes.codes_clone(gid)
                eccodes.codes_set(new, "productDefinitionTemplateNumber", 1)
                eccodes.codes_set(new, "typeOfEnsembleForecast", 3)
                eccodes.codes_set(new, "perturbationNumber", mbr)
                eccodes.codes_set(new, "numberOfForecastsInEnsemble", N_MEMBERS)
                values = eccodes.codes_get_values(new)
                eccodes.codes_set_values(new, values + 0.5 * mbr)
                out.append(new)
        write_messages(path, out)
    finally:
        release(base)
        release(out)
    return path


def latlon_gid(field, lon0=0.0, lat0=0.0, d=1.0, i_neg=0, j_pos=1, j_consec=0):
    """A regular_ll GRIB-2 handle with the given field.

    Args:
        field: array (Nx, Ny), with [0, 0] the SW corner (the orientation of
               get_grid_values)
        lon0, lat0: SW corner
        d: grid spacing (degrees)
        i_neg, j_pos, j_consec: scanning mode of the encoded record

    The caller must release the handle.
    """
    field = np.asarray(field, dtype=float)
    nx, ny = field.shape
    lon1, lat1 = lon0 + (nx - 1) * d, lat0 + (ny - 1) * d
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    for key, value in [
        ("Ni", nx),
        ("Nj", ny),
        ("iScansNegatively", i_neg),
        ("jScansPositively", j_pos),
        ("jPointsAreConsecutive", j_consec),
        ("iDirectionIncrementInDegrees", d),
        ("jDirectionIncrementInDegrees", d),
        ("longitudeOfFirstGridPointInDegrees", lon1 if i_neg else lon0),
        ("longitudeOfLastGridPointInDegrees", lon0 if i_neg else lon1),
        ("latitudeOfFirstGridPointInDegrees", lat0 if j_pos else lat1),
        ("latitudeOfLastGridPointInDegrees", lat1 if j_pos else lat0),
        ("packingType", "grid_ieee"),
    ]:
        eccodes.codes_set(gid, key, value)
    scan = field[:: -1 if i_neg else 1, :: 1 if j_pos else -1]
    values = scan.ravel() if j_consec else scan.T.ravel()
    eccodes.codes_set_values(gid, values)
    return gid


def clim_records():
    """Handles of the orography and mask records of CLIM_FILE (release!)."""
    gids = read_messages(CLIM_FILE)
    assert [short_name(g) for g in gids] == ["z", "lsm"]
    return gids


def write_clim_variant(path, order=("z", "lsm"), modify_lsm=None):
    """Write a variant of CLIM_FILE.

    Args:
        path: output file
        order: which records to write, in this order ("z", "lsm")
        modify_lsm: optional function gid -> None that changes the mask record
    """
    z, lsm = clim_records()
    try:
        if modify_lsm is not None:
            modify_lsm(lsm)
        records = {"z": z, "lsm": lsm}
        write_messages(path, [records[name] for name in order])
    finally:
        release([z, lsm])
    return path


def make_maxt2m_file(path):
    """FC_FILE's 2t, 10u and 10v, plus a copy of 2t encoded as a 3 h maximum.

    The copy matches the MAXT2m entry of the default parameter list.
    """

    def select(gid):
        return (
            short_name(gid) in ("2t", "10u", "10v")
            and eccodes.codes_get(gid, "productDefinitionTemplateNumber") == 0
        )

    gids = read_messages(FC_FILE, select)
    try:
        t2m = next(g for g in gids if short_name(g) == "2t")
        tmax = eccodes.codes_clone(t2m)
        eccodes.codes_set(tmax, "productDefinitionTemplateNumber", 8)
        eccodes.codes_set(tmax, "typeOfStatisticalProcessing", 2)
        eccodes.codes_set(tmax, "forecastTime", 0)
        eccodes.codes_set(tmax, "lengthOfTimeRange", 3)
        gids.append(tmax)
        write_messages(path, gids)
    finally:
        release(gids)
    return path


def decode_field(path, shortname, pdt=0):
    """Decoded field (get_grid_values) of the first matching record."""
    from grib2sqlite.grib import get_grid_values

    gids = read_messages(
        path,
        lambda g: short_name(g) == shortname
        and eccodes.codes_get(g, "productDefinitionTemplateNumber") == pdt,
    )
    try:
        return get_grid_values(gids[0])
    finally:
        release(gids)


# ---------------------------------------------------------------- SQLite output


def run_pipeline(outdir, infile=FC_FILE, **kwargs):
    """Run parse_grib_file with output in outdir. Returns (gt, gi)."""
    from grib2sqlite.pipeline import parse_grib_file

    kwargs.setdefault("model_name", "TEST")
    return parse_grib_file(
        infile=str(infile), sqlite_template=str(Path(outdir) / TEMPLATE), **kwargs
    )


def read_fc_table(sqlite_file):
    """Read the FC table of an SQLite file, sorted on the key columns."""
    with closing(sqlite3.connect(sqlite_file)) as con:
        table = pandas.read_sql_query("SELECT * FROM FC", con)
    keys = [k for k in ("fcst_dttm", "lead_time", "SID", "p", "z", "ml") if k in table]
    return table.sort_values(keys).reset_index(drop=True)


def dump_output(outdir):
    """All SQLite output under outdir as {relative path: csv text}.

    Floats are written with repr precision, so equal text means equal values.
    """
    outdir = Path(outdir)
    result = {}
    for f in sorted(outdir.rglob("*.sqlite")):
        name = str(f.relative_to(outdir)).replace("/", "__") + ".csv.gz"
        table = read_fc_table(f)
        result[name] = table.to_csv(
            index=False, float_format=lambda v: repr(float(v))
        )
    return result


def save_dump(dump, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in dump.items():
        # mtime=0: the same content gives the same bytes
        (directory / name).write_bytes(gzip.compress(text.encode(), mtime=0))


def load_dump(directory):
    return {
        f.name: gzip.decompress(f.read_bytes()).decode()
        for f in sorted(Path(directory).glob("*.csv.gz"))
    }


def table_for(outdir, param):
    """The FC table of one parameter (any month) under outdir."""
    files = sorted(Path(outdir).rglob(f"FCTABLE_{param}_*.sqlite"))
    assert len(files) == 1, f"expected one file for {param}, found {files}"
    return read_fc_table(files[0])
