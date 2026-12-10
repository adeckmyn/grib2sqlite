"""Write the regression baseline in tests/data/baseline/.

The baseline is the SQLite output (dumped as csv) of the code *before* the
land/sea mask was added (d5524b1), for parameter lists without "lsm".
test_regression.py checks that the current code still gives exactly this.

Only re-run this on purpose, when an output change is intended:

    python3 tests/make_baseline.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import BASELINE, CLIM_FILE, DET_PARAMS, ENS_PARAMS  # noqa: E402
from helpers import dump_output, make_ensemble_file  # noqa: E402
from helpers import TEST_STATIONS, run_pipeline, save_dump  # noqa: E402

# name -> (input file maker or None for FC_FILE, keyword arguments)
CASES = {
    "det_noclim": (None, {"param_list": str(DET_PARAMS)}),
    "det_clim": (None, {"clim_file": str(CLIM_FILE), "param_list": str(DET_PARAMS)}),
    "ens_clim": (
        make_ensemble_file,
        {"clim_file": str(CLIM_FILE), "ensemble": True, "param_list": str(ENS_PARAMS)},
    ),
}


def run_case(name, workdir):
    maker, kwargs = CASES[name]
    workdir = Path(workdir)
    extra = {}
    if maker is not None:
        extra["infile"] = maker(workdir / "input.grib2")
    run_pipeline(workdir / "out", station_list=str(TEST_STATIONS), **extra, **kwargs)
    return dump_output(workdir / "out")


def main():
    for name in CASES:
        with tempfile.TemporaryDirectory() as tmp:
            dump = run_case(name, tmp)
        target = BASELINE / name
        for old in target.glob("*.csv*"):
            old.unlink()
        save_dump(dump, target)
        print(f"{name}: {len(dump)} tables -> {target}")


if __name__ == "__main__":
    main()
