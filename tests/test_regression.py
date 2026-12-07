"""The output for parameter lists without "lsm" must not change.

Compares with tests/data/baseline, made from the code before the land/sea mask
was added (see make_baseline.py).
"""

import pytest

from helpers import BASELINE, load_dump
from make_baseline import CASES, run_case


@pytest.mark.parametrize("case", sorted(CASES))
def test_output_unchanged(case, tmp_path):
    expected = load_dump(BASELINE / case)
    assert expected, f"no baseline for {case}"
    actual = run_case(case, tmp_path)
    assert sorted(actual) == sorted(expected)
    for name in expected:
        assert actual[name] == expected[name], f"{case}: {name} differs"
