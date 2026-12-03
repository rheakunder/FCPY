"""Unit tests for `fcpy.cfl.utils`."""

import pathlib

import numpy as np

from fcpy.cfl import utils as cut
from tests import info
from tests import utils as ut


def _check_get_expm1_ratio() -> ut.Results:
    """Compute test results."""
    arg = np.array([0.0, 0.5, 1.0, 2.0, -1.0, 1e-10])
    result = cut.get_expm1_ratio(arg=arg)
    return {"arg": arg, "result": result}


def _check_repeat_array() -> ut.Results:
    """Compute test results."""
    arr = np.array([1.0, 2.0, 3.0])
    n = 4
    copies = np.array(list(cut.repeat_array(arr=arr, n=n)))
    return {"arr": arr, "copies": copies}


def _check_validate_event_times() -> ut.Results:
    """Compute test results."""
    event_times = np.array([0.0, 0.5, 1.0, 2.0])
    cut.validate_event_times(event_times=event_times, initial_time=0.0)
    return {"event times": event_times}


def _check_get_gaps() -> ut.Results:
    """Compute test results."""
    bridge_indices = np.array([2, 5], dtype=np.intp)
    max_idx = 7
    result = cut.get_gaps(bridge_indices=bridge_indices, max_idx=max_idx)
    return {
        "bridge indices": bridge_indices.astype(float),
        "max idx": np.array([max_idx], dtype=float),
        "gaps": result.astype(float),
    }


def _make_report(output_dir: pathlib.Path) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        ((_check_get_expm1_ratio(), None), "get_expm1_ratio", 1),
        ((_check_repeat_array(), None), "repeat_array", 2),
        ((_check_validate_event_times(), None), "validate_event_times", 1),
        ((_check_get_gaps(), None), "get_gaps", 2),
    ]
    module_name = "test_utils"
    return ut.make_module_report(
        module_results=module_results,
        output_dir=output_dir,
        module_name=module_name,
        atol=1e-14,
        rtol=0.0,
    )


def make_report(output_dir: pathlib.Path) -> ut.Report:
    """Collect module report for project report."""
    return _make_report(output_dir=output_dir)


def test_get_expm1_ratio(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_get_expm1_ratio()
    ndarrays_regression.check(results)


def test_repeat_array(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_repeat_array()
    ndarrays_regression.check(results)


def test_validate_event_times(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_validate_event_times()
    ndarrays_regression.check(results)


def test_get_gaps(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_get_gaps()
    ndarrays_regression.check(results)


def test_report(request):
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_cfl" / "output"
    report_dir = root_dir / "reports/test_cfl"
    report = _make_report(output_dir=output_dir)
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )
