"""Unit tests for `fcpy.cfl.telegraph_filter`."""

import pathlib

import numpy as np

from fcpy.cfl import telegraph_filter as tf
from tests import info
from tests import utils as ut


def _check_make_telegraph_filter() -> ut.Results:
    """Get test results."""
    params = tf.Parameters(
        lam=1.0,
        mu=2.0,
        gain=3.0,
        initial_time=0.5,
        initial_value=1.5,
    )
    f = tf.make_telegraph_filter(params=params)
    times = params.initial_time + np.linspace(0.0, 1.0, 10)
    values = np.sin(times)
    dataset = np.column_stack((times, values))
    estimates, std_devs = f(dataset)
    results: ut.Results = {
        "lam": params.lam,
        "mu": params.mu,
        "gain": params.gain,
        "initial time": params.initial_time,
        "initial value": params.initial_value,
        "observations: (time,value)": dataset,
        "filter estimates": estimates,
        "filter std devs": std_devs,
    }
    return results


def make_report(output_dir: pathlib.Path) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            (_check_make_telegraph_filter(), None),
            "make_telegraph_filter",
            4,
        ),
    ]
    module_name = "test_telegraph_filter"
    return ut.make_module_report(
        module_results=module_results,
        output_dir=output_dir,
        module_name=module_name,
        atol=1e-4,
        rtol=1e-5,
    )


def test_make_telegraph_filter(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_make_telegraph_filter()
    ndarrays_regression.check(results)


def test_report(request):
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_cfl" / "output"
    report_dir = root_dir / "reports/test_cfl"
    report = make_report(output_dir=output_dir)
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )
