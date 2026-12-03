"""Unit tests for data_functions module."""

import pathlib

import numpy as np

from fcpy.cfl import data_functions as df
from tests import info
from tests import utils as ut


def _check_make_average_covariance_function() -> ut.Results:
    """Compute test results."""
    initial_time = 0.25
    rng = np.random.default_rng(seed=2026)
    rates = np.array([0.0, 1e-8, 1e-4, 0.1, 1.0, 2.0])
    times = np.linspace(initial_time, initial_time + 5.0, 10)
    matrix = rng.uniform(size=(rates.size, rates.size))
    covariances = matrix @ matrix.T
    average_covar_function = df.make_average_covariance_function(
        initial_time=initial_time, rates=rates, covariances=covariances
    )
    condition = average_covar_function is not None
    average_covariances = average_covar_function(times) if condition else None
    return {
        "initial time": initial_time,
        "mean reversion rates": rates,
        "covariances": covariances,
        "times": times,
        "average covariances": average_covariances,
    }


def _check_make_average_drift_function() -> ut.Results:
    """Compute test results."""
    initial_time = 0.25
    drift = 0.16
    rates = np.array([0.0, 1e-8, 1e-4, 0.1, 1.0, 2.0])
    times = np.linspace(initial_time, initial_time + 5.0, 10)
    average_drift_functions = [
        df.make_average_drift_function(
            initial_time=initial_time, rate=rate, drift=drift
        )
        for rate in rates
    ]
    condition = all(f is not None for f in average_drift_functions)
    average_drifts = (
        np.vstack([f(times) for f in average_drift_functions])
        if condition
        else None
    )
    return {
        "initial time": initial_time,
        "drift": drift,
        "mean reversion rates": rates,
        "times": times,
        "average drifts": average_drifts,
    }


def _check_make_average_variance_function() -> ut.Results:
    """Compute test results."""
    initial_time = 0.25
    volatility = 0.16
    rates = np.array([0.0, 1e-8, 1e-4, 0.1, 1.0, 2.0])
    times = np.linspace(initial_time, initial_time + 5.0, 10)
    average_variance_functions = [
        df.make_average_variance_function(
            initial_time=initial_time, rate=rate, volatility=volatility
        )
        for rate in rates
    ]
    condition = all(f is not None for f in average_variance_functions)
    average_variances = (
        np.vstack([f(times) for f in average_variance_functions])
        if condition
        else None
    )
    return {
        "initial time": initial_time,
        "volatility": volatility,
        "mean reversion rates": rates,
        "times": times,
        "average variances": average_variances,
    }


def _make_report(output_dir: pathlib.Path) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            (_check_make_average_covariance_function(), None),
            "make_average_covariance_function",
            3,
        ),
        (
            (_check_make_average_variance_function(), None),
            "make_average_variance_function",
            2,
        ),
        (
            (_check_make_average_drift_function(), None),
            "make_average_drift_function",
            2,
        ),
    ]
    module_name = "test_data_functions"
    return ut.make_module_report(
        module_results=module_results,
        output_dir=output_dir,
        module_name=module_name,
        atol=1e-4,
        rtol=1e-5,
    )


def make_report(output_dir: pathlib.Path) -> ut.Report:
    """Collect module report for project report."""
    return _make_report(output_dir=output_dir)


def test_make_average_covariance_function(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_make_average_covariance_function()
    ndarrays_regression.check(results)


def test_make_average_drift_function(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_make_average_drift_function()
    ndarrays_regression.check(results)


def test_make_average_variance_function(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_make_average_variance_function()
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
