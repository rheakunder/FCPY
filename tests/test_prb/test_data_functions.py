"""Unit tests for data_functions module."""

import pathlib

import numpy as np

from fcpy.prb import data_functions as df
from tests import info
from tests import utils as ut


def _check_make_average_ou_drift_function() -> ut.Results:
    """Compute test results."""
    initial_time = 0.25
    initial_value = 0.16
    level = 0.3
    rates = np.array([0.0, 1e-8, 1e-4, 0.1, 1.0, 2.0])
    times = np.linspace(initial_time, initial_time + 5.0, 10)
    average_drift_functions = [
        df.make_average_ou_drift_function(
            initial_time=initial_time,
            initial_value=initial_value,
            rate=rate,
            level=level,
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
        "initial value": initial_value,
        "level": level,
        "mean reversion rates": rates,
        "times": times,
        "average drifts": average_drifts,
    }


def _check_make_multi_ou_mean_function() -> ut.Results:
    """Compute test results."""
    initial_time = 0.25
    rates = np.array([0.0, 1e-8, 1e-4, 0.1, 1.0, 2.0])
    times = np.linspace(initial_time, initial_time + 5.0, 10)
    rng = np.random.default_rng(seed=2026)
    initial_values = rng.uniform(low=-1.0, high=1.0, size=rates.size)
    levels = rng.uniform(low=-1.0, high=1.0, size=rates.size)
    mean_function = df.make_multi_ou_mean_function(
        initial_time=initial_time,
        initial_values=initial_values,
        rates=rates,
        levels=levels,
    )
    condition = mean_function is not None
    mean_values = mean_function(times) if condition else None
    return {
        "initial time": initial_time,
        "initial values": initial_values,
        "levels": levels,
        "mean reversion rates": rates,
        "times": times,
        "mean values": mean_values,
    }


def _check_make_multi_ou_var_function() -> ut.Results:
    """Compute test results."""
    initial_time = 0.25
    rates = np.array([0.0, 1e-8, 1e-4, 0.1, 1.0, 2.0])
    times = np.linspace(initial_time, initial_time + 5.0, 10)
    rng = np.random.default_rng(seed=2026)
    matrix = rng.uniform(size=(rates.size, rates.size))
    initial_covariances = matrix @ matrix.T
    covar_function = df.make_multi_ou_var_function(
        initial_time=initial_time,
        rates=rates,
        covariances=initial_covariances,
    )
    condition = covar_function is not None
    covariances = covar_function(times) if condition else None
    return {
        "initial time": initial_time,
        "mean reversion rates": rates,
        "initial covariances": initial_covariances,
        "times": times,
        "covariances": covariances,
    }


def _check_make_ou_mean_function() -> ut.Results:
    """Compute test results."""
    initial_time = 0.25
    initial_value = 0.16
    level = 0.3
    rates = np.array([0.0, 1e-8, 1e-4, 0.1, 1.0, 2.0])
    times = np.linspace(initial_time, initial_time + 5.0, 10)
    mean_functions = [
        df.make_ou_mean_function(
            initial_time=initial_time,
            initial_value=initial_value,
            rate=rate,
            level=level,
        )
        for rate in rates
    ]
    condition = all(f is not None for f in mean_functions)
    mean_values = (
        np.vstack([f(times) for f in mean_functions]) if condition else None
    )
    return {
        "initial time": initial_time,
        "initial value": initial_value,
        "level": level,
        "mean reversion rates": rates,
        "times": times,
        "mean values": mean_values,
    }


def _check_make_ou_var_function() -> ut.Results:
    """Compute test results."""
    initial_time = 0.25
    volatility = 0.16
    rates = np.array([0.0, 1e-8, 1e-4, 0.1, 1.0, 2.0])
    times = np.linspace(initial_time, initial_time + 5.0, 10)
    var_functions = [
        df.make_ou_var_function(
            initial_time=initial_time,
            volatility=volatility,
            rate=rate,
        )
        for rate in rates
    ]
    condition = all(f is not None for f in var_functions)
    variances = (
        np.vstack([f(times) for f in var_functions]) if condition else None
    )
    return {
        "initial time": initial_time,
        "volatility": volatility,
        "mean reversion rates": rates,
        "times": times,
        "variances": variances,
    }


def _make_report(output_dir: pathlib.Path) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        ((_check_make_average_ou_drift_function(), None), "make_average_ou_drift_function",2), 
        ((_check_make_multi_ou_mean_function(), None), "make_multi_ou_mean_function", 3),     
        ((_check_make_multi_ou_var_function(), None), "make_multi_ou_var_function", 3),       
        ((_check_make_ou_mean_function(), None), "make_ou_mean_function", 2),
        ((_check_make_ou_var_function(), None), "make_ou_var_function", 2),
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


def test_make_average_ou_drift_function(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_make_average_ou_drift_function()
    ndarrays_regression.check(results)


def test_make_multi_ou_mean_function(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_make_multi_ou_mean_function()
    ndarrays_regression.check(results)


def test_make_multi_ou_var_function(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_make_multi_ou_var_function()
    ndarrays_regression.check(results)


def test_make_ou_mean_function(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_make_ou_mean_function()
    ndarrays_regression.check(results)


def test_make_ou_var_function(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_make_ou_var_function()
    ndarrays_regression.check(results)


def test_report(request):
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_prb" / "output"
    report_dir = root_dir / "reports/test_prb"
    report = _make_report(output_dir=output_dir)
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )
