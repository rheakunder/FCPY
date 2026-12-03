"""Testing of `fcpy.cfl.stats`."""

import pathlib

import numpy as np

from fcpy.cfl import stats
from tests import info
from tests import utils as ut

_IGNORE = {"atol": 1000.0, "rtol": 1000.0}


def _check_eval_mean() -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    rng = np.random.default_rng()
    mean_exact = 0.0
    std_exact = 1.0
    npaths = 10000
    normals = rng.normal(loc=mean_exact, scale=std_exact, size=npaths)
    mean_exact_std = std_exact / np.sqrt(npaths)
    mean, mean_std, count = stats.eval_mean(iter_path=normals)
    mean_err = np.abs(mean_exact - mean) / (1e-10 + mean_exact_std)
    std_err = np.abs(mean_exact_std - mean_std) / (1e-10 + mean_exact_std)
    out = {
        "exact mean": mean_exact,
        "exact std of mean": mean_exact_std,
        "estimated mean": mean,
        "estimated std of mean": mean_std,
        "mean error in its stds": mean_err,
        "std relative error": std_err,
        "number of paths:": count,
    }
    nstd = 3
    tols = {
        "estimated mean": {"atol": nstd * mean_exact_std, "rtol": 1e-5},
        "estimated std of mean": _IGNORE,
        "mean error in its stds": _IGNORE,
        "std relative error": _IGNORE,
    }

    return (out, tols)


def _check_eval_mean_var() -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    rng = np.random.default_rng()
    mean_exact = 0.0
    std_exact = 1.0
    npaths = 10000
    normals = rng.normal(loc=mean_exact, scale=std_exact, size=npaths)
    mean_exact_std = std_exact / np.sqrt(npaths)
    est_mean, est_var, count = stats.eval_mean_var(iter_path=normals)
    mean_err = np.abs(mean_exact - est_mean) / (1e-10 + mean_exact_std)
    var_err = np.abs(std_exact**2 - est_var) / (
        1e-10 + np.sqrt(2.0) * mean_exact_std
    )
    out = {
        "exact mean": mean_exact,
        "exact var": std_exact**2,
        "estimated mean": est_mean,
        "estimated var": est_var,
        "mean error in its stds": mean_err,
        "var error in its stds": var_err,
        "number of paths:": count,
    }
    nstd = 3
    tols = {
        "estimated mean": {"atol": nstd * mean_exact_std, "rtol": 1e-5},
        "estimated var": {
            "atol": nstd * np.sqrt(2) * mean_exact_std,
            "rtol": 1e-5,
        },
        "mean error in its stds": _IGNORE,
        "var error in its stds": _IGNORE,
    }
    return (out, tols)


def make_report(output_dir: pathlib.Path) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            _check_eval_mean(),
            "eval_mean",
            2,
        ),
        (
            _check_eval_mean_var(),
            "eval_mean_var",
            2,
        ),
    ]
    module_name = "test_stats"
    return ut.make_module_report(
        module_results=module_results,
        output_dir=output_dir,
        module_name=module_name,
        atol=1e-4,
        rtol=1e-5,
    )


def test_eval_mean(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_eval_mean()
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_eval_mean_var(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_eval_mean_var()
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_report(request):
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_cfl" / "output"
    report_dir = root_dir / "reports/test_cfl"
    report = make_report(output_dir=output_dir)
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )
