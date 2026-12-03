"""Testing of `fcpy.prb.stats`."""

import pathlib

import numpy as np

from fcpy.prb import stats
from tests import info
from tests import utils as ut
from pathlib import Path


def _check_eval_max_drawdown() -> ut.Results:
    """Compute test results."""
    rng = np.random.default_rng(2026)
    shape = (10, 3)
    std = 0.2
    mean_exact = 0.0
    normals = rng.normal(loc=mean_exact, scale=std, size=shape)
    values = 100 * np.exp(
        np.cumsum(normals, axis=0) - 0.5 * std**2 * np.arange(shape[0])[:, None]
    )
    max_drawdown = stats.eval_max_drawdown(values=values)
    out: ut.Results = {
        "values": values,
        "maximal drawdown": max_drawdown,
    }
    return out


def make_report(output_dir: pathlib.Path) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            (_check_eval_max_drawdown(), None),
            "eval_max_drawdown",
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


def test_eval_max_drawdown(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_eval_max_drawdown()
    ndarrays_regression.check(results)


def test_report(request):
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_prb" / "output"
    report_dir = root_dir / "reports/test_prb"
    report = make_report(output_dir=output_dir)
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )

def make_report(output_dir: Path):
    file_path = output_dir / "test_stats" / "test_eval_max_drawdown.npz"
    benchmark = dict(np.load(file_path))
    
    return ut.make_module_report(
        module_results=[((benchmark, {}), "eval_max_drawdown", 2)],
        output_dir=output_dir,
        module_name="test_stats",
        atol=1e-6,
        rtol=1e-4,
        model_name=""
    )