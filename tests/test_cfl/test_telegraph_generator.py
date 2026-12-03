"""Testing generators of telegraph signals."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import telegraph_generator as tg
from fcpy.cfl import utils as cut
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    params: tg.Parameters
    """Parameters of telegraph signal."""

    times: cut.Array
    """Times for CF."""

    powers: cut.Array
    """Powers for CF."""


def _constant_average_rate(rate: float) -> cut.FloatArrayFunction:
    """Make a constant average intensity function."""

    def average_rate(times: cut.FloatOrArray) -> cut.Array:
        return np.full_like(np.asarray(times, dtype=float), fill_value=rate)

    return average_rate


def _get_parameters() -> _ParametersForTest:
    """Make parameters for testing."""
    initial_time = 0.25
    params = tg.Parameters(
        initial_time=initial_time,
        initial_value=1.0,
        average_up_intensity_function=_constant_average_rate(rate=1.0),
        average_down_intensity_function=_constant_average_rate(rate=3.0),
    )
    times = np.array([initial_time]) + np.linspace(0.0, 1.0, 10)
    powers = np.linspace(0.1, 2.0, 10)
    return _ParametersForTest(params=params, times=times, powers=powers)


def _check_make_cf(
    params: tg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> ut.Results:
    """Compute test results."""
    exact_cf = tg.make_cf(params=params)(times, powers)
    out: ut.Results = {
        "times": times,
        "powers": powers,
        "cf (real,imag)": np.array([exact_cf.real, exact_cf.imag]),
    }
    return out


def _check_make_factory_cumsum(
    params: tg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    generator = tg.make_factory_cumsum(npaths=npaths, seed=seed)(params)
    cf = tg.make_cf(params=params)
    return ut.eval_generator_cf(
        generator=generator,
        cf=cf,
        npaths=npaths,
        times=times,
        powers=powers,
    )


@pytest.fixture(scope="module", name="parameters")
def fixture_parameters() -> _ParametersForTest:
    """Parameters for testing."""
    return _get_parameters()


def _make_report(
    output_dir: pathlib.Path, parameters: _ParametersForTest
) -> ut.Report:
    """Collect reports from the module."""
    params, times, powers = (
        parameters.params,
        parameters.times,
        parameters.powers,
    )
    module_results = [
        (
            (_check_make_cf(params=params, times=times, powers=powers), None),
            "make_cf",
            3,
        ),
        (
            _check_make_factory_cumsum(
                params=params, times=times, powers=powers
            ),
            "make_factory_cumsum",
            3,
        ),
    ]
    module_name = "test_telegraph_generator"
    return ut.make_module_report(
        module_results=module_results,
        output_dir=output_dir,
        module_name=module_name,
        atol=1e-5,
        rtol=1e-5,
    )


def make_report(output_dir: pathlib.Path) -> ut.Report:
    """Collect module report for project report."""
    params = _get_parameters()
    return _make_report(output_dir=output_dir, parameters=params)


def test_make_cf(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_cf(
        params=parameters.params,
        times=parameters.times,
        powers=parameters.powers,
    )
    ndarrays_regression.check(results)


def test_make_factory_cumsum(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_factory_cumsum(
        params=parameters.params,
        times=parameters.times,
        powers=parameters.powers,
    )
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_report(request, parameters):
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_cfl" / "output"
    report_dir = root_dir / "reports/test_cfl"
    report = _make_report(output_dir=output_dir, parameters=parameters)
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )
