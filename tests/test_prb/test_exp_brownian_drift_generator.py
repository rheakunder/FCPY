"""Testing the generators of exp Brownian motion with drift and bridges."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import data_functions as df
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as cut
from fcpy.cfl.testing import process_generator as tpg
from fcpy.prb import exp_brownian_drift_generator as ebdg
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    params: ebdg.Parameters
    """Parameters of generator."""

    mean_reversion: float
    """Mean-reversion rate."""

    volatility: float
    """Volatility."""

    times: cut.Array
    """Times for CF."""

    powers: cut.Array
    """Powers for CF."""


def _get_parameters() -> _ParametersForTest:
    """Make parameters for testing."""
    mean_reversion = 0.05
    volatility = 0.2
    initial_time = 1.5
    initial_value = np.sqrt(np.e)
    average_variance_function = df.make_average_variance_function(
        initial_time=initial_time,
        rate=mean_reversion,
        volatility=volatility,
    )
    params = ebdg.Parameters(
        initial_time=initial_time,
        initial_value=initial_value,
        average_variance_function=average_variance_function,
        average_drift_function=lambda time: (
            0.5 * average_variance_function(time)
        ),
    )
    times = np.array([initial_time]) + np.linspace(0.0, 1.0, 10)
    powers = np.linspace(0.1, 2.0, 10)
    return _ParametersForTest(
        params=params,
        mean_reversion=mean_reversion,
        volatility=volatility,
        times=times,
        powers=powers,
    )


def _check_parameters(
    params: ebdg.Parameters, mean_reversion: float, volatility: float
) -> ut.Results:
    """Get parameters of exponential Brownian motion used in the tests."""
    return {
        "initial time": params.initial_time,
        "initial value": params.initial_value,
        "mean reversion rate": mean_reversion,
        "volatility": volatility,
        "average drift = 0.5 * average variance": 0.5 * volatility**2,
    }


def _check_make_cf_log(
    params: ebdg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> ut.Results:
    """Compute test results."""
    func = ebdg.make_cf_log(params=params)
    if func is None:
        return ut.result_is_none()
    exact_cf = func(times, powers)
    out: ut.Results = {
        "times": times,
        "powers": powers,
        "cf (real,imag)": np.array([exact_cf.real, exact_cf.imag]),
    }
    return out


def _eval_generator_cf_log(
    generator: pg.Generator,
    params: ebdg.Parameters,
    times: cut.Array,
    powers: cut.Array,
    npaths: int,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    log_generator = pg.transform(
        generators=[generator],
        inner_time_func=None,
        outer_ufunc=lambda x: np.log(x).squeeze(),
    )
    cf = ebdg.make_cf_log(params=params)
    return ut.eval_generator_cf(
        generator=log_generator,
        cf=cf,
        npaths=npaths,
        times=times,
        powers=powers,
        is_cfl_log=True,
    )


def _check_make_generator(
    params: ebdg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    generator = ebdg.make_generator(
        params=params,
        brownian_factory=bg.make_factory_bridges_qmc(npaths=npaths, seed=seed),
    )
    if generator is None:
        return (ut.result_is_none(), None)
    return _eval_generator_cf_log(
        generator=generator,
        params=params,
        times=times,
        powers=powers,
        npaths=npaths,
    )


def _check_make_bridges_generator(
    params: ebdg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    brownian_bridges_factory = bg.make_bridges_factory(npaths=1, seed=seed)
    brownian_factory = bg.make_factory_bridges_qmc(npaths=npaths, seed=seed)
    exp_brownian_generator = ebdg.make_generator(
        params=params, brownian_factory=brownian_factory
    )
    if exp_brownian_generator is None:
        return (ut.result_is_none(), None)
    bridge_times = np.array([params.initial_time + 0.1]) + np.linspace(
        0.0, np.sqrt(2), 5
    )
    generator = tpg.make_generator_from_bridges(
        generator=exp_brownian_generator,
        bridge_factory=lambda bridge_table: ebdg.make_bridges_generator(
            params=params,
            bridges=bridge_table,
            brownian_bridges_factory=brownian_bridges_factory,
        ),
        bridge_times=bridge_times,
    )
    if generator is None:
        return (ut.result_is_none(), None)
    return _eval_generator_cf_log(
        generator=generator,
        params=params,
        times=times,
        powers=powers,
        npaths=npaths,
    )


def _make_report(
    output_dir: pathlib.Path, parameters: _ParametersForTest
) -> ut.Report:
    """Collect reports from the module."""
    params, mean_reversion, volatility, times, powers = (
        parameters.params,
        parameters.mean_reversion,
        parameters.volatility,
        parameters.times,
        parameters.powers,
    )
    module_results = [
        (
            (
                _check_parameters(
                    params=params,
                    mean_reversion=mean_reversion,
                    volatility=volatility,
                ),
                None,
            ),
            "parameters",
            0,
        ),
        (
            (
                _check_make_cf_log(params=params, times=times, powers=powers),
                None,
            ),
            "make_cf_log",
            3,
        ),
        (
            _check_make_generator(params=params, times=times, powers=powers),
            "make_generator",
            3,
        ),
        (
            _check_make_bridges_generator(
                params=params, times=times, powers=powers
            ),
            "make_bridges_generator",
            3,
        ),
    ]
    module_name = "test_exp_brownian_drift_generator"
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


@pytest.fixture(scope="module", name="parameters")
def fixture_parameters() -> _ParametersForTest:
    """Parameters for testing."""
    return _get_parameters()


def test_parameters(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_parameters(
        params=parameters.params,
        mean_reversion=parameters.mean_reversion,
        volatility=parameters.volatility,
    )
    ndarrays_regression.check(results)


def test_make_cf_log(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_cf_log(
        params=parameters.params,
        times=parameters.times,
        powers=parameters.powers,
    )
    ndarrays_regression.check(results)


def test_make_generator(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_generator(
        params=parameters.params,
        times=parameters.times,
        powers=parameters.powers,
    )
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_make_bridges_generator(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_bridges_generator(
        params=parameters.params,
        times=parameters.times,
        powers=parameters.powers,
    )
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_report(request, parameters):
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_prb" / "output"
    report_dir = root_dir / "reports/test_prb"
    report = _make_report(output_dir=output_dir, parameters=parameters)
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )
