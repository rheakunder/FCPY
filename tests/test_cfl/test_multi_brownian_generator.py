"""Testing the generators of multi-dimensional Brownian motion."""

import dataclasses
import pathlib
from collections.abc import Sequence

import numpy as np
import pytest

from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import data_functions as df
from fcpy.cfl import multi_brownian_generator as mbg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as cut
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    params: mbg.Parameters
    """Parameters of correlated generator."""

    mean_reversion_rates: cut.Array
    """Mean-reversion rates for correlated generator."""

    covariances: cut.Array
    """Covariance matrix for correlated generator."""

    indep_params: mbg.Parameters
    """Parameters of independent generator."""

    indep_bg_params: Sequence[bg.Parameters]
    """Per-component 1D Brownian parameters for independent generator."""

    times: cut.Array
    """Times for CF."""

    powers: cut.Array
    """Powers for CF."""


def _get_parameters() -> _ParametersForTest:
    """Make parameters for testing."""
    initial_time = 1.5

    initial_values = np.array([0.5, -0.2, 0.1, 0.7])
    rates = np.array([0.05, 0.1, 0.02, 0.08])
    covariances = np.array(
        [
            [0.04, 0.01, -0.005, 0.002],
            [0.01, 0.0225, 0.004, -0.001],
            [-0.005, 0.004, 0.03, 0.006],
            [0.002, -0.001, 0.006, 0.05],
        ]
    )
    average_covariance_function = df.make_average_covariance_function(
        initial_time=initial_time, rates=rates, covariances=covariances
    )
    params = mbg.Parameters(
        initial_time=initial_time,
        initial_values=initial_values,
        average_covariance_function=average_covariance_function,
    )
    indep_initial_values = np.array([0.4, 0.6, -0.3, 0.2])
    indep_rates = np.array([0.02, 0.08, 0.04, 0.1])
    indep_volatilities = np.array([0.25, 0.18, 0.22, 0.15])
    indep_covariances = np.diag(indep_volatilities**2)
    indep_average_covariance_function = df.make_average_covariance_function(
        initial_time=initial_time,
        rates=indep_rates,
        covariances=indep_covariances,
    )
    indep_params = mbg.Parameters(
        initial_time=initial_time,
        initial_values=indep_initial_values,
        average_covariance_function=indep_average_covariance_function,
    )
    indep_bg_params = [
        bg.Parameters(
            initial_time=initial_time,
            initial_value=initial_value,
            average_variance_function=df.make_average_variance_function(
                initial_time=initial_time, rate=rate, volatility=volatility
            ),
        )
        for initial_value, rate, volatility in zip(
            indep_initial_values, indep_rates, indep_volatilities
        )
    ]
    times = np.array([initial_time]) + np.linspace(0.0, 1.0, 10)
    powers = np.column_stack(
        [
            np.linspace(0.1, 2.0, 10),
            np.linspace(-0.2, 1.8, 10),
            np.linspace(0.3, -1.1, 10),
            np.linspace(-0.4, 0.9, 10),
        ]
    )
    return _ParametersForTest(
        params=params,
        mean_reversion_rates=rates,
        covariances=covariances,
        indep_params=indep_params,
        indep_bg_params=indep_bg_params,
        times=times,
        powers=powers,
    )


def _check_parameters(
    params: mbg.Parameters,
    mean_reversion_rates: cut.Array,
    covariances: cut.Array,
) -> ut.Results:
    """Print parameters of correlated multi-dimensional Brownian motion."""
    return {
        "initial time": params.initial_time,
        "initial values": params.initial_values,
        "mean reversion rates": mean_reversion_rates,
        "covariances": covariances,
    }


def _check_make_cf(
    params: mbg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> ut.Results:
    """Compute test results."""
    exact_cf = mbg.make_cf(params=params)(times, powers)
    out: ut.Results = {
        "times": times,
        "powers": powers,
        "cf (real,imag)": np.array([exact_cf.real, exact_cf.imag]),
    }
    return out


def _eval_generator_cf(
    generator: pg.Generator,
    params: mbg.Parameters,
    times: cut.Array,
    powers: cut.Array,
    npaths: int,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    cf = mbg.make_cf(params=params)
    return ut.eval_generator_cf(
        generator=generator, cf=cf, npaths=npaths, times=times, powers=powers
    )


def _check_make_factory_eigen(
    params: mbg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    generator = mbg.make_factory_eigen(npaths=npaths, seed=seed)(params)
    return _eval_generator_cf(
        generator=generator,
        params=params,
        times=times,
        powers=powers,
        npaths=npaths,
    )


def _check_make_factory_cholesky(
    params: mbg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    generator = mbg.make_factory_cholesky(npaths=npaths, seed=seed)(params)
    return _eval_generator_cf(
        generator=generator,
        params=params,
        times=times,
        powers=powers,
        npaths=npaths,
    )


def _check_make_independent_generator(
    indep_params: mbg.Parameters,
    indep_bg_params: Sequence[bg.Parameters],
    times: cut.Array,
    powers: cut.Array,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    generator = mbg.make_independent_generator(
        params=indep_bg_params,
        brownian_factory=bg.make_factory_cumsum(npaths=npaths, seed=seed),
    )
    return _eval_generator_cf(
        generator=generator,
        params=indep_params,
        times=times,
        powers=powers,
        npaths=npaths,
    )


def _make_report(
    output_dir: pathlib.Path, parameters: _ParametersForTest
) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            (
                _check_parameters(
                    params=parameters.params,
                    mean_reversion_rates=parameters.mean_reversion_rates,
                    covariances=parameters.covariances,
                ),
                None,
            ),
            "parameters",
            0,
        ),
        (
            (
                _check_make_cf(
                    params=parameters.params,
                    times=parameters.times,
                    powers=parameters.powers,
                ),
                None,
            ),
            "make_cf",
            4,
        ),
        (
            _check_make_factory_eigen(
                params=parameters.params,
                times=parameters.times,
                powers=parameters.powers,
            ),
            "make_factory_eigen",
            4,
        ),
        (
            _check_make_factory_cholesky(
                params=parameters.params,
                times=parameters.times,
                powers=parameters.powers,
            ),
            "make_factory_cholesky",
            4,
        ),
        (
            _check_make_independent_generator(
                indep_params=parameters.indep_params,
                indep_bg_params=parameters.indep_bg_params,
                times=parameters.times,
                powers=parameters.powers,
            ),
            "make_independent_generator",
            4,
        ),
    ]
    module_name = "test_multi_brownian_generator"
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
        mean_reversion_rates=parameters.mean_reversion_rates,
        covariances=parameters.covariances,
    )
    ndarrays_regression.check(results)


def test_make_cf(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_cf(
        params=parameters.params,
        times=parameters.times,
        powers=parameters.powers,
    )
    ndarrays_regression.check(results)


def test_make_factory_eigen(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_factory_eigen(
        params=parameters.params,
        times=parameters.times,
        powers=parameters.powers,
    )
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_make_factory_cholesky(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_factory_cholesky(
        params=parameters.params,
        times=parameters.times,
        powers=parameters.powers,
    )
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_make_independent_generator(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_independent_generator(
        indep_params=parameters.indep_params,
        indep_bg_params=parameters.indep_bg_params,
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
