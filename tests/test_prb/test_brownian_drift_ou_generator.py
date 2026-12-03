"""Testing the generators of diffusion with OU drift."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import multi_brownian_generator as mbg
from fcpy.cfl import ou_generator as ou
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as cut
from fcpy.prb import brownian_drift_ou_generator as bdou
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    params: bdou.Parameters
    """Parameters of generator."""

    times: cut.Array
    """Times for CF."""

    powers: cut.Array
    """Powers for CF."""


def _get_parameters() -> _ParametersForTest:
    """Make parameters for testing."""
    drift_params = ou.Parameters(
        initial_time=1.5,
        initial_value=0.1,
        rate=0.05,
        level=0.15,
        volatility=0.1,
    )
    params = bdou.Parameters(
        initial_value=0.5,
        drift_params=drift_params,
        volatility=0.2,
        correlation=0.6,
    )
    times = np.array([drift_params.initial_time]) + np.linspace(0.0, 1.0, 10)
    powers = np.column_stack(
        [
            np.linspace(0.1, 2.0, 10),
            np.linspace(-0.2, 1.8, 10),
            np.linspace(0.3, -1.1, 10),
        ]
    )
    return _ParametersForTest(params=params, times=times, powers=powers)


def _check_parameters(params: bdou.Parameters) -> ut.Results:
    """Print parameters of diffusion with OU drift."""
    return {
        "initial time": params.drift_params.initial_time,
        "initial value": params.initial_value,
        "drift initial value": params.drift_params.initial_value,
        "drift rate": params.drift_params.rate,
        "drift level": params.drift_params.level,
        "drift volatility": params.drift_params.volatility,
        "volatility": params.volatility,
        "correlation": params.correlation,
    }


def _check_make_cf(parameters: _ParametersForTest) -> ut.Results:
    """Compute test results."""
    params, times, powers = (
        parameters.params,
        parameters.times,
        parameters.powers,
    )
    func = bdou.make_cf(params=params)
    if func is None:
        return ut.result_is_none()
    exact_cf = func(times, powers)
    out: ut.Results = {
        "times": times,
        "powers": powers,
        "cf (real,imag)": np.array([exact_cf.real, exact_cf.imag]),
    }
    return out


def _eval_generator_cf(
    generator: pg.Generator,
    parameters: _ParametersForTest,
    npaths: int,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    cf = bdou.make_cf(params=parameters.params)
    return ut.eval_generator_cf(
        generator=generator,
        cf=cf,
        npaths=npaths,
        times=parameters.times,
        powers=parameters.powers,
    )


def _check_make_generator(
    parameters: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    multi_brownian_factory = mbg.make_factory_eigen(npaths=npaths, seed=seed)
    generator = bdou.make_generator(
        params=parameters.params, multi_brownian_factory=multi_brownian_factory
    )
    if generator is None:
        return (ut.result_is_none(), None)
    return _eval_generator_cf(
        generator=generator, parameters=parameters, npaths=npaths
    )


def _make_report(
    output_dir: pathlib.Path,
    parameters: _ParametersForTest,
) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            (_check_parameters(params=parameters.params), None),
            "parameters",
            0,
        ),
        (
            (_check_make_cf(parameters=parameters), None),
            "make_cf",
            3,
        ),
        (
            _check_make_generator(parameters=parameters),
            "make_generator",
            4,
        ),
    ]
    module_name = "test_brownian_drift_ou_generator"
    return ut.make_module_report(
        module_results=module_results,
        output_dir=output_dir,
        module_name=module_name,
        atol=1e-5,
        rtol=1e-5,
    )


def make_report(output_dir: pathlib.Path) -> ut.Report:
    """Collect module report for project report."""
    parameters = _get_parameters()
    return _make_report(output_dir=output_dir, parameters=parameters)


@pytest.fixture(scope="module", name="parameters")
def fixture_parameters() -> _ParametersForTest:
    """Parameters for testing."""
    return _get_parameters()


def test_parameters(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_parameters(params=parameters.params)
    ndarrays_regression.check(results)


def test_make_cf(
    ndarrays_regression,
    parameters,
):
    """Run pytest-regressions."""
    results = _check_make_cf(parameters=parameters)
    ndarrays_regression.check(results)


def test_make_generator(
    ndarrays_regression,
    parameters,
):
    """Run pytest-regressions."""
    results = _check_make_generator(parameters=parameters)
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_report(
    request,
    parameters,
) -> None:
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_prb" / "output"
    report_dir = root_dir / "reports/test_prb"
    report = _make_report(output_dir=output_dir, parameters=parameters)
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )
