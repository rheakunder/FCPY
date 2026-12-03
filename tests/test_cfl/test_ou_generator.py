"""Testing the generators of Ornstein-Uhlenbeck process."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import multi_brownian_generator as mbg
from fcpy.cfl import ou_generator as ou
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as cut
from fcpy.cfl.testing import process_generator as tpg
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    params: ou.Parameters
    """Parameters of generator."""

    times: cut.Array
    """Times for CF."""

    powers: cut.Array
    """Powers for CF."""

    full_powers: cut.Array
    """Powers for full CF of shape `(ntimes, 3)`."""


def _get_parameters() -> _ParametersForTest:
    """Make parameters of OU process."""
    initial_time = 1.5
    initial_value = 0.5
    rate = 0.05
    level = 0.55
    volatility = 0.2
    params = ou.Parameters(
        initial_time=initial_time,
        initial_value=initial_value,
        rate=rate,
        level=level,
        volatility=volatility,
    )
    times = np.array([initial_time]) + np.linspace(0.0, 1.0, 10)
    powers = np.linspace(0.1, 2.0, 10)
    full_powers = np.column_stack(
        [
            np.linspace(0.1, 2.0, 10),
            np.linspace(0.05, 1.0, 10),
            np.linspace(-0.5, 0.5, 10),
        ]
    )
    return _ParametersForTest(
        params=params,
        times=times,
        powers=powers,
        full_powers=full_powers,
    )


def _check_parameters(
    params: ou.Parameters,
) -> ut.Results:
    """Print parameters of OU process."""
    return {
        "initial time": params.initial_time,
        "initial value": params.initial_value,
        "mean reversion rate": params.rate,
        "mean reversion level": params.level,
        "volatility": params.volatility,
    }


def _check_make_cf(
    parameters: _ParametersForTest,
) -> ut.Results:
    """Compute test results."""
    exact_cf = ou.make_cf(params=parameters.params)(
        parameters.times, parameters.powers
    )
    out: ut.Results = {
        "times": parameters.times,
        "powers": parameters.powers,
        "cf (real,imag)": np.array([exact_cf.real, exact_cf.imag]),
    }
    return out


def _eval_generator_cf(
    generator: pg.Generator,
    parameters: _ParametersForTest,
    npaths: int,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    cf = ou.make_cf(params=parameters.params)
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
    brownian_factory = bg.make_factory_cumsum(npaths=npaths, seed=seed)
    generator = ou.make_generator(
        params=parameters.params, brownian_factory=brownian_factory
    )
    return _eval_generator_cf(
        generator=generator,
        parameters=parameters,
        npaths=npaths,
    )


def _check_make_full_cf(
    parameters: _ParametersForTest,
) -> ut.Results:
    """Compute test results."""
    exact_cf = ou.make_full_cf(params=parameters.params)(
        parameters.times, parameters.full_powers
    )
    return {
        "times": parameters.times,
        "full_powers": parameters.full_powers,
        "cf (real,imag)": np.array([exact_cf.real, exact_cf.imag]),
    }


def _check_make_full_generator(
    parameters: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    multi_brownian_factory = mbg.make_factory_eigen(npaths=npaths, seed=seed)
    generator = ou.make_full_generator(
        params=parameters.params,
        multi_brownian_factory=multi_brownian_factory,
    )
    cf = ou.make_full_cf(params=parameters.params)
    return ut.eval_generator_cf(
        generator=generator,
        cf=cf,
        npaths=npaths,
        times=parameters.times,
        powers=parameters.full_powers,
    )


def _check_make_bridges_generator(
    parameters: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    brownian_bridges_factory = bg.make_bridges_factory(npaths=1, seed=seed)
    brownian_factory = bg.make_factory_cumsum(npaths=npaths, seed=seed)
    ou_generator = ou.make_generator(
        params=parameters.params, brownian_factory=brownian_factory
    )
    bridge_times = np.array(
        [parameters.params.initial_time + 0.1]
    ) + np.linspace(
        0.0,
        np.sqrt(2),
        5,
    )
    generator = tpg.make_generator_from_bridges(
        generator=ou_generator,
        bridge_factory=lambda bridge_table: ou.make_bridges_generator(
            params=parameters.params,
            bridges=bridge_table,
            brownian_bridges_factory=brownian_bridges_factory,
        ),
        bridge_times=bridge_times,
    )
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
            (
                _check_parameters(params=parameters.params),
                None,
            ),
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
        (
            _check_make_bridges_generator(parameters=parameters),
            "make_bridges_generator",
            4,
        ),
        (
            (_check_make_full_cf(parameters=parameters), None),
            "make_full_cf",
            3,
        ),
        (
            _check_make_full_generator(parameters=parameters),
            "make_full_generator",
            4,
        ),
    ]
    module_name = "test_ou_generator"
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


def test_make_cf(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_cf(parameters=parameters)
    ndarrays_regression.check(results)


def test_make_generator(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_generator(parameters=parameters)
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_make_bridges_generator(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_bridges_generator(parameters=parameters)
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_make_full_cf(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_full_cf(parameters=parameters)
    ndarrays_regression.check(results)


def test_make_full_generator(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_full_generator(parameters=parameters)
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_report(request, parameters) -> None:
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_cfl" / "output"
    report_dir = root_dir / "reports/test_cfl"
    report = _make_report(output_dir=output_dir, parameters=parameters)
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )
