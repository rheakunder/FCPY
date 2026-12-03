"""Testing the generators of Brownian motion and its bridges."""

import dataclasses
import pathlib
from collections import abc

import numpy as np
import pytest

from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import data_functions as df
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as cut
from fcpy.cfl.testing import process_generator as tpg
from tests import info
from tests import utils as ut

_FACTORIES: dict[str, abc.Callable[..., bg.Factory]] = {
    "cumsum": bg.make_factory_cumsum,
    "bridges": bg.make_factory_bridges,
    "qmc": bg.make_factory_bridges_qmc,
}

parametrize_factories = pytest.mark.parametrize(
    argnames="factory_name",
    argvalues=list(_FACTORIES.keys()),
)


@dataclasses.dataclass
class _ParametersForTest:
    params: bg.Parameters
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
    initial_value = 0.5
    average_variance_function = df.make_average_variance_function(
        initial_time=initial_time,
        rate=mean_reversion,
        volatility=volatility,
    )
    params = bg.Parameters(
        initial_time=initial_time,
        initial_value=initial_value,
        average_variance_function=average_variance_function,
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
    params: bg.Parameters, mean_reversion: float, volatility: float
) -> ut.Results:
    """Print parameters of Brownian motion."""
    return {
        "initial time": params.initial_time,
        "initial value": params.initial_value,
        "mean reversion rate": mean_reversion,
        "volatility": volatility,
    }


def _check_make_cf(
    params: bg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> ut.Results:
    """Compute test results."""
    exact_cf = bg.make_cf(params=params)(times, powers)
    out: ut.Results = {
        "times": times,
        "powers": powers,
        "cf (real,imag)": np.array([exact_cf.real, exact_cf.imag]),
    }
    return out


def _eval_generator_cf(
    generator: pg.Generator,
    params: bg.Parameters,
    times: cut.Array,
    powers: cut.Array,
    npaths: int,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    cf = bg.make_cf(params=params)
    return ut.eval_generator_cf(
        generator=generator, cf=cf, npaths=npaths, times=times, powers=powers
    )


def _check_make_factory(
    params: bg.Parameters,
    times: cut.Array,
    powers: cut.Array,
    factory: abc.Callable[..., bg.Factory],
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    generator = factory(npaths=npaths, seed=seed)(params)
    return _eval_generator_cf(
        generator=generator,
        params=params,
        times=times,
        powers=powers,
        npaths=npaths,
    )


def _check_make_bridges_factory(
    params: bg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    brownian_generator = bg.make_factory_cumsum(npaths=npaths, seed=seed)(
        params
    )
    bridge_times = np.array([params.initial_time + 0.1]) + np.linspace(
        0.0,
        np.sqrt(2),
        5,
    )
    bridge_factory = bg.make_bridges_factory(npaths=1, seed=seed)
    generator = tpg.make_generator_from_bridges(
        generator=brownian_generator,
        bridge_factory=lambda bridge_table: bridge_factory(
            params, bridge_table
        ),
        bridge_times=bridge_times,
    )
    return _eval_generator_cf(
        generator=generator,
        params=params,
        times=times,
        powers=powers,
        npaths=npaths,
    )


def _make_report(
    output_dir: pathlib.Path,
    parameters: _ParametersForTest,
    factory_name: str,
) -> ut.Report:
    """Collect reports from the module."""
    params, mean_reversion, volatility, times, powers = (
        parameters.params,
        parameters.mean_reversion,
        parameters.volatility,
        parameters.times,
        parameters.powers,
    )
    module_name = "test_brownian_generator"
    model_name = "_" + factory_name + "_"
    shared_results = [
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
            (_check_make_cf(params=params, times=times, powers=powers), None),
            "make_cf",
            3,
        ),
        (
            _check_make_bridges_factory(
                params=params, times=times, powers=powers
            ),
            "make_bridges_factory",
            3,
        ),
    ]
    factory_results = [
        (
            _check_make_factory(
                params=params,
                times=times,
                powers=powers,
                factory=_FACTORIES[factory_name],
            ),
            "make_factory",
            3,
        ),
    ]
    shared_report = ut.make_module_report(
        module_results=shared_results,
        output_dir=output_dir,
        module_name=module_name,
        atol=1e-5,
        rtol=1e-5,
    )
    factory_report = ut.make_module_report(
        module_results=factory_results,
        output_dir=output_dir,
        module_name=module_name,
        atol=1e-5,
        rtol=1e-5,
        model_name=model_name,
    )
    return ut.combine_reports(
        name=module_name + model_name, reports=[shared_report, factory_report]
    )


def make_report_cumsum(output_dir: pathlib.Path) -> ut.Report:
    """Collect module report for cumsum factory."""
    params = _get_parameters()
    return _make_report(
        output_dir=output_dir, parameters=params, factory_name="cumsum"
    )


def make_report_bridges(output_dir: pathlib.Path) -> ut.Report:
    """Collect module report for bridge fillings factory."""
    params = _get_parameters()
    return _make_report(
        output_dir=output_dir, parameters=params, factory_name="bridges"
    )


def make_report_qmc(output_dir: pathlib.Path) -> ut.Report:
    """Collect module report for QMC factory."""
    params = _get_parameters()
    return _make_report(
        output_dir=output_dir, parameters=params, factory_name="qmc"
    )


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


def test_make_cf(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_cf(
        params=parameters.params,
        times=parameters.times,
        powers=parameters.powers,
    )
    ndarrays_regression.check(results)


@parametrize_factories
def test_make_factory(ndarrays_regression, parameters, factory_name):
    """Run pytest-regressions."""
    results = _check_make_factory(
        params=parameters.params,
        times=parameters.times,
        powers=parameters.powers,
        factory=_FACTORIES[factory_name],
    )
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_make_bridges_factory(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_bridges_factory(
        params=parameters.params,
        times=parameters.times,
        powers=parameters.powers,
    )
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_factories
def test_report(request, parameters, factory_name):
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_cfl" / "output"
    report_dir = root_dir / "reports/test_cfl"
    report = _make_report(
        output_dir=output_dir,
        parameters=parameters,
        factory_name=factory_name,
    )
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )
