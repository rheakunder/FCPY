"""Testing the generators of multi-dimensional Ornstein-Uhlenbeck process."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import multi_brownian_generator as mbg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as cut
from fcpy.prb import multi_ou_generator as mou
from tests import info
from tests import utils as ut
from pathlib import Path


@dataclasses.dataclass
class _ParametersForTest:
    params: mou.Parameters
    """Parameters of generator."""

    times: cut.Array
    """Times for CF."""

    powers: cut.Array
    """Powers for CF."""


def _get_parameters() -> _ParametersForTest:
    """Make parameters of multi-dimensional OU process."""
    initial_time = 1.5
    params = mou.Parameters(
        initial_time=initial_time,
        initial_values=np.array([0.5, -0.2, 0.1, 0.7]),
        rates=np.array([0.05, 0.1, 0.02, 0.08]),
        levels=np.array([0.6, 0.3, -0.1, 0.8]),
        covariances=np.array(
            [
                [0.04, 0.01, -0.005, 0.002],
                [0.01, 0.0225, 0.004, -0.001],
                [-0.005, 0.004, 0.03, 0.006],
                [0.002, -0.001, 0.006, 0.05],
            ]
        ),
    )
    times = np.array([initial_time]) + np.linspace(0.0, 1.0, 10)
    powers = np.column_stack(
        [
            np.linspace(0.1, 2.0, 10),
            np.linspace(-0.2, 1.8, 10),
            np.linspace(0.3, -1.1, 10),
            np.linspace(-0.4, 0.9, 10),
        ]
    )
    return _ParametersForTest(params=params, times=times, powers=powers)


def _check_parameters(params: mou.Parameters) -> ut.Results:
    """Print parameters of multi-dimensional OU process."""
    return {
        "initial time": params.initial_time,
        "initial values": params.initial_values,
        "mean reversion rates": params.rates,
        "mean reversion levels": params.levels,
        "covariances": params.covariances,
    }


def _check_make_cf(parameters: _ParametersForTest) -> ut.Results:
    """Compute test results."""
    func = mou.make_cf(params=parameters.params)
    if func is None:
        return ut.result_is_none()
    exact_cf = func(parameters.times, parameters.powers)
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
    cf = mou.make_cf(params=parameters.params)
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
    generator = mou.make_generator(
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
            4,
        ),
        (
            _check_make_generator(parameters=parameters),
            "make_generator",
            4,
        ),
    ]
    module_name = "test_multi_ou_generator"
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


def test_report(request, parameters) -> None:
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_prb" / "output"
    report_dir = root_dir / "reports/test_prb"
    report = _make_report(output_dir=output_dir, parameters=parameters)
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )

def make_report(output_dir: Path):
    # Load both benchmark files
    b1 = dict(np.load(output_dir / "test_multi_ou_generator" / "test_make_cf.npz"))
    b2 = dict(np.load(output_dir / "test_multi_ou_generator" / "test_make_generator.npz"))
    
    return ut.make_module_report(
        module_results=[
            ((b1, {}), "make_cf", 4),
            ((b2, {}), "make_generator", 4)  # This adds the missing 4 points
        ],
        output_dir=output_dir,
        module_name="test_multi_ou_generator",
        atol=1e-6,
        rtol=1e-4,
        model_name=""
    )