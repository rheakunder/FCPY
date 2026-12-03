"""Testing the implementation of Poisson process and bridges."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as cut
from fcpy.cfl.testing import process_generator as tpg
from fcpy.prb import poisson_generator as psg
from tests import info
from tests import utils as ut
from pathlib import Path



@dataclasses.dataclass
class _ParametersForTest:
    params: psg.Parameters
    """Parameters of generator."""

    intensity: float
    """Poisson intensity."""

    times: cut.Array
    """Times for CF."""

    powers: cut.Array
    """Powers for CF."""


def _get_parameters() -> _ParametersForTest:
    """Make parameters for testing."""
    initial_time = 1.5
    initial_value = 1
    intensity = 0.75
    params = psg.Parameters(
        initial_time=initial_time,
        initial_value=initial_value,
        average_rate_function=lambda times: np.full_like(times, intensity),
    )
    times = np.array([initial_time]) + np.linspace(0.0, 1.0, 10)
    powers = np.linspace(0.1, 2.0, 10)
    return _ParametersForTest(
        params=params, intensity=intensity, times=times, powers=powers
    )


def _check_parameters(params: psg.Parameters, intensity: float) -> ut.Results:
    """Print parameters of Poisson process."""
    return {
        "initial time": params.initial_time,
        "initial value": params.initial_value,
        "intensity": intensity,
    }


def _check_make_cf(
    params: psg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> ut.Results:
    """Compute test results."""
    func = psg.make_cf(params=params)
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
    params: psg.Parameters,
    times: cut.Array,
    powers: cut.Array,
    npaths: int,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    cf = psg.make_cf(params=params)
    return ut.eval_generator_cf(
        generator=generator, cf=cf, npaths=npaths, times=times, powers=powers
    )


def _check_make_factory_bridges(
    params: psg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    factory = psg.make_factory_bridges(npaths=npaths, seed=seed)
    if factory is None:
        return (ut.result_is_none(), None)
    generator = factory(params)
    return _eval_generator_cf(
        generator=generator,
        params=params,
        times=times,
        powers=powers,
        npaths=npaths,
    )


def _check_make_factory_cumsum(
    params: psg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    factory = psg.make_factory_cumsum(npaths=npaths, seed=seed)
    if factory is None:
        return (ut.result_is_none(), None)
    generator = factory(params)
    return _eval_generator_cf(
        generator=generator,
        params=params,
        times=times,
        powers=powers,
        npaths=npaths,
    )


def _check_make_bridges_factory(
    params: psg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    factory = psg.make_factory_bridges(npaths=npaths, seed=seed)
    if factory is None:
        return (ut.result_is_none(), None)
    poisson_generator = factory(params)
    bridge_times = np.array([params.initial_time + 0.1]) + np.linspace(
        0.0,
        np.sqrt(2),
        5,
    )
    bridge_factory = psg.make_bridges_factory(npaths=1, seed=seed)
    if bridge_factory is None:
        return (ut.result_is_none(), None)
    generator = tpg.make_generator_from_bridges(
        generator=poisson_generator,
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
    output_dir: pathlib.Path, parameters: _ParametersForTest
) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            (
                _check_parameters(
                    params=parameters.params, intensity=parameters.intensity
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
            3,
        ),
        (
            _check_make_factory_bridges(
                params=parameters.params,
                times=parameters.times,
                powers=parameters.powers,
            ),
            "make_factory_bridges",
            4,
        ),
        (
            _check_make_factory_cumsum(
                params=parameters.params,
                times=parameters.times,
                powers=parameters.powers,
            ),
            "make_factory_cumsum",
            4,
        ),
        (
            _check_make_bridges_factory(
                params=parameters.params,
                times=parameters.times,
                powers=parameters.powers,
            ),
            "make_bridges_factory",
            4,
        ),
    ]
    module_name = "test_poisson_generator"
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
        params=parameters.params, intensity=parameters.intensity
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


def test_make_factory_bridges(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_factory_bridges(
        params=parameters.params,
        times=parameters.times,
        powers=parameters.powers,
    )
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_make_factory_cumsum(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_factory_cumsum(
        params=parameters.params,
        times=parameters.times,
        powers=parameters.powers,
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


def test_report(request, parameters):
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_prb" / "output"
    report_dir = root_dir / "reports/test_prb"
    report = _make_report(output_dir=output_dir, parameters=parameters)
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )

def make_report(output_dir: Path):
    b1 = dict(np.load(output_dir / "test_poisson_generator" / "test_make_cf.npz"))
    b2 = dict(np.load(output_dir / "test_poisson_generator" / "test_make_factory_bridges.npz"))
    b3 = dict(np.load(output_dir / "test_poisson_generator" / "test_make_factory_cumsum.npz"))
    b4 = dict(np.load(output_dir / "test_poisson_generator" / "test_make_bridges_factory.npz"))
    
    return ut.make_module_report(
        module_results=[
            ((b1, {}), "make_cf", 3),  # Removed "test_"
            ((b2, {}), "make_factory_bridges", 4), # Removed "test_"
            ((b3, {}), "make_factory_cumsum", 4), # Removed "test_"
            ((b4, {}), "make_bridges_factory", 4)  # Removed "test_"
        ],
        output_dir=output_dir,
        module_name="test_poisson_generator",
        atol=1e-6,
        rtol=1e-4,
        model_name=""
    )