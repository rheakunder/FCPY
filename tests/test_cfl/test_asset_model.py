"""Tests for asset models."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import asset_model as am
from fcpy.cfl import utils as cut
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    initial_time: float
    """Initial time."""

    spot: cut.Array
    """Initial spot prices."""

    interest_rate: float
    """Constant interest rate."""

    carry_rate: float
    """Constant carry rate."""

    event_times: cut.Array
    """Event times for generated model."""

    output_title: str
    """Result table title."""

    atol: float
    """Absolute tolerance for report checks."""

    rtol: float
    """Relative tolerance for report checks."""


def _get_parameters() -> _ParametersForTest:
    """Make parameters for testing."""
    initial_time = 0.25
    spot_mean = 100
    spot = spot_mean * np.linspace(0.9, 1.1, 9)
    interest_rate = 0.07
    carry_rate = 0.02
    maturity = initial_time + 5.0
    event_times = np.linspace(initial_time, maturity, 9)
    output_title = "spot prices at event times"
    atol = 1e-5
    rtol = 1e-6
    return _ParametersForTest(
        initial_time=initial_time,
        spot=spot,
        interest_rate=interest_rate,
        carry_rate=carry_rate,
        event_times=event_times,
        output_title=output_title,
        atol=atol,
        rtol=rtol,
    )


def _check_determ_parameters(parameters: _ParametersForTest) -> ut.Results:
    """Get parameters of deterministic asset model."""
    return {
        "initial time": parameters.initial_time,
        "spot prices": parameters.spot,
        "carry rate": parameters.carry_rate,
        "interest rate": parameters.interest_rate,
    }


def _make_discount_curve(
    parameters: _ParametersForTest,
) -> cut.FloatArrayFunction:
    """Make discount curve for testing."""
    return lambda time: np.add.outer(
        np.exp(
            -parameters.interest_rate
            * (np.asarray(time) - parameters.initial_time)
        ),
        0.0 * parameters.spot,
    )


def _make_forward_curve(
    parameters: _ParametersForTest,
) -> cut.FloatArrayFunction:
    """Make forward curve for testing."""
    return lambda time: np.multiply.outer(
        np.exp(
            parameters.carry_rate * (np.asarray(time) - parameters.initial_time)
        ),
        parameters.spot,
    )


def _make_model_determ(parameters: _ParametersForTest) -> am.Model:
    """Make deterministic asset model."""
    model_params = am.Parameters(
        initial_time=parameters.initial_time,
        discount_curve=_make_discount_curve(parameters=parameters),
        forward_curve=_make_forward_curve(parameters=parameters),
    )
    generator = am.make_determ_generator(params=model_params)
    return next(generator.generate(event_times=parameters.event_times))


def _check_make_determ_generator(
    parameters: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Make test results for deterministic generator."""
    model = _make_model_determ(parameters=parameters)
    indices = np.arange(parameters.event_times.size)
    spots = model.get_spot(indices_event_times=indices)
    results: ut.Results = {
        "event times": parameters.event_times,
        parameters.output_title: spots,
    }
    tolerances: ut.Tolerances = (
        {
            parameters.output_title: {
                "atol": parameters.atol,
                "rtol": parameters.rtol,
            }
        }
        if spots is not None
        else None
    )
    return (results, tolerances)


def _make_report(
    output_dir: pathlib.Path, parameters: _ParametersForTest
) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            (_check_determ_parameters(parameters=parameters), None),
            "determ_parameters",
            0,
        ),
        (
            _check_make_determ_generator(parameters=parameters),
            "make_determ_generator",
            3,
        ),
    ]
    module_name = "test_asset_model"
    return ut.make_module_report(
        module_results=module_results,
        output_dir=output_dir,
        module_name=module_name,
        atol=parameters.atol,
        rtol=parameters.rtol,
    )


def make_report(output_dir: pathlib.Path) -> ut.Report:
    """Collect module report for project report."""
    parameters = _get_parameters()
    return _make_report(output_dir=output_dir, parameters=parameters)


@pytest.fixture(scope="module", name="parameters")
def fixture_parameters() -> _ParametersForTest:
    """Parameters for testing."""
    return _get_parameters()


def test_determ_parameters(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_determ_parameters(parameters=parameters)
    ndarrays_regression.check(results)


def test_make_determ_generator(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_determ_generator(parameters=parameters)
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
