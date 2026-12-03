"""Tests for Bachelier-like models."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import asset_model as am
from fcpy.cfl import brownian_drift_generator as bdg
from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import data_functions as df
from fcpy.cfl import utils as cut
from fcpy.prb import bachelier_model as bm
from tests import info
from tests import utils as ut
from pathlib import Path


@dataclasses.dataclass
class _ParametersForTest:
    initial_time: float
    """Initial time."""

    spot: cut.Array
    """Initial spot prices for each scenario."""

    interest_rate: float
    """Constant interest rate."""

    carry_rate: float
    """Constant carry rate."""

    mean_reversion: float
    """Mean reversion coefficient."""

    volatility: float
    """Volatility coefficient."""

    alpha: float
    """Market price of risk."""

    drift: float
    """Drift coefficient used in non-RN cases."""

    seed: int
    """Random seed."""

    event_times: cut.Array
    """Event times for generated model."""

    output_title: str
    """Result table title."""

    model_name: str
    """Model flavor identifier."""

    atol: float
    """Absolute tolerance for report checks."""

    rtol: float
    """Relative tolerance for report checks."""


def _get_parameters(model_name: str) -> _ParametersForTest:
    """Make parameters for testing."""
    initial_time = 0.25
    spot_mean = 100
    spot = spot_mean * np.linspace(0.9, 1.1, 9)
    interest_rate = 0.07
    carry_rate = 0.02
    mean_reversion = 0.05
    volatility = 0.1
    alpha = 0.1
    drift = alpha * volatility
    seed = 2026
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
        mean_reversion=mean_reversion,
        volatility=volatility,
        alpha=alpha,
        drift=drift,
        seed=seed,
        event_times=event_times,
        output_title=output_title,
        model_name=model_name,
        atol=atol,
        rtol=rtol,
    )


def _check_parameters(parameters: _ParametersForTest) -> ut.Results:
    """Get model parameters for the selected model flavor."""
    results: ut.Results = {
        "initial time": parameters.initial_time,
        "spot prices": parameters.spot,
        "carry rate": parameters.carry_rate,
        "interest rate": parameters.interest_rate,
        "mean reversion": parameters.mean_reversion,
        "volatility": parameters.volatility,
        "seed": parameters.seed,
    }
    if parameters.model_name in ("determ_mpr", "generator"):
        results["market price of risk"] = parameters.alpha
    return results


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


def _make_model_parameters(parameters: _ParametersForTest) -> bm.Parameters:
    """Get parameters of Bachelier model."""
    return bm.Parameters(
        initial_time=parameters.initial_time,
        discount_curve=_make_discount_curve(parameters=parameters),
        forward_curve=_make_forward_curve(parameters=parameters),
        mean_reversion=parameters.mean_reversion,
        average_variance_curve=df.make_average_variance_function(
            initial_time=parameters.initial_time,
            rate=parameters.mean_reversion,
            volatility=parameters.volatility,
        ),
    )


def _make_average_drift_curve(
    parameters: _ParametersForTest,
) -> cut.FloatArrayFunction:
    """Average drift curve for the model."""
    return df.make_average_drift_function(
        initial_time=parameters.initial_time,
        rate=parameters.mean_reversion,
        drift=parameters.drift,
    )


def _make_model_determ_mpr(parameters: _ParametersForTest) -> am.Model:
    """Make Bachelier model with deterministic mpr."""
    npaths = 1
    generator = bm.make_generator_determ_mpr(
        params=_make_model_parameters(parameters=parameters),
        average_drift_curve=_make_average_drift_curve(parameters=parameters),
        brownian_factory=bg.make_factory_cumsum(
            npaths=npaths, seed=parameters.seed
        ),
    )
    if generator is None:
        return None
    return next(generator.generate(event_times=parameters.event_times))


def _make_model_generator(parameters: _ParametersForTest) -> am.Model:
    """Make Bachelier model with generated market price of risk."""
    npaths = 1
    model_params = _make_model_parameters(parameters=parameters)
    state_params = bdg.Parameters(
        initial_time=parameters.initial_time,
        initial_value=0.0,
        average_variance_function=model_params.average_variance_curve,
        average_drift_function=_make_average_drift_curve(parameters=parameters),
    )
    state_generator = bdg.make_generator(
        params=state_params,
        brownian_factory=bg.make_factory_cumsum(
            npaths=npaths, seed=parameters.seed
        ),
    )
    generator = bm.make_generator(
        params=model_params, state_generator=state_generator
    )
    if generator is None:
        return None
    return next(generator.generate(event_times=parameters.event_times))


def _make_model_rn(parameters: _ParametersForTest) -> am.Model:
    """Make Bachelier model under forward measure."""
    npaths = 1
    generator = bm.make_generator_risk_neutral(
        params=_make_model_parameters(parameters=parameters),
        brownian_factory=bg.make_factory_cumsum(
            npaths=npaths, seed=parameters.seed
        ),
    )
    if generator is None:
        return None
    return next(generator.generate(event_times=parameters.event_times))


def _make_model(parameters: _ParametersForTest) -> am.Model:
    """Build model for selected flavor."""
    match parameters.model_name:
        case "determ_mpr":
            return _make_model_determ_mpr(parameters=parameters)
        case "generator":
            return _make_model_generator(parameters=parameters)
        case "rn":
            return _make_model_rn(parameters=parameters)
        case _:
            raise ValueError(f"Unknown model name: {parameters.model_name}")


def _check_make_generator(
    parameters: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Make test results for generators."""
    model = _make_model(parameters=parameters)
    if model is None:
        return (ut.result_is_none(), None)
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
    output_dir: pathlib.Path,
    parameters: _ParametersForTest,
) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            (_check_parameters(parameters=parameters), None),
            "parameters",
            0,
        ),
        (
            _check_make_generator(parameters=parameters),
            "make_generator",
            3,
        ),
    ]
    module_name = "test_bachelier_model"
    model_name = "_" + parameters.model_name + "_"
    return ut.make_module_report(
        module_results=module_results,
        output_dir=output_dir,
        module_name=module_name,
        atol=parameters.atol,
        rtol=parameters.rtol,
        model_name=model_name,
    )


def make_report_determ(output_dir: pathlib.Path) -> ut.Report:
    """Collect report for deterministic model."""
    return _make_report(
        output_dir=output_dir,
        parameters=_get_parameters(model_name="determ_mpr"),
    )


def make_report_generator(output_dir: pathlib.Path) -> ut.Report:
    """Collect report for direct generator model."""
    return _make_report(
        output_dir=output_dir,
        parameters=_get_parameters(model_name="generator"),
    )


def make_report_rn(output_dir: pathlib.Path) -> ut.Report:
    """Collect report for risk-neutral model."""
    return _make_report(
        output_dir=output_dir,
        parameters=_get_parameters(model_name="rn"),
    )


@pytest.fixture(
    scope="module",
    params=["determ_mpr", "generator", "rn"],
    name="parameters",
)
def fixture_parameters(request) -> _ParametersForTest:
    """Parameters for testing."""
    return _get_parameters(model_name=request.param)


def test_parameters(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_parameters(parameters=parameters)
    ndarrays_regression.check(results)


def test_make_generator(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results_dict, tolerances = _check_make_generator(parameters=parameters)
    ndarrays_regression.check(results_dict, tolerances=tolerances)

def test_report(request, parameters):
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_prb" / "output"
    report_dir = root_dir / "reports/test_prb"
    report = _make_report(output_dir=output_dir, parameters=parameters)
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )
