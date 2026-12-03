"""Tests for interest rate portfolios."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import data_functions as df
from fcpy.cfl import hull_white_model as hwm
from fcpy.cfl import interest_rate_model as irm
from fcpy.cfl import interest_rate_portfolio as irp
from fcpy.cfl import utils as cut
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    """Parameters passed to testing function."""

    model: irm.Model
    """A path of interest rate model."""

    model_parameters: ut.Results
    """Model parameters to print."""

    model_name: str
    """Model flavor identifier."""

    atol: float = 1e-5
    """Absolute tolerance for report checks."""

    rtol: float = 1e-6
    """Relative tolerance for report checks."""


def _make_discount_curve(
    initial_time: float, interest_rate: float
) -> cut.FloatArrayFunction:
    """Make discount curve for testing."""
    return lambda time: np.exp(-(time - initial_time) * interest_rate)


def _make_model_determ(
    interest_rate: float, event_times: cut.Array
) -> irm.Model:
    """Make deterministic model."""
    params = irm.Parameters(
        initial_time=event_times[0],
        discount_curve=_make_discount_curve(
            initial_time=event_times[0], interest_rate=interest_rate
        ),
    )
    generator = irm.make_determ_generator(params=params)
    model = next(generator.generate(event_times=event_times))
    return model


def _make_model_hull_white(
    interest_rate: float,
    mean_reversion: float,
    volatility: float,
    drift: float,
    seed: int | None,
    event_times: cut.Array,
) -> irm.Model:
    """Make Hull-White model with deterministic mpr."""
    npaths = 1
    initial_time = event_times[0]
    params = hwm.Parameters(
        initial_time=initial_time,
        discount_curve=_make_discount_curve(
            initial_time=initial_time, interest_rate=interest_rate
        ),
        mean_reversion=mean_reversion,
        average_variance_curve=df.make_average_variance_function(
            initial_time=initial_time,
            rate=mean_reversion,
            volatility=volatility,
        ),
    )
    average_drift_curve = df.make_average_drift_function(
        initial_time=initial_time,
        rate=mean_reversion,
        drift=drift,
    )
    generator = hwm.make_generator_determ_mpr(
        params=params,
        model_maturity=event_times[-1],
        average_drift_curve=average_drift_curve,
        brownian_factory=bg.make_factory_cumsum(npaths=npaths, seed=seed),
    )
    model = next(generator.generate(event_times=event_times))
    return model


def _get_params_determ() -> _ParametersForTest:
    """Get testing parameters."""
    initial_time = 0.25
    interest_rate = 0.05
    maturity = initial_time + 5.0
    event_times = np.linspace(initial_time, maturity, 6)
    return _ParametersForTest(
        model=_make_model_determ(
            interest_rate=interest_rate, event_times=event_times
        ),
        model_parameters={
            "initial time": initial_time,
            "interest rates": interest_rate,
        },
        model_name="determ",
    )


def _get_params_hull_white() -> _ParametersForTest:
    """Get testing parameters."""
    initial_time = 0.25
    interest_rate = 0.05
    maturity = initial_time + 5.0
    mean_reversion = 0.05
    volatility = 0.02
    maturity = initial_time + 5.0
    market_price_risk = 0.1  # market price of risk
    drift = market_price_risk * volatility
    seed = 2026
    event_times = np.linspace(initial_time, maturity, 6)
    return _ParametersForTest(
        model=_make_model_hull_white(
            interest_rate=interest_rate,
            mean_reversion=mean_reversion,
            volatility=volatility,
            drift=drift,
            seed=seed,
            event_times=event_times,
        ),
        model_parameters={
            "initial time": initial_time,
            "interest rate": interest_rate,
            "mean reversion": mean_reversion,
            "volatility": volatility,
            "market price of risk": market_price_risk,
            "seed": seed,
        },
        model_name="hull_white",
    )


def _get_parameters(name: str) -> _ParametersForTest:
    """Get testing parameters."""
    match name:
        case "determ":
            return _get_params_determ()
        case "hull_white":
            return _get_params_hull_white()
        case _:
            raise ValueError(f"Unknown model name: {name}")


def _show_portfolio_key(show_portfolio: bool) -> str:
    """Make title for the table of results for strategies."""
    return (
        "Portfolio values if `show_portfolio = True`"
        if show_portfolio
        else "Portfolio values if `show_portfolio = False`"
    )


def _check_portfolio_eval_bonds(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Make test results for `Portfolio.eval_bonds`."""
    model = params.model
    idx_event_time = int(model.event_times.size / 2)
    event_time = model.event_times[idx_event_time]
    maturities = event_time + 0.25 * np.arange(6)
    amounts = 100.0 * np.sin(100000 * maturities)
    bonds = np.column_stack((maturities, amounts))
    portfolio = irp.Portfolio(bonds=bonds)
    value = portfolio.eval_bonds(idx_event_time=idx_event_time, model=model)
    results: ut.Results = {
        "event times": model.event_times,
        "index of event time": idx_event_time,
        "event time": event_time,
        "bonds": bonds,
        "value": value,
    }
    tolerances: ut.Tolerances = (
        {"value": {"atol": params.atol, "rtol": params.rtol}}
        if value is not None
        else None
    )
    return (results, tolerances)


def _check_eval_strategy1(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Make test results for `eval_strategy1`."""
    model = params.model
    initial_wealth = 100
    short_proportion = 0.5
    maturity = model.event_times[-1] + 0.1
    results: ut.Results = {
        "event times": model.event_times,
        "initial wealth": initial_wealth,
        "short proportion": short_proportion,
        "maturity": maturity,
    }
    strategy = irp.eval_strategy1(
        initial_wealth=initial_wealth,
        short_proportion=short_proportion,
        maturity=maturity,
        model=model,
        show_portfolio=False,
    )
    if strategy is None:
        return (results, None)

    assert isinstance(strategy, np.ndarray)
    results[_show_portfolio_key(False)] = strategy
    strategy = irp.eval_strategy1(
        initial_wealth=initial_wealth,
        short_proportion=short_proportion,
        maturity=maturity,
        model=model,
        show_portfolio=True,
    )
    results[_show_portfolio_key(True)] = strategy[0]

    portfolios: list[irp.Portfolio] = strategy[1]
    results["Portfolio composition"] = np.array(
        [portfolio.bonds for portfolio in portfolios]
    )

    results["Is self-financing?"] = irp.is_self_financing(
        strategy=portfolios,
        model=model,
        start=0,
    )
    tolerances: ut.Tolerances = (
        {
            _show_portfolio_key(False): {
                "atol": params.atol,
                "rtol": params.rtol,
            },
            _show_portfolio_key(True): {
                "atol": params.atol,
                "rtol": params.rtol,
            },
            "Portfolio composition": {
                "atol": params.atol,
                "rtol": params.rtol,
            },
        }
        if strategy[0] is not None
        else None
    )
    return (results, tolerances)


def _check_eval_strategy2(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Make test results for `eval_strategy2`."""
    model = params.model
    initial_wealth = 100
    maturities = model.event_times[-1] + 0.1 * np.arange(1, 5)
    props = np.array([0.1, 0.2, 0.3, 0.4])
    proportions = np.column_stack((maturities, props))
    results: ut.Results = {
        "event times": model.event_times,
        "initial wealth": initial_wealth,
        "maturities and proportions": proportions,
    }
    strategy = irp.eval_strategy2(
        initial_wealth=initial_wealth,
        proportions=proportions,
        model=model,
        show_portfolio=False,
    )
    if strategy is None:
        return (results, None)

    assert isinstance(strategy, np.ndarray)
    results[_show_portfolio_key(False)] = strategy

    strategy = irp.eval_strategy2(
        initial_wealth=initial_wealth,
        proportions=proportions,
        model=model,
        show_portfolio=True,
    )
    results[_show_portfolio_key(True)] = strategy[0]
    portfolios: list[irp.Portfolio] = strategy[1]
    results["Portfolio composition"] = np.array(
        [portfolio.bonds for portfolio in portfolios]
    )
    results["Is self-financing?"] = irp.is_self_financing(
        strategy=portfolios,
        model=model,
        start=0,
    )
    tolerances: ut.Tolerances = (
        {
            _show_portfolio_key(False): {
                "atol": params.atol,
                "rtol": params.rtol,
            },
            _show_portfolio_key(True): {
                "atol": params.atol,
                "rtol": params.rtol,
            },
            "Portfolio composition": {
                "atol": params.atol,
                "rtol": params.rtol,
            },
        }
        if strategy[0] is not None
        else None
    )
    return (results, tolerances)


def _check_eval_turnover(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Test of a turnover function."""
    model = params.model
    initial_wealth = 100.0
    float_account = irp.make_float_account(
        initial_wealth=initial_wealth, model=model
    )
    if float_account is None:
        return (ut.result_is_none(), None)
    strategy = float_account[1]
    is_self_financing = irp.is_self_financing(
        strategy=strategy, model=model, start=0
    )
    turnover = irp.eval_turnover(strategy=strategy, model=model, start=0)
    results: ut.Results = {
        "event times": model.event_times,
        "wealth evolution": float_account[0],
        "strategy": np.array([portfolio.bonds for portfolio in strategy]),
        "Is self-financing?": is_self_financing,
        "turnover": turnover,
    }
    tolerances: ut.Tolerances = (
        {"turnover": {"atol": params.atol, "rtol": params.rtol}}
        if turnover is not None
        else None
    )
    return (results, tolerances)


def _check_make_float_account(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Make test results for `make_float_account`."""
    model = params.model
    initial_wealth = 100.0
    float_account = irp.make_float_account(
        initial_wealth=initial_wealth, model=model
    )
    if float_account is None:
        return (ut.result_is_none(), None)
    values, strategy = float_account
    results: ut.Results = {
        "event times": model.event_times,
        "initial wealth": initial_wealth,
        "wealth evolution": values,
        "strategy": np.array([portfolio.bonds for portfolio in strategy]),
    }
    tolerances: ut.Tolerances = {
        "wealth evolution": {"atol": params.atol, "rtol": params.rtol},
    }
    return (results, tolerances)


def _check_is_self_financing(
    params: _ParametersForTest,
) -> ut.Results:
    """Make test results for `is_self_financing`."""
    model = params.model
    float_account = irp.make_float_account(initial_wealth=100.0, model=model)
    if float_account is None:
        return ut.result_is_none()
    _, strategy = float_account
    result = irp.is_self_financing(strategy=strategy, model=model, start=0)
    return {"is self-financing": result}


def _make_report(
    output_dir: pathlib.Path, params: _ParametersForTest
) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            (params.model_parameters, None),
            "parameters",
            0,
        ),
        (
            _check_portfolio_eval_bonds(params=params),
            "portfolio_eval_bonds",
            1,
        ),
        (
            _check_eval_strategy1(params=params),
            "eval_strategy1",
            2,
        ),
        (
            _check_eval_strategy2(params=params),
            "eval_strategy2",
            2,
        ),
        (
            _check_eval_turnover(params=params),
            "eval_turnover",
            2,
        ),
        (
            _check_make_float_account(params=params),
            "make_float_account",
            2,
        ),
        (
            (_check_is_self_financing(params=params), None),
            "is_self_financing",
            1,
        ),
    ]
    module_name = "test_interest_rate_portfolio"
    model_name = "_" + params.model_name + "_"
    return ut.make_module_report(
        module_results=module_results,
        output_dir=output_dir,
        module_name=module_name,
        atol=params.atol,
        rtol=params.rtol,
        model_name=model_name,
    )


def make_report_determ(output_dir: pathlib.Path) -> ut.Report:
    """Collect report for deterministic model."""
    return _make_report(output_dir=output_dir, params=_get_params_determ())


def make_report_hull_white(output_dir: pathlib.Path) -> ut.Report:
    """Collect report for Hull-White model."""
    return _make_report(output_dir=output_dir, params=_get_params_hull_white())


parametrize_models = pytest.mark.parametrize(
    argnames="model_name",
    argvalues=["determ", "hull_white"],
)


@parametrize_models
def test_parameters(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    ndarrays_regression.check(params.model_parameters)


@parametrize_models
def test_portfolio_eval_bonds(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_portfolio_eval_bonds(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_eval_strategy1(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_eval_strategy1(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_eval_strategy2(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_eval_strategy2(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_eval_turnover(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_eval_turnover(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_make_float_account(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_make_float_account(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_is_self_financing(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_is_self_financing(params=params)
    ndarrays_regression.check(results)


@parametrize_models
def test_report(request, model_name) -> None:
    """Make a report for the module."""
    params = _get_parameters(name=model_name)
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_cfl" / "output"
    report_dir = root_dir / "reports/test_cfl"
    report = _make_report(output_dir=output_dir, params=params)
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )
