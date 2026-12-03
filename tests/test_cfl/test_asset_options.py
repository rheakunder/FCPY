"""Testing of options on a single stock."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import asset_model as am
from fcpy.cfl import asset_options as ao
from fcpy.cfl import black_model as bm
from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import data_functions as df
from fcpy.cfl import stats
from fcpy.cfl import utils as cut
from fcpy.cfl.testing import asset_options as tao
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    """Parameters passed to testing function."""

    generator: am.Generator
    """Model generator used for pricing paths."""

    nstd: float
    """Number of standard deviations in tolerance."""

    atol: float
    """Absolute tolerance for regression checks."""

    rtol: float
    """Relative tolerance for regression checks."""

    model_parameters: ut.Results
    """Model parameter values shown in reports."""

    model_name: str
    """Model flavor identifier."""

    spot_mean: float
    """Mean spot level used to build grids/strikes."""

    spot: cut.Array
    """Spot grid used for option valuation."""

    result_title: str = "row 0 = spot, row 1 = price, row 2 = std of price"
    """Title for stacked pricing output arrays."""


def _make_discount_curve(
    initial_time: float, interest_rate: float, spot: cut.Array
) -> cut.FloatArrayFunction:
    """Make discount curve for testing."""
    return lambda time: np.add.outer(
        np.exp(-interest_rate * (np.asarray(time) - initial_time)), 0.0 * spot
    )


def _make_forward_curve(
    initial_time: float, carry_rate: float, spot: cut.Array
) -> cut.FloatArrayFunction:
    """Make forward curve for testing."""
    return lambda time: np.multiply.outer(
        np.exp(carry_rate * (np.asarray(time) - initial_time)), spot
    )


def _make_generator_determ(
    initial_time: float,
    carry_rate: float,
    interest_rate: float,
    spot: cut.Array,
) -> am.Generator:
    """Make generator of deterministic asset model."""
    params = am.Parameters(
        initial_time=initial_time,
        discount_curve=_make_discount_curve(
            initial_time=initial_time,
            interest_rate=interest_rate,
            spot=spot,
        ),
        forward_curve=_make_forward_curve(
            initial_time=initial_time,
            carry_rate=carry_rate,
            spot=spot,
        ),
    )
    return am.make_determ_generator(params=params)


def _make_generator_black(
    initial_time: float,
    carry_rate: float,
    interest_rate: float,
    spot: cut.Array,
    mean_reversion: float,
    volatility: float,
) -> am.Generator:
    """Make generator of the Black model under forward measure."""
    npaths = 10000
    seed = None
    params = bm.Parameters(
        initial_time=initial_time,
        discount_curve=_make_discount_curve(
            initial_time=initial_time,
            interest_rate=interest_rate,
            spot=spot,
        ),
        forward_curve=_make_forward_curve(
            initial_time=initial_time,
            carry_rate=carry_rate,
            spot=spot,
        ),
        mean_reversion=mean_reversion,
        average_variance_curve=df.make_average_variance_function(
            initial_time=initial_time,
            rate=mean_reversion,
            volatility=volatility,
        ),
    )
    return bm.make_generator_risk_neutral(
        params=params,
        brownian_factory=bg.make_factory_bridges_qmc(npaths=npaths, seed=seed),
    )


def _get_params_determ() -> _ParametersForTest:
    """Get testing parameters."""
    initial_time = 0.25
    spot_mean = 100
    spot = spot_mean * np.linspace(0.9, 1.1, 9)
    interest_rate = 0.07
    carry_rate = 0.02
    return _ParametersForTest(
        generator=_make_generator_determ(
            initial_time=initial_time,
            carry_rate=carry_rate,
            interest_rate=interest_rate,
            spot=spot,
        ),
        nstd=1e-5,
        atol=1e-6 * spot_mean,
        rtol=1e-4,
        model_parameters={
            "initial time": initial_time,
            "spot prices": spot,
            "carry rate": carry_rate,
            "interest rate": interest_rate,
        },
        model_name="determ",
        spot_mean=spot_mean,
        spot=spot,
    )


def _get_params_black() -> _ParametersForTest:
    """Get testing parameters."""
    initial_time = 0.25
    spot_mean = 100
    spot = spot_mean * np.linspace(0.9, 1.1, 9)
    interest_rate = 0.07
    carry_rate = 0.02
    mean_reversion = 0.05
    volatility = 0.1
    return _ParametersForTest(
        generator=_make_generator_black(
            initial_time=initial_time,
            carry_rate=carry_rate,
            interest_rate=interest_rate,
            spot=spot,
            mean_reversion=mean_reversion,
            volatility=volatility,
        ),
        nstd=3.0,
        atol=1e-4 * spot_mean,
        rtol=1e-4,
        model_parameters={
            "initial time": initial_time,
            "spot prices": spot,
            "carry rate": carry_rate,
            "interest rate": interest_rate,
            "mean reversion rate": mean_reversion,
            "volatility": volatility,
        },
        model_name="black",
        spot_mean=spot_mean,
        spot=spot,
    )


def _get_parameters(name: str) -> _ParametersForTest:
    """Get testing parameters."""
    match name:
        case "determ":
            return _get_params_determ()
        case "black":
            return _get_params_black()
        case _:
            raise ValueError(f"Unknown model name: {name}")


def _get_tolerances(
    result_title: str, err: cut.Array, nstd: float, atol: float, rtol: float
) -> ut.Tolerances:
    """Compute tolerances for prices."""
    return {
        result_title: {"atol": nstd * err + atol, "rtol": rtol},
    }


def _check_gen_asset_flow(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    maturities = np.array(
        [generator.initial_time + 0.5, params.generator.initial_time + 1.0]
    )
    quantities = np.array([1.0, 0.5])
    asset_flow = np.column_stack((maturities, quantities))
    price_iter = ao.gen_asset_flow(asset_flow=asset_flow, generator=generator)
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((params.spot, mean, err))
    results: ut.Results = {
        "number of flows": maturities.size,
        "total quantity": quantities.sum(),
        "number of paths": npaths,
        params.result_title: result,
    }
    tolerances = (
        _get_tolerances(
            result_title=params.result_title,
            err=err,
            nstd=nstd,
            atol=atol,
            rtol=rtol,
        )
        if err is not None
        else None
    )
    return (results, tolerances)


def _check_gen_asset_flow_diff(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    maturities = params.generator.initial_time + np.array([0.1, 0.3, 0.5, 1.7])
    stock_payments = np.array([-5.0, 2.0, 3.0, 3.5])
    asset_flow = np.column_stack((maturities, stock_payments))
    price_iter = tao.gen_asset_flow_diff(
        asset_flow=asset_flow, generator=generator
    )
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((params.spot, mean, err))
    results: ut.Results = {
        "maturities": maturities,
        "stock_payments": stock_payments,
        "number of paths": npaths,
        params.result_title: result,
    }
    tolerances = (
        _get_tolerances(
            result_title=params.result_title,
            err=err,
            nstd=nstd,
            atol=atol,
            rtol=rtol,
        )
        if err is not None
        else None
    )
    return (results, tolerances)


def _check_gen_call(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    strike = params.spot_mean
    maturity = params.generator.initial_time + 1.0
    price_iter = ao.gen_call(
        strike=strike, maturity=maturity, generator=generator
    )
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((params.spot, mean, err))
    results: ut.Results = {
        "strike": strike,
        "maturity": maturity,
        "number of paths": npaths,
        params.result_title: result,
    }
    tolerances = (
        _get_tolerances(
            result_title=params.result_title,
            err=err,
            nstd=nstd,
            atol=atol,
            rtol=rtol,
        )
        if err is not None
        else None
    )
    return (results, tolerances)


def _check_gen_clique(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    strike = params.spot_mean
    reset_times = generator.initial_time + np.array([0.4, 0.8])
    aver_times = generator.initial_time + np.array([0.25, 0.5, 0.75, 1.0])
    maturity = generator.initial_time + 1.5
    price_iter = ao.gen_clique(
        strike=strike,
        reset_times=reset_times,
        aver_times=aver_times,
        maturity=maturity,
        generator=generator,
    )
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((params.spot, mean, err))
    results: ut.Results = {
        "strike": strike,
        "number of reset times": reset_times.size,
        "number of averaging times": aver_times.size,
        "maturity": maturity,
        "number of paths": npaths,
        params.result_title: result,
    }
    tolerances = (
        _get_tolerances(
            result_title=params.result_title,
            err=err,
            nstd=nstd,
            atol=atol,
            rtol=rtol,
        )
        if err is not None
        else None
    )
    return (results, tolerances)


def _check_gen_down_range_rebate(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    lower_barrier = 0.9 * params.spot_mean
    barrier_times = generator.initial_time + np.linspace(0.2, 1.0, 6)
    nrange = 3
    rebate = 50.0
    price_iter = ao.gen_down_range_rebate(
        lower_barrier=lower_barrier,
        barrier_times=barrier_times,
        nrange=nrange,
        rebate=rebate,
        generator=generator,
    )
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((params.spot, mean, err))
    results: ut.Results = {
        "lower barrier": lower_barrier,
        "number of barrier times": barrier_times.size,
        "required consecutive events": nrange,
        "rebate": rebate,
        "number of paths": npaths,
        params.result_title: result,
    }
    tolerances = (
        _get_tolerances(
            result_title=params.result_title,
            err=err,
            nstd=nstd,
            atol=atol,
            rtol=rtol,
        )
        if err is not None
        else None
    )
    return (results, tolerances)


def _check_gen_lookback_call(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    strike = params.spot_mean
    reset_times = generator.initial_time + np.array([0.25, 0.5, 0.75])
    maturity = generator.initial_time + 1.0
    price_iter = ao.gen_lookback_call(
        strike=strike,
        reset_times=reset_times,
        maturity=maturity,
        generator=generator,
    )
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((params.spot, mean, err))
    results: ut.Results = {
        "strike": strike,
        "number of reset times": reset_times.size,
        "maturity": maturity,
        "number of paths": npaths,
        params.result_title: result,
    }
    tolerances = (
        _get_tolerances(
            result_title=params.result_title,
            err=err,
            nstd=nstd,
            atol=atol,
            rtol=rtol,
        )
        if err is not None
        else None
    )
    return (results, tolerances)


def _check_gen_ratchet(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    strike = params.spot_mean
    strike_spread = 0.02 * params.spot_mean
    reset_times = generator.initial_time + np.array([0.4, 0.8])
    payment_times = generator.initial_time + np.array([0.25, 0.5, 0.75, 1.0])
    price_iter = ao.gen_ratchet(
        reset_times=reset_times,
        payment_times=payment_times,
        strike=strike,
        strike_spread=strike_spread,
        generator=generator,
    )
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((params.spot, mean, err))
    results: ut.Results = {
        "strike": strike,
        "strike spread": strike_spread,
        "number of reset times": reset_times.size,
        "number of payment times": payment_times.size,
        "number of paths": npaths,
        params.result_title: result,
    }
    tolerances = (
        _get_tolerances(
            result_title=params.result_title,
            err=err,
            nstd=nstd,
            atol=atol,
            rtol=rtol,
        )
        if err is not None
        else None
    )
    return (results, tolerances)


def _check_gen_square_strike_variance_swap(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    maturity = generator.initial_time + 1.0
    nperiods = 8
    price_iter = ao.gen_square_strike_variance_swap(
        maturity=maturity,
        nperiods=nperiods,
        generator=generator,
    )
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((params.spot, mean, err))
    results: ut.Results = {
        "maturity": maturity,
        "number of periods": nperiods,
        "number of paths": npaths,
        params.result_title: result,
    }
    tolerances = (
        _get_tolerances(
            result_title=params.result_title,
            err=err,
            nstd=nstd,
            atol=atol,
            rtol=rtol,
        )
        if err is not None
        else None
    )
    return (results, tolerances)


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
            _check_gen_asset_flow(params=params),
            "gen_asset_flow",
            2,
        ),
        (
            _check_gen_call(params=params),
            "gen_call",
            1,
        ),
        (
            _check_gen_clique(params=params),
            "gen_clique",
            3,
        ),
        (
            _check_gen_down_range_rebate(params=params),
            "gen_down_range_rebate",
            2,
        ),
        (
            _check_gen_lookback_call(params=params),
            "gen_lookback_call",
            2,
        ),
        (
            _check_gen_ratchet(params=params),
            "gen_ratchet",
            3,
        ),
        (
            _check_gen_square_strike_variance_swap(params=params),
            "gen_square_strike_variance_swap",
            2,
        ),
    ]
    module_name = "test_asset_options"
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


def make_report_black(output_dir: pathlib.Path) -> ut.Report:
    """Collect report for Black model."""
    return _make_report(output_dir=output_dir, params=_get_params_black())


parametrize_models = pytest.mark.parametrize(
    argnames="model_name",
    argvalues=["determ", "black"],
)


@parametrize_models
def test_parameters(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    ndarrays_regression.check(params.model_parameters)


@parametrize_models
def test_gen_asset_flow(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_asset_flow(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_asset_flow_diff(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_asset_flow_diff(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_call(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_call(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_clique(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_clique(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_down_range_rebate(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_down_range_rebate(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_lookback_call(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_lookback_call(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_ratchet(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_ratchet(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_square_strike_variance_swap(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_square_strike_variance_swap(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_report(request, model_name) -> None:
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_cfl" / "output"
    report_dir = root_dir / "reports/test_cfl"
    params = _get_parameters(name=model_name)
    report = _make_report(output_dir=output_dir, params=params)
    ut.save_report(
        report=report, report_dir=report_dir, student_name=info.STUDENT
    )
