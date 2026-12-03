"""Testing of interest rate options."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import data_functions as df
from fcpy.cfl import hull_white_model as hwm
from fcpy.cfl import interest_rate_model as irm
from fcpy.cfl import interest_rate_options as iro
from fcpy.cfl import stats
from fcpy.cfl import utils as cut
from fcpy.cfl.testing import interest_rate_options as tiro
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    """Parameters passed to testing function."""

    generator: irm.Generator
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

    interest_rate: cut.Array
    """Interest-rate grid used for output tables."""

    cash_flow: df.CashFlow
    """Base cash-flow parameters used by option tests."""

    result_title: str = "row 0 = rate, row 1 = price, row 2 = std of price"
    """Title for stacked pricing output arrays."""


def _make_discount_curve(
    initial_time: float,
    interest_rate: cut.Array,
) -> cut.FloatArrayFunction:
    """Make discount curve for testing."""
    return lambda time: np.exp(
        -np.multiply.outer(np.asarray(time) - initial_time, interest_rate)
    )


def _make_generator_determ(
    initial_time: float,
    interest_rate: cut.Array,
) -> irm.Generator:
    """Make generator of deterministic model."""
    params = irm.Parameters(
        initial_time=initial_time,
        discount_curve=_make_discount_curve(
            initial_time=initial_time,
            interest_rate=interest_rate,
        ),
    )
    return irm.make_determ_generator(params=params)


def _make_generator_hull_white(
    initial_time: float,
    interest_rate: cut.Array,
    mean_reversion: float,
    volatility: float,
) -> irm.Generator:
    """Make generator of the Hull-White model under forward measure."""
    npaths = 10000
    seed = None
    params = hwm.Parameters(
        initial_time=initial_time,
        discount_curve=_make_discount_curve(
            initial_time=initial_time,
            interest_rate=interest_rate,
        ),
        mean_reversion=mean_reversion,
        average_variance_curve=df.make_average_variance_function(
            initial_time=initial_time,
            rate=mean_reversion,
            volatility=volatility,
        ),
    )
    return hwm.make_generator_risk_neutral(
        params=params,
        brownian_factory=bg.make_factory_bridges_qmc(npaths=npaths, seed=seed),
    )


def _get_params_determ() -> _ParametersForTest:
    """Get testing parameters."""
    initial_time = 0.25
    rate_mean = 0.05
    rate_step = 0.01
    interest_rate = np.linspace(
        rate_mean - 4 * rate_step,
        rate_mean + 4 * rate_step,
        9,
    )
    cash_flow = df.CashFlow(notional=100.0, rate=0.07, period=0.25, npayments=6)
    return _ParametersForTest(
        generator=_make_generator_determ(
            initial_time=initial_time,
            interest_rate=interest_rate,
        ),
        nstd=0.0,
        atol=1e-5,
        rtol=1e-6,
        model_parameters={
            "initial time": initial_time,
            "interest rates": interest_rate,
        },
        model_name="determ",
        interest_rate=interest_rate,
        cash_flow=cash_flow,
    )


def _get_params_hull_white() -> _ParametersForTest:
    """Get testing parameters."""
    initial_time = 0.25
    rate_mean = 0.05
    rate_step = 0.01
    interest_rate = np.linspace(
        rate_mean - 4 * rate_step,
        rate_mean + 4 * rate_step,
        9,
    )
    mean_reversion = 0.05
    volatility = 0.02
    cash_flow = df.CashFlow(notional=100.0, rate=0.07, period=0.25, npayments=6)
    return _ParametersForTest(
        generator=_make_generator_hull_white(
            initial_time=initial_time,
            interest_rate=interest_rate,
            mean_reversion=mean_reversion,
            volatility=volatility,
        ),
        nstd=3.0,
        atol=1e-2 * cash_flow.notional,
        rtol=1e-4,
        model_parameters={
            "initial time": initial_time,
            "interest rate": interest_rate,
            "mean reversion": mean_reversion,
            "volatility": volatility,
        },
        model_name="hull_white",
        interest_rate=interest_rate,
        cash_flow=cash_flow,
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


def _make_swap_key(
    pay_float: bool,
    result_title: str,
) -> str:
    """Make title for the table of results of swap-like options."""
    side = "float rate" if pay_float else "fixed rate"
    return f"We pay {side}\n" + result_title


def _get_tolerances(
    result_title: str,
    err: cut.Array,
    nstd: float,
    atol: float,
    rtol: float,
) -> ut.Tolerances:
    """Compute tolerances for prices."""
    return {
        result_title: {"atol": nstd * err + atol, "rtol": rtol},
    }


def _get_swap_tolerances(
    result_title: str,
    err: cut.Array,
    nstd: float,
    atol: float,
    rtol: float,
) -> ut.Tolerances:
    """Compute tolerances for prices."""
    return {
        _make_swap_key(pay_float=True, result_title=result_title): {
            "atol": nstd * err + atol,
            "rtol": rtol,
        },
        _make_swap_key(pay_float=False, result_title=result_title): {
            "atol": nstd * err + atol,
            "rtol": rtol,
        },
    }


def _check_gen_cap(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    cash_flow = params.cash_flow
    interest_rate = params.interest_rate
    output = params.result_title
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    price_iter = iro.gen_cap(params=cash_flow, generator=generator)
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((interest_rate, mean, err))
    results: ut.Results = {
        "notional": cash_flow.notional,
        "period": cash_flow.period,
        "number of payments": cash_flow.npayments,
        "cap rate": cash_flow.rate,
        "number of paths": npaths,
        output: result,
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


def _check_gen_cap_average_rate(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    cash_flow = params.cash_flow
    interest_rate = params.interest_rate
    output = params.result_title
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    naver_times = 3
    price_iter = iro.gen_cap_average_rate(
        params=cash_flow, naver_times=naver_times, generator=generator
    )
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((interest_rate, mean, err))
    results: ut.Results = {
        "notional": cash_flow.notional,
        "period": cash_flow.period,
        "number of payments": cash_flow.npayments,
        "cap rate": cash_flow.rate,
        "number of averaging times": naver_times,
        "number of paths": npaths,
        output: result,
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


def _check_gen_cash_flow_diff(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results for cash flow pricing."""
    interest_rate = params.interest_rate
    output = params.result_title
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    maturities = generator.initial_time + np.array(
        [
            0.25,
            0.5,
            1.0,
            1.5,
        ]
    )
    amounts = np.array([10.0, 20.0, 15.0, 5.0])
    cash_flow = np.column_stack((maturities, amounts))
    price_iter = tiro.gen_cash_flow_diff(
        cash_flow=cash_flow, generator=generator
    )
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((interest_rate, mean, err))
    results: ut.Results = {
        "maturities": maturities,
        "amounts": amounts,
        "number of paths": npaths,
        output: result,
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


def _check_gen_coupon_bond(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    cash_flow = params.cash_flow
    interest_rate = params.interest_rate
    output = params.result_title
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    price_iter = iro.gen_coupon_bond(params=cash_flow, generator=generator)
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((interest_rate, mean, err))
    results: ut.Results = {
        "notional": cash_flow.notional,
        "period": cash_flow.period,
        "number of payments": cash_flow.npayments,
        "coupon rate": cash_flow.rate,
        "number of paths": npaths,
        output: result,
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


def _check_gen_coupon_bond_diff(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results for coupon bond pricing."""
    interest_rate = params.interest_rate
    output = params.result_title
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    cash_flow_params = df.CashFlow(
        notional=100.0, rate=0.05, period=0.25, npayments=6
    )
    price_iter = tiro.gen_coupon_bond_diff(
        params=cash_flow_params, generator=generator
    )
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((interest_rate, mean, err))
    results: ut.Results = {
        "notional": cash_flow_params.notional,
        "coupon_rate": cash_flow_params.rate,
        "period": cash_flow_params.period,
        "npayments": cash_flow_params.npayments,
        "number of paths": npaths,
        output: result,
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


def _check_gen_futures_average_rate(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    interest_rate = params.interest_rate
    output = params.result_title
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    maturity = generator.initial_time + 2.0
    ntimes = 8
    price_iter = iro.gen_futures_average_rate(
        maturity=maturity, ntimes=ntimes, generator=generator
    )
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((interest_rate, mean, err))
    results: ut.Results = {
        "maturity": maturity,
        "number of times": ntimes,
        "number of paths": npaths,
        output: result,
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


def _check_gen_ratchet_inverse_floater(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    cash_flow = params.cash_flow
    interest_rate = params.interest_rate
    output = params.result_title
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    initial_rate = 0.05
    leverage = 2.0
    price_iter = iro.gen_ratchet_inverse_floater(
        params=cash_flow,
        initial_rate=initial_rate,
        leverage=leverage,
        generator=generator,
    )
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((interest_rate, mean, err))
    results: ut.Results = {
        "notional": cash_flow.notional,
        "period": cash_flow.period,
        "number of payments": cash_flow.npayments,
        "fixed rate": cash_flow.rate,
        "initial rate": initial_rate,
        "leverage": leverage,
        "number of paths": npaths,
        output: result,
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


def _check_gen_reset_cap(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    cash_flow = params.cash_flow
    interest_rate = params.interest_rate
    output = params.result_title
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    spread = 0.01
    reset_times = np.array(
        [
            generator.initial_time + 0.5 * cash_flow.period,
            generator.initial_time
            + (cash_flow.npayments - 1.5) * cash_flow.period,
        ]
    )
    price_iter = iro.gen_reset_cap(
        params=cash_flow,
        spread=spread,
        reset_times=reset_times,
        generator=generator,
    )
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((interest_rate, mean, err))
    results: ut.Results = {
        "notional": cash_flow.notional,
        "period": cash_flow.period,
        "number of payments": cash_flow.npayments,
        "cap rate": cash_flow.rate,
        "spread": spread,
        "number of reset times": reset_times.size,
        "number of paths": npaths,
        output: result,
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


def _check_gen_swap(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    cash_flow = params.cash_flow
    interest_rate = params.interest_rate
    result_title = params.result_title
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    swap_params = df.make_swap_params(cash_flow=cash_flow, pay_float=True)
    price_iter = iro.gen_swap(params=swap_params, generator=generator)
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((interest_rate, mean, err))
    results: ut.Results = {
        "notional": swap_params.notional,
        "period": swap_params.period,
        "number of payments": swap_params.npayments,
        "fixed rate": swap_params.rate,
        "number of paths": npaths,
        _make_swap_key(pay_float=True, result_title=result_title): result,
    }
    swap_params = dataclasses.replace(swap_params, pay_float=False)
    price_iter = iro.gen_swap(params=swap_params, generator=generator)
    result = None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((interest_rate, mean, err))
    results[_make_swap_key(pay_float=False, result_title=result_title)] = result
    tolerances = (
        _get_swap_tolerances(
            err=err,
            nstd=nstd,
            atol=atol,
            rtol=rtol,
            result_title=result_title,
        )
        if err is not None
        else None
    )
    return (results, tolerances)


def _check_gen_swap_diff(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results for swap pricing."""
    interest_rate = params.interest_rate
    result_title = params.result_title
    generator, nstd, atol, rtol = (
        params.generator,
        params.nstd,
        params.atol,
        params.rtol,
    )
    swap_params = df.Swap(
        notional=100.0, rate=0.06, period=0.25, npayments=8, pay_float=True
    )
    price_iter = tiro.gen_swap_diff(params=swap_params, generator=generator)
    result, err, npaths = None, None, None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((interest_rate, mean, err))
    results: ut.Results = {
        "notional": swap_params.notional,
        "fixed_rate": swap_params.rate,
        "period": swap_params.period,
        "npayments": swap_params.npayments,
        "number of paths": npaths,
        "pay_float": swap_params.pay_float,
        _make_swap_key(pay_float=True, result_title=result_title): result,
    }
    swap_params = dataclasses.replace(swap_params, pay_float=False)
    price_iter = tiro.gen_swap_diff(params=swap_params, generator=generator)
    result = None
    if price_iter is not None:
        mean, err, npaths = stats.eval_mean(iter_path=price_iter)
        result = np.vstack((interest_rate, mean, err))
    results[_make_swap_key(pay_float=False, result_title=result_title)] = result
    tolerances = (
        _get_swap_tolerances(
            err=err,
            nstd=nstd,
            atol=atol,
            rtol=rtol,
            result_title=result_title,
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
            _check_gen_cap(params=params),
            "gen_cap",
            2,
        ),
        (
            _check_gen_cap_average_rate(params=params),
            "gen_cap_average_rate",
            3,
        ),
        (
            _check_gen_cash_flow_diff(params=params),
            "gen_cash_flow_diff",
            2,
        ),
        (
            _check_gen_coupon_bond(params=params),
            "gen_coupon_bond",
            2,
        ),
        (
            _check_gen_coupon_bond_diff(params=params),
            "gen_coupon_bond_diff",
            2,
        ),
        (
            _check_gen_futures_average_rate(params=params),
            "gen_futures_average_rate",
            2,
        ),
        (
            _check_gen_ratchet_inverse_floater(params=params),
            "gen_ratchet_inverse_floater",
            3,
        ),
        (
            _check_gen_reset_cap(params=params),
            "gen_reset_cap",
            3,
        ),
        (
            _check_gen_swap(params=params),
            "gen_swap",
            2,
        ),
        (
            _check_gen_swap_diff(params=params),
            "gen_swap_diff",
            2,
        ),
    ]
    module_name = "test_interest_rate_options"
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
def test_gen_cap(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_cap(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_cap_average_rate(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_cap_average_rate(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_cash_flow_diff(ndarrays_regression, model_name):
    """Test cash flow pricing."""
    params = _get_parameters(name=model_name)
    results = _check_gen_cash_flow_diff(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_coupon_bond(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_coupon_bond(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_coupon_bond_diff(ndarrays_regression, model_name):
    """Test coupon bond pricing."""
    params = _get_parameters(name=model_name)
    results = _check_gen_coupon_bond_diff(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_futures_average_rate(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_futures_average_rate(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_ratchet_inverse_floater(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_ratchet_inverse_floater(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_reset_cap(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_reset_cap(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_swap(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(name=model_name)
    results = _check_gen_swap(params=params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_gen_swap_diff(ndarrays_regression, model_name):
    """Test swap pricing."""
    params = _get_parameters(name=model_name)
    results = _check_gen_swap_diff(params=params)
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
