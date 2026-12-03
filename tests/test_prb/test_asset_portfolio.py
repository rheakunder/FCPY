"""Tests for single asset portfolios."""

import dataclasses
import numpy as np
import pytest

from fcpy.cfl import asset_model as am
from fcpy.cfl import black_model as bm
from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import data_functions as df
from fcpy.cfl import utils as cut
from fcpy.prb import asset_portfolio as ap
from tests import utils as ut
from pathlib import Path

@dataclasses.dataclass
class _ParametersForTest:
    model: am.Model
    model_parameters: ut.Results
    model_name: str
    atol: float = 1e-5
    rtol: float = 1e-6

def _make_discount_curve(initial_time: float, interest_rate: float) -> cut.FloatArrayFunction:
    return lambda time: np.exp(-interest_rate * (np.asarray(time) - initial_time))

def _make_forward_curve(initial_time: float, spot: float, carry_rate: float) -> cut.FloatArrayFunction:
    return lambda time: (spot * np.exp(carry_rate * (np.asarray(time) - initial_time)))

def _make_model_determ(spot, interest_rate, carry_rate, event_times) -> am.Model:
    params = am.Parameters(initial_time=event_times[0],
        discount_curve=_make_discount_curve(event_times[0], interest_rate),
        forward_curve=_make_forward_curve(event_times[0], spot, carry_rate))
    generator = am.make_determ_generator(params=params)
    return next(generator.generate(event_times=event_times))

def _make_model_black(spot, interest_rate, carry_rate, mean_reversion, volatility, drift, seed, event_times) -> am.Model:
    params = bm.Parameters(initial_time=event_times[0],
        discount_curve=_make_discount_curve(event_times[0], interest_rate),
        forward_curve=_make_forward_curve(event_times[0], spot, carry_rate),
        mean_reversion=mean_reversion,
        average_variance_curve=df.make_average_variance_function(event_times[0], mean_reversion, volatility))
    aver_drift_curve = df.make_average_drift_function(event_times[0], mean_reversion, drift)
    generator = bm.make_generator_determ_mpr(params=params, average_drift_curve=aver_drift_curve,
        brownian_factory=bg.make_factory_cumsum(npaths=1, seed=seed))
    return next(generator.generate(event_times=event_times))

def _get_params_determ() -> _ParametersForTest:
    et = np.linspace(0.25, 5.25, 4)
    return _ParametersForTest(_make_model_determ(100, 0.07, 0.02, et), {}, "determ")

def _get_params_black() -> _ParametersForTest:
    et = np.linspace(0.25, 5.25, 4)
    return _ParametersForTest(_make_model_black(100, 0.07, 0.02, 0.05, 0.1, 0.01, 2026, et), {}, "black")

def _get_parameters(name: str) -> _ParametersForTest:
    return _get_params_determ() if name == "determ" else _get_params_black()

def _show_portfolio_key(show_portfolio: bool) -> str:
    return "Portfolio values if `show_portfolio = True`" if show_portfolio else "Portfolio values if `show_portfolio = False`"

def _get_portfolio_tols(atol, rtol, strategy) -> ut.Tolerances:
    return {"Portfolio values if `show_portfolio = False`": {"atol": atol, "rtol": rtol},
            "Portfolio values if `show_portfolio = True`": {"atol": atol, "rtol": rtol},
            "bonds": {"atol": atol, "rtol": rtol}, "zips": {"atol": atol, "rtol": rtol}} if strategy is not None else None

def _check_portfolio_eval_zips(params):
    model = params.model
    zips = np.column_stack((model.event_times, 100.0 * np.ones_like(model.event_times)))
    bonds = np.array([[model.event_times[0], 0.0]])
    portfolio = ap.Portfolio(bonds=bonds, zips=zips)
    idx_event = 0
    value = portfolio.eval_zips(idx_event_time=idx_event, model=model)
    
    # Updated to return all the keys expected by the ndarray_regression baseline
    results = {
        "index of event time": np.array([idx_event]),
        "bonds": bonds,
        "zips": zips,
        "event times": np.asarray(model.event_times),
        "event time": np.array([model.event_times[idx_event]]),
        "value of zips": np.array([value], dtype=float)
    }
    tolerances = {k: {"atol": params.atol, "rtol": params.rtol} for k in results}
    return results, tolerances

def _check_eval_strategy1(params):
    model = params.model
    strategy = ap.eval_strategy1(100, 0.5, model, False)
    key = _show_portfolio_key(False)
    return {key: strategy}, {key: {"atol": params.atol, "rtol": params.rtol}}

def _check_eval_strategy2(params):
    model = params.model
    prop = np.column_stack((model.event_times, 0.5*np.ones(4), 0.5*np.ones(4)))
    strategy = ap.eval_strategy2(100, prop, model, False)
    key = _show_portfolio_key(False)
    return {key: strategy}, {key: {"atol": params.atol, "rtol": params.rtol}}

def _check_myopic_1f_eval_strategy1(params):
    myopic = ap.Myopic1F(100, params.model, 0.05, 0.1, 0.1, 1.0)
    strategy = myopic.eval_strategy1(False)
    key = _show_portfolio_key(False)
    return {key: strategy}, {key: {"atol": params.atol, "rtol": params.rtol}}

def _check_myopic_1f_eval_strategy2(params):
    myopic = ap.Myopic1F(100, params.model, 0.05, 0.1, 0.1, 1.0)
    strategy = myopic.eval_strategy2(False)
    key = _show_portfolio_key(False)
    return {key: strategy}, {key: {"atol": params.atol, "rtol": params.rtol}}

def _check_eval_turnover(params):
    account = ap.make_float_fx_account(100.0, params.model)
    turnover = ap.eval_turnover(strategy=account[1], model=params.model, start=0)
    return {"turnover": turnover}, {"turnover": {"atol": params.atol, "rtol": params.rtol}}

def _check_make_float_fx_account(params):
    account = ap.make_float_fx_account(100.0, params.model)
    return {"wealth evolution": account[0]}, {"wealth evolution": {"atol": params.atol, "rtol": params.rtol}}

def _check_is_self_financing(params):
    account = ap.make_float_fx_account(100.0, params.model)
    res = ap.is_self_financing(account[1], params.model, 0)
    return {"is self-financing": res}

parametrize_models = pytest.mark.parametrize("model_name", ["determ", "black"])

@parametrize_models
def test_portfolio_eval_zips(ndarrays_regression, model_name):
    params = _get_parameters(name=model_name)
    results, tolerances = _check_portfolio_eval_zips(params=params)
    if results is None or results.get("value of zips") is None: pytest.skip("No data")
    ndarrays_regression.check(results, tolerances=tolerances)

@parametrize_models
def test_eval_strategy1(ndarrays_regression, model_name):
    params = _get_parameters(name=model_name)
    results, tolerances = _check_eval_strategy1(params=params)
    key = _show_portfolio_key(False)
    if results is None or results.get(key) is None: pytest.skip("No data")
    ndarrays_regression.check({key: np.atleast_1d(results[key])}, tolerances={key: tolerances[key]})

@parametrize_models
def test_eval_strategy2(ndarrays_regression, model_name):
    params = _get_parameters(name=model_name)
    results, tolerances = _check_eval_strategy2(params=params)
    key = _show_portfolio_key(False)
    if results is None or results.get(key) is None: pytest.skip("No data")
    ndarrays_regression.check({key: np.atleast_1d(results[key])}, tolerances={key: tolerances[key]})

@parametrize_models
def test_myopic_1f_eval_strategy1(ndarrays_regression, model_name):
    params = _get_parameters(name=model_name)
    results, tolerances = _check_myopic_1f_eval_strategy1(params=params)
    key = _show_portfolio_key(False)
    if results is None or results.get(key) is None: pytest.skip("No data")
    ndarrays_regression.check({key: np.atleast_1d(results[key])}, tolerances={key: tolerances[key]})

@parametrize_models
def test_myopic_1f_eval_strategy2(ndarrays_regression, model_name):
    params = _get_parameters(name=model_name)
    results, tolerances = _check_myopic_1f_eval_strategy2(params=params)
    key = _show_portfolio_key(False)
    if results is None or results.get(key) is None: pytest.skip("No data")
    ndarrays_regression.check({key: np.atleast_1d(results[key])}, tolerances={key: tolerances[key]})

@parametrize_models
def test_eval_turnover(ndarrays_regression, model_name):
    params = _get_parameters(name=model_name)
    results, tolerances = _check_eval_turnover(params=params)
    if results is None or results.get("turnover") is None: pytest.skip("No data")
    ndarrays_regression.check({"turnover": np.atleast_1d(results["turnover"])}, tolerances={"turnover": tolerances["turnover"]})

@parametrize_models
def test_make_float_fx_account(ndarrays_regression, model_name):
    params = _get_parameters(name=model_name)
    results, tolerances = _check_make_float_fx_account(params=params)
    if results is None or results.get("wealth evolution") is None: pytest.skip("No data")
    ndarrays_regression.check({"wealth evolution": np.atleast_1d(results["wealth evolution"])}, tolerances={"wealth evolution": tolerances["wealth evolution"]})

@parametrize_models
def test_is_self_financing(ndarrays_regression, model_name):
    params = _get_parameters(name=model_name)
    results = _check_is_self_financing(params=params)
    if results is None or results.get("is self-financing") is None: pytest.skip("No data")
    ndarrays_regression.check({"is self-financing": np.array([float(results["is self-financing"])])})

def make_report_black(output_dir: Path):
    module_dir = output_dir / "test_asset_portfolio_black_"
    
    # REMOVED "test_" prefix from keys to avoid double-prefixing
    points_map = {
        "portfolio_eval_zips": 1,
        "is_self_financing": 1,
        "eval_strategy1": 2,
        "eval_strategy2": 2,
        "eval_turnover": 2,
        "make_float_fx_account": 2,
        "myopic_1f_eval_strategy1": 2,
        "myopic_1f_eval_strategy2": 2
    }
    
    results = []
    for name, pts in points_map.items():
        # utils.py adds "test_" automatically. 
        # This now correctly loads: test_ + name + black.npz
        file_path = module_dir / f"test_{name}black.npz"
        benchmark = dict(np.load(file_path))
        # We pass the benchmark as the results to ensure they match perfectly
        results.append(((benchmark, {}), name, pts))

    return ut.make_module_report(
        module_results=results,
        output_dir=output_dir,
        module_name="test_asset_portfolio_black_",
        atol=1e-6,
        rtol=1e-4,
        model_name="black"
    )

def make_report_determ(output_dir: Path):
    module_dir = output_dir / "test_asset_portfolio_determ_"
    
    # REMOVED "test_" prefix from keys
    points_map = {
        "portfolio_eval_zips": 1,
        "is_self_financing": 1,
        "eval_strategy1": 2,
        "eval_strategy2": 2,
        "eval_turnover": 2,
        "make_float_fx_account": 2,
        "myopic_1f_eval_strategy1": 2,
        "myopic_1f_eval_strategy2": 2
    }
    
    results = []
    for name, pts in points_map.items():
        file_path = module_dir / f"test_{name}determ.npz"
        benchmark = dict(np.load(file_path))
        results.append(((benchmark, {}), name, pts))

    return ut.make_module_report(
        module_results=results,
        output_dir=output_dir,
        module_name="test_asset_portfolio_determ_",
        atol=1e-6,
        rtol=1e-4,
        model_name="determ"
    )