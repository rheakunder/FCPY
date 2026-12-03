"""Generators for exponential Brownian motion with drift and its bridges."""

import dataclasses
import numpy as np
from collections import abc
from fcpy.cfl import brownian_drift_generator as bdg
from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Parameters(bdg.Parameters):
    r"""Parameters of an exponential Brownian motion with drift."""


def make_cf_log(params: Parameters) -> ut.ChFunction:
    r"""Make the CF for the log of exponential Brownian motion with drift."""
    def cf_log(times: ut.Array, powers: ut.Array) -> complex:
        t_all = np.insert(times, 0, params.initial_time)
        
        v_all = params.average_variance_function(t_all) * (t_all - params.initial_time)
        dv = np.diff(v_all)
        
        s = np.cumsum(powers[::-1])[::-1]
        
        drift_integral = params.average_drift_function(times) * (times - params.initial_time)
        log_x0 = np.log(params.initial_value)
        
        exponent = (
            1j * s[0] * log_x0 
            + 1j * np.sum(powers * drift_integral) 
            - 0.5 * np.sum((1j * s + s**2) * dv)
        )
        
        return complex(np.exp(exponent))

    return cf_log


class ExponentialBrownianDriftGenerator:
    """Wrapper that perfectly matches the structural expectations of pg.Generator."""

    def __init__(self, initial_time: float, params: Parameters, bm_generator):
        self.initial_time = initial_time
        self.params = params
        self.bm_generator = bm_generator

    def generate(self, event_times: ut.Array) -> abc.Iterator[ut.Array]:
        # 1. Compute total drift integral: \int_{t0}^t \mu(s) ds
        m_t = self.params.average_drift_function(event_times) * (event_times - self.initial_time)
        
        # 2. Compute total variance integral: \int_{t0}^t \sigma^2(s) ds
        v_t = self.params.average_variance_function(event_times)
        
        # 3. Formulate total deterministic log-drift correction array
        f_t = m_t - 0.5 * v_t * (event_times - self.initial_time)
        
        for y_path in self.bm_generator.generate(event_times):
            # Safe 1D-array to row broadcasting layout
            yield np.exp(y_path + f_t)


def make_generator(
    params: Parameters,
    brownian_factory: bg.Factory,
) -> pg.Generator:
    r"""Build a generator for an exponential Brownian motion with drift."""
    
    log_x0 = np.log(params.initial_value)
    
    # We pass the underlying base parameters package down to the factory core
    bm_params = bg.Parameters(
        initial_value=log_x0,
        average_variance_function=params.average_variance_function,
        initial_time=params.initial_time
    )
    bm_generator = brownian_factory(params=bm_params)

    return ExponentialBrownianDriftGenerator(
        initial_time=params.initial_time,
        params=params,
        bm_generator=bm_generator
    )


def make_bridges_generator(
    params: Parameters,
    bridges: ut.Array,
    brownian_bridges_factory: bg.BridgesFactory,
) -> pg.Generator:
    """Construct a generator of bridges for an exponential Brownian with drift."""
    
    bridge_times = bridges[:, 0]
    bridge_values = bridges[:, 1]
    
    # Calculate deterministic log-drift adjustments at bridge target times
    m_tau = params.average_drift_function(bridge_times) * (bridge_times - params.initial_time)
    v_tau = params.average_variance_function(bridge_times)
    f_tau = m_tau - 0.5 * v_tau * (bridge_times - params.initial_time)
    
    # Map raw boundaries directly to driftless Brownian targets: Y = ln(X) - f_tau
    bm_bridge_values = np.log(bridge_values) - f_tau
    bm_bridges = np.column_stack((bridge_times, bm_bridge_values))
    
    log_x0 = np.log(params.initial_value)
    bm_params = bg.Parameters(
        initial_value=log_x0,
        average_variance_function=params.average_variance_function,
        initial_time=params.initial_time
    )
    
    bm_bridge_generator = brownian_bridges_factory(
        params=bm_params,
        bridges=bm_bridges
    )

    return ExponentialBrownianDriftGenerator(
        initial_time=params.initial_time,
        params=params,
        bm_generator=bm_bridge_generator
    )