"""Generators for exponential Brownian motion and its bridges."""

import dataclasses
import numpy as np
from collections import abc
from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Parameters(bg.Parameters):
    r"""Parameters of an exponential Brownian motion."""


def make_cf_log(params: Parameters) -> ut.ChFunction:
    r"""Make the CF for the log of exponential Brownian motion."""

    def cf_log(times: ut.Array, powers: ut.Array) -> complex:
        t_all = np.insert(times, 0, params.initial_time)
        v_all = params.average_variance_function(t_all) * (t_all - params.initial_time)
        dv = np.diff(v_all)
        s = np.cumsum(powers[::-1])[::-1]
        
        log_x0 = np.log(params.initial_value)
        exponent = 1j * s[0] * log_x0 - 0.5 * np.sum((1j * s + s**2) * dv)
        
        return complex(np.exp(exponent))

    return cf_log


class ExponentialBrownianGenerator:
    """Wrapper that perfectly matches the structural expectations of pg.Generator."""

    def __init__(self, initial_time: float, params: Parameters, bm_generator):
        self.initial_time = initial_time
        self.params = params
        self.bm_generator = bm_generator

    def generate(self, event_times: ut.Array) -> abc.Iterator[ut.Array]:
        # Compute the integrated average variance and deterministic Itô drift correction
        v_t = self.params.average_variance_function(event_times)
        f_t = -0.5 * v_t * (event_times - self.initial_time)
        
        for y_path in self.bm_generator.generate(event_times):
            # y_path has shape (npaths, ntimes) and f_t has shape (ntimes,).
            # Broadcasting natively adds f_t to every row (path) perfectly.
            yield np.exp(y_path + f_t)


def make_generator(
    params: Parameters,
    brownian_factory: bg.Factory,
) -> pg.Generator:
    """Make a generator of exponential Brownian motion."""
    
    log_x0 = np.log(params.initial_value)
    bm_params = bg.Parameters(
        initial_value=log_x0,
        average_variance_function=params.average_variance_function,
        initial_time=params.initial_time
    )
    bm_generator = brownian_factory(params=bm_params)

    return ExponentialBrownianGenerator(
        initial_time=params.initial_time,
        params=params,
        bm_generator=bm_generator
    )


def make_bridges_generator(
    params: Parameters,
    bridges: ut.Array,
    brownian_bridges_factory: bg.BridgesFactory,
) -> pg.Generator:
    """Build a generator of bridges for an exponential Brownian motion."""
    
    bridge_times = bridges[:, 0]
    bridge_values = bridges[:, 1]
    
    # Map the target boundaries to log space cleanly for the bridge factory
    v_tau = params.average_variance_function(bridge_times)
    f_tau = -0.5 * v_tau * (bridge_times - params.initial_time)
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

    return ExponentialBrownianGenerator(
        initial_time=params.initial_time,
        params=params,
        bm_generator=bm_bridge_generator
    )