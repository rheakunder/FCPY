from __future__ import annotations

import dataclasses
import numpy as np

from fcpy.cfl import asset_model as am
from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut 

@dataclasses.dataclass(frozen=True)
class Parameters(am.Parameters):
    mean_reversion: float
    average_variance_curve: ut.FloatArrayFunction

@dataclasses.dataclass(frozen=True)
class BachelierPath(am.Model):
    """A single generated path of the Bachelier model."""
    params: Parameters
    x_path: np.ndarray
    epsilon: float = 1e-10

    def get_discount(self, indices_event_times, maturities):
        """Returns the deterministic discount factor D(t, T)."""
        idx, maturities = np.broadcast_arrays(indices_event_times, maturities)
        times = self.event_times[idx]
        d_t0_t = self.params.discount_curve(times)
        d_t0_T = self.params.discount_curve(maturities)
        return d_t0_T / d_t0_t

    def get_forward(self, indices_event_times, maturities):
        """Returns the clipped forward price max(F(t, T), epsilon)."""
        idx, maturities = np.broadcast_arrays(indices_event_times, maturities)
        t0 = self.params.initial_time
        
        # Flatten x_t strictly to the shape of the broadcasted indices
        x_t = self.x_path[idx]
        if x_t.shape != idx.shape:
            x_t = x_t.reshape(idx.shape)
            
        f_t0_T = self.params.forward_curve(maturities)
        lam = self.params.mean_reversion
        
        # Calculate how many extra dimensions the initial spot curve added
        extra_dims = f_t0_T.ndim - idx.ndim
        
        # Expand x_t and maturities to ensure they multiply rows instead of columns
        if extra_dims > 0:
            reshape_tup = idx.shape + (1,) * extra_dims
            x_t = x_t.reshape(reshape_tup)
            maturities_bnd = maturities.reshape(reshape_tup)
        else:
            maturities_bnd = maturities
            
        f_t_T = f_t0_T * (1.0 + np.exp(-lam * (maturities_bnd - t0)) * x_t)
        return np.maximum(f_t_T, self.epsilon)

@dataclasses.dataclass(frozen=True)
class ModelGenerator(am.Generator):
    """Wrapper class to provide the required .generate() method interface."""
    params: Parameters
    state_generator: pg.Generator

    def generate(self, event_times: np.ndarray):
        for x_path in self.state_generator.generate(event_times):
            yield BachelierPath(
                event_times=event_times,
                params=self.params, 
                x_path=x_path
            )

def make_generator(params: Parameters, state_generator: pg.Generator) -> am.Generator:
    """Make a generator of a Bachelier-like model."""
    # Inherit initial_time to comply with am.Generator base class
    return ModelGenerator(
        initial_time=params.initial_time, 
        params=params, 
        state_generator=state_generator
    )

@dataclasses.dataclass(frozen=True)
class DetermStateGenerator(pg.Generator):
    """Custom state generator for deterministic MPR."""
    bm_generator: pg.Generator
    params: Parameters
    average_drift_curve: ut.FloatArrayFunction

    def generate(self, event_times: np.ndarray):
        t_minus_t0 = event_times - self.initial_time
        drift = self.average_drift_curve(event_times) * t_minus_t0
        drift = np.where(t_minus_t0 == 0, 0.0, drift)
        
        for bm_path in self.bm_generator.generate(event_times):
            yield bm_path + drift

def make_generator_determ_mpr(
    params: Parameters,
    average_drift_curve: ut.FloatArrayFunction,
    brownian_factory: bg.Factory,
) -> am.Generator:
    """Make a generator with deterministic market price of risk (MPR)."""
    bm_params = bg.Parameters(
        initial_time=params.initial_time,
        initial_value=0.0,
        average_variance_function=params.average_variance_curve
    )
    bm_generator = brownian_factory(params=bm_params)
    
    # Inherit initial_time to comply with pg.Generator base class
    state_generator = DetermStateGenerator(
        initial_time=params.initial_time,
        bm_generator=bm_generator, 
        params=params, 
        average_drift_curve=average_drift_curve
    )
    
    return make_generator(params, state_generator)

def make_generator_risk_neutral(
    params: Parameters,
    brownian_factory: bg.Factory,
) -> am.Generator:
    """Make a generator of a risk-neutral (RN) Bachelier model."""
    bm_params = bg.Parameters(
        initial_time=params.initial_time,
        initial_value=0.0,
        average_variance_function=params.average_variance_curve
    )
    state_generator = brownian_factory(params=bm_params)
    
    return make_generator(params, state_generator)