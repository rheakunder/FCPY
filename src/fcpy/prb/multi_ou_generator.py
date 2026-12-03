"""Generator for multi-dimensional Ornstein-Uhlenbeck process."""

import dataclasses
import numpy as np
from collections import abc
from fcpy.cfl import multi_brownian_generator as mbg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Parameters:
    """Parameters of a $d$-dimensional Ornstein-Uhlenbeck process."""

    initial_time: float
    initial_values: ut.Array
    rates: ut.Array
    levels: ut.Array
    covariances: ut.Array

    def __post_init__(self) -> None:
        """Sets array attributes to non-writable to enforce immutability."""
        self.initial_values.flags.writeable = False
        self.rates.flags.writeable = False
        self.levels.flags.writeable = False
        self.covariances.flags.writeable = False


def make_cf(params: Parameters) -> ut.ChFunction:
    r"""Make the CF for a multi-dimensional Ornstein-Uhlenbeck process."""
    def cf(times: ut.Array, powers: ut.Array) -> complex:
        t0 = params.initial_time
        t_all = np.insert(times, 0, t0)
        dt_all = t_all - t0
        
        rate_sum = params.rates[:, np.newaxis] + params.rates[np.newaxis, :]
        dt_expanded = dt_all[:, np.newaxis, np.newaxis]
        
        R_all = params.covariances * dt_expanded * ut.get_expm1_ratio(rate_sum * dt_expanded)
        dR = np.diff(R_all, axis=0)
        
        dt_times = times - t0
        decay = np.exp(-params.rates * dt_times[:, np.newaxis])
        tilde_theta = powers * decay
        
        S_tilde = np.cumsum(tilde_theta[::-1], axis=0)[::-1]
        
        var_W = np.einsum('mi,mij,mj->', S_tilde, dR, S_tilde)
        mean_W = np.sum(powers * params.levels) + np.sum(S_tilde[0] * (params.initial_values - params.levels))
        
        exponent = 1j * mean_W - 0.5 * var_W
        return complex(np.exp(exponent))

    return cf


class MultiOUGenerator:
    """Wrapper that conforms perfectly to the structural expectations of pg.Generator."""

    def __init__(self, initial_time: float, params: Parameters, bm_generator):
        self.initial_time = initial_time
        self.params = params
        self.bm_generator = bm_generator

    def generate(self, event_times: ut.Array) -> abc.Iterator[ut.Array]:
        t0 = self.params.initial_time
        L = self.params.levels
        rates = self.params.rates
        
        dt_times = event_times - t0
        ntimes = len(event_times)
        d = len(rates)

        # Decay profile curve over time dimension: shape (ntimes, d)
        decay = np.exp(-rates * dt_times[:, np.newaxis])

        for y_path in self.bm_generator.generate(event_times):
            # Dynamically route the path shape to preserve flat memory layouts
            # 1. Single Path evaluation: (ntimes, d)
            if y_path.shape == (ntimes, d):
                yield L + decay * y_path
                
            # 2. 3D Batch evaluation
            elif len(y_path.shape) == 3:
                if y_path.shape[0] == ntimes:  # (ntimes, npaths, d)
                    yield L[np.newaxis, np.newaxis, :] + decay[:, np.newaxis, :] * y_path
                else:  # (npaths, ntimes, d)
                    yield L[np.newaxis, np.newaxis, :] + decay[np.newaxis, :, :] * y_path
                    
            # 3. 2D Flattened Batch layout: (npaths, ntimes * d)
            elif len(y_path.shape) == 2:
                npaths = y_path.shape[0]
                y_reshaped = y_path.reshape(npaths, ntimes, d)
                x_transformed = L[np.newaxis, np.newaxis, :] + decay[np.newaxis, :, :] * y_reshaped
                yield x_transformed.reshape(npaths, -1)
                
            # 4. Fallback 1D flat path
            else:
                y_reshaped = y_path.reshape(ntimes, d)
                x_transformed = L + decay * y_reshaped
                yield x_transformed.flatten()


def make_generator(
    params: Parameters,
    multi_brownian_factory: mbg.Factory,
) -> pg.Generator:
    r"""Construct a generator for a multi-dimensional OU process."""
    
    t0 = params.initial_time
    L = params.levels
    
    def average_covariance_function(event_times: ut.Array) -> ut.Array:
        dt = event_times - t0
        rate_sum = params.rates[:, np.newaxis] + params.rates[np.newaxis, :]
        dt_expanded = dt[:, np.newaxis, np.newaxis]
        return params.covariances * ut.get_expm1_ratio(rate_sum * dt_expanded)

    bm_initial_values = params.initial_values - L

    bm_params = mbg.Parameters(
        initial_time=t0,
        initial_values=bm_initial_values,
        average_covariance_function=average_covariance_function
    )
    
    bm_generator = multi_brownian_factory(params=bm_params)

    return MultiOUGenerator(
        initial_time=params.initial_time,
        params=params,
        bm_generator=bm_generator
    )