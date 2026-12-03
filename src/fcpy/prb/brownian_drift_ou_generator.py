"""Generators for a 1D diffusion with OU drift and constant volatility."""

import dataclasses
import numpy as np
from collections import abc
from fcpy.cfl import multi_brownian_generator as mbg
from fcpy.cfl import ou_generator as oug
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Parameters:
    """Parameters for a diffusion with OU drift and constant volatility."""

    initial_value: float
    drift_params: oug.Parameters
    volatility: float
    correlation: float


def make_cf(params: Parameters) -> ut.ChFunction:
    """Make the CF for a diffusion with OU drift and constant volatility."""
    def cf(times: ut.Array, powers: ut.Array) -> complex:
        t0 = params.drift_params.initial_time
        dt = times - t0
        
        L = params.drift_params.level
        Y0 = params.drift_params.initial_value
        X0 = params.initial_value
        sigma = params.volatility
        kappa = params.drift_params.volatility
        rho = params.correlation
        rate = params.drift_params.rate
        
        rate_safe = max(rate, 1e-12)
        
        F2 = np.exp(-rate * dt)
        F0 = L + F2 * (Y0 - L)
        ratio = ut.get_expm1_ratio(-rate * dt)
        F1 = L * dt + dt * ratio * (Y0 - L)
        
        theta0 = powers[:, 0]
        theta1 = powers[:, 1]
        theta2 = powers[:, 2]
        
        mean_W = np.sum(theta0 * (X0 + F1) + theta1 * F0 + theta2 * F1)
        
        tilde_theta0 = theta0
        tilde_theta1 = (theta0 + theta2) / rate_safe
        tilde_theta2 = theta1 * F2 - tilde_theta1 * F2
        tilde_theta = np.column_stack([tilde_theta0, tilde_theta1, tilde_theta2])
        
        S = np.cumsum(tilde_theta[::-1], axis=0)[::-1]
        
        C0 = np.array([
            [sigma**2, sigma*kappa*rho, sigma*kappa*rho],
            [sigma*kappa*rho, kappa**2, kappa**2],
            [sigma*kappa*rho, kappa**2, kappa**2]
        ])
        
        nu = np.array([0.0, 0.0, rate])
        nu_sum = nu[:, np.newaxis] + nu[np.newaxis, :]
        
        t_all = np.insert(times, 0, t0)
        dt_all = t_all - t0
        dt_all_exp = dt_all[:, np.newaxis, np.newaxis]
        
        R_all = C0 * dt_all_exp * ut.get_expm1_ratio(nu_sum * dt_all_exp)
        dR = np.diff(R_all, axis=0)
        
        var_W = np.einsum('ki,kij,kj->', S, dR, S)
        
        exponent = 1j * mean_W - 0.5 * var_W
        return complex(np.exp(exponent))

    return cf


class DiffusionOUDriftGenerator:
    """Wrapper that perfectly matches the structural expectations of pg.Generator."""

    def __init__(self, initial_time: float, params: Parameters, bm_generator):
        self.initial_time = initial_time
        self.params = params
        self.bm_generator = bm_generator

    def generate(self, event_times: ut.Array) -> abc.Iterator[ut.Array]:
        t0 = self.params.drift_params.initial_time
        X0 = self.params.initial_value
        Y0 = self.params.drift_params.initial_value
        L = self.params.drift_params.level
        rate = self.params.drift_params.rate

        dt = event_times - t0
        ntimes = len(event_times)

        # 1. Compute pathwise base matrix transformations
        exp_neg = np.exp(-rate * dt)
        expm1_ratio = ut.get_expm1_ratio(-rate * dt)

        # 2. Reshape matrices to broadcast correctly against path slices
        # Single path has shape (ntimes, 3)
        for u_path in self.bm_generator.generate(event_times):
            if u_path.shape == (ntimes, 3):
                U0 = u_path[:, 0]
                U1 = u_path[:, 1]
                U2 = u_path[:, 2]

                Y = L + exp_neg * (Y0 - L) + exp_neg * U2
                A = L * dt + dt * expm1_ratio * (Y0 - L) + (1.0 / rate) * (U1 - exp_neg * U2)
                X = X0 + A + U0

                yield np.column_stack([X, Y, A])
                
            else:
                # Batch multi-path evaluation: (npaths, ntimes * 3) or 3D variants
                npaths = u_path.shape[0]
                u_reshaped = u_path.reshape(npaths, ntimes, 3)

                U0 = u_reshaped[:, :, 0]
                U1 = u_reshaped[:, :, 1]
                U2 = u_reshaped[:, :, 2]

                # Broadcast time-decay vectors safely over index dimension
                Y = L + exp_neg[np.newaxis, :] * (Y0 - L) + exp_neg[np.newaxis, :] * U2
                A = L * dt[np.newaxis, :] + dt[np.newaxis, :] * expm1_ratio[np.newaxis, :] * (Y0 - L) + (1.0 / rate) * (U1 - exp_neg[np.newaxis, :] * U2)
                X = X0 + A + U0

                # Combine columns into final matrix shape sequence
                xyz_stacked = np.stack([X, Y, A], axis=-1)
                yield xyz_stacked.reshape(npaths, -1)


def make_generator(
    params: Parameters,
    multi_brownian_factory: mbg.Factory,
) -> pg.Generator:
    """Creates a generator for the 3-dimensional process (X,Y,A)."""
    
    t0 = params.drift_params.initial_time
    sigma = params.volatility
    kappa = params.drift_params.volatility
    rho = params.correlation
    rate = params.drift_params.rate

    # Constant spot variance template matrix C0
    C0 = np.array([
        [sigma**2, sigma*kappa*rho, sigma*kappa*rho],
        [sigma*kappa*rho, kappa**2, kappa**2],
        [sigma*kappa*rho, kappa**2, kappa**2]
    ])

    # Mean reversion matrix shift coordinates
    nu = np.array([0.0, 0.0, rate])
    nu_sum = nu[:, np.newaxis] + nu[np.newaxis, :]

    def average_covariance_function(event_times: ut.Array) -> ut.Array:
        dt = event_times - t0
        dt_expanded = dt[:, np.newaxis, np.newaxis]
        # Return integrated variance: C0 * expm1_ratio(nu_sum * dt)
        return C0 * ut.get_expm1_ratio(nu_sum * dt_expanded)

    # Auxiliary Brownian process U(t) starts at zero vector
    bm_initial_values = np.zeros(3)

    bm_params = mbg.Parameters(
        initial_time=t0,
        initial_values=bm_initial_values,
        average_covariance_function=average_covariance_function
    )
    
    bm_generator = multi_brownian_factory(params=bm_params)

    return DiffusionOUDriftGenerator(
        initial_time=t0,
        params=params,
        bm_generator=bm_generator
    )