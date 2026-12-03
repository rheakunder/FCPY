r"""Generators for a 1D Brownian motion with drift and its bridges.

This module provides factory functions for generators of a 1D Brownian motion
with drift and its bridges. A Brownian motion with drift $X$ evolves as
$$
X(t) = X(t_0) + \int_{t_0}^t \mu(s) ds + \int_{t_0}^t \sigma(s)dB(s),
$$
where $\mu(t)$ and $\sigma(t)$ are deterministic drift and volatility functions
and $B$ is a standard Brownian motion.
"""

import dataclasses
import functools

import numpy as np

from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Parameters(bg.Parameters):
    r"""Parameters of a 1D Brownian motion with drift.

    A Brownian motion with drift $X$ evolves as
    $$
    X(t) = X(t_0) + \int_{t_0}^t \mu(s) ds + \int_{t_0}^t \sigma(s)dB(s),
    $$
    where $\mu(t)$ and $\sigma(t)$ are deterministic drift and volatility
    functions and $B$ is a standard Brownian motion.
    """

    average_drift_function: ut.FloatArrayFunction
    r"""A function that returns average drifts
    $$
    A(t) = \frac{1}{t-t_0} \int_{t_0}^t \mu(s) ds
    $$
    for times $t$ such that $t\geq t_0$."""


def _compute_cf(
    times: ut.Array,
    powers: ut.Array,
    params: Parameters,
) -> complex:
    """Compute the CF for a 1D Brownian motion with drift."""
    times_diff = times - params.initial_time
    mean = np.sum(
        (
            params.initial_value
            + params.average_drift_function(times) * times_diff
        )
        * powers
    )
    variances = params.average_variance_function(times) * (
        times - params.initial_time
    )
    min_vars = np.minimum(variances[:, None], variances[None, :])
    variance = powers @ min_vars @ powers
    return complex(np.exp(1j * mean - 0.5 * variance))


def make_cf(params: Parameters) -> ut.ChFunction:
    r"""Make a characteristic function for a 1D Brownian motion with drift.

    Args:
        params: The parameters of a Brownian motion with drift.

    Returns:
        The characteristic function $\phi$ for a 1D Brownian motion with drift
        $X$:
        $$
          \phi((t_n), (\lambda_n)) = \mathbb{E}\left[
          \exp\left(i \sum_n \lambda_n X(t_n)\right)\right]
        $$

    """
    return functools.partial(_compute_cf, params=params)


def _inner_time_func(event_times: ut.Array, params: Parameters) -> ut.Array:
    return params.average_drift_function(event_times) * (
        event_times - params.initial_time
    )


def _outer_ufunc(in_path: ut.Array) -> ut.Array:
    return in_path[:, 0] + in_path[:, 1]


def make_generator(
    params: Parameters,
    brownian_factory: bg.Factory,
) -> pg.Generator:
    r"""Make a generator of a 1D Brownian motion with drift.

    Args:
        params: Parameters of a 1D Brownian motion with drift.
        brownian_factory: Factory function that creates generators for 1D
            Brownian motions.

    Returns:
        A generator yielding paths of a 1D Brownian motion with drift.

    """
    generator = brownian_factory(params)
    inner_time_func = functools.partial(_inner_time_func, params=params)
    return pg.transform([generator], inner_time_func, _outer_ufunc)


def make_bridges_generator(
    params: Parameters,
    bridges: ut.Array,
    brownian_bridges_factory: bg.BridgesFactory,
) -> pg.Generator:
    """Construct a generator of bridges for a 1D Brownian motion with drift.

    A Brownian motion with drift $X$ with bridges $(t_n,x_n)$ is a Brownian
    motion with drift $Y$ conditioned to the event $Y(t_n) = x_n$.

    Args:
        params: Parameters of a 1D Brownian motion with drift.
        bridges: A table `(bridge_times, bridge_values)`. The first column
            contains a strictly increasing vector of bridge times. The second
            column contains the corresponding bridge values. The first bridge
            time must be strictly greater than the initial time.
        brownian_bridges_factory: Factory function that creates generators for
            1D Brownian bridges.

    Returns:
        A generator of bridges for 1D Brownian motion with drift.

    """
    brownian_bridges = bridges.copy()
    brownian_bridges[:, 1] -= _inner_time_func(
        event_times=bridges[:, 0], params=params
    )
    generator = brownian_bridges_factory(params, brownian_bridges)
    inner_time_func = functools.partial(_inner_time_func, params=params)
    return pg.transform([generator], inner_time_func, _outer_ufunc)
