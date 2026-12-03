r"""Generators for telegraph signals.

This module provides factory functions for generators of a 1D telegraph
signal. A telegraph signal $X$ is a two-state continuous-time Markov chain
on $\\{+1, -1\\}$ that jumps $-1\to+1$ with intensity $\lambda(t)\geq 0$
and $+1\to-1$ with intensity $\mu(t)\geq 0$.

The module contains the following type aliases:

`type Factory = abc.Callable[[Parameters], pg.Generator]`: A factory of
generators for a 1D telegraph signal. One implementation is provided:

- `make_factory_cumsum`: constructs paths by stepping through the exact
  two-state Markov transition at each event time.

"""

import dataclasses
import functools
from collections import abc

import numpy as np

from fcpy.cfl import _telegraph_generator as _tg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Parameters:
    r"""Parameters of a 1D telegraph signal.

    A telegraph signal $X$ is a two-state continuous-time Markov chain on
    $\\{+1, -1\\}$ that at time $t\geq t_0$ jumps $-1\to+1$ with intensity
    $\lambda(t)\geq 0$ and $+1\to-1$ with intensity $\mu(t)\geq 0$.

    """

    initial_time: float
    """The initial time $t_0$."""

    initial_value: float
    r"""The initial value $X(t_0) \in \\{+1, -1\\}$."""

    average_up_intensity_function: ut.FloatArrayFunction
    r"""A function $A_\lambda(t) = \frac1{t-t_0}\int_{t_0}^t \lambda(s) ds$
    that returns average rates for jumps $-1\to+1$ for times $t \geq t_0$."""

    average_down_intensity_function: ut.FloatArrayFunction
    r"""A function $A_\mu(t) = \frac1{t-t_0}\int_{t_0}^t \mu(s) ds$
    that returns average rates for jumps $+1\to-1$ for times $t \geq t_0$."""


def _compute_cf(
    times: ut.Array, powers: ut.Array, params: Parameters
) -> complex:
    """Compute the CF for a telegraph signal."""
    cum_lambda = params.average_up_intensity_function(times) * (
        times - params.initial_time
    )
    cum_mu = params.average_down_intensity_function(times) * (
        times - params.initial_time
    )
    d_lambda = np.diff(cum_lambda, prepend=0.0)
    d_mu = np.diff(cum_mu, prepend=0.0)
    c = d_lambda + d_mu
    q = np.exp(-c)
    mask = c > 0
    pi_plus = np.full_like(c, fill_value=0.5)
    pi_plus[mask] = d_lambda[mask] / c[mask]
    pi_minus = 1.0 - pi_plus
    a: complex = 1.0
    b: complex = 1.0
    for theta, pp, pm, qi in zip(
        powers[::-1], pi_plus[::-1], pi_minus[::-1], q[::-1]
    ):
        ep = np.exp(1j * theta)
        em = np.exp(-1j * theta)
        new_a = (pp + pm * qi) * ep * a + pm * (1.0 - qi) * em * b
        new_b = pp * (1.0 - qi) * ep * a + (pm + pp * qi) * em * b
        a, b = new_a, new_b
    return complex(a) if params.initial_value > 0 else complex(b)


def make_cf(params: Parameters) -> ut.ChFunction:
    r"""Make the characteristic function for a 1D telegraph signal.

    Args:
        params: The parameters of a telegraph signal.

    Returns:
        The characteristic function $\phi$ of a 1D telegraph signal $X$:
        $$
          \phi((t_n), (\theta_n)) = \mathbb{E}\left[
          \exp\left(i \sum_n \theta_n X(t_n)\right)\right]
        $$

    """
    return functools.partial(_compute_cf, params=params)


type Factory = abc.Callable[[Parameters], pg.Generator]
"""A factory of generators for a 1D telegraph signal."""


def _build_generator_cumsum(
    params: Parameters,
    npaths: int,
    seed: int | None,
    max_batch_bytes: int,
) -> pg.Generator:
    """Build a generator of a telegraph signal using Markov chain steps."""
    if params.initial_value not in {1.0, -1.0}:
        raise ValueError(
            f"initial value must be +1 or -1, got {params.initial_value}"
        )
    return _tg.GeneratorCumsum(
        initial_time=params.initial_time,
        initial_value=params.initial_value,
        average_up_intensity_function=params.average_up_intensity_function,
        average_down_intensity_function=params.average_down_intensity_function,
        npaths=npaths,
        seed=seed,
        max_batch_bytes=max_batch_bytes,
    )


def make_factory_cumsum(
    npaths: int,
    seed: int | None = None,
    max_batch_bytes: int = ut.DEFAULT_MAX_BATCH_BYTES,
) -> Factory:
    """Make a factory of generators for a 1D telegraph signal.

    Given a NumPy vector of event times, the generator steps through the
    exact two-state Markov transition at each event time. Batch sizes are
    bounded by `max_batch_bytes`.

    Args:
        npaths: The number of paths.
        seed: An optional initial seed for the NumPy random number
            generator; pass an integer for reproducible paths.
        max_batch_bytes: Memory budget for a single batch in bytes. The
            batch size is at most `max_batch_bytes / (ntimes * 8)` paths,
            where `ntimes` is the number of event times. Defaults to 8 MB.

    Returns:
        A factory of generators for a 1D telegraph signal.

    """
    if npaths <= 0:
        raise ValueError(f"number of paths must be positive, got {npaths}")
    if max_batch_bytes <= 0:
        raise ValueError(
            f"max_batch_bytes must be positive, got {max_batch_bytes}"
        )
    return functools.partial(
        _build_generator_cumsum,
        npaths=npaths,
        seed=seed,
        max_batch_bytes=max_batch_bytes,
    )
