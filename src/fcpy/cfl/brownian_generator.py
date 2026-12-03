r"""Generators for Brownian motion and its bridges.

This module provides factory functions for generators of a 1D Brownian motion
and its bridges. A Brownian motion $X$ evolves as
$$
X(t) = X(t_0) + \int_{t_0}^t \sigma(s)dB(s),
$$
where $t_0$ is an initial time, $X(t_0)$ is an initial value, $\sigma(s)$ is
a deterministic volatility function, and $B$ is a standard Brownian motion.

The module contains the following type aliases:

`type Factory = abc.Callable[[Parameters], pg.Generator]`: A factory of
generators for a 1D Brownian motion. Two implementations are provided:

- `make_factory_bridges`: constructs paths using Brownian bridge
  fillings.

- `make_factory_bridges_qmc`: constructs paths using a hybrid
  QMC/pseudo-random scheme. For every path, the first `min(nsobol_dims, d)`
  normals in breadth-first search (BFS) order — terminal value first, then
  fill levels by decreasing variance — use a scrambled Sobol sequence; the
  remaining normals use standard pseudo-random.

- `make_factory_cumsum`: constructs paths using cumulative sums of independent
  Gaussians.

`type BridgesFactory = abc.Callable[[Parameters, ut.Array], pg.Generator]`: A
factory of generators for 1D Brownian bridges. A Brownian bridge $X$ with
bridges $(t_n,x_n)$ is a Brownian motion $Y$ conditioned on $Y(t_n) = x_n$.

- `Parameters`: The parameters of a Brownian motion.

- `ut.Array`: A table `(bridge_time, bridge_value)`. The column of bridge times
  is strictly increasing, with its first element greater than the initial time.

- `pg.Generator`: A generator of 1D Brownian bridges.

"""

import dataclasses
import functools
from collections import abc

import numpy as np

from fcpy.cfl import _brownian_generator as _bg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Parameters:
    r"""Parameters of a 1D Brownian motion with time-dependent volatility.

    A Brownian motion $X$ evolves as
    $$
      X(t) = X(t_0) + \int_{t_0}^t \sigma(s)dB(s),
    $$
    where $t_0$ is the initial time, $X(t_0)$ is the initial value, $\sigma(s)$
    is a deterministic volatility function, and $B$ is a standard Brownian
    motion.
    """

    initial_time: float
    """The initial time $t_0$."""

    initial_value: float
    """The initial value $X(t_0)$."""

    average_variance_function: ut.FloatArrayFunction
    r"""A function that returns average variances
    $$
      V(t) = \frac{1}{t-t_0} \int_{t_0}^t \sigma^2(s) ds
    $$
    for times $t$ such that $t\geq t_0$.
    """


def _compute_cf(
    times: ut.Array, powers: ut.Array, params: Parameters
) -> complex:
    """Compute the CF for 1D Brownian motion."""
    mean = params.initial_value * np.sum(powers)
    variances = params.average_variance_function(times) * (
        times - params.initial_time
    )
    min_vars = np.minimum(variances[:, None], variances[None, :])
    variance = powers @ min_vars @ powers
    return complex(np.exp(1j * mean - 0.5 * variance))


def make_cf(params: Parameters) -> ut.ChFunction:
    r"""Make the characteristic function for a 1D Brownian motion.

    Args:
        params: The parameters of a Brownian motion.

    Returns:
        The characteristic function $\phi$ of a 1D Brownian motion $X$:
        $$
          \phi((t_n), (\lambda_n)) = \mathbb{E}\left[
          \exp\left(i \sum_n \lambda_n X(t_n)\right)\right]
        $$

    """
    return functools.partial(_compute_cf, params=params)


type Factory = abc.Callable[[Parameters], pg.Generator]
"""A factory of generators for a 1D Brownian motion."""


def _build_generator_bridges(
    params: Parameters,
    npaths: int,
    seed: int | None,
    max_batch_bytes: int,
) -> pg.Generator:
    """Build a generator of a 1D Brownian motion using bridge fillings."""
    return _bg.GeneratorBridges(
        initial_time=params.initial_time,
        initial_value=params.initial_value,
        average_variance_function=params.average_variance_function,
        npaths=npaths,
        seed=seed,
        max_batch_bytes=max_batch_bytes,
    )


def make_factory_bridges(
    npaths: int,
    seed: int | None = None,
    max_batch_bytes: int = ut.DEFAULT_MAX_BATCH_BYTES,
) -> Factory:
    """Make a factory of generators for a 1D Brownian motion.

    Given a NumPy vector of event times, the generator is constructed using
    bridge fillings. Batch sizes are bounded by `max_batch_bytes`.

    Args:
        npaths: The number of paths.
        seed: An optional initial seed for the NumPy random number generator;
            pass an integer for reproducible paths.
        max_batch_bytes: Memory budget for a single batch in bytes. The batch
            size is at most `max_batch_bytes / (ntimes * 8)` paths, where
            `ntimes` is the number of event times. Defaults to 8 MB.

    Returns:
        A factory of generators for a 1D Brownian motion.

    """
    if npaths <= 0:
        raise ValueError(f"number of paths must be positive, got {npaths}")
    if max_batch_bytes <= 0:
        raise ValueError(
            f"max_batch_bytes must be positive, got {max_batch_bytes}"
        )
    return functools.partial(
        _build_generator_bridges,
        npaths=npaths,
        seed=seed,
        max_batch_bytes=max_batch_bytes,
    )


def _build_generator_cumsum(
    params: Parameters,
    npaths: int,
    seed: int | None,
    max_batch_bytes: int,
) -> pg.Generator:
    """Build a generator of a 1D Brownian motion using cumulative sums."""
    return _bg.GeneratorCumsum(
        initial_time=params.initial_time,
        initial_value=params.initial_value,
        average_variance_function=params.average_variance_function,
        npaths=npaths,
        seed=seed,
        max_batch_bytes=max_batch_bytes,
    )


def make_factory_cumsum(
    npaths: int,
    seed: int | None = None,
    max_batch_bytes: int = ut.DEFAULT_MAX_BATCH_BYTES,
) -> Factory:
    """Make a factory of generators for a 1D Brownian motion.

    Given a NumPy vector of event times, the generator is constructed using
    cumulative sums of independent Gaussians. Batch sizes are bounded by
    `max_batch_bytes`.

    Args:
        npaths: The number of paths.
        seed: An optional initial seed for the NumPy random number generator;
            pass an integer for reproducible paths.
        max_batch_bytes: Memory budget for a single batch in bytes. The batch
            size is at most `max_batch_bytes / (ntimes * 8)` paths, where
            `ntimes` is the number of event times. Defaults to 8 MB.

    Returns:
        A factory of generators for a 1D Brownian motion.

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


def _build_generator_bridges_qmc(
    params: Parameters,
    npaths: int,
    seed: int | None,
    max_batch_bytes: int,
    nsobol_dims: int,
) -> pg.Generator:
    """Build a generator of a 1D Brownian motion using QMC bridge fillings."""
    return _bg.GeneratorBridgesQMC(
        initial_time=params.initial_time,
        initial_value=params.initial_value,
        average_variance_function=params.average_variance_function,
        npaths=npaths,
        seed=seed,
        max_batch_bytes=max_batch_bytes,
        nsobol_dims=nsobol_dims,
    )


def make_factory_bridges_qmc(
    npaths: int,
    seed: int | None = None,
    max_batch_bytes: int = ut.DEFAULT_MAX_BATCH_BYTES,
    nsobol_dims: int = 32,
) -> Factory:
    """Make a factory of generators for a 1D Brownian motion using QMC.

    For every path, the first `min(nsobol_dims, d)` normals — in
    BFS order (terminal value first, then fill levels by decreasing
    variance) — are drawn from a scrambled Sobol sequence; the
    remaining normals use a standard pseudo-random generator. Paths
    are generated in batches bounded by `max_batch_bytes`.

    Args:
        npaths: The number of paths.
        seed: An optional seed for both the scrambled Sobol sequence
            and the pseudo-random generator.
        max_batch_bytes: Memory budget for a single batch in bytes. The
            batch size is at most `max_batch_bytes / (ntimes * 8)`
            paths, where `ntimes` is the number of event times. Default: 8 MB.
        nsobol_dims: Number of leading bridge normals per path drawn from
            Sobol. Remaining `d - nsobol_dims` normals use pseudo-random.
            Defaults to 32.

    Returns:
        A factory of generators for a 1D Brownian motion.

    """
    if npaths <= 0:
        raise ValueError(f"number of paths must be positive, got {npaths}")
    if max_batch_bytes <= 0:
        raise ValueError(
            f"max_batch_bytes must be positive, got {max_batch_bytes}"
        )
    if nsobol_dims <= 0:
        raise ValueError(f"nsobol_dims must be positive, got {nsobol_dims}")
    return functools.partial(
        _build_generator_bridges_qmc,
        npaths=npaths,
        seed=seed,
        max_batch_bytes=max_batch_bytes,
        nsobol_dims=nsobol_dims,
    )


type BridgesFactory = abc.Callable[[Parameters, ut.Array], pg.Generator]
"""A factory of generators for 1D Brownian bridges."""


def _build_bridges_generator(
    params: Parameters,
    bridges: ut.Array,
    npaths: int,
    seed: int | None,
    max_batch_bytes: int,
) -> pg.Generator:
    """Build a generator of 1D Brownian bridges."""
    if len(bridges) == 0:
        raise ValueError("bridge times and bridge values must be non-empty")
    if bridges.ndim != 2 or bridges.shape[1] != 2:
        raise ValueError("bridges must be a 2D array with shape (n, 2)")
    if bridges[0, 0] <= params.initial_time:
        raise ValueError("first bridge time must be greater than initial time")
    if not np.all(bridges[:-1, 0] < bridges[1:, 0]):
        raise ValueError("bridge times must be strictly increasing")
    return _bg.BridgesGenerator(
        initial_time=params.initial_time,
        initial_value=params.initial_value,
        average_variance_function=params.average_variance_function,
        bridge_times=bridges[:, 0],
        bridge_values=bridges[:, 1],
        npaths=npaths,
        seed=seed,
        max_batch_bytes=max_batch_bytes,
    )


def make_bridges_factory(
    npaths: int,
    seed: int | None = None,
    max_batch_bytes: int = ut.DEFAULT_MAX_BATCH_BYTES,
) -> BridgesFactory:
    """Make a factory of generators for 1D Brownian bridges.

    Paths are generated in batches bounded by `max_batch_bytes`.

    Args:
        npaths: The number of paths.
        seed: An optional initial seed for the NumPy random number generator;
            pass an integer for reproducible paths.
        max_batch_bytes: Memory budget for a single batch in bytes. The batch
            size is at most `max_batch_bytes / (ntimes * 8)` paths, where
            `ntimes` is the number of merged event and bridge times.
            Defaults to 8 MB.

    Returns:
        A factory of generators for 1D Brownian bridges.

    """
    if npaths <= 0:
        raise ValueError(f"number of paths must be positive, got {npaths}")
    if max_batch_bytes <= 0:
        raise ValueError(
            f"max_batch_bytes must be positive, got {max_batch_bytes}"
        )
    return functools.partial(
        _build_bridges_generator,
        npaths=npaths,
        seed=seed,
        max_batch_bytes=max_batch_bytes,
    )
