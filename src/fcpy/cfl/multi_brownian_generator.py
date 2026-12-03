r"""Generators for multi-dimensional Brownian motion.

This module provides factory functions to construct generators for
multi-dimensional Brownian motion with independent and correlated
components. A $d$-dimensional Brownian motion $X$ evolves as
$$
X(t) = X(t_0) + \int_{t_0}^t \Sigma(s) dB(s),
$$
where $B$ is a $d$-dimensional standard Brownian motion and $\Sigma(t)$ is
a $d \times d$ volatility matrix.

The module contains the following type aliases:

`type Factory = abc.Callable[[Parameters], pg.Generator]`: A factory of
generators for a multi-dimensional Brownian motion with correlated components,
where

- `Parameters`: The parameters of a multi-dimensional Brownian motion with
  correlated components.

- `cfl.process_generator.Generator`: A generator for a multi-dimensional
  Brownian motion with correlated components.

The following implementations are provided:

- `make_factory_eigen`: constructs paths via eigenvalue decomposition of each
  covariance increment.

- `make_factory_cholesky`: constructs paths via Cholesky decomposition of
  each covariance increment.

"""

import dataclasses
import functools
from collections import abc

import numpy as np

from fcpy.cfl import _multi_brownian_generator as _mbg
from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Parameters:
    r"""Parameters of a $d$-dimensional correlated Brownian motion.

    A $d$-dimensional Brownian motion $X$ evolves as
    $$
      X(t) = X(t_0) + \int_{t_0}^t \Sigma(s) dB(s),
    $$
    where $B$ is a $d$-dimensional standard Brownian motion and $\Sigma(t)$ is
    a $d \times d$ volatility matrix. The spot covariance matrix is
    $C(t) = \Sigma(t) \Sigma(t)^T$.
    """

    initial_time: float
    """The initial time $t_0$."""

    initial_values: ut.Array
    r"""The vector of initial values $X(t_0)$; a 1D NumPy array of shape $(d,)$.

    Set to non-writable in `__post_init__`; must be treated as immutable for
    its lifetime.
    """

    average_covariance_function: ut.FloatArrayFunction
    r"""The average covariance function $V$.

    For a 1D array of times $t_1, \dots, t_n$, this callable returns a 3D
    array of shape $(n, d, d)$ containing the average covariance matrices
    $$
      V(t_k) = \frac{1}{t_k-t_0} \int_{t_0}^{t_k} C(s) ds
    $$
    for each time $t_k$.
    """

    def __post_init__(self) -> None:
        """Set `initial_values` to non-writable to enforce immutability."""
        self.initial_values.flags.writeable = False


def _compute_cf(
    times: ut.Array,
    powers: ut.Array,
    params: Parameters,
) -> complex:
    """Compute the CF for a multi-dimensional Brownian motion."""
    mean = np.sum(powers @ params.initial_values, axis=0)
    total_covar = params.average_covariance_function(times) * (
        times[:, None, None] - params.initial_time
    )
    mask = times[None, :, None, None] <= times[:, None, None, None]
    covar = total_covar[None, :] * mask + total_covar[:, None] * (~mask)
    variance = np.einsum("ni,mj,nmij->", powers, powers, covar)
    arg = 1j * mean - 0.5 * variance
    return complex(np.exp(arg))


def make_cf(
    params: Parameters,
) -> ut.ChFunction:
    r"""Make the CF for a multi-dimensional Brownian motion.

    Args:
        params: The parameters of a multi-dimensional Brownian motion with
            correlated components.

    Returns:
        The characteristic function $\phi$ for a $d$-dimensional Brownian
        motion $X$:
        $$
          \phi((t_n), (\lambda_n)) = \mathbb{E}\left[
          \exp\left(i \sum_n \langle \lambda_n, X(t_n)\rangle \right)\right],
          \quad t_n\geq t_0, \; \lambda_n \in \mathbb{R}^d,
        $$
        where $\langle x, y\rangle$ is the scalar product on $\mathbb{R}^d$.

    """
    return functools.partial(_compute_cf, params=params)


type Factory = abc.Callable[[Parameters], pg.Generator]
"""A factory of generators for correlated Brownian motions."""


def _build_generator_eigen(
    params: Parameters,
    npaths: int,
    seed: int | None,
    max_batch_bytes: int,
) -> pg.Generator:
    """Build a generator for multi-Brownian motions via eigendecomposition."""
    return _mbg.GeneratorEigh(
        initial_time=params.initial_time,
        initial_values=params.initial_values,
        average_covariance_function=params.average_covariance_function,
        npaths=npaths,
        seed=seed,
        max_batch_bytes=max_batch_bytes,
    )


def make_factory_eigen(
    npaths: int,
    seed: int | None = None,
    max_batch_bytes: int = ut.DEFAULT_MAX_BATCH_BYTES,
) -> Factory:
    """Make a factory of generators for correlated Brownian motions.

    Given a NumPy vector of event times, the generator is constructed by
    applying eigenvalue decomposition to each covariance increment and
    multiplying scaled eigenvectors by standard normals. Batch sizes are
    bounded by `max_batch_bytes`.

    Args:
        npaths: The number of paths.
        seed: An optional initial seed for the NumPy random number generator;
            pass an integer for reproducible paths.
        max_batch_bytes: Memory budget for a single batch in bytes. The batch
            size is at most `max_batch_bytes / (ntimes * d * 8)` paths, where
            `ntimes` is the number of event times and `d` is the dimension.
            Defaults to 8 MB.

    Returns:
        A factory of generators for a multi-dimensional Brownian motion with
        correlated components.

    """
    if npaths <= 0:
        raise ValueError(f"number of paths must be positive, got {npaths}")
    if max_batch_bytes <= 0:
        raise ValueError(
            f"max_batch_bytes must be positive, got {max_batch_bytes}"
        )
    return functools.partial(
        _build_generator_eigen,
        npaths=npaths,
        seed=seed,
        max_batch_bytes=max_batch_bytes,
    )


def _build_generator_cholesky(
    params: Parameters,
    npaths: int,
    seed: int | None,
    max_batch_bytes: int,
) -> pg.Generator:
    """Build a generator for correlated Brownian motions via Cholesky."""
    return _mbg.GeneratorCholesky(
        initial_time=params.initial_time,
        initial_values=params.initial_values,
        average_covariance_function=params.average_covariance_function,
        npaths=npaths,
        seed=seed,
        max_batch_bytes=max_batch_bytes,
    )


def make_factory_cholesky(
    npaths: int,
    seed: int | None = None,
    max_batch_bytes: int = ut.DEFAULT_MAX_BATCH_BYTES,
) -> Factory:
    """Make a factory of generators for correlated Brownian motions.

    Given a NumPy vector of event times, the generator is constructed by
    applying Cholesky decomposition to each covariance increment and
    multiplying the factor by standard normals. Batch sizes are bounded
    by `max_batch_bytes`.

    Args:
        npaths: The number of paths.
        seed: An optional initial seed for the NumPy random number generator;
            pass an integer for reproducible paths.
        max_batch_bytes: Memory budget for a single batch in bytes. The batch
            size is at most `max_batch_bytes / (ntimes * d * 8)` paths, where
            `ntimes` is the number of event times and `d` is the dimension.
            Defaults to 8 MB.

    Returns:
        A factory of generators for a multi-dimensional Brownian motion with
        correlated components.

    """
    if npaths <= 0:
        raise ValueError(f"number of paths must be positive, got {npaths}")
    if max_batch_bytes <= 0:
        raise ValueError(
            f"max_batch_bytes must be positive, got {max_batch_bytes}"
        )
    return functools.partial(
        _build_generator_cholesky,
        npaths=npaths,
        seed=seed,
        max_batch_bytes=max_batch_bytes,
    )


def make_independent_generator(
    params: abc.Sequence[bg.Parameters],
    brownian_factory: bg.Factory,
) -> pg.Generator:
    """Construct a generator for Brownian motion with independent components.

    Each component is produced by calling `brownian_factory` with the
    corresponding element of `params`.

    Args:
        params: Per-component parameters; one `bg.Parameters` per dimension.
        brownian_factory: Factory for 1D Brownian motion.

    Returns:
        A generator that produces paths of Brownian motion with independent
        components.

    """
    generators = [brownian_factory(p) for p in params]
    return pg.transform(
        generators=generators, inner_time_func=None, outer_ufunc=np.copy
    )
