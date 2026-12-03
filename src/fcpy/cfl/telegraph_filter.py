r"""A filter for telegraph signals observed under Gaussian noise.

The **signal** $\theta(t) = a Y(t)$ where $a > 0$ is the gain coefficient
and $Y$ is a telegraph signal on $\\{+1,-1\\}$ that jumps $-1\to+1$ with
constant rate $\lambda \geq 0$ and $+1\to-1$ with constant rate $\mu \geq 0$.
The **observation** process $X$ evolves as
$$
  dX(t) = \theta(t)\,dt + dB(t),
$$
where $B$ is a standard Brownian motion independent of $Y$.

The module contains the following type alias:

`type FilterFunction = abc.Callable[[Array], tuple[Array, Array]]`: a function
mapping a two-dimensional NumPy array $(t_n, X(t_n))$ of shape `(N+1, 2)` to
a pair of one-dimensional arrays $(\hat{\theta}(t_n), \sqrt{\gamma(t_n)})$
of shape `(N+1,)` each, where $\hat{\theta}(t_n)$ are the filter estimates
and $\sqrt{\gamma(t_n)}$ are the standard deviations of the filtering error.

"""

import dataclasses
import functools
from collections import abc

import numba as nb
import numpy as np

from fcpy.cfl import utils as ut

type FilterFunction = abc.Callable[[ut.Array], tuple[ut.Array, ut.Array]]
"""A telegraph filter function."""


@dataclasses.dataclass(frozen=True)
class Parameters:
    r"""Parameters of the telegraph filter.

    The signal $\theta(t) = a Y(t)$ where $Y$ is a telegraph signal on
    $\\{+1,-1\\}$ that jumps $-1\to+1$ with constant rate $\lambda \geq 0$
    and $+1\to-1$ with constant rate $\mu \geq 0$, independent of the
    observation noise.

    """

    lam: float
    r"""The jump rate $\lambda \geq 0$ for transitions $-1\to+1$."""

    mu: float
    r"""The jump rate $\mu \geq 0$ for transitions $+1\to-1$."""

    gain: float
    r"""The gain coefficient $a > 0$."""

    initial_time: float
    """The initial time $t_0$."""

    initial_value: float
    r"""The initial filter value $\hat{\theta}(t_0) \in [-a, a]$."""


@nb.njit
def _telegraph_recurrence(
    time_diffs: ut.Array,
    state_diffs: ut.Array,
    lam: float,
    mu: float,
    gain: float,
    state0: float,
) -> ut.Array:
    """Euler-Maruyama recurrence for the telegraph filter."""
    n = time_diffs.size
    state = np.empty(n + 1, dtype=time_diffs.dtype)
    state[0] = state0
    for k in range(n):
        dt = time_diffs[k]
        dx = state_diffs[k]
        th = state[k]
        gamma = gain * gain - th * th
        alpha = (
            th
            + (gain * (lam - mu) - (lam + mu) * th) * dt
            + gamma * (dx - th * dt)
        )
        state[k + 1] = min(gain, max(-gain, alpha))
    return state


def _compute_telegraph_filter(
    dataset: ut.Array,
    lam: float,
    mu: float,
    gain: float,
    initial_value: float,
) -> tuple[ut.Array, ut.Array]:
    """Compute telegraph filter estimates and standard deviations."""
    diffs = np.diff(dataset, axis=0)
    time_diffs, state_diffs = diffs[:, 0], diffs[:, 1]
    estimates: ut.Array = _telegraph_recurrence(
        time_diffs, state_diffs, lam, mu, gain, initial_value
    )
    std_devs: ut.Array = np.sqrt(np.maximum(0.0, gain * gain - estimates**2))
    return estimates, std_devs


def make_telegraph_filter(params: Parameters) -> FilterFunction:
    r"""Construct a telegraph signal filter.

    The **signal** $\theta(t) = a Y(t)$ where $a > 0$ is the gain coefficient
    and $Y$ is a telegraph signal on $\\{+1,-1\\}$ that jumps $-1\to+1$ with
    constant rate $\lambda \geq 0$ and $+1\to-1$ with constant rate
    $\mu \geq 0$. The **observation** process $X$ evolves as
    $$
      dX(t) = \theta(t)\,dt + dB(t),
    $$
    where $B$ is a standard Brownian motion independent of $Y$.

    The **filtering variance** satisfies
    $\gamma(t) = a^2 - \hat{\theta}^2(t)$.
    The filter $\hat{\theta}$ solves the SDE
    $$
      d\hat{\theta}(t)
      = \bigl[a(\lambda-\mu) - (\lambda+\mu)\hat{\theta}(t)\bigr]dt
        + \bigl(a^2-\hat{\theta}^2(t)\bigr)
          \bigl[dX(t) - \hat{\theta}(t)\,dt\bigr].
    $$

    Given discrete observations at $t_0 < t_1 < \cdots < t_N$, the function
    returns the Euler--Maruyama approximation. Setting
    $\gamma_n = a^2 - \hat{\theta}^2(t_n)$:
    $$
      \begin{align*}
      \alpha(t_{n+1})
      &= \hat{\theta}(t_n)
        + \bigl[a(\lambda-\mu)
          - (\lambda+\mu)\hat{\theta}(t_n)\bigr](t_{n+1}-t_n) \\
      &\quad + \gamma_n
        \bigl[X(t_{n+1}) - X(t_n) - \hat{\theta}(t_n)(t_{n+1}-t_n)\bigr], \\
      \hat{\theta}(t_{n+1})
      &= \operatorname{clip}(\alpha(t_{n+1}), -a, a).
      \end{align*}
    $$

    Args:
        params: The parameters of the signal and filter:

            - `params.lam`: the jump rate $\lambda \geq 0$ for $-1\to+1$,
            - `params.mu`: the jump rate $\mu \geq 0$ for $+1\to-1$,
            - `params.gain`: the gain coefficient $a > 0$,
            - `params.initial_time`: the initial time $t_0$,
            - `params.initial_value`: the initial filter value
              $\hat{\theta}(t_0) \in [-a, a]$.

    Returns:
        A function mapping a two-dimensional NumPy array $(t_n, X(t_n))$ of
        shape `(N+1, 2)` to a pair of one-dimensional arrays
        $(\hat{\theta}(t_n), \sqrt{\gamma(t_n)})$ of shape `(N+1,)` each.

    """
    if not (-params.gain <= params.initial_value <= params.gain):
        raise ValueError(
            f"initial_value={params.initial_value!r} is outside "
            f"[-gain, gain] = [{-params.gain!r}, {params.gain!r}]"
        )
    return functools.partial(
        _compute_telegraph_filter,
        lam=params.lam,
        mu=params.mu,
        gain=params.gain,
        initial_value=params.initial_value,
    )
