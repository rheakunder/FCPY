"""This module implements generators for telegraph signals."""

import dataclasses
from collections import abc

import numba as nb
import numpy as np

from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@nb.njit
def _fill_paths(
    paths: ut.Array,
    uniforms: ut.Array,
    prob_plus_given_plus: ut.Array,
    prob_plus_given_minus: ut.Array,
) -> None:
    """Fill telegraph paths via Markov chain stepping.

    Modifies `paths` in-place. Outer loop over paths, inner loop over
    time steps for cache-friendly access of row-major arrays.

    """
    n, ntimes = paths.shape
    for i in range(n):
        for k in range(ntimes - 1):
            if paths[i, k] > 0.0:
                prob = prob_plus_given_plus[k]
            else:
                prob = prob_plus_given_minus[k]
            paths[i, k + 1] = 1.0 if uniforms[i, k] < prob else -1.0


@dataclasses.dataclass(frozen=True)
class GeneratorCumsum(pg.Generator):
    """Generator of telegraph signal paths using a Markov chain step.

    Paths are generated in batches. At each time step the next state is
    drawn from the exact two-state transition distribution; steps are
    vectorized over the batch. The batch size is determined by
    `max_batch_bytes` and the number of event times: at most
    `max_batch_bytes / (ntimes * 8)` paths are held in memory at once.

    """

    initial_value: float
    r"""The initial value $X(t_0) \in \\{+1, -1\\}$."""

    average_up_intensity_function: ut.FloatArrayFunction
    r"""A function that returns average rates $A_\lambda(t)$ for jumps
    $-1\to+1$ for times $t \geq t_0$."""

    average_down_intensity_function: ut.FloatArrayFunction
    r"""A function that returns average rates $A_\mu(t)$ for jumps
    $+1\to-1$ for times $t \geq t_0$."""

    npaths: int
    """Number of paths to generate."""

    seed: int | None
    """Optional seed for the random number generator."""

    max_batch_bytes: int
    """Memory budget for a single batch in bytes."""

    def generate(
        self,
        event_times: ut.Array,
    ) -> abc.Iterator[ut.Array]:
        ut.validate_event_times(event_times, initial_time=self.initial_time)
        ntimes = len(event_times)
        if ntimes == 1:
            yield from ut.repeat_array(
                np.array([self.initial_value]), self.npaths
            )
            return
        cum_lambda = self.average_up_intensity_function(event_times) * (
            event_times - self.initial_time
        )
        cum_mu = self.average_down_intensity_function(event_times) * (
            event_times - self.initial_time
        )
        d_lambda = np.diff(cum_lambda)
        d_mu = np.diff(cum_mu)
        c = d_lambda + d_mu
        q = np.exp(-c)
        mask = c > 0
        pi_plus = np.full_like(c, fill_value=0.5)
        pi_plus[mask] = d_lambda[mask] / c[mask]
        prob_plus_given_minus = pi_plus * (1.0 - q)
        prob_plus_given_plus = prob_plus_given_minus + q
        batch_size = max(1, self.max_batch_bytes // (ntimes * 8))
        rng = np.random.default_rng(self.seed)
        remaining = self.npaths
        while remaining > 0:
            n = min(batch_size, remaining)
            paths = np.empty((n, ntimes))
            paths[:, 0] = self.initial_value
            uniforms = rng.uniform(size=(n, ntimes - 1))
            _fill_paths(
                paths=paths,
                uniforms=uniforms,
                prob_plus_given_plus=prob_plus_given_plus,
                prob_plus_given_minus=prob_plus_given_minus,
            )
            for path in paths:
                yield path.copy()
            remaining -= n
