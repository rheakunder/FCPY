"""An interface for a generator of a stochastic process.

This module defines the `Generator` abstract base class, which serves as
a blueprint for generating stochastic processes.  The module also provides
the `transform` utility function for making new process generators and the
`eval_cf` function for Monte Carlo estimation of full characteristic functions.
"""

import abc
import collections.abc
from dataclasses import dataclass

import numpy as np

from fcpy.cfl import utils as ut


@dataclass(frozen=True)
class Generator(abc.ABC):
    """Abstract base class for a stochastic process generator."""

    initial_time: float
    """The initial time of the process. It must match the first element of
    any vector of `event_times` passed to the `generate` function.
    """

    @abc.abstractmethod
    def generate(
        self, event_times: ut.Array
    ) -> collections.abc.Iterator[ut.Array]:
        """Generate process paths for given event times.

        Args:
            event_times: Strictly increasing sequence of times at which to
                generate process values. The first element must equal
                `self.initial_time`. It must be a NumPy array of dimension 1.

        Yields:
            Array with shape `(ntimes,)` if $d=1$ and shape `(ntimes, d)` if
            $d>1$, where `ntimes = len(event_times)` and `d` is the process
            dimension. Each yielded path represents one simulated trajectory.

        Notes:
            Each yielded NumPy array must be a fresh allocation. Callers may
            retain yielded paths without copying.

        """


@dataclass(frozen=True)
class _TransformGenerators(Generator):
    """Transform multiple process generators into a single generator."""

    generators: tuple[Generator, ...]
    inner_time_func: ut.ArrayFunction | None
    outer_ufunc: ut.ArrayFunction

    def generate(
        self,
        event_times: ut.Array,
    ) -> collections.abc.Iterator[ut.Array]:
        """Generate transformed process paths for given event times."""
        ut.validate_event_times(event_times, initial_time=self.initial_time)
        ntimes = len(event_times)
        paths_iter = [
            generator.generate(event_times) for generator in self.generators
        ]
        components = []
        ncols = 0
        if self.inner_time_func:
            time_path = self.inner_time_func(event_times).reshape(ntimes, -1)
            components.append(time_path)
            ncols += time_path.shape[1]
        slices = []
        for path_iter in paths_iter:
            path = next(path_iter).reshape(ntimes, -1)
            components.append(path)
            width = path.shape[1]
            slices.append(slice(ncols, ncols + width))
            ncols += width
        in_path = np.hstack(components)
        yield self.outer_ufunc(in_path)
        for paths in zip(*paths_iter):
            for slc, path in zip(slices, paths):
                in_path[:, slc] = path.reshape(ntimes, -1)
            yield self.outer_ufunc(in_path)


def transform(
    generators: collections.abc.Sequence[Generator],
    inner_time_func: ut.ArrayFunction | None,
    outer_ufunc: ut.ArrayFunction,
) -> Generator:
    """Creates a new process generator by transforming existing generators.

    This function acts as a factory, creating a new `Generator` that combines
    and transforms the outputs of one or more input generators.  The
    transformation consists of two steps:

    1. `inner_time_func` constructs the deterministic time-dependent columns.

    2. New paths from `generators`, combined with the deterministic columns,
       are transformed into the new path by `outer_ufunc`. For maximal
       efficiency, `outer_ufunc` should use only NumPy universal functions.

    The input to `outer_ufunc` is structured as a 2D array with columns:

    - `[time_cols | gen0_cols | gen1_cols | ...]` if `inner_time_func` is
      provided.

    - `[gen0_cols | gen1_cols | ...]`, otherwise.

    The `time_cols` contain deterministic time-dependent values, and
    `gen*_cols` hold the dynamic paths from each generator in sequence.

    Args:
        generators: A sequence of process generators to transform. All
            generators must have the same `initial_time`.
        inner_time_func: An optional callable that produces deterministic,
            path-independent data. It receives the `event_times` array of shape
            `(ntimes,)` and returns a 2D NumPy array of shape `(ntimes,
            d_inner)`. This data is computed only once and concatenated with
            the paths from the input `generators`. If `None`, then no
            deterministic data is added.
        outer_ufunc: A callable that computes a new process path from a table
            of inputs. The table consists of columns from `inner_time_func` (if
            any) and columns from the paths of the input generators. This
            function should be implemented using only NumPy universal
            functions (ufunc) for performance. It must return a fresh array at
            every call.

    Returns:
        A new `Generator` that combines paths from multiple process generators
        and applies a transformation function to produce new process paths.

    """
    if not generators:
        raise ValueError("The `generators` sequence must not be empty.")
    initial_time = generators[0].initial_time
    if not all(
        generator.initial_time == initial_time for generator in generators[1:]
    ):
        raise ValueError("All generators must have the same `initial_time`.")
    gens: tuple[Generator, ...] = tuple(generators)
    return _TransformGenerators(
        initial_time=initial_time,
        generators=gens,
        inner_time_func=inner_time_func,
        outer_ufunc=outer_ufunc,
    )


def eval_cf(
    generator: Generator, times: ut.Array, powers: ut.Array
) -> tuple[complex, float, int]:
    r"""Estimate the characteristic function of a process from its generator.

    The characteristic function of a $d$-dimensional stochastic process $X$
    has the form:
    $$
     \phi((t_k),(\lambda_{kl})) =
     \mathbb{E}\left[\exp\left(i \sum_{kl} \lambda_{kl} X_l(t_k)\right)\right]
    $$
    The function can be used for testing of generators for stochastic processes
    with known characteristic functions.

    Args:
        generator: A generator for a $d$-dimensional process $X$.
        times: A strictly increasing NumPy array of times $(t_k)$ of shape
            `(ntimes,)`. We must have `times[0] >= generator.initial_time`.
        powers: A NumPy array of powers $(\lambda_{kl})$ for characteristic
            function of shape `(ntimes,)` if $d=1$ and `(ntimes,d)` if $d>1$.

    Returns:
        The tuple containing:

        1. The MC estimate $\hat{\phi}$ of the characteristic function
           $\phi$.
        2. The MC estimate $\hat{\sigma}$ of the standard deviation of
           $|\hat{\phi}-\phi|$. We use the formula:
           $$
             \hat{\sigma}^2 = \frac{1 - |\hat{\phi}|^2}{n}.
           $$
        3. The number of paths $n$ produced by the generator.

    """
    idx = 0
    if times[0] > generator.initial_time:
        times = np.insert(times, obj=0, values=generator.initial_time)
        idx = 1
    path_iter = generator.generate(times)
    sum_val = 0j
    count = 0
    for path in path_iter:
        sum_val += np.exp(1j * np.sum(powers * path[idx:]))
        count += 1
    mean_val = sum_val / count
    std_val = np.sqrt(np.abs((1.0 - np.abs(mean_val) ** 2) / count))
    return (mean_val, std_val, count)
