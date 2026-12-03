r"""Utilities module for cfl.

The module provides the following utility functions:

`get_expm1_ratio(arg)`: compute `np.expm1(arg) / arg` with fill value `1.0`
  for `arg` near 0.

`repeat_array(arr, n)`: yield `arr.copy()` exactly `n` times.

The module contains the following type aliases:

`type Array = npt.NDArray[np.floating]`: NumPy array of floats.

`type ArrayFunction = abc.Callable[[Array], Array]`: a mapping between NumPy
    arrays.

`type ComplexOrArray = complex | npt.NDArray[np.complexfloating]`: A complex
    number or a NumPy array of complex numbers.

`type ChFunction = abc.Callable[[Array, Array], complex]`, where

- first argument (`Array`) is a strictly increasing NumPy array of times
  $(t_k)$ of shape `(ntimes,)`.

- second argument (`Array`) is a NumPy array of powers $(\lambda_{kl})$ of
  shape `(ntimes,)` if $d=1$ and `(ntimes, d)` if $d > 1$.

- The function returns the value of a characteristic function which is a
  complex number.

`type FloatArrayFunction = abc.Callable[[FloatOrArray], Array]`: a mapping
    taking a float or NumPy array and returning a NumPy array.

`type FloatOrArray = float | np.floating | npt.NDArray[np.floating]`: a float
    or NumPy array of floats.

`type IntArray = npt.NDArray[np.integer]`: a NumPy array of integers.

`type IntOrArray = int | np.integer | npt.NDArray[np.integer]`: an int or
    NumPy array of integers.
"""

from collections import abc

import numpy as np
import numpy.typing as npt

# types
type Array = npt.NDArray[np.floating]
"""A NumPy array of floats."""

type ArrayFunction = abc.Callable[[Array], Array]
"""A function that maps NumPy array into NumPy array."""

type ComplexOrArray = complex | npt.NDArray[np.complexfloating]
"""A complex number or a NumPy array of complex numbers."""

type ChFunction = abc.Callable[[Array, Array], complex]
"""The type of a characteristic function of a stochastic process.

It follows the pattern (times, powers) -> complex.
"""

type FloatOrArray = float | np.floating | npt.NDArray[np.floating]
"""A float or NumPy array of floats."""

type IntArray = npt.NDArray[np.integer]
"""A NumPy array of integers."""

type IntOrArray = int | np.integer | npt.NDArray[np.integer]
"""An int or NumPy array of integers."""

type FloatArrayFunction = abc.Callable[[FloatOrArray], Array]
"""A function that takes a float or NumPy array and returns a NumPy array."""


DEFAULT_MAX_BATCH_BYTES: int = 8 * 1024 * 1024
"""Default memory budget per batch for batch generators (8 MB)."""


def get_expm1_ratio(arg: Array) -> Array:
    """Compute `np.expm1(arg) / arg` with fill value `1.0` for `arg` near 0."""
    mask = ~np.isclose(arg, 0.0)
    result = np.ones_like(arg)
    result[mask] = np.expm1(arg[mask]) / arg[mask]
    return result


def repeat_array(arr: Array, n: int) -> abc.Iterator[Array]:
    """Yield `arr.copy()` exactly `n` times.

    Args:
        arr: A NumPy array to repeat.
        n: Number of times to yield the array.

    Yields:
        A copy of `arr` on each iteration.

    """
    for _ in range(n):
        yield arr.copy()


def validate_event_times(event_times: Array, initial_time: float) -> None:
    """Validate a NumPy array of event times.

    Args:
        event_times: NumPy array of event times to validate.
        initial_time: The initial time.

    Raises:
        ValueError: If `event_times` is not 1-dimensional, if
            `event_times[0]` does not equal `initial_time`, or if
            `event_times` is not strictly increasing.
    """
    if event_times.ndim != 1:
        raise ValueError("event_times must be a 1-dimensional array")
    if event_times[0] != initial_time:
        raise ValueError(
            f"event_times[0]={event_times[0]} must equal "
            f"initial_time={initial_time}"
        )
    if not np.all(np.diff(event_times) > 0):
        raise ValueError("event_times must be strictly increasing")


def get_gaps(bridge_indices: IntArray, max_idx: int) -> IntArray:
    """Compute gaps between bridge points for path filling.

    Identifies intervals (left, right) between bridge indices where
    intermediate points need to be filled during bridge construction.

    Args:
        bridge_indices: Strictly increasing NumPy array of bridge point indices;
            `0 < bridge_indices[0]` and `bridge_indices[-1] <= max_idx`.
        max_idx: Maximal index of event times.

    Returns:
        Array of shape (n, 2) of (left, right) index pairs where
        right - left > 1, requiring intermediate fills.

    """
    assert len(bridge_indices) > 0
    assert bridge_indices[-1] <= max_idx
    assert bridge_indices[0] > 0
    endpoints = np.concatenate(([0], bridge_indices))
    if bridge_indices[-1] < max_idx:
        endpoints = np.append(endpoints, max_idx)
    lefts, rights = endpoints[:-1], endpoints[1:]
    mask = rights - lefts > 1
    if not np.any(mask):
        return np.empty((0, 2), dtype=bridge_indices.dtype)
    return np.column_stack([lefts[mask], rights[mask]])
