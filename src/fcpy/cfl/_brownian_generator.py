"""This module implements generators for Brownian motion."""

import bisect
import dataclasses
import math
from collections import abc

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut

# Clip uniform samples away from 0 and 1 before applying ndtri to avoid ±inf.
_SOBOL_CLIP: float = np.finfo(np.float64).tiny


def get_filling_values(
    variances: ut.Array, idx_left: int, idx_right: int
) -> tuple[int, float, float]:
    """Calculate parameters needed to fill an intermediate point.

    Given an increasing sequence of cumulative variances and two
    indices (left and right), this function finds an intermediate index
    `idx` between `idx_left` and `idx_right` such that `variances[idx]` is the
    first value not less than the midpoint of `var_left` and `var_right`.

    It returns a tuple `(idx, wt, std)` where `idx` is the index to fill, `wt`
    is the interpolation weight, and `std` is the conditional standard
    deviation of the midpoint. They are used in the bridge formula::

        path[idx] = (
            wt * path[idx_left] + (1 - wt) * path[idx_right] + std * normal
        )

    Args:
        variances: Increasing sequence of cumulative variances.
        idx_left: Index of the left endpoint.
        idx_right: Index of the right endpoint.

    Returns:
        The tuple `(idx, wt, std)`: `idx` is the index to fill, `wt` is the
        interpolation weight, and `std` is the conditional standard deviation.

    """
    assert idx_left + 1 < idx_right
    var_left = variances[idx_left]
    var_right = variances[idx_right]
    if var_left < var_right:
        idx = bisect.bisect_left(
            variances,
            0.5 * (var_left + var_right),
            lo=idx_left + 1,
            hi=idx_right - 1,
        )
        var = variances[idx]
        wt = (var_right - var) / (var_right - var_left)
        assert idx_left < idx < idx_right
        assert var_left < var < var_right
        var_extra = wt * (1.0 - wt) * (var_right - var_left)
        std: float = math.sqrt(var_extra)
    else:
        assert var_left == var_right
        idx, wt, std = idx_left + 1, 1.0, 0.0
    return (idx, wt, std)


type FillingLevels = list[
    tuple[ut.IntArray, ut.IntArray, ut.IntArray, ut.Array, ut.Array]
]
"""BFS levels for vectorized bridge filling.

Each level is a tuple `(idxs, lefts, rights, wts, stds)` of equal-length
arrays. All fills within a level are mutually independent and can be
applied in a single vectorized operation.
"""


def get_filling_levels(
    variances: ut.Array, gaps: list[tuple[int, int]]
) -> FillingLevels:
    """Build filling levels using BFS for vectorized bridge construction.

    Fills are organized into BFS levels; all fills within a level are
    mutually independent and can be applied as a single vectorized operation.

    Args:
        variances: Increasing (non-decreasing) variance sequence.
        gaps: List of (left, right) index pairs to fill at the first level.

    Returns:
        A list of levels; each level is a tuple `(idxs, lefts, rights, wts,
        stds)` of equal-length arrays for all independent fills at that level.

    """
    levels: FillingLevels = []
    current_gaps = gaps
    while current_gaps:
        next_gaps: list[tuple[int, int]] = []
        idxs, lefts, rights, wts, stds = [], [], [], [], []
        for idx_left, idx_right in current_gaps:
            assert idx_right - idx_left > 1
            idx, wt, std = get_filling_values(
                variances=variances,
                idx_left=idx_left,
                idx_right=idx_right,
            )
            idxs.append(idx)
            lefts.append(idx_left)
            rights.append(idx_right)
            wts.append(wt)
            stds.append(std)
            if idx - idx_left > 1:
                next_gaps.append((idx_left, idx))
            if idx_right - idx > 1:
                next_gaps.append((idx, idx_right))
        levels.append(
            (
                np.array(idxs, dtype=np.intp),
                np.array(lefts, dtype=np.intp),
                np.array(rights, dtype=np.intp),
                np.array(wts),
                np.array(stds),
            )
        )
        current_gaps = next_gaps
    return levels


def fill_paths_levels(
    paths: ut.Array,
    filling_levels: FillingLevels,
    normals: ut.Array,
) -> None:
    """Fill a batch of Brownian bridge paths level by level.

    Processes each BFS level with a single vectorized NumPy operation
    across both the batch and all fills in the level. All fills within
    a level are independent.

    Args:
        paths: Batch of paths, shape `(n, ntimes)`, modified in-place.
        filling_levels: List of levels as returned by `get_filling_levels`.
        normals: Standard normals, shape `(n, nfills)`, one column per fill.

    """
    offset = 0
    for idxs, lefts, rights, wts, stds in filling_levels:
        k = len(idxs)
        paths[:, idxs] = (
            wts * paths[:, lefts]
            + (1.0 - wts) * paths[:, rights]
            + stds * normals[:, offset : offset + k]
        )
        offset += k


@dataclasses.dataclass(frozen=True)
class GeneratorBridges(pg.Generator):
    """Generator of Brownian motion paths using bridge fillings.

    Paths are generated in batches. Fills are organized into BFS levels;
    within each level all fills are independent and applied as a single
    NumPy operation across both the batch and all fills in the level
    simultaneously. The batch size is determined by `max_batch_bytes`
    and the number of event times: at most
    `max_batch_bytes / (ntimes * 8)` paths are held in memory at once.

    Attributes:
        initial_value: The initial value of the Brownian motion.
        average_variance_function: The average variance function.
        npaths: Number of paths to generate.
        seed: Optional seed for the random number generator.
        max_batch_bytes: Memory budget for a single batch in bytes.

    """

    initial_value: float
    average_variance_function: ut.FloatArrayFunction
    npaths: int
    seed: int | None
    max_batch_bytes: int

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
        variances = self.average_variance_function(event_times) * (
            event_times - self.initial_time
        )
        assert np.all(np.diff(variances) >= 0.0)
        filling_levels: FillingLevels = []
        if ntimes > 2:
            filling_levels = get_filling_levels(
                variances=variances, gaps=[(0, ntimes - 1)]
            )
        std_terminal = math.sqrt(variances[-1])
        batch_size = max(1, self.max_batch_bytes // (ntimes * 8))
        rng = np.random.default_rng(self.seed)
        remaining = self.npaths
        while remaining > 0:
            n = min(batch_size, remaining)
            paths = np.empty((n, ntimes))
            paths[:, 0] = self.initial_value
            normals = rng.standard_normal((n, ntimes - 1))
            paths[:, -1] = self.initial_value + std_terminal * normals[:, 0]
            fill_paths_levels(
                paths=paths,
                filling_levels=filling_levels,
                normals=normals[:, 1:],
            )
            for path in paths:
                yield path.copy()
            remaining -= n


@dataclasses.dataclass(frozen=True)
class GeneratorBridgesQMC(pg.Generator):
    """Generator of Brownian motion paths using hybrid QMC bridge fillings.

    For every path, the first `nsobol = min(nsobol_dims, d)`
    normals — in BFS order (terminal value first, then fill levels) —
    are drawn from a scrambled Sobol sequence; the remaining
    `d - nsobol` normals use a standard pseudo-random generator.
    This concentrates the low-discrepancy property on the
    highest-variance bridge dimensions. Paths are generated in batches
    bounded by `max_batch_bytes`.

    Attributes:
        initial_value: The initial value of the Brownian motion.
        average_variance_function: The average variance function.
        npaths: Number of paths to generate.
        seed: Optional seed for both the scrambled Sobol sequence and
            the pseudo-random generator.
        max_batch_bytes: Memory budget for a single batch in bytes.
        nsobol_dims: Number of leading bridge normals (per path) drawn
            from the Sobol sequence. Remaining normals use pseudo-random.

    """

    initial_value: float
    average_variance_function: ut.FloatArrayFunction
    npaths: int
    seed: int | None
    max_batch_bytes: int
    nsobol_dims: int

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
        variances = self.average_variance_function(event_times) * (
            event_times - self.initial_time
        )
        assert np.all(np.diff(variances) >= 0.0)
        filling_levels: FillingLevels = []
        if ntimes > 2:
            filling_levels = get_filling_levels(
                variances=variances, gaps=[(0, ntimes - 1)]
            )
        std_terminal = math.sqrt(variances[-1])
        d = ntimes - 1
        nsobol = min(self.nsobol_dims, d)
        nprng_dims = d - nsobol
        batch_size = max(1, self.max_batch_bytes // (ntimes * 8))
        # Sobol requires a power-of-2 sample count to avoid discrepancy
        # degradation; round batch_size down to the nearest power of 2.
        sobol_batch = 1 << (batch_size.bit_length() - 1)
        sobol = qmc.Sobol(d=nsobol, scramble=True, seed=self.seed)
        rng = np.random.default_rng(self.seed)
        remaining = self.npaths
        while remaining > 0:
            n = min(sobol_batch, remaining)
            paths = np.empty((n, ntimes))
            paths[:, 0] = self.initial_value
            normals = np.empty((n, d))
            # Round up to next power of 2 so sobol.random() is
            # always called with a power-of-2 count; discard extras.
            npow2 = 1 << (n - 1).bit_length() if n > 1 else 1
            uniforms = np.clip(
                sobol.random(npow2)[:n], _SOBOL_CLIP, 1.0 - _SOBOL_CLIP
            )
            normals[:, :nsobol] = ndtri(uniforms)
            normals[:, nsobol:] = rng.standard_normal((n, nprng_dims))
            paths[:, -1] = self.initial_value + std_terminal * normals[:, 0]
            fill_paths_levels(
                paths=paths,
                filling_levels=filling_levels,
                normals=normals[:, 1:],
            )
            for path in paths:
                yield path.copy()
            remaining -= n


@dataclasses.dataclass(frozen=True)
class GeneratorCumsum(pg.Generator):
    """Generator of Brownian motion paths using cumulative sums.

    Paths are generated in batches. The batch size is determined by
    `max_batch_bytes` and the number of event times: at most
    `max_batch_bytes / (ntimes * 8)` paths are held in memory at once.

    Attributes:
        initial_value: The initial value of the Brownian motion.
        average_variance_function: The average variance function.
        npaths: Number of paths to generate.
        seed: Optional seed for the random number generator.
        max_batch_bytes: Memory budget for a single batch in bytes.

    """

    initial_value: float
    average_variance_function: ut.FloatArrayFunction
    npaths: int
    seed: int | None
    max_batch_bytes: int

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
        variances = self.average_variance_function(event_times) * (
            event_times - self.initial_time
        )
        batch_size = max(1, self.max_batch_bytes // (ntimes * 8))
        std_devs = np.sqrt(np.diff(variances))
        rng = np.random.default_rng(self.seed)
        remaining = self.npaths
        while remaining > 0:
            n = min(batch_size, remaining)
            paths = np.empty((n, ntimes))
            paths[:, 0] = self.initial_value
            normals = rng.standard_normal((n, ntimes - 1))
            paths[:, 1:] = self.initial_value + np.cumsum(
                std_devs * normals, axis=1
            )
            for path in paths:
                yield path.copy()
            remaining -= n


@dataclasses.dataclass(frozen=True)
class BridgesGenerator(pg.Generator):
    """Generator of Brownian bridges.

    Paths are generated in batches. Fills are organized into BFS levels;
    within each level all fills are independent and applied as a single
    NumPy operation across both the batch and all fills in the level
    simultaneously. The batch size is determined by `max_batch_bytes`
    and the number of merged event and bridge times: at most
    `max_batch_bytes / (ntimes * 8)` paths are held in memory at once.

    Attributes:
        initial_value: The initial value of the Brownian motion.
        average_variance_function: The average variance function.
        bridge_times: Times at which the Brownian motion takes fixed values.
        bridge_values: Fixed values of the Brownian motion at corresponding
            bridge times.
        npaths: Number of paths to generate.
        seed: Optional seed for the random number generator.
        max_batch_bytes: Memory budget for a single batch in bytes.

    """

    initial_value: float
    average_variance_function: ut.FloatArrayFunction
    bridge_times: ut.Array
    bridge_values: ut.Array
    npaths: int
    seed: int | None
    max_batch_bytes: int

    def generate(
        self,
        event_times: ut.Array,
    ) -> abc.Iterator[ut.Array]:
        ut.validate_event_times(event_times, initial_time=self.initial_time)
        maturity = event_times[-1]
        # remove unused bridge times
        idx = bisect.bisect_left(self.bridge_times, maturity)
        bridge_times = self.bridge_times[0 : idx + 1]
        bridge_values = self.bridge_values[0 : idx + 1]
        # merge event times and bridge times
        times = np.union1d(event_times, bridge_times)
        variances = self.average_variance_function(times) * (
            times - self.initial_time
        )
        assert np.all(np.diff(variances) >= 0.0)
        event_indices = np.searchsorted(times, event_times)
        bridge_indices = np.searchsorted(times, bridge_times)
        ntimes = len(times)
        assert set(event_indices) | set(bridge_indices) == set(range(ntimes))
        filling_levels: FillingLevels = []
        nfills = 0
        if ntimes > 2:
            gaps_array = ut.get_gaps(
                bridge_indices=bridge_indices, max_idx=ntimes - 1
            )
            initial_gaps: list[tuple[int, int]] = [
                (int(r[0]), int(r[1])) for r in gaps_array
            ]
            filling_levels = get_filling_levels(
                variances=variances, gaps=initial_gaps
            )
            nfills = sum(len(level[0]) for level in filling_levels)
        has_tail = maturity > bridge_times[-1]
        std_tail = 0.0
        if has_tail:
            assert bridge_indices[-1] < event_indices[-1]
            std_tail = math.sqrt(variances[-1] - variances[bridge_indices[-1]])
        ntail = 1 if has_tail else 0
        batch_size = max(1, self.max_batch_bytes // (ntimes * 8))
        rng = np.random.default_rng(self.seed)
        remaining = self.npaths
        while remaining > 0:
            n = min(batch_size, remaining)
            paths = np.empty((n, ntimes))
            paths[:, 0] = self.initial_value
            for i, value in zip(bridge_indices, bridge_values):
                paths[:, i] = value
            normals = rng.standard_normal((n, ntail + nfills))
            if has_tail:
                paths[:, -1] = bridge_values[-1] + std_tail * normals[:, 0]
            fill_paths_levels(
                paths=paths,
                filling_levels=filling_levels,
                normals=normals[:, ntail:],
            )
            for path in paths:
                yield path[event_indices]
            remaining -= n
