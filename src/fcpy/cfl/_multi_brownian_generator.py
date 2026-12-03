"""Implementation of generators for correlated Brownian motions."""

import dataclasses
from collections import abc

import numpy as np

from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class GeneratorEigh(pg.Generator):
    r"""Generator for multi-dimensional Brownian motion via eigendecomposition.

    Paths are constructed by decomposing each covariance increment
    $\Delta C_k = Q_k \Lambda_k Q_k^T$ via `numpy.linalg.eigh`, then
    sampling correlated increments
    $\Delta X_k = Q_k \mathrm{diag}(\sqrt{\Lambda_k}) z_k$ where
    $z_k \sim \mathcal{N}(0, I_d)$. Paths are generated in batches bounded
    by `max_batch_bytes`.

    """

    initial_values: ut.Array
    """Starting values for each component; 1D array of shape `(d,)`."""

    average_covariance_function: ut.FloatArrayFunction
    r"""The average covariance function $V$.

    For a 1D array of times $t_1, \dots, t_n$, returns a 3D array of shape
    $(n, d, d)$ containing the average covariance matrices for each time.
    """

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
        """Generate correlated Brownian motion paths.

        Args:
            event_times: Strictly increasing sequence of times starting at
                `self.initial_time`.

        Yields:
            Correlated Brownian motion paths as a 2D array with shape
            `(len(event_times), d)`.

        """
        ut.validate_event_times(event_times, initial_time=self.initial_time)
        ntimes = len(event_times)
        dim = len(self.initial_values)
        if ntimes == 1:
            yield from ut.repeat_array(
                self.initial_values[None, :], self.npaths
            )
            return
        total_covariances = (
            self.average_covariance_function(event_times)
            * (event_times - self.initial_time)[:, None, None]
        )
        assert total_covariances.shape == (ntimes, dim, dim)
        covariances = np.diff(total_covariances, axis=0)
        assert covariances.shape == (ntimes - 1, dim, dim)
        eigenvalues, eigenvectors = np.linalg.eigh(covariances)
        assert eigenvalues.shape == (ntimes - 1, dim)
        assert eigenvectors.shape == (ntimes - 1, dim, dim)
        assert np.all(eigenvalues + 1e-6 > 0)
        scale = np.sqrt(np.maximum(eigenvalues, 0.0))
        assert scale.shape == (ntimes - 1, dim)
        batch_size = max(1, self.max_batch_bytes // (ntimes * dim * 8))
        rng = np.random.default_rng(self.seed)
        remaining = self.npaths
        while remaining > 0:
            n = min(batch_size, remaining)
            paths = np.empty((n, ntimes, dim))
            paths[:, 0, :] = self.initial_values
            z = rng.standard_normal(size=(n, ntimes - 1, dim))
            increments = np.einsum("kij,nkj->nki", eigenvectors, z * scale)
            paths[:, 1:, :] = self.initial_values + np.cumsum(
                increments, axis=1
            )
            for path in paths:
                yield path.copy()
            remaining -= n


@dataclasses.dataclass(frozen=True)
class GeneratorCholesky(pg.Generator):
    r"""Generator for multi-Brownian motion via Cholesky decomposition.

    Paths are constructed by factoring each covariance increment
    $\Delta C_k = L_k L_k^T$ via `numpy.linalg.cholesky`, then sampling
    correlated increments $\Delta X_k = L_k z_k$ where
    $z_k \sim \mathcal{N}(0, I_d)$. Paths are generated in batches bounded
    by `max_batch_bytes`.

    """

    initial_values: ut.Array
    """Starting values for each component; 1D array of shape `(d,)`."""

    average_covariance_function: ut.FloatArrayFunction
    r"""The average covariance function $V$.

    For a 1D array of times $t_1, \dots, t_n$, returns a 3D array of shape
    $(n, d, d)$ containing the average covariance matrices for each time.
    """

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
        """Generate correlated Brownian motion paths.

        Args:
            event_times: Strictly increasing sequence of times starting at
                `self.initial_time`.

        Yields:
            Correlated Brownian motion paths as a 2D array with shape
            `(len(event_times), d)`.

        """
        ut.validate_event_times(event_times, initial_time=self.initial_time)
        ntimes = len(event_times)
        dim = len(self.initial_values)
        if ntimes == 1:
            yield from ut.repeat_array(
                self.initial_values[None, :], self.npaths
            )
            return
        total_covariances = (
            self.average_covariance_function(event_times)
            * (event_times - self.initial_time)[:, None, None]
        )
        assert total_covariances.shape == (ntimes, dim, dim)
        covariances = np.diff(total_covariances, axis=0)
        assert covariances.shape == (ntimes - 1, dim, dim)
        chol_factors = np.linalg.cholesky(covariances)
        assert chol_factors.shape == (ntimes - 1, dim, dim)
        batch_size = max(1, self.max_batch_bytes // (ntimes * dim * 8))
        rng = np.random.default_rng(self.seed)
        remaining = self.npaths
        while remaining > 0:
            n = min(batch_size, remaining)
            paths = np.empty((n, ntimes, dim))
            paths[:, 0, :] = self.initial_values
            z = rng.standard_normal(size=(n, ntimes - 1, dim))
            increments = np.einsum("tij,ntj->nti", chol_factors, z)
            paths[:, 1:, :] = self.initial_values + np.cumsum(
                increments, axis=1
            )
            for path in paths:
                yield path.copy()
            remaining -= n
