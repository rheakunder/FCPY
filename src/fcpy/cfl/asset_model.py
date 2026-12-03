"""Interface for a generator of a single asset model."""

import abc
import collections.abc
import dataclasses

import numpy as np

from fcpy.cfl import interest_rate_model as irm
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Parameters(irm.Parameters):
    """Common parameters of single-asset models."""

    forward_curve: ut.FloatArrayFunction
    r"""The initial forward curve $F(t_0,T)$, $T\geq t_0$.

    If maturity is a float, then the function returns a NumPy array of shape
    `initial_shape`, which is the shape of initial conditions.  If the function
    is called with an array of `maturities`, then it returns an array of shape
    `(*maturities.shape, *initial_shape)`.

    Note:
        The attributes `forward_curve` and `discount_curve` must have the same
        (maybe empty) `initial_shape`.

    """


@dataclasses.dataclass(frozen=True)
class Model(irm.Model):
    """Represents a path of a single-asset model.

    This abstract base class extends the `interest_rate_model.Model` to
    include asset-specific quantities, such as forward and spot prices.

    Notes:
        The (maybe empty) shape of initial conditions is the same for the
        outputs of `get_discount`, `get_forward`, and `get_spot`.

    """

    @abc.abstractmethod
    def get_forward(
        self, indices_event_times: ut.IntOrArray, maturities: ut.FloatOrArray
    ) -> ut.Array:
        """Computes forward prices.

        The forward prices are computed at event times having
        `indices_event_times` for `maturities`. If `indices_event_times` and
        `maturities` have identical shapes, then the forward prices are computed
        element-wise. If not, then `indices_event_times` and `maturities` are
        first broadcast into a common shape.

        Args:
            indices_event_times: An index or an array of indices of event times.
            maturities: A float or an array of floats representing maturities
                for forward prices computed at event times with indices from
                `indices_event_times`. It must be broadcast-compatible with
                `indices_event_times`.

        Returns:
            The computed forward prices. The shape of this NumPy array starts
            with the broadcast shape of `indices_event_times` and `maturities`
            and then is followed by the shape of initial conditions.

        """

    def get_spot(self, indices_event_times: ut.IntOrArray) -> ut.Array:
        """Computes spot prices at event time with given indices.

        This function is a shorthand for `get_forward` with `maturities` equal
        `self.event_times[indices_event_times]`.

        Args:
            indices_event_times: An index or an array of indices of event times.

        Returns:
            The computed spot prices.

        """
        maturities = self.event_times[indices_event_times]
        return self.get_forward(
            indices_event_times=indices_event_times, maturities=maturities
        )


@dataclasses.dataclass(frozen=True)
class Generator(irm.Generator):
    """An abstract factory for generating paths of asset models.

    Subclasses must implement the `generate` method to produce an iterator
    over instances of single asset `Model`.
    """

    @abc.abstractmethod
    def generate(
        self, event_times: ut.Array
    ) -> collections.abc.Iterator[Model]:
        """Generates paths of an asset model.

        Args:
            event_times: A strictly increasing sequence of times for which model
                instances must be produced. The first event time must be equal
                to `self.initial_time`.

        Yields:
            An iterator that yields instances of single asset `Model`. Each
            instance represents a simulated path of the model over
            `event_times`.

        """


@dataclasses.dataclass(frozen=True)
class _DetermModel(Model):
    """A deterministic asset model based on discount and forward curves.

    This class implements the `Model` for a non-random environment, where all
    discount factors and forward prices are derived from fixed initial curves.
    """

    discount_curve: ut.FloatArrayFunction
    """A function $D(t_0,t)$ that returns the discount factors for maturities
    $t$ at the initial time $t_0$.
    """

    forward_curve: ut.FloatArrayFunction
    """A function $F(t_0,t)$ that returns the forward prices for maturities $t$
    at the initial time $t_0$.
    """

    def get_discount(
        self, indices_event_times: ut.IntOrArray, maturities: ut.FloatOrArray
    ) -> ut.Array:
        times = self.event_times[indices_event_times]
        return self.discount_curve(maturities) / self.discount_curve(times)

    def get_forward(
        self, indices_event_times: ut.IntOrArray, maturities: ut.FloatOrArray
    ) -> ut.Array:
        _, maturities = np.broadcast_arrays(indices_event_times, maturities)
        return self.forward_curve(maturities)


@dataclasses.dataclass(frozen=True)
class _DetermGenerator(Generator):
    """Generator for a deterministic asset model."""

    discount_curve: ut.FloatArrayFunction
    """A function $D(t_0,t)$ that returns the discount factors for maturities
    $t$ at the initial time $t_0$.
    """

    forward_curve: ut.FloatArrayFunction
    """A function $F(t_0,t)$ that returns the forward prices for maturities $t$
    at the initial time $t_0$.
    """

    npaths: int
    """The number of identical paths produced by the model generator."""

    def generate(
        self, event_times: ut.Array
    ) -> collections.abc.Iterator[Model]:
        """Generates identical paths for the deterministic asset model."""
        ut.validate_event_times(event_times, initial_time=self.initial_time)
        model = _DetermModel(
            event_times=event_times,
            discount_curve=self.discount_curve,
            forward_curve=self.forward_curve,
        )
        return (model for _ in range(self.npaths))


def make_determ_generator(params: Parameters, npaths: int = 2) -> Generator:
    r"""Creates a generator for a deterministic asset model.

    In a deterministic asset model, interest rates and asset prices are not
    random.  All calculations are based on initial discount and forward curves.

    Args:
        params: The parameters of deterministic model on a single stock. The
            discount factors at event time $t$ are given by
            $$
              D(t,T) = \frac{D(t_0,T)}{D(t_0,t)}, \; t\in [t_0,T].
            $$
            The forward prices remain constant:
            $$
              F(t,T) = F(t_0,T), \; t\in [t_0,T].
            $$
        npaths: The number of identical paths produced by the model
            generator. The default number is 2 to avoid division by zero in the
            computation of sample variances.

    Returns:
        A generator that produces model instances for the deterministic asset
        model.

    """
    return _DetermGenerator(
        initial_time=params.initial_time,
        discount_curve=params.discount_curve,
        forward_curve=params.forward_curve,
        npaths=npaths,
    )
