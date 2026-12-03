"""Interface for a generator of an interest-rate model."""

import abc
import collections.abc
import dataclasses

from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Parameters:
    """Common parameters of interest rate models."""

    initial_time: float
    """The initial time $t_0$."""

    discount_curve: ut.FloatArrayFunction
    r"""The initial discount curve $D(t_0,T)$, $T\geq t_0$.

    If maturity is a float, then the function returns a NumPy array of shape
    `initial_shape`, which is the shape of initial conditions.  If the function
    is called with an array of `maturities`, then it returns an array of shape
    `(*maturities.shape, *initial_shape)`.
    """


@dataclasses.dataclass(frozen=True)
class Model(abc.ABC):
    """Represents a path of an interest rate model.

    This abstract base class defines the interface for a single simulated path
    of an interest rate model over a discrete set of event times.

    Notes:
        - Although `frozen=True`, instances of this class are not hashable
          because `event_times` is a NumPy array, which is not hashable.

        - The (maybe empty) shape of initial conditions is the same for the
          outputs of all `get_discount` functions.

    """

    event_times: ut.Array
    """A strictly increasing vector of event times.

    The first element is the initial time. This attribute is set to non-writable
    in `__post_init__` and must be treated as immutable for its lifetime.
    """

    def __post_init__(self) -> None:
        """Sets event_times to non-writable to enforce immutability."""
        self.event_times.flags.writeable = False

    @abc.abstractmethod
    def get_discount(
        self, indices_event_times: ut.IntOrArray, maturities: ut.FloatOrArray
    ) -> ut.Array:
        """Computes discount factors.

        The discount factors are computed at event times with
        `indices_event_times` for `maturities`. If `indices_event_times` and
        `maturities` have identical shapes, then the discount factors are
        computed element-wise. If not, then `indices_event_times` and
        `maturities` are first broadcast into a common shape.

        Args:
            indices_event_times: An index or an array of indices of event times.
            maturities: A float or an array of floats representing maturities
                for discount factors computed at event times with indices from
                `indices_event_times`. It must be broadcast-compatible with
                `indices_event_times`.

        Returns:
            The computed discount factors. The shape of this NumPy array starts
            with the broadcast shape of `indices_event_times` and `maturities`
            and then is followed by the shape of initial conditions.

        """


@dataclasses.dataclass(frozen=True)
class Generator(abc.ABC):
    """An abstract factory for generating paths of an interest rate model.

    Subclasses must implement the `generate` method to produce an iterator
    over instances of interest rate `Model`.
    """

    initial_time: float
    """The initial time of the model. It must match the first element of
    any vector of `event_times` passed to the `generate` function.
    """

    @abc.abstractmethod
    def generate(
        self, event_times: ut.Array
    ) -> collections.abc.Iterator[Model]:
        """Generates paths of an interest rate model.

        Args:
            event_times: A strictly increasing sequence of times for which
                model instances must be produced. The first element must be
                equal to the `initial_time`.

        Yields:
            An iterator that yields instances of interest rate `Model`. Each
            instance represents a simulated path of the model over
            `event_times`.

        """


@dataclasses.dataclass(frozen=True)
class _DetermModel(Model):
    """A deterministic interest rate model."""

    discount_curve: ut.FloatArrayFunction
    r"""The initial discount curve $D(t_0,T)$, $T\geq t_0$."""

    def get_discount(
        self, indices_event_times: ut.IntOrArray, maturities: ut.FloatOrArray
    ) -> ut.Array:
        times = self.event_times[indices_event_times]
        return self.discount_curve(maturities) / self.discount_curve(times)


@dataclasses.dataclass(frozen=True)
class _DetermGenerator(Generator):
    """Generator for a deterministic interest rate model."""

    discount_curve: ut.FloatArrayFunction
    """A function $D(t_0,t)$ that returns the discount factors for maturities
    $t$ at the initial time $t_0$.
    """

    npaths: int
    """The number of identical paths produced by the model generator."""

    def generate(
        self, event_times: ut.Array
    ) -> collections.abc.Iterator[Model]:
        """Generates identical paths for the deterministic model."""
        ut.validate_event_times(event_times, initial_time=self.initial_time)
        model = _DetermModel(
            event_times=event_times, discount_curve=self.discount_curve
        )
        return (model for _ in range(self.npaths))


def make_determ_generator(params: Parameters, npaths: int = 2) -> Generator:
    r"""Creates a generator for a deterministic interest rate model.

    In a deterministic model, interest rates are not random. The discount factor
    at event time $t$ for maturity $T$ is given by
    $$
        D(t,T) = \frac{D(t_0,T)}{D(t_0,t)},
    $$
    where $t_0$ is the initial time.

    Args:
        params: The parameters of a model with deterministic interest rates.
        npaths: The number of identical paths produced by the model generator.
            The default number is 2 to avoid division by zero in the
            computation of sample variances.

    Returns:
        A generator that produces model instances for a deterministic interest
        rate model.

    """
    return _DetermGenerator(
        initial_time=params.initial_time,
        discount_curve=params.discount_curve,
        npaths=npaths,
    )
