r"""A family of generators for Black-like models on a single stock.

In these models, forward prices $F(t,T)$ for maturity $T$ evolve as

$$
  dF(t,T) = F(t,T)  e^{-\lambda (T-t_0)} dX(t)
           = F(t,T) e^{-\lambda (T-t)}\sigma(t)(\alpha(t) dt + dB(t)),
$$
where

- $t_0$ is the initial time.
- $F(t,T)$ is the forward price computed at $t$ for maturity $T$.
- $\lambda\geq 0$ is the mean-reversion rate.
- $X$ is the state process:

$$
  X(t) = \int_{t_0}^t e^{\lambda (s-t_0)}\sigma(s)(\alpha(s) ds + dB(s)).
$$

- $\sigma$ is a deterministic volatility function of the spot price.
- $B$ is the standard Brownian motion.
- $\alpha$ is a deterministic or stochastic process of the market price of risk
  (= the process of Sharpe ratios). This process determines the type of a
  Black-like model. For the risk-neutral version, used in the valuation of
  derivatives, $\alpha = 0$.

"""

import dataclasses
from collections import abc

import numpy as np

from fcpy.cfl import asset_model as am
from fcpy.cfl import brownian_drift_generator as bdg
from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Parameters(am.Parameters):
    r"""The parameters of the risk-neutral Black model.

    Under the risk-neutral probability, the forward prices $F(t,T)$ for
    maturity $T$ evolve as
    $$
        dF(t,T) = F(t,T) e^{-\lambda (T-t)} \sigma(t) dB(t),
    $$
    where $B$ is a standard Brownian motion, $\sigma(t)>0$ is the spot
    volatility, and $\lambda \geq 0$ is the mean-reversion rate. In this
    case, the state process is a time-dependent Brownian motion:
    $$
        X(t) = \int_{t_0}^t e^{\lambda (s-t_0)}\sigma(s) dB(s).
    $$

    """

    mean_reversion: float
    r"""The mean-reversion rate $\lambda\geq 0$."""

    average_variance_curve: ut.FloatArrayFunction
    r"""The average quadratic variation of the state process:
    $$
      \Sigma^2(t) = \frac1{t-t_0} \int_{t_0}^t
      e^{2\lambda (s-t_0)} \sigma^2(s) ds
    $$
    """


@dataclasses.dataclass(frozen=True)
class _Model(am.Model):
    """Black model for a stock."""

    params: Parameters
    state_path: ut.Array
    variance_path: ut.Array

    def get_discount(
        self, indices_event_times: ut.IntOrArray, maturities: ut.FloatOrArray
    ) -> ut.Array:
        times = self.event_times[indices_event_times]
        return self.params.discount_curve(
            maturities
        ) / self.params.discount_curve(times)

    def get_forward(
        self, indices_event_times: ut.IntOrArray, maturities: ut.FloatOrArray
    ) -> ut.Array:
        initial_forward_prices = self.params.forward_curve(maturities)
        state = self.state_path[indices_event_times]
        slope = np.exp(
            -self.params.mean_reversion
            * (maturities - self.params.initial_time)
        )
        shift = (
            -0.5 * np.power(slope, 2) * self.variance_path[indices_event_times]
        )
        factor = np.exp(state * slope + shift)
        ndim = initial_forward_prices.ndim - np.asarray(maturities).ndim
        shape = factor.shape + ndim * (1,)
        forward_prices: ut.Array = initial_forward_prices * factor.reshape(
            shape
        )
        return forward_prices


@dataclasses.dataclass(frozen=True)
class _Generator(am.Generator):
    """Generator of the Black model."""

    params: Parameters
    state_generator: pg.Generator

    def generate(self, event_times: ut.Array) -> abc.Iterator[am.Model]:
        ut.validate_event_times(event_times, initial_time=self.initial_time)
        state_path_iter = self.state_generator.generate(event_times)
        variance_path = self.params.average_variance_curve(event_times) * (
            event_times - self.params.initial_time
        )
        for state_path in state_path_iter:
            assert state_path.shape == event_times.shape
            yield _Model(
                event_times=event_times,
                params=self.params,
                state_path=state_path,
                variance_path=variance_path,
            )


def make_generator(
    params: Parameters, state_generator: pg.Generator
) -> am.Generator:
    r"""Make a generator of a Black-like model.

    Args:
        params: Parameters of the Black model.
        state_generator: A generator for the state process $X$ of a Black-like
            model:
            $$
              X(t) = \int_{t_0}^t e^{\lambda (s-t_0)}
                 \sigma(s) (\alpha(s) ds + dB(s))
            $$

    Returns:
        A generator yielding paths of a Black-like model.

    """
    return _Generator(
        initial_time=params.initial_time,
        params=params,
        state_generator=state_generator,
    )


def make_generator_determ_mpr(
    params: Parameters,
    average_drift_curve: ut.FloatArrayFunction,
    brownian_factory: bg.Factory,
) -> am.Generator:
    r"""Make a generator with deterministic market price of risk (MPR).

    Args:
        params: Parameters of the Black model.
        average_drift_curve: The deterministic function describing the average
            drift of the state process:
            $$
              A(t) = \frac1{t-t_0} \int_{t_0}^t e^{\lambda (s-t_0)}
              \sigma(s)\alpha(s) ds.
            $$
            If $A=\alpha = 0$, then we get a risk-neutral version of the Black
            model which is used in the valuation of derivatives.

        brownian_factory: Factory function that creates generators for 1D
            Brownian motions. It is used to create the state process
            $$
              X(t) =  \int_{t_0}^t e^{\lambda (s-t_0)}
                  \sigma(s)(\alpha(s) ds  + dB(s))
                = A(t)(t-t_0)
                + \int_{t_0}^t e^{\lambda (s-t_0)} \sigma(s) dB(s)
            $$

    Returns:
        A generator yielding paths of the classical Black model with
        deterministic market price of risk.

    """
    state_parameters = bdg.Parameters(
        initial_time=params.initial_time,
        initial_value=0.0,
        average_variance_function=params.average_variance_curve,
        average_drift_function=average_drift_curve,
    )
    state_generator = bdg.make_generator(
        params=state_parameters, brownian_factory=brownian_factory
    )
    return make_generator(params=params, state_generator=state_generator)


def make_generator_risk_neutral(
    params: Parameters,
    brownian_factory: bg.Factory,
) -> am.Generator:
    r"""Make a generator of a risk-neutral (RN) Black model.

    In the risk-neutral Black model, the process $\alpha$ of the market price of
    risk is given by zero. This generator is used for valuation of derivatives.

    Args:
        params: Parameters of the Black model.
        brownian_factory: Factory function that creates generators for 1D
            Brownian motions. It is used to create the state process
            $$
              X(t) = \int_{t_0}^t e^{\lambda (s-t_0)}\sigma(s) dB(s).
            $$

    Returns:
        A generator yielding paths of the risk-neutral Black model.

    Note:
        In the Black model, interest rates are deterministic. Thus, forward
        martingale measures for every maturity are identical and coincide with
        the money market martingale measure.

    """
    return make_generator_determ_mpr(
        params=params,
        average_drift_curve=np.zeros_like,
        brownian_factory=brownian_factory,
    )
