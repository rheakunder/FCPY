r"""A family of generators for Hull-White-like models on interest rates.

We denote

- $D(t,T)$ the discount factor computed at $t$ for maturity $T$,
- $F(t,T,U) = D(t,U)/D(t,T)$ the forward price computed at $t$ in the contract
  expiring at $T$ and written on the discount factor with maturity $U\geq T$.

The forward prices evolve as
$$
  dF(t,T,U) = F(t,T,U)\left(e^{-\lambda (U-t_0)} - e^{-\lambda (T-t_0)}\right)
  dX^T_t \\
  = F(t,T,U)\left(e^{-\lambda (U-t)}-e^{-\lambda (T-t)}\right) \sigma(t)
  (\alpha^T dt + dB(t)),
$$
where

- $t_0$ is the initial time.
- $\lambda\geq 0$ is the mean-reversion rate.
- $X^T$ is the state process for maturity $T$ given by
$$
  X^T_t = \int_{t_0}^t e^{\lambda (s-t_0)}\sigma(s)(\alpha^T_s ds + dB(s)).
$$

- $\sigma$ is a deterministic volatility function of the short-term interest
  rate.
- $B$ is the standard Brownian motion.
- $\alpha^T$ is a deterministic or stochastic process of the market price of
risk for maturity $T$. This process determines the type of a Hull-White-like
model. For the risk-neutral version, used in the valuation of derivatives,
$\alpha^T = 0$.

The equation for $F(t,T,U)$ also holds if $t\leq U\leq T$ if we interpret
$F(t,T,U)$ as the ratio $F(t,T,U) = D(t,U)/D(t,T)$ of the discount factors.

"""

import dataclasses
from collections import abc

import numpy as np

from fcpy.cfl import brownian_drift_generator as bdg
from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import interest_rate_model as irm
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Parameters(irm.Parameters):
    r"""The parameters of the risk-neutral Hull-White model.

    Under the forward martingale measure $\mathbb{P}^T$ associated with maturity
    $T$, the forward prices $F(t,T,U)$ computed at $t$ in the contract expiring
    at $T$ and written on the discount factor with maturity $U>T$ evolve as
    $$
      dF(t,T,U) = F(t,T,U) \left(e^{-\lambda (U-t)}-e^{-\lambda (T-t)}\right)
      \sigma(t) dB^T_t,
    $$
    where $B^T$ is a standard Brownian motion under $\mathbb{P}^T$,
    $\sigma(t)>0$ is the spot volatility, and $\lambda \geq 0$ is the
    mean-reversion rate. In this case, the state process $X^T$ associated with
    $T$ is a time-dependent Brownian motion under $\mathbb{P}^T$:
    $$
      X^T_t = \int_{t_0}^t e^{\lambda (s-t_0)}\sigma(s) dB^T_s.
    $$

    Note:
        The parameters do not depend on maturity $T$.

    """

    mean_reversion: float
    r"""The mean-reversion rate $\lambda\geq 0$."""

    average_variance_curve: ut.FloatArrayFunction
    r"""The average quadratic variation of the state process:
    $$
      \Sigma^2(t) = \frac1{t-t_0} \int_{t_0}^t e^{2\lambda (s-t_0)}
      \sigma^2(s) ds
    $$
    """


@dataclasses.dataclass(frozen=True)
class _Model(irm.Model):
    """Hull-White model for interest rates."""

    params: Parameters
    model_maturity: float
    state_path: ut.Array
    variance_path: ut.Array

    def get_discount(
        self,
        indices_event_times: ut.IntOrArray,
        maturities: ut.FloatOrArray,
    ) -> ut.Array:
        event_times = self.event_times[indices_event_times]
        g_event_times = np.exp(
            -self.params.mean_reversion
            * (event_times - self.params.initial_time)
        )
        g_model_maturity = np.exp(
            -self.params.mean_reversion
            * (self.model_maturity - self.params.initial_time)
        )
        g_maturities = np.exp(
            -self.params.mean_reversion
            * (maturities - self.params.initial_time)
        )
        variance_t = self.variance_path[indices_event_times]
        state_t = self.state_path[indices_event_times]
        forward_discount_factors = self.params.discount_curve(
            maturities
        ) / self.params.discount_curve(event_times)
        factor = np.exp(
            (g_maturities - g_event_times)
            * (
                state_t
                - 0.5
                * (g_event_times + g_maturities - 2.0 * g_model_maturity)
                * variance_t
            )
        )
        ndim = forward_discount_factors.ndim - factor.ndim
        shape = factor.shape + ndim * (1,)
        discount_factors: ut.Array = forward_discount_factors * factor.reshape(
            shape
        )
        return discount_factors


@dataclasses.dataclass(frozen=True)
class _Generator(irm.Generator):
    """Generator of the Hull and White model."""

    params: Parameters
    model_maturity: float
    state_generator: pg.Generator

    def generate(self, event_times: ut.Array) -> abc.Iterator[irm.Model]:
        ut.validate_event_times(event_times, initial_time=self.initial_time)
        if not np.all(event_times <= self.model_maturity):
            raise ValueError(
                "all event_times must be <= "
                f"model_maturity={self.model_maturity}"
            )
        state_path_iter = self.state_generator.generate(event_times)
        variance_path = self.params.average_variance_curve(event_times) * (
            event_times - self.params.initial_time
        )
        for state_path in state_path_iter:
            yield _Model(
                event_times=event_times,
                params=self.params,
                model_maturity=self.model_maturity,
                state_path=state_path,
                variance_path=variance_path,
            )


def make_generator(
    params: Parameters,
    model_maturity: float,
    state_generator: pg.Generator,
) -> irm.Generator:
    r"""Make a generator of a Hull-White-like model on interest rates.

    Args:
        params: Parameters of the Hull-White model.
        model_maturity: The maturity $T$ that defines the state process. Every
            event time used by the `generate` function in the returned generator
            must be less than or equal to $T$.
        state_generator: Factory function that creates generators for the state
            process $X^T$ associated with the model maturity $T$:
            $$
                X^T_t = \int_{t_0}^t e^{\lambda (s-t_0)} \sigma(s)
                (\alpha^T_s ds + dB(s)).
            $$

    Returns:
        A generator yielding paths of a Hull-White-like model.

    """
    return _Generator(
        initial_time=params.initial_time,
        params=params,
        model_maturity=model_maturity,
        state_generator=state_generator,
    )


def make_generator_determ_mpr(
    params: Parameters,
    model_maturity: float,
    average_drift_curve: ut.FloatArrayFunction,
    brownian_factory: bg.Factory,
) -> irm.Generator:
    r"""Make a generator of HW model with deterministic market price of risk.

    Args:
        params: Parameters of the Hull-White model.
        model_maturity: The maturity $T$ that defines the state process. Every
            event time used by the `generate` function in the returned generator
            must be less than or equal to $T$.
        average_drift_curve: The deterministic function describing the average
            drift of the state process $X^T$:
            $$
                A^T(t) = \frac1{t-t_0} \int_{t_0}^t e^{\lambda (s-t_0)}
                \sigma(s)\alpha^T(s) ds.
            $$
        brownian_factory: Factory function that creates generators for 1D
            Brownian motions. It is used to create the state process $X^T$
            associated with the model maturity $T$:
            $$
                X^T_t =  \int_{t_0}^t e^{\lambda (s-t_0)}
                \sigma(s)(\alpha^T(s) ds  + dB(s))
                = A^T(t)(t-t_0)
                + \int_{t_0}^t e^{\lambda (s-t_0)} \sigma(s) dB(s)
            $$

    Returns:
        A generator yielding paths of the Hull-White model with deterministic
        market price of risk.

    Note:
        The market price of risk process $\alpha^T$ remains deterministic for
        every model maturity $T$.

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
    return make_generator(
        params=params,
        model_maturity=model_maturity,
        state_generator=state_generator,
    )


@dataclasses.dataclass(frozen=True)
class _RiskNeutralGenerator(irm.Generator):
    """Generator of a risk-neutral Hull and White model."""

    params: Parameters
    brownian_factory: bg.Factory

    def generate(self, event_times: ut.Array) -> abc.Iterator[irm.Model]:
        generator = make_generator_determ_mpr(
            params=self.params,
            model_maturity=event_times[-1],
            average_drift_curve=np.zeros_like,
            brownian_factory=self.brownian_factory,
        )
        return generator.generate(event_times)


def make_generator_risk_neutral(
    params: Parameters,
    brownian_factory: bg.Factory,
) -> irm.Generator:
    r"""Make a generator of a risk-neutral Hull-White model.

    The generator will produce model paths under the forward martingale measure
    $\mathbb{P}^{T}$ associated with the last event time $T$ used in the
    `generate` function.

    Args:
        params: Parameters of the Hull-White model.
        brownian_factory: Factory function that creates generators for 1D
            Brownian motions. It is used to create the state process
            $$
                X^T_t =  \int_{t_0}^t e^{\lambda (s-t_0)} \sigma(s) dB^T_s,
            $$
            where $T$ is the last event time used in the `generate` function of
            the returned generator and $B^T$ is the standard Brownian motion
            under the forward martingale measure $\mathbb{P}^T$ associated with
            $T$.

    Returns:
        A generator yielding paths of the Hull-White model under the
        forward martingale measure associated with the last event time.

    """
    return _RiskNeutralGenerator(
        initial_time=params.initial_time,
        params=params,
        brownian_factory=brownian_factory,
    )
