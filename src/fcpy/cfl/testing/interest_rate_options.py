r"""Interest rate options with analytical prices.

The module contains pricing algorithms for interest rate options having exact
model-independent values. These functions are useful for testing of interest
rate models.

The value of a financial security is estimated by two methods:

1. Analytically, using discount curve $D(t_0,t)$, $t\geq t_0$, at initial time
   $t_0$ returned by `generator.initial_time`.

2. Using Monte Carlo method for simulations under the forward martingale measure
   $\mathbb{P}^{t_M}$ corresponding to the last event time $t_M$.

The iterator to the difference between path estimated and analytical prices
is returned. The difference should be around zero.

"""

import itertools
from collections import abc

import numpy as np

from fcpy.cfl import data_functions as df
from fcpy.cfl import interest_rate_model as irm
from fcpy.cfl import utils as ut


def gen_cash_flow_diff(
    cash_flow: ut.Array,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate difference of estimated and exact values of a **cash flow**.

    Args:
        cash_flow: A table `(maturity, quantity)` describing the cash flow.
            The column of maturities `cash_flow[:,0]` is strictly increasing.
            Its first element is greater than or equal to the initial time.
        generator: A generator of `cfl.interest_rate_model.Model`.

    Returns:
        An iterator of the difference between estimated and analytical prices
        computed along the generated model paths.

    """
    # event times = initial time + payment times
    maturities = cash_flow[:, 0]
    amounts = cash_flow[:, 1]
    event_times = maturities
    indices = np.arange(event_times.size)
    assert generator.initial_time <= maturities[0]
    if generator.initial_time < maturities[0]:
        event_times = np.insert(
            event_times, obj=0, values=generator.initial_time
        )
        indices += 1
    model_iter = generator.generate(event_times)
    model = next(model_iter)
    value = np.einsum(
        "i...,i->...",
        model.get_discount(indices_event_times=0, maturities=maturities),
        amounts,
    )
    last_time = event_times[-1]
    factor = model.get_discount(indices_event_times=0, maturities=last_time)
    for model in itertools.chain([model], model_iter):
        discount_last = model.get_discount(
            indices_event_times=indices, maturities=last_time
        )
        payoff = np.einsum(
            "i,i...->...",
            amounts,
            1.0 / discount_last,
        )
        yield factor * payoff - value


def gen_coupon_bond_diff(
    params: df.CashFlow,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate difference of estimated and exact values of a **coupon bond**.

    The payment times of the bond are given by
    $$
        t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    At the payment time $t_{m}$, the bond pays the *coupon* $NR\delta t$. At the
    last payment time $T=t_M$, the bond also pays the notional $N$.

    Args:
        params: The notional $N$, the coupon rate $R$, the period between
            payments $\delta t$, and the number of payments $M$.
        generator: A generator of `cfl.interest_rate_model.Model`.

    Returns:
        An iterator of the difference between estimated and analytical prices
        computed along the generated model paths.

    """
    # event times = initial time + payment times
    indices = np.arange(params.npayments + 1)
    event_times = generator.initial_time + indices * params.period
    model_iter = generator.generate(event_times)
    model = next(model_iter)
    discount_period = model.get_discount(
        indices_event_times=0, maturities=event_times[1:]
    )
    coupon = params.rate * params.period
    value = params.notional * (
        discount_period.sum(axis=0) * coupon + discount_period[-1]
    )
    last_time = event_times[-1]
    discount = model.get_discount(indices_event_times=0, maturities=last_time)
    factor = discount * params.notional
    for model in itertools.chain([model], model_iter):
        payoff = (
            np.sum(
                1.0
                / model.get_discount(
                    indices_event_times=indices[1:], maturities=last_time
                ),
                axis=0,
            )
            * coupon
            + 1.0
        )
        yield factor * payoff - value


def gen_swap_diff(
    params: df.Swap,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the difference of estimated and exact values of a **swap**.

    The payment times of the swap are given by
    $$
        t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    At each payment time $t_m$, a payment is exchanged. For the party that
    pays the floating rate and receives the fixed rate, the payment is
    $$
        N \delta t (R - r(t_{m-1}, t_m)),
    $$
    where $r(t_{m-1}, t_m)$ is the float rate for the period $[t_{m-1}, t_m]$.

    Args:
        params: The parameters of the swap: the notional $N$, the fixed rate
            $R$, the period between payments $\delta t$, the number of
            payments $M$, and the side of the contract described by the boolean
            `pay_float`.
        generator: A generator of `cfl.interest_rate_model.Model`.

    Returns:
        An iterator of the difference between estimated and analytical prices
        computed along the generated model paths.

    """
    # event times = initial time + payment times
    indices = np.arange(params.npayments + 1)
    event_times = generator.initial_time + indices * params.period
    model_iter = generator.generate(event_times)
    model = next(model_iter)
    discount_period = model.get_discount(
        indices_event_times=0, maturities=event_times[1:]
    )
    side = 2 * params.pay_float - 1
    fixed_coupon = params.rate * params.period
    value = (
        side
        * params.notional
        * (
            discount_period.sum(axis=0) * fixed_coupon
            + discount_period[-1]
            - 1.0
        )
    )
    last_time = event_times[-1]
    discount = model.get_discount(indices_event_times=0, maturities=last_time)
    factor = side * discount * params.notional
    for model in itertools.chain([model], model_iter):
        float_coupons = (
            1.0
            / model.get_discount(
                indices_event_times=indices[:-1], maturities=event_times[1:]
            )
            - 1.0
        )
        swaplets = fixed_coupon - float_coupons
        payoff = np.sum(
            swaplets
            / model.get_discount(
                indices_event_times=indices[1:], maturities=last_time
            ),
            axis=0,
        )
        yield factor * payoff - value
