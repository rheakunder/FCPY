r"""Valuation of interest rate options.

All contracts are evaluated at their issue times. Given the vector of event
times $(t_0,t_1,\dots,t_M)$, the model is generated under the forward martingale
measure $\mathbb{P}^{t_M}$ corresponding to the last event time $t_M$. The
numeraire is the trading strategy $Y^{t_M}$ that starts with the initial capital
$Y^{t_M}(t_0)=1$ and takes a long position in the discount factor
$D(t,t_M)$. The wealth of the numeraire evolves in time as
$$
Y^{t_M}(t) = \frac{D(t,T)}{D(t_0,T)}, \; t\in [t_0,t_M].
$$
The pricing functions generate the present value of the $Y^{t_M}$-discounted
payoff of the option, that is, the value of the payoff expressed in terms of the
units of $Y^{t_M}$. For instance, if option's payment takes place at $t_M$ and
is given by $V(t_M)$, then the pricing function returns an iterator to
$$
V^{t_M}(t_M) = \frac{V(t_M)}{Y^{t_M}(t_M)} = D(t_0,t_M)V(t_M).
$$
A mean of the generated values yields an estimate for the arbitrage-free price
of the security.

Notations:
    - $t_0$: the initial time of a model and also the issue time for every
      option. It is the attribute `generator.initial_time` of every
      `interest_rate_model.Generator`.
    - $D(s,t)$: the discount factor computed at time $s$ for maturity $t$.
    - $r(s,t)$: the float rate computed at time $s$ for maturity $t$. We have
      the identity:
      $$
        D(s,t)(1+r(s,t)(t-s)) = 1.
      $$

"""

import itertools
from collections import abc

import numba as nb
import numpy as np

from fcpy.cfl import data_functions as df
from fcpy.cfl import interest_rate_model as irm
from fcpy.cfl import utils as ut


def gen_cap(
    params: df.CashFlow,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an interest rate **cap**.

    The payment times of the cap are given by
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    At the payment time $t_{m}$, the cap pays the *caplet*
    $$
      N\delta t \max(r(t_{m-1},t_{m-1}+\delta t) - R,0).
    $$

    Args:
        params: The notional $N$, the cap rate $R$, the period between payments
            $\delta t$, and the number of payments $M$.
        generator: A generator of `cfl.interest_rate_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    # event times = initial time + payment times except the last
    indices = np.arange(params.npayments)
    event_times = generator.initial_time + indices * params.period
    model_iter = generator.generate(event_times)
    payment_times = event_times + params.period
    last_time = event_times[-1]
    cap_amount = 1.0 + params.rate * params.period
    model = next(model_iter)
    discount = model.get_discount(indices_event_times=0, maturities=last_time)
    factor = discount * params.notional
    for model in itertools.chain([model], model_iter):
        discount_payment = model.get_discount(
            indices_event_times=indices, maturities=payment_times
        )
        caplets_at_issue = np.maximum(1.0 - discount_payment * cap_amount, 0.0)
        discount_last = model.get_discount(
            indices_event_times=indices, maturities=last_time
        )
        payoff = np.sum(caplets_at_issue / discount_last, axis=0)
        yield factor * payoff


def gen_cap_average_rate(
    params: df.CashFlow,
    naver_times: int,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **cap on average rate**.

    The payment times of the cap are given by
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    We denote by $\delta s = \delta t/K$ the period for averaging float rates.
    At time $t_{m+1}$, the holder receives the *average rate caplet*:
    $$
      N \delta t \max(Y(t_{m+1}-\delta s) - R, 0),
    $$
    where $Y(t_{m+1}-\delta s)$ is the average float rate in the interval
    $[t_m,t_{m+1})$ for the period $\delta s$:
    $$
       Y(t_{m+1}-\delta s) = \frac1{K}\sum_{k=0}^{K-1}
       r(t_m+k\delta s,t_m+ (k+1)\delta s).
    $$

    Args:
        params: The notional $N$, the cap rate $R$, the period between payments
            $\delta t$, and the number of payments $M$.
        naver_times: The number of averaging times $K$ between payments.
        generator: A generator of `cfl.interest_rate_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    # event_times = averaging times
    period = params.period / naver_times
    indices = np.arange(params.npayments * naver_times)
    event_times = generator.initial_time + indices * period
    model_iter = generator.generate(event_times)
    next_times = event_times + period
    fixed_coupon = params.rate * params.period
    last_time = event_times[-1]
    last_aver_indices = naver_times * np.arange(1, params.npayments + 1) - 1
    payment_times = generator.initial_time + params.period * np.arange(
        1, params.npayments + 1
    )
    model = next(model_iter)
    discount = model.get_discount(indices_event_times=0, maturities=last_time)
    factor = params.notional * discount
    shape = (params.npayments, naver_times) + factor.shape
    for model in itertools.chain([model], model_iter):
        discounts_next = model.get_discount(
            indices_event_times=indices, maturities=next_times
        )
        aver_coupons = 1.0 / discounts_next - 1.0
        float_coupons = np.sum(aver_coupons.reshape(shape), axis=1)
        caplets = np.maximum(float_coupons - fixed_coupon, 0.0)
        discount_payment = model.get_discount(
            indices_event_times=last_aver_indices, maturities=payment_times
        )
        discount_last = model.get_discount(
            indices_event_times=last_aver_indices, maturities=last_time
        )
        payoff = (caplets * discount_payment / discount_last).sum(axis=0)
        yield factor * payoff


def gen_coupon_bond(
    params: df.CashFlow,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **coupon bond**.

    The payment times of the bond are given by
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    At the payment time $t_{m}$, the bond pays the *coupon* $NR\delta t$. At
    the last payment time $T=t_M$, the bond also pays the notional $N$.

    Args:
        params: The notional $N$, the coupon rate $R$, the period between
            payments $\delta t$, and the number of payments $M$.
        generator: A generator of `cfl.interest_rate_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    # event times = initial time
    event_times = np.array([generator.initial_time])
    model_iter = generator.generate(event_times)
    payment_times = (
        generator.initial_time
        + np.arange(1, params.npayments + 1) * params.period
    )
    model = next(model_iter)
    discounts = model.get_discount(
        indices_event_times=0, maturities=payment_times
    )
    coupon = params.rate * params.period
    value = params.notional * (discounts.sum(axis=0) * coupon + discounts[-1])
    for model in itertools.chain([model], model_iter):
        yield value


def gen_futures_average_rate(
    maturity: float,
    ntimes: int,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate $F(t_0)$, the **futures price on average rate**.

    The futures of this type were traded on EUREX, where they were called
    *EONIA* (Effective Over Night Interest Average) futures.

    The settlement times are given by
    $$
      t_m = t_0 + m\delta t, \quad m=1,\dots,M,
    $$
    where $\delta t = \frac{T-t_0}{M}$. At maturity $T = t_M$, the futures
    price is given by
    $$
      F(T) = 1 - \frac1{M} \sum_{m=1}^M r(t_m,t_m + \delta t).
    $$

    Every futures contract involves the following transactions:

    1. It costs nothing to take long or short position at any time.
    2. At every settlement time $t_m$, a holder of a long position receives the
       difference $F(t_m)-F(t_{m-1})$ of futures prices.

    We generate $F(t_0)$ as the value of $F(T)B(T)$ paid at $T$, where $B(T)$ is
    the value at $T$ of the float account paying interest at times
    $t_1,\dots,t_M$:
    $$
      B(T) = \prod_{m=0}^{M-1} (1 + r(t_m,t_{m}+\delta t)\delta t).
    $$

    Args:
        maturity: The maturity $T$.
        ntimes: The number of settlement times $M$.
        generator: A generator of `cfl.interest_rate_model.Model`.

    Returns:
        An iterator of the futures prices computed along the generated model
        paths.

    """
    # event times = initial time + settlement times
    event_times = np.linspace(generator.initial_time, maturity, ntimes + 1)
    model_iter = generator.generate(event_times)
    indices = np.arange(ntimes + 1)
    period = event_times[1] - event_times[0]
    next_times = event_times + period
    model = next(model_iter)
    discount = model.get_discount(indices_event_times=0, maturities=maturity)
    for model in itertools.chain([model], model_iter):
        discounts_one_step = model.get_discount(
            indices_event_times=indices, maturities=next_times
        )
        float_account = 1.0 / np.prod(discounts_one_step[:-1], axis=0)
        aver_rates = (1.0 / discounts_one_step[1:] - 1.0) / period
        price = 1.0 - np.mean(aver_rates, axis=0)
        yield discount * float_account * price


@nb.vectorize([nb.float64(nb.float64, nb.float64)])
def _pos_plus(x: float, y: float) -> float:
    """Get ufunc max(x+y,0.) for NumPy."""
    return max(x + y, 0.0)


def gen_ratchet_inverse_floater(
    params: df.CashFlow,
    initial_rate: float,
    leverage: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **ratchet inverse floater**.

    The holder gets coupons $C_m$ at the payments times
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    The first coupon is
    $$
      C_1 = Nq\delta t.
    $$

    The subsequent coupons are defined recursively as
    $$
      C_m = \max(C_{m-1}+ Np (R-r(t_{m-1},t_m))\delta t,0), \quad m=2,\dots,M.
    $$

    Args:
        params: The notional $N$, the fixed rate $R$, the period between
            payments $\delta t$, and the number of payments $M$.
        initial_rate: The initial coupon rate $q$.
        leverage: The leverage factor $p$.
        generator: A generator of `cfl.interest_rate_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    # event times = initial time + payment time except the last
    indices = np.arange(params.npayments)
    event_times = generator.initial_time + indices * params.period
    model_iter = generator.generate(event_times)
    last_time = event_times[-1]
    payment_times = event_times + params.period
    fixed_coupon = params.rate * params.period
    initial_coupon = initial_rate * params.period
    model = next(model_iter)
    discount = model.get_discount(indices_event_times=0, maturities=last_time)
    factor = discount * params.notional
    for model in itertools.chain([model], model_iter):
        discount_one_period = model.get_discount(
            indices_event_times=indices, maturities=payment_times
        )
        float_coupons = 1.0 / discount_one_period[1:] - 1.0
        diffs = leverage * (fixed_coupon - float_coupons)
        coupons = _pos_plus.accumulate(
            np.insert(diffs, obj=0, values=initial_coupon, axis=0), axis=0
        )
        discount_last_time = model.get_discount(
            indices_event_times=indices, maturities=last_time
        )
        payoff = np.sum(
            coupons * discount_one_period / discount_last_time, axis=0
        )
        yield factor * payoff


def gen_reset_cap(
    params: df.CashFlow,
    spread: float,
    reset_times: ut.Array,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of **resettable cap**.

    The payment times of the cap are given by
    $$
      t_m = t_0 + m\delta t, \quad m=1,\dots,M.
    $$
    At a payment time $t_{m+1}$, the cap pays the *caplet*
    $$
      N \delta t \max(r(t_{m}, t_{m}+\delta t) - R(t_{m}), 0),
    $$
    where $R(t_m)$ is the *resettable* cap rate given by

    - The initial cap rate $q$ if there are no reset times before $t_m$.

    - The reset value determined at the previous reset time $u(t_m) < t_m$ as
    $$
      R(t_m) = r(u(t_m),u(t_m)+\delta t) + \delta r.
    $$

    Args:
        params: The parameters of the cap: the notional $N$, the initial cap
            rate $q$, the period between payments $\delta t$, and the number of
            payments $M$.
        spread: The cap spread $\delta r$ over the float rate.
        reset_times: The reset times of the cap. There is at most one reset time
            between every pair of payment times. The first reset time is
            strictly greater than the first payment time. The last reset time is
            strictly less than the last payment time. The set of reset times is
            disjoint with the set of payment times.
        generator: A generator of `cfl.interest_rate_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    # event times = initial time + reset times + payment times except the last
    cap_times = (
        generator.initial_time + np.arange(params.npayments) * params.period
    )
    event_times = np.unique(
        np.concatenate(
            (
                cap_times,
                reset_times,
            ),
            axis=None,
        )
    )
    model_iter = generator.generate(event_times)
    cap_indices = np.searchsorted(event_times, cap_times)
    reset_indices = np.searchsorted(event_times, reset_times)
    repeats = np.diff(reset_indices, prepend=-1, append=event_times.size) - 1
    assert np.all(np.diff(reset_indices) > 1)
    assert np.all(np.diff(cap_indices) > 0)
    assert reset_indices.size + cap_indices.size == event_times.size
    assert repeats.sum() == cap_indices.size
    assert repeats.size == reset_indices.size + 1
    assert np.all(repeats > 0)
    coupon_spread = spread * params.period
    initial_growth_factor = 1.0 + params.rate * params.period
    indices = np.arange(event_times.size)
    next_times = event_times + params.period
    last_time = event_times[-1]
    model = next(model_iter)
    discount = model.get_discount(indices_event_times=0, maturities=last_time)
    factor = discount * params.notional
    for model in itertools.chain([model], model_iter):
        discounts_one_step = model.get_discount(
            indices_event_times=indices, maturities=next_times
        )
        reset_growth_factors = np.insert(
            1.0 / discounts_one_step[reset_indices] + coupon_spread,
            obj=0,
            values=initial_growth_factor,
            axis=0,
        )
        growth_factors = np.repeat(reset_growth_factors, repeats, axis=0)
        caplets = np.maximum(
            1.0 - discounts_one_step[cap_indices] * growth_factors, 0.0
        )
        discounts_last_time = model.get_discount(
            indices_event_times=cap_indices, maturities=last_time
        )
        payoff = np.sum(caplets / discounts_last_time, axis=0)
        yield payoff * factor


def gen_swap(
    params: df.Swap,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an interest rate **swap**.

    The payment times of the swap are given by
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    At time $t_{m+1}$, the side paying float receives the amount
    $$
      N \delta t (R-r(t_{m},t_{m+1})).
    $$

    Args:
        params: The parameters of the swap: the notional $N$, the fixed rate
            $R$, the period between payments $\delta t$, the number of payments
            $M$, and the side of the contract described by the boolean
            `pay_float`.
        generator: A generator of `cfl.interest_rate_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    side = 2 * params.pay_float - 1
    coupon_bond_iter = gen_coupon_bond(params, generator)
    for coupon_bond in coupon_bond_iter:
        yield side * (coupon_bond - params.notional)
