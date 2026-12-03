r"""Valuation of options on a single stock.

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
      `cfl.asset_model.Generator`.
    - $D(s,t)$: the discount factor computed at time $s$ for maturity $t$.
    - $F(s,T)$: the forward price computed at time $s$ for maturity $t$.
    - $S(t)=F(t,T)$: the spot price at time $t$.
    - $r(s,t)$: the float rate computed at time $s$ for maturity $t$. The
      identity holds:
      $$
          D(s,t)(1+r(s,t)(t-s)) = 1.
      $$

"""

import itertools
from collections import abc

import numpy as np

from fcpy.cfl import asset_model as am
from fcpy.cfl import utils as ut


def gen_asset_flow(
    asset_flow: ut.Array,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an **asset flow**.

    Args:
        asset_flow: A table `(maturity, quantity)` describing the asset flow.
            The column of maturities `asset_flow[:,0]` is strictly increasing.
            Its first element is greater than or equal to the initial time.
        generator: A generator of `cfl.asset_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    # event times = initial time
    maturities, amounts = asset_flow[:, 0], asset_flow[:, 1]
    event_times = np.array([generator.initial_time])
    model_iter = generator.generate(event_times)
    model = next(model_iter)
    zips = model.get_discount(
        indices_event_times=0, maturities=maturities
    ) * model.get_forward(indices_event_times=0, maturities=maturities)
    value = np.einsum("i...,i->...", zips, amounts)
    for model in itertools.chain([model], model_iter):
        yield value


def gen_call(
    strike: float, maturity: float, generator: am.Generator
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **call** option.

    At maturity $T$, a holder can buy the stock at the strike $K$. The payoff
    is given by
    $$
        V(T) = \max\left(S(T)-K,0\right),
    $$
    where $S(T)$ is stock's price at $T$.

    Args:
        strike: The strike $K$.
        maturity: The maturity $T$.
        generator: A generator of `cfl.asset_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    # event times = initial time + maturity
    event_times = np.array([generator.initial_time, maturity])
    model_iter = generator.generate(event_times)
    model = next(model_iter)
    discount = model.get_discount(indices_event_times=0, maturities=maturity)
    last_idx = 1
    for model in itertools.chain([model], model_iter):
        yield discount * np.maximum(model.get_spot(last_idx) - strike, 0.0)


def gen_clique(
    strike: float,
    reset_times: ut.Array,
    aver_times: ut.Array,
    maturity: float,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **clique** option.

    The payoff at maturity $T$ is given by
    $$
        V(T) = \frac1{M} \sum_{m=1}^M \max(S(t_m) - K(t_m), 0),
    $$
    where $S(t)$ and $K(t)$ are stock's price and clique's strike at $t$,
    respectively. The strike is reset as follows:

    1. $K(t_m) = K$ if $t_m < u_1$.
    2. $K(t_m) = S(u(t_m))$, where $u(t_m)$ is the largest reset time $u_k$ such
       that $u_k < t_m$.

    The vectors of averaging and reset times are disjoint, $t_1 < u_1$ and
    $u_K < t_M$. There is at least one averaging time between any two reset
    times.

    Args:
        strike: The strike $K$.
        reset_times: A strictly increasing vector of reset times
            $(u_1,\dots,u_K)$.
        aver_times: The strictly increasing vector of averaging times
            $(t_1,\dots,t_M)$. We have $u_1 > t_1 > t_0$.
        maturity: The maturity $T$. We have $T > t_M > u_K$.
        generator: A generator of `cfl.asset_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    # event times = initial time + reset times + averaging times
    event_times = np.unique(
        np.concatenate(
            [[generator.initial_time], reset_times, aver_times], axis=None
        )
    )
    model_iter = generator.generate(event_times)
    reset_indices = np.searchsorted(event_times, reset_times)
    aver_indices = np.searchsorted(event_times, aver_times)
    repeats = np.diff(reset_indices, prepend=0, append=event_times.size) - 1
    assert np.all(np.diff(reset_indices) > 1)
    assert np.all(np.diff(aver_indices) > 0)
    assert reset_indices.size + aver_indices.size + 1 == event_times.size
    assert repeats.sum() == aver_indices.size
    assert repeats.size == reset_indices.size + 1
    assert np.all(repeats > 0)
    last_idx = event_times.size - 1
    model = next(model_iter)
    discount = model.get_discount(
        indices_event_times=0, maturities=event_times[-1]
    )
    for model in itertools.chain([model], model_iter):
        reset_strikes = np.insert(
            model.get_spot(reset_indices), obj=0, values=strike, axis=0
        )
        strikes = np.repeat(reset_strikes, repeats, axis=0)
        discount_maturity = model.get_discount(
            indices_event_times=last_idx, maturities=maturity
        )
        payoff = (
            np.mean(
                np.maximum(model.get_spot(aver_indices) - strikes, 0.0),
                axis=0,
            )
            * discount_maturity
        )
        yield discount * payoff


def gen_down_range_rebate(
    lower_barrier: float,
    barrier_times: ut.Array,
    nrange: int,
    rebate: float,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of **down over range and rebate** option.

    The holder receives a fixed rebate payment $R$ as soon as the stock price
    $S$ has stayed below the lower barrier $L$ for $M$ *consecutive* barrier
    times. In other words, the option pays $R$ at the first barrier time $t_n$
    such that
    $$
        S(t_k) < L, \; k=n, n-1,\dots,n-M+1.
    $$
    If no such sequence of consecutive events occurs, the option expires
    worthless.

    Args:
        lower_barrier: The lower barrier $L$.
        barrier_times: The strictly increasing sequence of observation times
            $(t_1,\dots,t_N)$. We have $t_1 > t_0$.
        nrange: The required number of consecutive barrier events $M$ to
            trigger the rebate ($0 < M \leq N$).
        rebate: The rebate amount $R$ paid at the exit time $t_n$.
        generator: A generator of `cfl.asset_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    # event times = initial time + barrier times
    event_times = np.insert(barrier_times, obj=0, values=generator.initial_time)
    model_iter = generator.generate(event_times)
    barrier_indices = np.arange(1, event_times.size)
    last_time = event_times[-1]
    model = next(model_iter)
    discount = model.get_discount(indices_event_times=0, maturities=last_time)
    for model in itertools.chain([model], model_iter):
        spots = model.get_spot(barrier_indices)
        barrier_events = np.insert(
            spots <= lower_barrier, obj=0, values=False, axis=0
        )
        cum_sum = np.cumsum(barrier_events, axis=0).astype(int)
        roll_sum = cum_sum[nrange:] - cum_sum[:-nrange]
        range_events = roll_sum == nrange
        pay_events = np.any(range_events, axis=0)
        idx_exit_time = np.argmax(range_events, axis=0) + nrange
        labels = "".join(chr(ord("a") + i) for i in range(idx_exit_time.ndim))
        diag_op = f"{labels}{labels}->{labels}"
        discount_maturity = model.get_discount(
            indices_event_times=idx_exit_time, maturities=last_time
        )
        discounts_last_time = np.einsum(diag_op, discount_maturity)
        payoff = pay_events * rebate / discounts_last_time
        yield discount * payoff


def gen_lookback_call(
    strike: float,
    reset_times: ut.Array,
    maturity: float,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **lookback call** option.

    A holder of the option receives the difference between the highest spot
    price observed at reset times $(t_1,\dots,t_M)$ and the strike $K$,
    floored at zero. The payoff at maturity $T$ is given by
    $$
        V(T) = \max\left(\max_{m=1,\dots,M} S(t_m) - K,0\right).
    $$

    Args:
        strike: The strike $K$.
        reset_times: The strictly increasing vector of reset times
            $(t_1,\dots,t_M)$. We have $t_1 > t_0$.
        maturity: The maturity $T$. We have $T > t_M$.
        generator: A generator of `cfl.asset_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    # event times = initial time + reset times
    event_times = np.insert(reset_times, obj=0, values=generator.initial_time)
    model_iter = generator.generate(event_times)
    last_idx = event_times.size - 1
    reset_indices = np.arange(1, event_times.size)
    model = next(model_iter)
    discount = model.get_discount(
        indices_event_times=0, maturities=event_times[-1]
    )
    for model in itertools.chain([model], model_iter):
        max_spot = np.max(model.get_spot(reset_indices), axis=0)
        discount_maturity = model.get_discount(
            indices_event_times=last_idx, maturities=maturity
        )
        payoff = np.maximum(max_spot - strike, 0.0) * discount_maturity
        yield discount * payoff


def gen_ratchet(
    reset_times: ut.Array,
    payment_times: ut.Array,
    strike: float,
    strike_spread: float,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **ratchet** option.

    The option pays the amounts
    $$
        V(t_n) = \max(S(t_n) - K(t_n), 0)
    $$
    at the payment times $(t_n)_{n=1,\dots,N}$, where $S(t_n)$ and $K(t_n)$ are
    the spot price and the strike at $t_n$, respectively. The strike is reset as
    follows:

    1. $K(t_n) = K$ if $t_n < u_1$.
    2. $K(t_n) = S(u(t_n)) + \delta K$, where $u(t_n)$ is the largest reset time
        $u_k$ such that $u_k < t_n$.

    The vectors of payments and reset times are disjoint, $t_1 < u_1$ and
    $u_M < t_N$. There is at least one payment time between any two reset times.

    Args:
        reset_times: A strictly increasing sequence of times
            $(u_1,\dots,u_M)$ at which the strike is updated.
        payment_times: A strictly increasing sequence of times
            $(t_1,\dots,t_N)$ at which payoffs occur. We have $t_0 < t_1 < u_1$
            and $u_M < t_N$.
        strike: The initial strike $K$.
        strike_spread: The spread $\delta K$ added to the spot price at a reset
            time to determine the new strike.
        generator: A generator of `cfl.asset_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    # event times = initial time + reset times + payment times
    event_times = np.unique(
        np.concatenate([[generator.initial_time], reset_times, payment_times])
    )
    model_iter = generator.generate(event_times)
    reset_indices = np.searchsorted(event_times, reset_times)
    payment_indices = np.searchsorted(event_times, payment_times)
    repeats = np.diff(reset_indices, prepend=0, append=event_times.size) - 1
    assert np.all(np.diff(reset_indices) > 1)
    assert np.all(np.diff(payment_indices) > 0)
    assert reset_indices.size + payment_indices.size + 1 == event_times.size
    assert repeats.sum() == payment_indices.size
    assert repeats.size == reset_indices.size + 1
    assert np.all(repeats > 0)
    last_time = event_times[-1]
    model = next(model_iter)
    discount = model.get_discount(indices_event_times=0, maturities=last_time)
    for model in itertools.chain([model], model_iter):
        reset_strikes = np.insert(
            model.get_spot(reset_indices) + strike_spread,
            obj=0,
            values=strike,
            axis=0,
        )
        strikes = np.repeat(reset_strikes, repeats, axis=0)
        spots = model.get_spot(payment_indices)
        discounts_last_time = model.get_discount(
            indices_event_times=payment_indices, maturities=last_time
        )
        payments = np.maximum(spots - strikes, 0.0) / discounts_last_time
        payoff = np.sum(payments, axis=0)
        yield discount * payoff


def gen_square_strike_variance_swap(
    maturity: float,
    nperiods: int,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate $K^2$, the square of the strike for a **variance swap**.

    At maturity $T=t_M$, the long position in variance swap pays

    $$
        V(T) - K^2 = \frac{1}{T - t_0} \sum_{m=1}^M
        \left(\ln\left(\frac{S(t_m)}{S(t_{m-1})} \right)\right)^2 - K^2.
    $$
    In this formula, $S(t_m)$ is the spot price at time
    $$
        t_m = t_0 + m \frac{T - t_0}{M}, \quad m=0,1,\dots,M,
    $$
    where $t_0$ is the initial time and $M$ is the number of periods used in the
    computation of the variance.

    We generate $K^2$ so that $K^2 D(t_0,T)$ is the value of the average
    variance $V(T)$ paid at $T$.

    Args:
        maturity: The maturity $T=t_M$ of the variance swap.
        nperiods: The number of periods $M$ participating in the computation of
            the variance.
        generator: A generator of `cfl.asset_model.Model`.

    Returns:
        An iterator of the forward price (the square of the swap strike) on
        realized variance computed along the generated model paths.

    """
    event_times = np.linspace(generator.initial_time, maturity, nperiods + 1)
    model_iter = generator.generate(event_times)
    indices = np.arange(event_times.size)
    for model in model_iter:
        spots = model.get_spot(indices)
        payoff = np.square(np.log(spots[1:] / spots[:-1])).sum(axis=0) / (
            maturity - generator.initial_time
        )
        yield payoff
