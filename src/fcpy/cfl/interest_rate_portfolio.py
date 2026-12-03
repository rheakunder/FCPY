r"""Trading strategies in interest rate models.

At every time $t$, a **strategy** is a portfolio
$(a(t,T_k))_{k=0,\dots,K-1}$ of zero-coupon bonds, where $a(t,T_k)$
is the number of zero-coupon bonds expiring at $T_k$. The wealth of the
strategy is
$$
  V(t) = \sum_{k=0}^{K-1} a(t,T_k)D(t,T_k),
$$
where $D(t,T_k)$ is the discount factor (=price of zero-coupon bond) for
maturity $T_k$. The strategy is *self-financing*, if its wealth evolves as
$$
  dV(t) = \sum_{k=0}^{K-1} a(t,T_k) dD(t,T_k).
$$

"""

import dataclasses
import itertools
from collections import abc

import numpy as np

from fcpy.cfl import interest_rate_model as irm
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Portfolio:
    """Portfolio of zero-coupon bonds.

    Although `frozen=True`, instances of this class are not hashable
    because `bonds` is a NumPy array, which is not hashable.

    """

    bonds: ut.Array
    """A position in zero-coupon bonds.

    A 2D NumPy array of shape `(nbonds, 2)` describing the position
    `(maturity, quantity)` in zero-coupon bonds. The column of maturities
    `bonds[:, 0]` is strictly increasing. This attribute is set to
    non-writable in `__post_init__` and must be treated as immutable for
    its lifetime.
    """

    def __post_init__(self) -> None:
        """Sets bonds to non-writable to enforce immutability."""
        self.bonds.flags.writeable = False

    def eval_bonds(self, idx_event_time: int, model: irm.Model) -> float:
        r"""Evaluates the value of the zero-coupon bonds.

        The computations are done at the event time with index
        `idx_event_time` in the framework of `model` having 1D path.

        Args:
            idx_event_time: The index of event time in `model`. The
                corresponding event time
                `model.event_times[idx_event_time]` needs to be smaller
                than or equal to every maturity in `bonds`.
            model: The interest rate model having a 1D path.

        Returns:
            The value of `bonds`.

        """
        if self.bonds.size == 0:
            return 0.0
        maturities, amounts = self.bonds[:, 0], self.bonds[:, 1]
        event_time = model.event_times[idx_event_time]
        if maturities[0] < event_time:
            raise ValueError(
                f"maturities[0]={maturities[0]} must be >="
                f" event_time={event_time}"
            )
        if not np.all(np.diff(maturities) > 0):
            raise ValueError("maturities must be strictly increasing")
        return float(
            model.get_discount(
                indices_event_times=idx_event_time, maturities=maturities
            )
            @ amounts
        )


def eval_strategy1(
    initial_wealth: float,
    short_proportion: float,
    maturity: float,
    model: irm.Model,
    show_portfolio: bool = False,
) -> ut.Array | tuple[ut.Array, list[Portfolio]]:
    r"""Evaluates a self-financing strategy with short and long bonds.

    After a trade at event time $t_m$, the portfolio contains zero-coupon
    bonds that expire at the next event time $t_{m+1}$ and at the maturity
    $T$. The proportion of the portfolio wealth invested into
    $D(t_m,t_{m+1})$ equals `short_proportion`.

    Args:
        initial_wealth: The initial wealth $V(t_0)$ of the strategy.
        short_proportion: The proportion of the portfolio wealth invested
            into the short bond that expires at the next event time.
        maturity: The maturity $T$ of the long bond. It needs to be
            strictly greater than the last event time $t_M$ in the
            `model`.
        model: An interest rate model with event times
            $(t_0,\dots,t_{M})$. The last event time is the horizon of
            the investment strategy. The model has 1D path.
        show_portfolio: The boolean controlling the output. If `True`,
            then both wealth and portfolio (family of bonds) evolutions
            are shown. If `False` (default), then only wealth evolution
            is shown.

    Returns:
        If `show_portfolio = False`, then the function returns the
        portfolio values $(V(t_m))_{m=0,\dots,M}$, as a 1D NumPy array
        with shape `(ntimes,)`.

        If `show_portfolio = True`, then the function also returns a list
        of `Portfolio` classes at times $(t_m)_{m=0,\dots,M-1}$. The
        number of elements in the list equals `ntimes-1`.

        The element of the list with index $m$ shows the composition of
        the portfolio, that is, the number of zero-coupon bonds held
        *between* event times $t_m$ and $t_{m+1}$.

    """
    times = model.event_times
    indices = np.arange(times.size)
    if maturity <= times[-1]:
        raise ValueError(
            f"maturity={maturity} must be > last event time={times[-1]}"
        )
    if initial_wealth <= 0:
        raise ValueError(f"initial_wealth={initial_wealth} must be positive")
    short_bonds = model.get_discount(
        indices_event_times=indices[:-1], maturities=times[1:]
    )
    long_bonds = model.get_discount(
        indices_event_times=indices, maturities=maturity
    )
    short_growth = 1.0 / short_bonds
    long_growth = long_bonds[1:] / long_bonds[:-1]
    portfolio_growth = (
        long_growth * (1.0 - short_proportion) + short_growth * short_proportion
    )
    portfolio_growth = np.insert(portfolio_growth, 0, 1.0)
    portfolio_values = np.cumprod(portfolio_growth) * initial_wealth
    if not show_portfolio:
        return portfolio_values
    short_values = portfolio_values[:-1] * short_proportion
    long_values = portfolio_values[:-1] - short_values
    short_amounts = short_values / short_bonds
    long_amounts = long_values / long_bonds[:-1]
    portfolios = [
        Portfolio(
            bonds=np.array([[time, short_amount], [maturity, long_amount]]),
        )
        for time, short_amount, long_amount in zip(
            times[1:], short_amounts, long_amounts
        )
    ]
    return (portfolio_values, portfolios)


def eval_strategy2(
    initial_wealth: float,
    proportions: ut.Array,
    model: irm.Model,
    show_portfolio: bool = False,
) -> ut.Array | tuple[ut.Array, list[Portfolio]]:
    r"""Evaluates a strategy with fixed proportions in zero-coupon bonds.

    At every event time $t_m$, the proportion of the portfolio wealth
    invested into zero-coupon bond with maturity $T_k$ equals $\pi_k$.

    Args:
        initial_wealth: The initial wealth $V(t_0)$ of the strategy.
        proportions: The NumPy array of shape `(nmaturities, 2)`
            representing the table `(maturities, proportions)`, where

            - `maturities`: the column of maturities $(T_k)$. This
              vector is strictly increasing and its first element is
              greater than or equal to the last event time $t_M$ in the
              `model`.
            - `proportions`: the column of proportions $(\pi_k)$. At
              event time $t_m$, the value of the position in bonds for
              maturity $T_k$ is
              $$
                a(t_m,T_k) D(t_m,T_k) = \pi_k V(t_m).
              $$
              We have $\sum_k \pi_k = 1$.

        model: An interest rate model with event times
            $(t_0,\dots,t_{M})$. The model has 1D path.
        show_portfolio: The boolean controlling the output. If `True`,
            then both wealth and portfolio (family of bonds) evolutions
            are shown. If `False` (default), then only wealth evolution
            is shown.

    Returns:
        If `show_portfolio = False`, then the function returns the
        portfolio values $(V(t_m))_{m=0,\dots,M}$, as a 1D NumPy array
        with shape `(ntimes,)`.

        If `show_portfolio = True`, then the function also returns a list
        of `Portfolio` classes at times $(t_m)_{m=0,\dots,M-1}$. The
        number of elements in the list equals `ntimes-1`.

        The element of the list with index $m$ shows the composition of
        the portfolio, that is, the number of zero-coupon bonds *between*
        event times $t_m$ and $t_{m+1}$.

    """
    ntimes = model.event_times.size
    indices = np.arange(ntimes).reshape(ntimes, 1)
    maturities, props = proportions[:, 0], proportions[:, 1]
    if not np.all(np.diff(maturities) > 0):
        raise ValueError("maturities must be strictly increasing")
    if maturities[0] < model.event_times[-1]:
        raise ValueError(
            f"maturities[0]={maturities[0]} must be >= last event time"
            f"={model.event_times[-1]}"
        )
    if not np.isclose(np.sum(props), 1.0):
        raise ValueError(f"proportions must sum to 1, got {np.sum(props)}")
    if initial_wealth <= 0:
        raise ValueError(f"initial_wealth={initial_wealth} must be positive")
    discounts = model.get_discount(
        indices_event_times=indices, maturities=maturities
    )
    bond_growth = discounts[1:] / discounts[:-1]
    portfolio_growth = bond_growth @ props
    portfolio_vals = initial_wealth * np.cumprod(
        np.insert(portfolio_growth, 0, 1.0)
    )
    if not show_portfolio:
        return portfolio_vals
    bond_amounts = portfolio_vals[:-1, None] * props / discounts[:-1]
    portfolios = [
        Portfolio(
            bonds=np.column_stack((maturities, bond_amount)),
        )
        for bond_amount in bond_amounts
    ]
    return (portfolio_vals, portfolios)


def _calc_turnover(
    prev: Portfolio, curr: Portfolio, idx: int, model: irm.Model
) -> float:
    """Calculates the turnover due to rebalance."""
    time = model.event_times[idx]
    prev_bonds = prev.bonds if prev.bonds.size > 0 else np.array([(time, 0.0)])
    curr_bonds = curr.bonds if curr.bonds.size > 0 else np.array([(time, 0.0)])
    maturities = np.union1d(prev_bonds[:, 0], curr_bonds[:, 0])
    prev_indices = np.searchsorted(maturities, prev_bonds[:, 0])
    curr_indices = np.searchsorted(maturities, curr_bonds[:, 0])
    prev_amounts = np.zeros(maturities.size)
    curr_amounts = np.zeros_like(prev_amounts)
    prev_amounts[prev_indices] = prev_bonds[:, 1]
    curr_amounts[curr_indices] = curr_bonds[:, 1]
    discounts = model.get_discount(
        indices_event_times=idx, maturities=maturities
    )
    return float(0.5 * np.abs(curr_amounts - prev_amounts) @ discounts)


def eval_turnover(
    strategy: abc.Sequence[Portfolio], model: irm.Model, start: int = 0
) -> float:
    r"""Calculates the total turnover of a trading `strategy`.

    The *turnover* at rebalancing time $t_{m+1}$ is defined as
    $$
      \frac{1}{2} \sum_k |a(t_{m+1},T_k) - a(t_m,T_k)| D(t_{m+1}, T_k),
    $$
    where the sum is over all bonds held in the strategy before or after
    the rebalance.

    Args:
        strategy: A trading strategy as a sequence of `Portfolio`
            classes. An element of the sequence with index `idx`
            describes the positions in zero-coupon bonds between model
            event times having indexes `start+idx` and `start+idx+1`.
            We should have

            `start + len(strategy) <= model.event_times.size`

        model: An interest rate model. The model has 1D path.
        start: The index of the event time where `strategy` starts. The
            default is 0, in which case, the strategy starts at the
            initial time of the `model`.

    Returns:
        The total turnover of the trading `strategy`, that is, the sum
        of turnovers over all trading times.

    """
    turnovers = [
        _calc_turnover(prev=prev, curr=curr, idx=start + idx + 1, model=model)
        for idx, (prev, curr) in enumerate(itertools.pairwise(strategy))
    ]
    return float(np.sum(turnovers, axis=0))


def make_float_account(
    initial_wealth: float,
    model: irm.Model,
) -> tuple[ut.Array, list[Portfolio]]:
    r"""Constructs a rollover strategy for a float account.

    After a trade at event time $t_m$, the portfolio contains zero-coupon
    bonds that expire at the next event time $t_{m+1}$.

    Args:
        initial_wealth: The initial wealth $V(t_0)$ of the strategy.
        model: An interest rate model with event times
            $(t_0,\dots,t_{M})$. The last event time is the horizon of
            the investment strategy. The model has 1D path.

    Returns:
        The first argument is the 1D NumPy array of portfolio values
        $(V(t_m))_{m=0,\dots,M}$. The array has shape `(ntimes,)`.

        The second argument is the list of `Portfolio` classes at times
        $(t_m)_{m=0,\dots,M-1}$. The number of elements in the list
        equals `ntimes-1`.

        The element of the list with index $m$ shows the composition of
        the portfolio, that is, the number of zero-coupon bonds *between*
        event times $t_m$ and $t_{m+1}$.

    """
    times = model.event_times
    indices = np.arange(times.size)
    assert initial_wealth > 0
    bonds = model.get_discount(
        indices_event_times=indices[:-1], maturities=times[1:]
    )
    growth = 1.0 / bonds
    values = np.cumprod(np.insert(growth, 0, 1.0)) * initial_wealth
    amounts = values[:-1] / bonds
    portfolios = [
        Portfolio(
            bonds=np.array([[time, amount]]),
        )
        for time, amount in zip(times[1:], amounts)
    ]
    return (values, portfolios)


def is_self_financing(
    strategy: abc.Sequence[Portfolio], model: irm.Model, start: int = 0
) -> bool:
    """Checks whether the `strategy` is self-financing.

    Args:
        strategy: A trading strategy as a sequence of `Portfolio`
            classes. An element of the sequence with index `idx`
            describes the positions in zero-coupon bonds between event
            times of the `model` having indexes `start + idx` and
            `start + idx + 1`. We should have

            `start + len(strategy) <= model.event_times.size`

        model: An interest rate model. The model has 1D path.
        start: The index of the event time where `strategy` starts. The
            default is 0, in which case, the strategy starts at the
            initial time of the `model`.

    Returns:
        `True` if the `strategy` is self-financing and `False` if not.

    """
    return all(
        np.isclose(
            prev.eval_bonds(idx_event_time=start + idx + 1, model=model),
            curr.eval_bonds(idx_event_time=start + idx + 1, model=model),
        )
        for idx, (prev, curr) in enumerate(itertools.pairwise(strategy))
    )
