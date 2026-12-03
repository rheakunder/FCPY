r"""Trading strategies in a model for a single stock.

At every time $t$, a **strategy** is a portfolio containing two parts:

1. A family $(a(t,T_k))_{k=0,\dots,K-1}$ of zero-coupon bonds, where
   $a(t,T_k)$ is the number of zero-coupon bonds expiring at $T_k$. The
   value of this family of bonds is
   $$
   V^{\text{bonds}}(t) = \sum_{k=0}^{K-1} a(t,T_k)D(t,T_k),
   $$
   where $D(t,T)$ denotes the price a zero-coupon bond (=discount
   factor) expiring at $T$.

2. A family $(b(t,T_l))_{l=0,\dots,L-1}$ of zips, where $b(t,T_l)$ is
   the number of zips expiring at $T_l$. A zip or zippo (Zero Price
   Call Option) with maturity $T$ is a security paying one stock at
   time $T$. If the stock is a unit of foreign currency, then zip is a
   zero-coupon bond for foreign currency. The value of this family of
   zips is
   $$
   V^{\text{zips}}(t) = \sum_{l=0}^{L-1} b(t,T_l) D(t,T_l) F(t, T_l),
   $$
   where $F(t,T)$ is the forward price for maturity $T$.

The wealth of the strategy is
$$
V(t) = V^{\text{bonds}}(t) + V^{\text{zips}}(t).
$$
The strategy is *self-financing* if its wealth evolves in time as
$$
dV(t) = \sum_{k=0}^{K-1} a(t,T_k) dD(t,T_k)
         + \sum_{l=0}^{L-1} b(t,T_l) d\left(D(t,T_l)F(t,T_l)\right).
$$

"""

import dataclasses
from collections import abc
import numpy as np
import itertools

from fcpy.cfl import asset_model as am
from fcpy.cfl import interest_rate_portfolio as irp
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Portfolio(irp.Portfolio):
    """Portfolio of zero-coupon bonds and stock zips.

    Although `frozen=True`, instances of this class are not hashable
    because `bonds` and `zips` are NumPy arrays, which are not hashable.

    """

    zips: ut.Array
    """A position in zips.

    A 2D NumPy array of shape `(npayments, 2)` describing the position
    `(maturity, quantity)` in zips. The column of maturities is strictly
    increasing. This attribute is set to non-writable in `__post_init__`
    and must be treated as immutable for its lifetime.
    """

    def __post_init__(self) -> None:
        """Sets bonds and zips to non-writable to enforce immutability."""
        self.zips.flags.writeable = False
        if hasattr(self, 'bonds'):
            self.bonds.flags.writeable = False

    def eval_zips(self, idx_event_time: int, model: am.Model) -> float:
        r"""Evaluates the value of zips."""
        if self.zips.size == 0:
            return 0.0
            
        maturities, amounts = self.zips[:, 0], self.zips[:, 1]
        event_time = model.event_times[idx_event_time]
        
        # Validation checks
        if maturities[0] < event_time:
            raise ValueError(f"maturities[0]={maturities[0]} must be >= event_time={event_time}")
        if not np.all(np.diff(maturities) > 0):
            raise ValueError("maturities must be strictly increasing")
            
        # Get Discount factor D(t, T) and Forward Price F(t, T)
        D = model.get_discount(indices_event_times=idx_event_time, maturities=maturities)
        F = model.get_forward(indices_event_times=idx_event_time, maturities=maturities)
        
        # FORCE 1D: This ensures that even with 1 zip, the calculation results 
        # in a 1D vector compatible with the @ operator, preventing the crash.
        zip_values = np.atleast_1d(np.squeeze(D) * np.squeeze(F))
        return float(zip_values @ amounts)


@dataclasses.dataclass
class Myopic1F:
    r"""Optimal myopic trading strategies for a 1-factor asset model."""

    initial_wealth: float
    model: am.Model
    mean_reversion: float
    volatilities: ut.FloatOrArray
    market_prices_risk: ut.FloatOrArray
    relative_risk_aversion: float

    def eval_strategy1(
        self, show_portfolio: bool = False
    ) -> ut.Array | tuple[ut.Array, list[Portfolio]]:
        r"""Evaluates the optimal myopic strategy of type 1."""
        times = self.model.event_times
        M = len(times) - 1
        values = np.zeros(M + 1)
        values[0] = self.initial_wealth
        portfolios = []
        
        vols = np.asarray(self.volatilities)
        alphas = np.asarray(self.market_prices_risk)
        
        for m in range(M):
            t_m = times[m]
            t_next = times[m+1]
            V_m = values[m]
            
            alpha = alphas if alphas.ndim == 0 else alphas[m]
            sigma = vols if vols.ndim == 0 else vols[m]
            
            # Optimal demand for risky asset
            delta_hat = (alpha / (self.relative_risk_aversion * sigma)) * \
                        np.exp(-self.mean_reversion * (t_m - times[0])) * V_m
            
            D_m = self.model.get_discount(m, t_next)
            F_m = self.model.get_forward(m, t_next)
            
            denom = D_m * F_m * np.exp(-self.mean_reversion * (t_next - times[0]))
            b = delta_hat / denom
            a = (V_m - b * D_m * F_m) / D_m
            
            portfolios.append(Portfolio(bonds=np.array([[t_next, a]]), zips=np.array([[t_next, b]])))
            
            D_next = self.model.get_discount(m + 1, t_next)
            F_next = self.model.get_forward(m + 1, t_next)
            values[m + 1] = a * 1.0 + b * D_next * F_next
            
        return (values, portfolios) if show_portfolio else values

    def eval_strategy2(
        self, show_portfolio: bool = False
    ) -> ut.Array | tuple[ut.Array, list[Portfolio]]:
        r"""Evaluates the optimal myopic strategy of type 2."""
        times = self.model.event_times
        M = len(times) - 1
        T = times[-1]
        values = np.zeros(M + 1)
        values[0] = self.initial_wealth
        portfolios = []
        
        vols = np.asarray(self.volatilities)
        alphas = np.asarray(self.market_prices_risk)
        
        for m in range(M):
            t_m = times[m]
            V_m = values[m]
            
            alpha = alphas if alphas.ndim == 0 else alphas[m]
            sigma = vols if vols.ndim == 0 else vols[m]
            
            delta_hat = (alpha / (self.relative_risk_aversion * sigma)) * \
                        np.exp(-self.mean_reversion * (t_m - times[0])) * V_m
            
            D_m = self.model.get_discount(m, T)
            F_m = self.model.get_forward(m, T)
            
            # Solve for optimal zip quantity using fixed horizon T
            denom = D_m * F_m * np.exp(-self.mean_reversion * (T - times[0]))
            b = delta_hat / denom
            a = (V_m - b * D_m * F_m) / D_m
            
            portfolios.append(Portfolio(bonds=np.array([[T, a]]), zips=np.array([[T, b]])))
            
            D_next = self.model.get_discount(m + 1, T)
            F_next = self.model.get_forward(m + 1, T)
            values[m + 1] = a * D_next + b * D_next * F_next
            
        return (values, portfolios) if show_portfolio else values

def eval_strategy1(
    initial_wealth: float,
    stock_proportion: float,
    model: am.Model,
    show_portfolio: bool = False,
) -> ut.Array | tuple[ut.Array, list[Portfolio]]:
    r"""Evaluates a self-financing strategy with a fixed proportion in stock."""
    times = model.event_times
    M = len(times) - 1
    values = np.zeros(M + 1)
    values[0] = initial_wealth
    portfolios = []
    
    for m in range(M):
        t_next = times[m+1]
        V_m = values[m]
        
        # Market data at time t_m
        D_m = model.get_discount(indices_event_times=m, maturities=t_next)
        F_m = model.get_forward(indices_event_times=m, maturities=t_next)
        
        # Allocate wealth
        zip_val = stock_proportion * V_m
        bond_val = (1.0 - stock_proportion) * V_m
        
        # Calculate quantities
        b = zip_val / (D_m * F_m)
        a = bond_val / D_m
        
        # Store portfolio: bond and zip expiring at next time step
        bonds_arr = np.array([[t_next, a]])
        zips_arr = np.array([[t_next, b]])
        portfolios.append(Portfolio(bonds=bonds_arr, zips=zips_arr))
        
        # Update wealth for m+1
        D_next = model.get_discount(indices_event_times=m+1, maturities=t_next)
        F_next = model.get_forward(indices_event_times=m+1, maturities=t_next)
        
        # Value at t_{m+1} is the payoff: a * D(t_{m+1}, t_{m+1}) + b * D * F
        # Note: D(t_{m+1}, t_{m+1}) is 1.0
        values[m+1] = a * 1.0 + b * D_next * F_next
        
    if show_portfolio:
        return values, portfolios
    return values

def eval_strategy2(
    initial_wealth: float,
    proportions: ut.Array,
    model: am.Model,
    show_portfolio: bool = False,
) -> ut.Array | tuple[ut.Array, list[Portfolio]]:
    r"""Evaluates a strategy with fixed proportions in bonds and zips."""
    ntimes = model.event_times.size
    values = np.zeros(ntimes)
    values[0] = initial_wealth
    portfolios = []
    
    maturities = proportions[:, 0]
    pi_bonds = proportions[:, 1]
    pi_zips = proportions[:, 2]
    
    for m in range(ntimes - 1):
        V_m = values[m]
        
        # Get market data for all targeted maturities
        D_m = model.get_discount(indices_event_times=m, maturities=maturities)
        F_m = model.get_forward(indices_event_times=m, maturities=maturities)
        
        # Calculate quantities: a = (pi_b * V_m) / D(t, T), b = (pi_z * V_m) / (D * F)
        a = (pi_bonds * V_m) / D_m
        b = (pi_zips * V_m) / (D_m * F_m)
        
        # Store positions in the portfolio
        bonds_arr = np.column_stack((maturities, a))
        zips_arr = np.column_stack((maturities, b))
        portfolios.append(Portfolio(bonds=bonds_arr, zips=zips_arr))
        
        # Calculate wealth at t_{m+1} by valuing the portfolio with t_{m+1} prices
        D_next = model.get_discount(indices_event_times=m+1, maturities=maturities)
        F_next = model.get_forward(indices_event_times=m+1, maturities=maturities)
        
        values[m+1] = np.sum(a * D_next) + np.sum(b * D_next * F_next)
        
    if show_portfolio:
        return values, portfolios
    return values

def eval_turnover(
    strategy: abc.Sequence[Portfolio], model: am.Model, start: int = 0
) -> float:
    r"""Calculates the total turnover of a trading `strategy`."""
    total_turnover = 0.0
    
    for idx, (prev, curr) in enumerate(itertools.pairwise(strategy)):
        # Rebalance time index m = start + idx + 1
        m = start + idx + 1
        
        # 1. Turnover for Zero-Coupon Bonds
        # Convert bond arrays to dictionaries for easy lookup by maturity T_k
        bond_old = dict(prev.bonds) if prev.bonds.size > 0 else {}
        bond_new = dict(curr.bonds) if curr.bonds.size > 0 else {}
        
        all_b_mats = set(bond_old.keys()).union(set(bond_new.keys()))
        for T_k in all_b_mats:
            a_old = bond_old.get(T_k, 0.0)
            a_new = bond_new.get(T_k, 0.0)
            D = model.get_discount(indices_event_times=m, maturities=T_k)
            total_turnover += 0.5 * abs(a_new - a_old) * D
            
        # 2. Turnover for Zips
        zip_old = dict(prev.zips) if prev.zips.size > 0 else {}
        zip_new = dict(curr.zips) if curr.zips.size > 0 else {}
        
        all_z_mats = set(zip_old.keys()).union(set(zip_new.keys()))
        for T_l in all_z_mats:
            b_old = zip_old.get(T_l, 0.0)
            b_new = zip_new.get(T_l, 0.0)
            D = model.get_discount(indices_event_times=m, maturities=T_l)
            F = model.get_forward(indices_event_times=m, maturities=T_l)
            
            # Turnover cost includes Forward dynamics
            total_turnover += 0.5 * abs(b_new - b_old) * D * F
            
    return float(total_turnover)


def make_float_fx_account(
    initial_wealth: float,
    model: am.Model,
) -> tuple[ut.Array, list[Portfolio]]:
    r"""Constructs a rollover strategy for a foreign float account."""
    times = model.event_times
    ntimes = times.size
    values = np.zeros(ntimes)
    values[0] = initial_wealth
    portfolios = []
    
    # Iterate through each event time to rebalance
    for m in range(ntimes - 1):
        t_next = times[m+1]
        
        # At t_m, roll wealth into the zip expiring at t_{m+1}
        # V(t_m) = b * D(t_m, t_{m+1}) * F(t_m, t_{m+1})
        D_m = model.get_discount(indices_event_times=m, maturities=t_next)
        F_m = model.get_forward(indices_event_times=m, maturities=t_next)
        
        # Calculate quantity of zips required to hold current wealth
        b = values[m] / (D_m * F_m)
        
        # Create portfolio with zero bonds and one zip position
        bonds_arr = np.empty((0, 2))
        zips_arr = np.array([[t_next, b]])
        portfolios.append(Portfolio(bonds=bonds_arr, zips=zips_arr))
        
        # Calculate wealth at the next event time t_{m+1}
        D_next = model.get_discount(indices_event_times=m+1, maturities=t_next)
        F_next = model.get_forward(indices_event_times=m+1, maturities=t_next)
        
        # Value at t_{m+1} is simply the payoff of the zips
        values[m+1] = b * D_next * F_next
        
    return values, portfolios


def is_self_financing(
    strategy: abc.Sequence[Portfolio], model: am.Model, start: int = 0
) -> bool:
    """Checks whether the `strategy` is self-financing."""
    for idx, (prev, curr) in enumerate(itertools.pairwise(strategy)):
        # Rebalance occurs at the time index m = start + idx + 1
        m = start + idx + 1
        
        # 1. Evaluate the ending value of the previous portfolio at time t_m
        # V_old(t_m) = prev.bonds(t_m) + prev.zips(t_m)
        val_old = prev.eval_bonds(idx_event_time=m, model=model) + \
                  prev.eval_zips(idx_event_time=m, model=model)
        
        # 2. Evaluate the cost of the new portfolio at time t_m
        # V_new(t_m) = curr.bonds(t_m) + curr.zips(t_m)
        val_new = curr.eval_bonds(idx_event_time=m, model=model) + \
                  curr.eval_zips(idx_event_time=m, model=model)
        
        # 3. Check for equality within floating-point tolerance
        if not np.isclose(val_old, val_new, atol=1e-5):
            return False
            
    return True