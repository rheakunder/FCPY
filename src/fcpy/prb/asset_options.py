"""Valuation of options on a single stock."""

from collections import abc

from fcpy.cfl import asset_model as am
from fcpy.cfl import data_functions as df
from fcpy.cfl import utils as ut


def gen_asian_call(
    strike: float,
    aver_times: ut.Array,
    maturity: float,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an **asian call** option."""
    import numpy as np

    t0 = generator.initial_time
    event_times = np.concatenate(([t0], aver_times, [maturity]))
    idx_aver = np.arange(1, len(aver_times) + 1)

    for model in generator.generate(event_times):
        # Extract spot prices S(t_m) at each averaging time
        S_aver = np.array([model.get_forward(i, aver_times[i - 1]) for i in idx_aver])
        
        # Calculate payoff at maturity: max(1/M * sum(S_tm) - K, 0)
        payoff = np.maximum(np.mean(S_aver, axis=0) - strike, 0.0)
        
        # Express in terminal-measure numeraire units
        yield model.get_discount(0, maturity) * payoff


def gen_boost(
    notional: float,
    lower_barrier: float,
    upper_barrier: float,
    barrier_times: ut.Array,
    maturity: float,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **BOOST** option."""
    import numpy as np

    t0 = generator.initial_time
    event_times = np.concatenate(([t0], barrier_times, [maturity]))
    M = len(barrier_times)

    for model in generator.generate(event_times):
        npaths = model.get_discount(0, maturity).shape[0]
        total_pv = np.zeros(npaths)
        active_paths = np.ones(npaths, dtype=bool)

        for m, t_m in enumerate(barrier_times, start=1):
            if not np.any(active_paths):
                break

            S_m = model.get_forward(m, t_m)
            breached = (S_m < lower_barrier) | (S_m > upper_barrier)
            exiting_now = active_paths & breached

            if np.any(exiting_now):
                payoff = notional * (m - 1) / M
                total_pv += exiting_now * model.get_discount(0, t_m) * payoff

            active_paths &= ~breached

        # Remaining active paths receive full notional at maturity
        if np.any(active_paths):
            total_pv += active_paths * model.get_discount(0, maturity) * notional

        yield total_pv


def gen_capped_clique(
    params: df.CashFlow,
    maturity: float,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **capped clique** option."""
    import numpy as np

    t0 = generator.initial_time
    N = params.notional
    C = params.rate
    dt = params.period
    M = params.npayments

    idx_m = np.arange(1, M + 1)
    t_m = t0 + idx_m * dt
    event_times = np.unique(np.concatenate(([t0], t_m, [maturity])))

    for model in generator.generate(event_times):
        total_clique_return = 0.0
        
        # Locate indices in global event curve
        idx_timeline = [np.searchsorted(event_times, t) for t in np.concatenate(([t0], t_m))]
        
        for m in range(1, M + 1):
            S_prev = model.get_forward(idx_timeline[m - 1], event_times[idx_timeline[m - 1]])
            S_curr = model.get_forward(idx_timeline[m], event_times[idx_timeline[m]])
            
            periodic_return = (S_curr / S_prev) - 1.0
            total_clique_return += np.maximum(np.minimum(C * dt, periodic_return), 0.0)

        yield model.get_discount(0, maturity) * N * total_clique_return


def gen_down_range_rebate_maturity(
    lower_barrier: float,
    barrier_times: ut.Array,
    nrange: int,
    rebate: float,
    maturity: float,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of **down over range and rebate at maturity** option."""
    import numpy as np

    t0 = generator.initial_time
    event_times = np.concatenate(([t0], barrier_times, [maturity]))

    for model in generator.generate(event_times):
        npaths = model.get_discount(0, maturity).shape[0]
        consecutive_counts = np.zeros(npaths, dtype=int)
        condition_met = np.zeros(npaths, dtype=bool)

        for m, t_m in enumerate(barrier_times, start=1):
            S_m = model.get_forward(m, t_m)
            below_barrier = S_m < lower_barrier
            
            # Reset counters if barrier breached from above, otherwise increment
            consecutive_counts = np.where(below_barrier, consecutive_counts + 1, 0)
            condition_met |= (consecutive_counts >= nrange)

        yield model.get_discount(0, maturity) * np.where(condition_met, rebate, 0.0)


def gen_down_up_rebate(
    notional: float,
    lower_barrier: float,
    upper_barrier: float,
    barrier_times: ut.Array,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **down-or-up-and-rebate** barrier option."""
    import numpy as np

    t0 = generator.initial_time
    event_times = np.concatenate(([t0], barrier_times))

    for model in generator.generate(event_times):
        npaths = model.get_discount(0, barrier_times[-1]).shape[0]
        total_pv = np.zeros(npaths)
        active_paths = np.ones(npaths, dtype=bool)

        for m, t_m in enumerate(barrier_times, start=1):
            if not np.any(active_paths):
                break

            S_m = model.get_forward(m, t_m)
            breached = (S_m < lower_barrier) | (S_m > upper_barrier)
            payout_now = active_paths & breached

            if np.any(payout_now):
                total_pv += payout_now * model.get_discount(0, t_m) * notional

            active_paths &= ~breached

        yield total_pv


def gen_forward_average(
    aver_times: ut.Array,
    maturity: float,
    generator: am.Generator
) -> abc.Iterator[ut.Array]:
    r"""Generate the forward price on **average spot**."""
    import numpy as np

    t0 = generator.initial_time
    event_times = np.concatenate(([t0], aver_times, [maturity]))
    idx_aver = np.arange(1, len(aver_times) + 1)

    for model in generator.generate(event_times):
        # 1. Fetch path spot prices S(t_m) at each averaging time milestone
        S_aver = np.array([model.get_forward(i, aver_times[i - 1]) for i in idx_aver])
        
        # 2. Accumulate the pathwise un-discounted arithmetic mean of the spot values
        avg_spot = np.mean(S_aver, axis=0)
        
        # 3. Apply the terminal discount factor D(t0, T) to the payout at maturity
        D_T = model.get_discount(0, maturity)
        pv_average = D_T * avg_spot
        
        # 4. F(t0, T) = E[ D(t0, T) * A(t_M) ] / D(t0, T)
        yield pv_average / D_T


def gen_put(
    strike: float,
    maturity: float,
    generator: am.Generator
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **put** option."""
    import numpy as np

    t0 = generator.initial_time
    event_times = np.array([t0, maturity])

    for model in generator.generate(event_times):
        S_T = model.get_forward(1, maturity)
        payoff = np.maximum(strike - S_T, 0.0)
        yield model.get_discount(0, maturity) * payoff


def gen_straddle(
    strike: float,
    maturity: float,
    generator: am.Generator
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **straddle** option."""
    import numpy as np

    t0 = generator.initial_time
    event_times = np.array([t0, maturity])

    for model in generator.generate(event_times):
        S_T = model.get_forward(1, maturity)
        payoff = np.abs(S_T - strike)
        yield model.get_discount(0, maturity) * payoff


def gen_up_down_out(
    notional: float,
    lower_barrier: float,
    upper_barrier: float,
    barrier_times: ut.Array,
    maturity: float,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an **up-or-down-and-out** barrier option."""
    import numpy as np

    t0 = generator.initial_time
    event_times = np.concatenate(([t0], barrier_times, [maturity]))

    for model in generator.generate(event_times):
        npaths = model.get_discount(0, maturity).shape[0]
        knocked_out = np.zeros(npaths, dtype=bool)

        for m, t_m in enumerate(barrier_times, start=1):
            S_m = model.get_forward(m, t_m)
            knocked_out |= (S_m < lower_barrier) | (S_m > upper_barrier)

        yield model.get_discount(0, maturity) * np.where(~knocked_out, notional, 0.0)


def gen_variance_call(
    strike: float,
    maturity: float,
    nperiods: int,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **variance call**."""
    import numpy as np

    t0 = generator.initial_time
    M = nperiods
    T = maturity
    dt = (T - t0) / M

    t_m = np.array([t0 + m * dt for m in range(M + 1)])
    event_times = t_m

    for model in generator.generate(event_times):
        realized_variance_sum = 0.0
        
        for m in range(1, M + 1):
            S_prev = model.get_forward(m - 1, t_m[m - 1])
            S_curr = model.get_forward(m, t_m[m])
            realized_variance_sum += (np.log(S_curr / S_prev)) ** 2

        realized_variance = realized_variance_sum / (T - t0)
        payoff = np.maximum(realized_variance - (strike ** 2), 0.0)
        yield model.get_discount(0, maturity) * payoff