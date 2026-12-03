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

from collections import abc

from fcpy.cfl import data_functions as df
from fcpy.cfl import interest_rate_model as irm
from fcpy.cfl import utils as ut


def gen_call_average_rate(
    notional: float,
    period: float,
    aver_times: ut.Array,
    maturity: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **call on average rate**.

    At maturity $T$, the holder of the option has the right to invest notional
    $N$ at the average float rate:
    $$
      R(t_M) = \frac1{M} \sum_{m=1}^M r(t_m,t_m + \delta t).
    $$
    In the case of exercise, the owner pays $N$ at time $T$ and receives
    $N(1+R(t_M)\delta t)$ at time $T+\delta t$.

    Args:
        notional: The notional $N$.
        period: The period $\delta t$ for float rate.
        aver_times: The strictly increasing vector of averaging times
            $(t_1,\dots,t_M)$. We have $t_1 > t_0$.
        maturity: The maturity $T$. We have $T > t_M$.
        generator: A generator of `cfl.interest_rate_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    import numpy as np

    t0 = generator.initial_time
    
    # 1. Define the event times ensuring they are strictly increasing
    event_times = np.concatenate(([t0], aver_times, [maturity]))
    
    # 2. Track the indices for our event_times array
    idx_aver = np.arange(1, len(aver_times) + 1)
    idx_T = len(aver_times) + 1

    for model in generator.generate(event_times):
        # 3. Extract discount factors and compute float rates at each averaging time
        # Using a list comprehension safely handles dimension broadcasting for npaths
        D_aver = np.array([
            model.get_discount(i, t_m + period) 
            for i, t_m in zip(idx_aver, aver_times)
        ])
        
        # r(t_m, t_m+dt) * dt = 1 / D(t_m, t_m+dt) - 1
        # R(t_M) * dt is the mean of these values over the M periods (axis=0)
        R_dt = np.mean(1.0 / D_aver - 1.0, axis=0)
        
        # 4. Compute equivalent payoff at maturity T
        D_T = model.get_discount(idx_T, maturity + period)
        V_T = notional * np.maximum(-1.0 + D_T * (1.0 + R_dt), 0.0)
        
        # 5. Discount the payoff back to t0 using the numeraire logic
        D_t0 = model.get_discount(0, maturity)
        yield D_t0 * V_T

def gen_cap_arrears(
    params: df.CashFlow,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an interest rate **cap set in arrears**.

    The payment times of the cap are given by
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    At payment time $t_{m}$, the cap pays the *caplet set in arrears*:
    $$
      N\delta t \max(r(t_{m},t_m+\delta t) - R,0).
    $$
    Contrary to the usual cap, the payment at $t_m$ is determined by the
    current float rate $r(t_m,t_{m}+\delta t)$, not the float rate computed a
    period before.

    Args:
        params: The notional $N$, the cap rate $R$, the period between
            payments $\delta t$, and the number of payments $M$.
        generator: A generator of `cfl.interest_rate_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    import numpy as np

    t0 = generator.initial_time
    # FIX: Updated attribute names to match the CashFlow dataclass exactly
    M = params.npayments
    dt = params.period
    N = params.notional
    R = params.rate

    # 1. Define the strictly increasing event times: t0, t1, ..., tM
    idx_m = np.arange(1, M + 1)
    t_m = t0 + idx_m * dt
    event_times = np.concatenate(([t0], t_m))

    for model in generator.generate(event_times):
        # 2. Extract forward discounts D(t_m, t_m + dt)
        D_forward = np.array([
            model.get_discount(m, t + dt) 
            for m, t in zip(idx_m, t_m)
        ])
        
        # 3. Compute float rates r(t_m, t_m + dt)
        float_rates = (1.0 / D_forward - 1.0) / dt
        
        # 4. Compute caplet payoffs at each t_m
        caplets = N * dt * np.maximum(float_rates - R, 0.0)
        
        # 5. Get discount factors from t0 to each t_m
        D_t0 = np.array([
            model.get_discount(0, t) 
            for t in t_m
        ])
        
        # 6. Discount back to t0 and sum across all M payments (axis=0)
        yield np.sum(D_t0 * caplets, axis=0)

def gen_cash_flow(
    cash_flow: ut.Array,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **cash flow**.

    Args:
        cash_flow: A table `(maturity, quantity)` describing the cash flow.
            The column of maturities `cash_flow[:,0]` is strictly increasing.
            Its first element is greater than or equal to the initial time.
        generator: A generator of `cfl.interest_rate_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    import numpy as np

    t0 = generator.initial_time
    maturities = cash_flow[:, 0]
    quantities = cash_flow[:, 1]

    # 1. Ensure event times are strictly increasing and start with t0
    if maturities[0] == t0:
        event_times = maturities
    else:
        event_times = np.concatenate(([t0], maturities))

    for model in generator.generate(event_times):
        # 2. Calculate the Present Value (PV) of each cash flow
        # model.get_discount(0, T) discounts from t0 (index 0) to maturity T
        pv_list = [
            q * model.get_discount(0, T) 
            for q, T in zip(quantities, maturities)
        ]
        
        # 3. Sum the discounted cash flows for all paths
        yield np.sum(pv_list, axis=0)


def gen_deferred_start_average_rate_swap(
    params: df.Swap,
    aver_times: ut.Array,
    issue_time: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **deferred start average rate swap**.

    The swap starts at $T$ and has the payment times
    $$
      t_m = T + m \delta t, \quad m=1,\dots,M.
    $$
    At time $t_{m+1}$, the side paying float receives the amount
    $$
      N \delta t (R(s_K)-r(t_{m},t_{m+1})).
    $$
    The fixed rate in the swap is given by
    $$
      R(s_K) = \frac1{K+1} \left(R_0 + \sum_{k=1}^K r(s_k, \delta t, M)\right),
    $$
    where $r(s,\delta t, M)$ is the market swap rate at time $s$ for the swap
    with the period $\delta t$ and the number of payments $M$.

    Args:
        params: The notional $N$, the initial fixed rate $R_0$, the period
            between payments $\delta t$, the number of payments $M$, and the
            side of the contract described by the boolean `pay_float`.
        aver_times: A strictly increasing array of averaging times
            $(s_1,\dots,s_K)$ such that $t_0 < s_1$ and $s_K < T$.
        issue_time: The issue time $T$.
        generator: A generator of `cfl.interest_rate_model.Model`.

    Returns:
        An iterator of the option values computed along the generated model
        paths.

    """
    import numpy as np

    t0 = generator.initial_time
    dt = params.period
    M = params.npayments
    N = params.notional
    R0 = params.rate
    pay_float = params.pay_float
    
    # If we pay float, we receive fixed. So value = Fixed - Float
    sign = 1.0 if pay_float else -1.0
    K = len(aver_times)
    
    # 1. Event times for the generator: t0 followed by the averaging times
    event_times = np.concatenate(([t0], aver_times))
    
    for model in generator.generate(event_times):
        r_swap_sum = 0.0
        
        # 2. Calculate the market swap rate at each s_k
        for k, s_k in enumerate(aver_times, start=1):
            # Extract discount factors from s_k to future payment times s_k + m*dt
            D_m = np.array([
                model.get_discount(k, s_k + m * dt) 
                for m in range(1, M + 1)
            ])
            D_sum = np.sum(D_m, axis=0)
            D_last = D_m[-1]
            
            # Market swap rate formula
            r_swap_k = (1.0 - D_last) / (dt * D_sum)
            r_swap_sum += r_swap_k
            
        # 3. Compute the path-dependent fixed rate R(s_K)
        R_sK = (R0 + r_swap_sum) / (K + 1)
        
        # 4. Compute Present Value at t0 for the main swap starting at issue_time T
        D_T_m = np.array([
            model.get_discount(0, issue_time + m * dt) 
            for m in range(1, M + 1)
        ])
        
        PV_fixed_annuity = np.sum(D_T_m, axis=0) * dt
        
        # PV of floating leg is just D(t0, T) - D(t0, T + M*dt)
        D_T = model.get_discount(0, issue_time)
        D_T_last = D_T_m[-1]
        PV_float = D_T - D_T_last
        
        # 5. Calculate total swap value and apply sign
        yield sign * N * (R_sK * PV_fixed_annuity - PV_float)

import collections.abc as abc
import numpy as np

def gen_forward_start_cap(
    notional: float,
    period: float,
    npayments: int,
    issue_time: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **forward start cap**."""
    import numpy as np
    
    t0 = generator.initial_time
    dt = period
    M = npayments
    T = issue_time
    
    reset_times = np.array([T + m * dt for m in range(M)])
    payment_times = reset_times + dt
    event_times = np.concatenate(([t0], [T], reset_times[1:]))
    
    idx_T = 1
    idx_reset = np.arange(1, M + 1)

    for model in generator.generate(event_times):
        D_swap = np.array([
            model.get_discount(idx_T, T + m * dt) 
            for m in range(1, M + 1)
        ])
        swap_rate = (1.0 - D_swap[-1]) / (dt * np.sum(D_swap, axis=0))
        
        total_val = 0.0
        for m, (idx_r, t_r, t_p) in enumerate(zip(idx_reset, reset_times, payment_times)):
            D_forward = model.get_discount(idx_r, t_p)
            r_float = (1.0 / D_forward - 1.0) / dt
            caplet = notional * dt * np.maximum(r_float - swap_rate, 0.0)
            total_val += model.get_discount(0, t_p) * caplet
            
        yield total_val


def gen_forward_start_swaption(
    notional: float,
    period: float,
    npayments: int,
    pay_float: bool,
    issue_time: float,
    maturity: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **forward start swaption**."""
    import numpy as np

    t0 = generator.initial_time
    U = issue_time
    T = maturity
    dt = period
    M = npayments
    sign = 1.0 if pay_float else -1.0

    # The timeline requires tracking: t0, fixing time U, and swaption maturity T
    event_times = np.array([t0, U, T])
    
    for model in generator.generate(event_times):
        # 1. Calculate the market swap rate R(U, \delta t, M) fixed at issue time U
        # Swap Rate = (D(U, U) - D(U, U + M*dt)) / (\delta t * \sum_{m=1}^M D(U, U + m*dt))
        D_swap_U = np.array([
            model.get_discount(1, U + m * dt) 
            for m in range(1, M + 1)
        ])
        swap_rate_U = (1.0 - D_swap_U[-1]) / (dt * np.sum(D_swap_U, axis=0))
        
        # 2. Evaluate the underlying swap components at swaption maturity time T
        # Fixed leg annuity and floating leg values observed from index 2 (time T)
        D_swap_T = np.array([
            model.get_discount(2, T + m * dt) 
            for m in range(1, M + 1)
        ])
        PV_annuity_T = np.sum(D_swap_T, axis=0) * dt
        PV_float_T = 1.0 - D_swap_T[-1]
        
        # 3. Compute option payoff at maturity T
        swap_val_at_T = sign * notional * (swap_rate_U * PV_annuity_T - PV_float_T)
        swaption_payoff = np.maximum(swap_val_at_T, 0.0)
        
        # 4. Discount back to t0 using the numeraire measure context
        yield model.get_discount(0, T) * swaption_payoff


def gen_futures_rate(
    maturity: float,
    ntimes: int,
    period: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate $F(t_0)$, the **futures price on float rate**."""
    import numpy as np

    t0 = generator.initial_time
    T = maturity
    M = ntimes
    delta_t = (T - t0) / M
    Delta = period

    # Establish the grid of settlement times: t_0, t_1, ..., t_M
    t_m = np.array([t0 + m * delta_t for m in range(M + 1)])
    event_times = t_m

    for model in generator.generate(event_times):
        # Initialize the float compounding account B(T)
        B_T = 1.0
        
        # Track and compound the account balance at each settlement interval step
        for m in range(M):
            D_forward = model.get_discount(m, t_m[m] + delta_t)
            r_float = (1.0 / D_forward - 1.0) / delta_t
            B_T *= (1.0 + r_float * delta_t)
            
        # Extract the terminal underlying reference rate r(T, T + \Delta)
        D_final = model.get_discount(M, T + Delta)
        r_T = (1.0 / D_final - 1.0) / Delta
        F_T = 1.0 - r_T
        
        # Discount the cumulative payout F(T) * B(T) back to t0
        yield model.get_discount(0, T) * F_T * B_T


def gen_index_amortizing_swap(
    params: df.Swap,
    amortizing_function: ut.ArrayFunction,
    threshold: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an **index amortizing swap**."""
    import numpy as np

    t0 = generator.initial_time
    N = params.notional
    R = params.rate
    dt = params.period
    M = params.npayments
    sign = 1.0 if params.pay_float else -1.0

    # Payment times are t_1, t_2, ..., t_M
    idx_m = np.arange(1, M + 1)
    t_m = t0 + idx_m * dt
    event_times = np.concatenate(([t0], t_m))

    for model in generator.generate(event_times):
        npaths = model.get_discount(0, t_m[0]).shape[0]
        current_notional = np.full(npaths, N)
        total_pv = np.zeros(npaths)
        active_paths = np.ones(npaths, dtype=bool)

        for m in range(M):
            if not np.any(active_paths):
                break
                
            # Floating rate is set at t_m (index m) for the interval [t_m, t_{m+1})
            D_forward = model.get_discount(m, t_m[m])
            r_float = (1.0 / D_forward - 1.0) / dt
            
            # The interest payment is delivered at t_{m+1} (index m+1)
            payoff_m = current_notional * dt * (R - r_float)
            
            # FIX: Discount back from the actual payment time t_{m+1} (index m+1)
            D_t0 = model.get_discount(0, t_m[m])
            
            # Accumulate present value tracking
            total_pv += active_paths * sign * D_t0 * payoff_m
            
            # Update the notional principal based on the observed rate
            if m < M - 1:
                current_notional = amortizing_function(r_float) * current_notional
                active_paths = active_paths & (current_notional > threshold * N)

        yield total_pv


def gen_put_on_float_account(
    params: df.CashFlow,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **put on float account**."""
    import numpy as np

    t0 = generator.initial_time
    N = params.notional
    R = params.rate
    dt = params.period
    M = params.npayments

    # Setup the payment timeline: t_1, t_2, ..., t_M
    idx_m = np.arange(1, M + 1)
    t_m = t0 + idx_m * dt
    event_times = np.concatenate(([t0], t_m))

    for model in generator.generate(event_times):
        npaths = model.get_discount(0, t_m[0]).shape[0]
        
        # Initialize accounts at t_0
        X = np.full(npaths, N)
        Y = np.full(npaths, N)

        # Evolve both accounts step-by-step up to maturity t_M
        for m in range(M):
            # Floating rate r(t_{m-1}, t_m) is determined by the discount factor
            # evaluated at the start of the period (index m) looking forward dt
            D_forward = model.get_discount(m, t_m[m])
            r_float = (1.0 / D_forward - 1.0) / dt
            
            # Compounding evolution rules
            X *= (1.0 + r_float * dt)
            Y *= (1.0 + R * dt)

        # Evaluate the put option payoff at maturity t_M
        put_payoff = np.maximum(Y - X, 0.0)
        
        # Discount the terminal payoff back to t_0
        yield model.get_discount(0, t_m[-1]) * put_payoff

def gen_swap_average_rate(
    params: df.Swap,
    naver_times: int,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **swap on average rate**."""
    import numpy as np

    t0 = generator.initial_time
    N = params.notional
    R = params.rate
    dt = params.period
    M = params.npayments
    K = naver_times
    sign = 1.0 if params.pay_float else -1.0
    ds = dt / K

    # Generate all sub-interval reset times across the entire lifetime of the swap 
    all_sub_times = []
    for m in range(M):
        t_m_start = t0 + m * dt
        for k in range(K):
            all_sub_times.append(t_m_start + k * ds)
            
    all_sub_times = np.array(all_sub_times)
    
    # FIX: Use np.unique to strip out duplicates (like a leading t0 matching the first sub-time) 
    event_times = np.unique(np.concatenate(([t0], all_sub_times)))

    for model in generator.generate(event_times):
        total_pv = 0.0
        
        for m in range(M):
            # Payment for the accrual interval [t_m, t_{m+1}) happens at t_{m+1} 
            t_pay = t0 + (m + 1) * dt
            r_sum = 0.0
            
            for k in range(K):
                t_sub = t0 + m * dt + k * ds
                
                # Dynamically locate the correct model timeline index for t_sub
                sub_time_idx = np.searchsorted(event_times, t_sub)
                
                # Fetch the sub-interval forward discount factor D(t_sub, t_sub + ds)
                D_forward = model.get_discount(sub_time_idx, t_sub + ds)
                
                # Reconstruct the corresponding sub-interval floating rate [cite: 233]
                r_sum += (1.0 / D_forward - 1.0) / ds
                
            # Compute the period average floating rate Y [cite: 233]
            Y_avg = r_sum / K
            
            # Net payoff paid at t_pay [cite: 230, 232]
            payoff = N * dt * (R - Y_avg)
            
            # Discount back to t0 from the payment date t_pay
            total_pv += model.get_discount(0, t_pay) * payoff
            
        yield sign * total_pv


def gen_swaption(
    params: df.Swap,
    maturity: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an interest rate **swaption**."""
    import numpy as np

    t0 = generator.initial_time
    T = maturity
    dt = params.period
    M = params.npayments
    N = params.notional
    R = params.rate
    sign = 1.0 if params.pay_float else -1.0

    # The timeline requires tracking initial time t0 and swaption maturity T
    event_times = np.array([t0, T])

    for model in generator.generate(event_times):
        # 1. Calculate the swap discount factors observed at maturity T (index 1)
        # for payment dates T + m*dt
        D_swap = np.array([
            model.get_discount(1, T + m * dt) 
            for m in range(1, M + 1)
        ])
        
        # 2. Compute the present value of the fixed annuity leg and floating leg at time T
        PV_annuity = np.sum(D_swap, axis=0) * dt
        PV_float = 1.0 - D_swap[-1]
        
        # 3. Calculate the total swap value seen at maturity T
        swap_val = sign * N * (R * PV_annuity - PV_float)
        
        # 4. Swaption payoff is max(swap_val, 0); discount it back to t0
        yield model.get_discount(0, T) * np.maximum(swap_val, 0.0)

def gen_target_redemption_inverse_floater(
    params: df.CashFlow,
    total_coupon: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **target redemption inverse floater**."""
    import numpy as np

    t0 = generator.initial_time
    N = params.notional
    R = params.rate
    dt = params.period
    M = params.npayments
    QN = total_coupon * N

    # Construct the sequential grid of execution timelines: t_0, t_1, ..., t_M
    idx_m = np.arange(1, M + 1)
    t_m = t0 + idx_m * dt
    event_times = np.concatenate(([t0], t_m))

    for model in generator.generate(event_times):
        npaths = model.get_discount(0, t_m[0]).shape[0]
        C_total_prev = np.zeros(npaths)
        total_pv = np.zeros(npaths)
        active_paths = np.ones(npaths, dtype=bool)

        for m in range(M):
            # Terminate path loop early if all avenues hit the target coupon ceiling
            if not np.any(active_paths):
                break
                
            # Floating rate is set at t_{m-1} (index m) for the accrual interval [t_{m-1}, t_m)
            D_forward = model.get_discount(m, t_m[m])
            r_float = (1.0 / D_forward - 1.0) / dt
            
            # Components paid at t_m (index m+1)
            rec_float = N * r_float * dt
            C_m = N * dt * np.maximum(R - r_float, 0.0)
            C_total_curr = C_total_prev + C_m
            
            # Apply the termination rule cap directly
            pay_inverse = np.where(
                (C_total_curr < QN) & (m < M - 1),
                C_m,
                QN - C_total_prev
            )
            
            # Net structural exchange payoff observed pathwise
            net_payoff = rec_float - pay_inverse
            
            # Discount back to t0 using the actual payment timestamp t_m (index m+1)
            D_t0 = model.get_discount(0, t_m[m])
            total_pv += active_paths * D_t0 * net_payoff
            
            # Deactivate paths that have met or breached the target redemption threshold
            active_paths = active_paths & (C_total_curr < QN) & (m < M - 1)
            C_total_prev = C_total_curr

        yield total_pv
