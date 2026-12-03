"""A collection of statistical functions."""

from fcpy.cfl import utils as ut


def eval_max_drawdown(values: ut.Array) -> ut.Array:
    r"""Compute the **maximum drawdown** of an array.

    The *drawdown* at time $t_m$ is defined as
    $$
      U(t_m) = \frac{V^*(t_m) - V(t_m)}{V^*(t_m)},
    $$
    where $V(t_m)$ is the value at $t_m$ and $V^*(t_m) =
    \max_{k=0,1,\dots,m} V(t_k)$ is the running maximum.

    The *maximum drawdown* over times $(t_0,\dots,t_M)$ is
    $$
      U^*(t_M) = \max_{m=0,1,\dots,M} U(t_m).
    $$

    Args:
        values: A NumPy array of shape `(ntimes,...)` storing values
            $(V(t_m))_{m=0,\dots,M}$. We assume that $V(t_0)>0$.

    Returns:
        The maximum drawdown $U^*(t_M)$ of an array of values $V(t_m)$,
        $m=0,\dots,M$.

    """
    import numpy as np
    
    # 1. Compute the running maximum V*(t) along the time axis (axis=0)
    running_max = np.maximum.accumulate(values, axis=0)
    
    # 2. Compute the drawdown percentage at each time step U(t)
    drawdowns = (running_max - values) / running_max
    
    # 3. Find the maximum drawdown over all time steps
    max_drawdown = np.max(drawdowns, axis=0)
    
    return max_drawdown