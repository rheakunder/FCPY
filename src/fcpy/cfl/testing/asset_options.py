r"""Options on a single stock with analytical prices.

The module contains pricing algorithms for options on a single asset having
exact model-independent values. These functions are useful for testing of
single asset models.

The value of a financial security is estimated by two methods:

1. Analytically, using discount curve $D(t_0,t)$ and forward curve $F(t_0,t)$,
   $t\geq t_0$, at the initial time $t_0$ returned by `generator.initial_time`.

2. Using Monte Carlo method for simulations under the forward martingale measure
   $\mathbb{P}^{t_M}$ corresponding to the last event time $t_M$.

The iterator to the difference between estimated and exact prices is returned.
The difference should be around zero.

"""

import itertools
from collections import abc

import numpy as np

from fcpy.cfl import asset_model as am
from fcpy.cfl import utils as ut


def gen_asset_flow_diff(
    asset_flow: ut.Array,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""The difference between estimated and exact values of an **asset flow**.

    Args:
        asset_flow: A table `(maturity, quantity)` describing the asset flow.
            The column of maturities `asset_flow[:,0]` is strictly increasing.
            Its first element is greater than or equal to the initial time
            $t_0$.
        generator: A generator of `cfl.asset_model.Model`.

    Returns:
        An iterator of the difference between estimated and analytical prices
        computed along the generated model paths.

    """
    # event times = initial time + payment times
    maturities = asset_flow[:, 0]
    amounts = asset_flow[:, 1]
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
        model.get_discount(indices_event_times=0, maturities=maturities)
        * model.get_forward(indices_event_times=0, maturities=maturities),
        amounts,
    )
    last_time = event_times[-1]
    discount = model.get_discount(indices_event_times=0, maturities=last_time)
    for model in itertools.chain([model], model_iter):
        discount_last = model.get_discount(
            indices_event_times=indices, maturities=last_time
        )
        payoff = np.einsum(
            "i,i...->...",
            amounts,
            model.get_spot(indices) / discount_last,
        )
        yield discount * payoff - value
