"""Utilities to help with testing of generators of stochastic processes."""

from collections import abc
from dataclasses import dataclass

import numpy as np

from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclass(frozen=True)
class _GeneratorFromBridges(pg.Generator):
    """Generator combining a base process with bridge interpolation."""

    generator: pg.Generator
    """The base process generator producing paths at bridge times."""

    bridge_times: ut.Array
    """Time points where base process values serve as bridge endpoints."""

    bridge_factory: abc.Callable[[ut.Array], pg.Generator]
    """Callable that creates a bridge generator from a constraint table."""

    def generate(
        self,
        event_times: ut.Array,
    ) -> abc.Iterator[ut.Array]:
        """Generate interpolated paths at `event_times` via bridge constraints.

        Args:
            event_times: Time points where path values are requested.

        Yields:
            Array of path values at each requested event time.

        """
        ext_bridge_times = np.insert(self.bridge_times, 0, self.initial_time)
        iter_process = self.generator.generate(event_times=ext_bridge_times)
        for process in iter_process:
            bridge_table = np.column_stack((self.bridge_times, process[1:]))
            bridge_generator = self.bridge_factory(bridge_table)
            yield next(bridge_generator.generate(event_times=event_times))


def make_generator_from_bridges(
    generator: pg.Generator,
    bridge_factory: abc.Callable[[ut.Array], pg.Generator],
    bridge_times: ut.Array,
) -> pg.Generator:
    """Create a generator using bridge interpolation for testing.

    Combines `generator` with bridge-based interpolation at `bridge_times`.
    The `bridge_factory` accepts a constraint table of shape `(nbridges, 2)`
    with rows `[maturity_time, endpoint_value]` and returns a generator.

    Args:
        generator: Base process generator producing paths at bridge times.
        bridge_factory: Callable taking a bridge constraint table and returning
            a generator.
        bridge_times: Increasing array of bridge time points, all greater than
            `generator.initial_time`.

    Returns:
        A composite generator producing interpolated paths.

    """
    assert generator.initial_time < bridge_times[0]
    assert np.all(np.diff(bridge_times) > 0)
    return _GeneratorFromBridges(
        initial_time=generator.initial_time,
        generator=generator,
        bridge_times=bridge_times,
        bridge_factory=bridge_factory,
    )
