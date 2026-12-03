"""Generators for Poisson process and its bridges."""

import dataclasses
import numpy as np
from collections import abc
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass(frozen=True)
class Parameters:
    """Parameters of a Poisson process with time-dependent intensity."""
    initial_time: float
    initial_value: int
    average_rate_function: ut.FloatArrayFunction


def make_cf(params: Parameters) -> ut.ChFunction:
    """Make a CF for a Poisson process."""
    def cf(times: ut.Array, powers: ut.Array) -> complex:
        t0 = params.initial_time
        t_all = np.insert(times, 0, t0)
        
        R_all = params.average_rate_function(t_all) * (t_all - t0)
        dR = np.diff(R_all)
        
        S = np.cumsum(powers[::-1])[::-1]
        
        term_initial = 1j * S[0] * params.initial_value
        term_increments = np.sum(dR * (np.exp(1j * S) - 1))
        
        exponent = term_initial + term_increments
        return complex(np.exp(exponent))

    return cf


class PoissonProcessGenerator:
    """Structural interface layout matching pg.Generator."""
    def __init__(self, initial_time: float, generate_func):
        self.initial_time = initial_time
        self._generate_func = generate_func

    def generate(self, event_times: ut.Array) -> abc.Iterator[ut.Array]:
        return self._generate_func(event_times)


type Factory = abc.Callable[[Parameters], pg.Generator]
"""A factory of generators for a 1D Poisson process."""

type BridgesFactory = abc.Callable[[Parameters, ut.Array], pg.Generator]
"""A factory of generators for Poisson bridges."""


def make_factory_bridges(
    npaths: int,
    seed: int | None = None,
    max_batch_bytes: int = ut.DEFAULT_MAX_BATCH_BYTES,
) -> Factory:
    """Make a factory of generators using terminal sampling and bridge filling."""
    
    def factory(params: Parameters) -> pg.Generator:
        t0 = params.initial_time
        x0 = params.initial_value

        def generate_func(event_times: ut.Array) -> abc.Iterator[ut.Array]:
            rng = np.random.default_rng(seed)
            T_max = event_times[-1]
            
            R_T = params.average_rate_function(np.array([T_max]))[0] * (T_max - t0)
            terminal_counts = x0 + rng.poisson(lam=R_T, size=npaths)
            
            all_times = np.unique(np.concatenate(([t0], event_times, [T_max])))
            R_all = params.average_rate_function(all_times) * (all_times - t0)
            
            ev_indices = [np.searchsorted(all_times, t) for t in event_times]
            T_idx = len(all_times) - 1
            
            bytes_per_path = len(all_times) * 8
            batch_size = max(1, int(max_batch_bytes // bytes_per_path))
            
            rem_paths = npaths
            start_path_idx = 0
            
            while rem_paths > 0:
                current_batch = min(rem_paths, batch_size)
                full_grid = np.zeros((len(all_times), current_batch), dtype=float)
                full_grid[0, :] = x0
                
                batch_terminals = terminal_counts[start_path_idx : start_path_idx + current_batch]
                full_grid[T_idx, :] = batch_terminals
                
                # Sequential Binomial sampling for the bridge between t0 and T_max
                rem_count = (batch_terminals - x0).astype(np.int64)
                R_rem = R_all[T_idx] - R_all[0]
                current_val = np.full(current_batch, x0, dtype=np.int64)
                
                for i in range(1, T_idx):
                    dR = R_all[i] - R_all[i-1]
                    p = np.clip(dR / R_rem, 0.0, 1.0) if R_rem > 1e-14 else 0.0
                    
                    inc = rng.binomial(n=rem_count, p=p, size=current_batch)
                    current_val += inc
                    full_grid[i, :] = current_val
                    
                    rem_count -= inc
                    R_rem -= dR
                    
                # Stream out individual 1D path arrays
                extracted = full_grid[ev_indices, :]
                for i in range(current_batch):
                    yield extracted[:, i]
                    
                start_path_idx += current_batch
                rem_paths -= current_batch

        return PoissonProcessGenerator(t0, generate_func)

    return factory


def make_factory_cumsum(
    npaths: int,
    seed: int | None = None,
    max_batch_bytes: int = ut.DEFAULT_MAX_BATCH_BYTES,
) -> Factory:
    """Make a factory of generators using independent increments cumulative sums."""
    
    def factory(params: Parameters) -> pg.Generator:
        t0 = params.initial_time
        x0 = params.initial_value

        def generate_func(event_times: ut.Array) -> abc.Iterator[ut.Array]:
            rng = np.random.default_rng(seed)
            ntimes = len(event_times)
            
            bytes_per_path = ntimes * 8
            batch_size = max(1, int(max_batch_bytes // bytes_per_path))
            
            t_all = np.insert(event_times, 0, t0)
            R_all = params.average_rate_function(t_all) * (t_all - t0)
            dR = np.diff(R_all)
            
            rem_paths = npaths
            while rem_paths > 0:
                current_batch = min(rem_paths, batch_size)
                inc = rng.poisson(lam=dR[:, np.newaxis], size=(ntimes, current_batch))
                paths = x0 + np.cumsum(inc, axis=0)
                
                # Stream the paths individually
                for i in range(current_batch):
                    yield paths[:, i]
                    
                rem_paths -= current_batch

        return PoissonProcessGenerator(t0, generate_func)

    return factory


def make_bridges_factory(
    npaths: int,
    seed: int | None = None,
    max_batch_bytes: int = ut.DEFAULT_MAX_BATCH_BYTES,
) -> BridgesFactory:
    """Make a factory of generators for Poisson bridges via conditional Binomial layout."""
    
    def factory(params: Parameters, bridges: ut.Array) -> pg.Generator:
        t0 = params.initial_time
        x0 = params.initial_value
        
        br_times = bridges[:, 0]
        br_values = bridges[:, 1]

        def generate_func(event_times: ut.Array) -> abc.Iterator[ut.Array]:
            rng = np.random.default_rng(seed)
            
            all_times = np.unique(np.concatenate(([t0], event_times, br_times)))
            ntimes_total = len(all_times)
            
            bytes_per_path = ntimes_total * 8
            batch_size = max(1, int(max_batch_bytes // bytes_per_path))
            
            R_all = params.average_rate_function(all_times) * (all_times - t0)
            
            br_indices = [np.searchsorted(all_times, t) for t in br_times]
            ev_indices = [np.searchsorted(all_times, t) for t in event_times]
            
            segments = []
            start_idx = 0
            start_val = x0
            
            for b_idx, b_val in zip(br_indices, br_values):
                e_val = int(round(b_val))
                segments.append((start_idx, b_idx, start_val, e_val))
                start_idx = b_idx
                start_val = e_val
                
            rem_paths = npaths
            while rem_paths > 0:
                current_batch = min(rem_paths, batch_size)
                full_grid = np.zeros((ntimes_total, current_batch), dtype=float)
                full_grid[0, :] = x0
                
                # 1. Fill all constrained internal bridges
                for s_idx, e_idx, s_val, e_val in segments:
                    full_grid[e_idx, :] = e_val
                    
                    # Prevent floating point inaccuracies sending n < 0
                    rem_count = np.full(current_batch, max(0, e_val - s_val), dtype=np.int64)
                    R_rem = R_all[e_idx] - R_all[s_idx]
                    current_val = np.full(current_batch, s_val, dtype=np.int64)
                    
                    # Sequential binomial draws
                    for i in range(s_idx + 1, e_idx):
                        dR = R_all[i] - R_all[i-1]
                        p = np.clip(dR / R_rem, 0.0, 1.0) if R_rem > 1e-14 else 0.0
                        
                        inc = rng.binomial(n=rem_count, p=p, size=current_batch)
                        current_val += inc
                        full_grid[i, :] = current_val
                        
                        rem_count -= inc
                        R_rem -= dR
                
                # 2. Complete open-ended tail (if event_times stretch past the last bridge)
                if segments:
                    last_idx = segments[-1][1]
                    current_val = np.full(current_batch, segments[-1][3], dtype=np.int64)
                else:
                    last_idx = 0
                    current_val = np.full(current_batch, x0, dtype=np.int64)
                    
                for i in range(last_idx + 1, ntimes_total):
                    dR = R_all[i] - R_all[i-1]
                    inc = rng.poisson(lam=dR, size=current_batch)
                    current_val += inc
                    full_grid[i, :] = current_val
                
                extracted = full_grid[ev_indices, :]
                for i in range(current_batch):
                    yield extracted[:, i]
                    
                rem_paths -= current_batch

        return PoissonProcessGenerator(t0, generate_func)

    return factory