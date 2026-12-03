import numpy as np
from fcpy.cfl import ou_generator as oug
from fcpy.cfl import utils as ut

def make_kalman_stationary(
    params: oug.Parameters,
) -> tuple[ut.ArrayFunction, float]:
    r"""Construct a factory of stationary Kalman filters."""
    # 1. Calculate stationary variance gamma and error standard deviation
    lam = params.rate
    sig = params.volatility
    gamma = np.sqrt(lam**2 + sig**2) - lam
    error_std = np.sqrt(gamma)
    
    # 2. Define the filter factory function
    def kalman_filter(data: np.ndarray) -> np.ndarray:
        """
        data: 2D array of shape (N, 2)
              data[:, 0] = times (t_n)
              data[:, 1] = observations (X(t_n))
        """
        times = data[:, 0]
        obs = data[:, 1]
        n = len(times)
        estimates = np.zeros(n)
        
        # Initial estimate at t_0
        estimates[0] = params.initial_value
        
        # Euler iteration
        for i in range(n - 1):
            dt = times[i+1] - times[i]
            dx = obs[i+1] - obs[i]
            
            # Kalman update formula
            estimates[i+1] = (
                estimates[i] * (1.0 - (gamma + lam) * dt) +
                (lam * params.level * dt) +
                (gamma * dx)
            )
            
        return estimates
        
    return kalman_filter, error_std