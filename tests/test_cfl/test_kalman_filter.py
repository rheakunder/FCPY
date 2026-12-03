import numpy as np
from fcpy.cfl import ou_generator as oug
from fcpy.prb import kalman_filter as kf  # Updated import

def test_make_kalman_stationary(ndarrays_regression):
    np.random.seed(2026)
    params = oug.Parameters(initial_time=0.0, initial_value=0.0, rate=0.1, level=0.5, volatility=0.2)
    times = np.linspace(0.0, 10.0, 101)
    observations = 0.5 * times + 0.1 * np.random.randn(101)
    data = np.column_stack((times, observations))
    filter_func, error_std = kf.make_kalman_stationary(params)
    estimates = filter_func(data)
    ndarrays_regression.check({"estimates": estimates, "error_std": np.array([error_std])})
