import numpy as np
from pathlib import Path
from fcpy.cfl import ou_generator as oug
from fcpy.prb import kalman_filter as kf
from tests import utils as ut

def test_make_kalman_stationary(ndarrays_regression):
    """Test the stationary Kalman filter."""
    
    # 1. Lock the random seed so the numbers stop changing
    np.random.seed(2026)
    
    params = oug.Parameters(
        initial_time=0.0, 
        initial_value=0.0, 
        rate=0.1, 
        level=0.5, 
        volatility=0.2
    )
    times = np.linspace(0.0, 10.0, 101)
    observations = 0.5 * times + 0.1 * np.random.randn(101)
    data = np.column_stack((times, observations))
    
    filter_func, error_std = kf.make_kalman_stationary(params)
    estimates = filter_func(data)
    
    # 2. Use the exact dictionary keys your baseline file is looking for
    ndarrays_regression.check({
        "estimates": estimates, 
        "error_std": np.array([error_std])
    })

def make_report(output_dir: Path):
    # 1. Use the correct filename (one 'test_')
    file_path = output_dir / "test_kalman_filter" / "test_make_kalman_stationary.npz"
    benchmark = dict(np.load(file_path))
    
    # 2. Pass the name WITHOUT the "test_" prefix
    # utils.py adds it automatically, resulting in the correct file path
    return ut.make_module_report(
        module_results=[((benchmark, {}), "make_kalman_stationary", 4)],
        output_dir=output_dir,
        module_name="test_kalman_filter",
        atol=1e-6,
        rtol=1e-4,
        model_name=""
    )