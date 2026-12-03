fcpy — Financial Computing with Python & NumPy

A modular quantitative finance library in Python for Monte Carlo simulation, stochastic process modeling, derivatives pricing, portfolio analysis, and signal filtering. Built with vectorized NumPy operations, Numba JIT acceleration, strict static typing (mypy), and a full regression test suite.

Key Capabilities:

1. Stochastic Process Generators: Exact and bridge-based path generators with characteristic function verification for:
- 1D & correlated multi-dimensional Brownian motion (cumulative sum, Brownian bridges, hybrid Sobol QMC bridges, Cholesky & eigendecomposition)
- Brownian motion with drift & Exponential Brownian motion (with and without drift)
- 1D & multi-dimensional Ornstein–Uhlenbeck (OU) processes and diffusions with OU drift
- Time-inhomogeneous Poisson processes (with bridges) and two-state telegraph signals

2. Market Models: Risk-neutral and deterministic market-price-of-risk (MPR) generators for Black, Bachelier, and Hull–White interest rate models, alongside deterministic curve baselines.

3. Derivatives Pricing: Forward-measure Monte Carlo valuation engines for:

4. Equity derivatives: European calls/puts, straddles, Asian calls, lookback options, cliquets, ratchets, barrier/BOOST/rebate options, and variance swaps/calls

5. Interest rate derivatives: Caps (standard, arrears, forward-start, reset), swaps, swaptions, average-rate swaps, index-amortizing swaps, ratchet & target-redemption inverse floaters, and rate futures

6. Portfolio Strategies & Risk: Self-financing bond and equity/zip portfolio tracking, turnover analysis, floating accounts, optimal 1-factor myopic trading strategies, and maximum drawdown analytics.

7. Filtering & Statistics: Stationary Kalman filter, Numba-accelerated Euler–Maruyama telegraph filter, and Welford online mean/variance estimators.

Project Structure:

fcpy/
├── src/fcpy/
│   ├── cfl/          # Core stochastic generators, market models, pricing, and utilities
│   └── prb/          # Extended models (Bachelier, multi-OU, Poisson), exotic options, portfolios, and Kalman filter
├── tests/
│   ├── test_cfl/     # Unit and numerical regression tests for core modules
│   └── test_prb/     # Unit and numerical regression tests for extended modules
├── scripts/          # Automation scripts for installation, testing, linting, and documentation
├── Makefile          # One-command workflows
├── pyproject.toml    # Package metadata, dependencies, and tool configurations
└── poetry.lock       # Locked dependency versions


Tech Stack:
- Core: Python 3.12, NumPy, Numba
- Testing & Quality: Pytest, pytest-regressions, Ruff, Mypy
- Packaging & Docs: Poetry, Make, pdoc

Quick Start:
Requires Python 3.12+ and Poetry.

# Install dependencies and package
make install

# Run the full test suite
make test

# Run linter and static type checks (Ruff + Mypy)
make lint

# Auto-format source and test files
make format

# Generate HTML API documentation
make docs