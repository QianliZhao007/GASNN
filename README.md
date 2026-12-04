# Neural Score-Driven Volatility and Risk Forecasting

Python implementations of generalized autoregressive score (GAS) volatility models with Gaussian, Student-t, and neural innovation densities. Neural GAS models can be estimated by two-step score matching or joint maximum likelihood.

## Getting started

Python 3.11 is recommended.

```bash
python -m pip install -r requirements.txt
```

Run the scripts from the repository root.

```bash
# Architecture selection
python scripts/run_insample.py --select-architecture

# In-sample estimation
python scripts/run_insample.py

# Rolling forecasts
python scripts/run_rolling.py --steps 3
python scripts/run_rolling.py --full-run --namespace rolling_full

# Monte Carlo simulation
python scripts/run_gas_nn_simulation.py --replications 1
```

Use `--help` to see the available options. The full estimation and simulation workflows can be computationally intensive.

## Repository structure

- `src/` — model estimation, neural density reconstruction, simulation, and forecast evaluation.
- `scripts/` — executable research workflows.
- `data/` — example S&P 500 daily log returns, in percentage units.
- `tests/` — unit and regression tests.

The empirical scripts read CSV files with dates and percentage log returns (`Date` and `Next_Day_Close_Log_Return_Percent`). Results and trained models are generated locally.

## Tests

```bash
python -m unittest discover -s tests
```
