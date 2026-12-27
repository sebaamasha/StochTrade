# StochTrade backend (proof of concept)

Python 3.12 package `stochtrade`: the research core and a thin multi-user platform slice.
Requirement identifiers (FR-xx, NFR-xx) refer to the SRS in [`../docs`](../docs).

## Install and test

```bash
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest --cov=stochtrade                                 # all tests, with coverage
```

## Run the POC on real data

```bash
python scripts/run_poc.py --provider yfinance           # downloads 2005-2019 only
```

`--round 1` or `--round 2` (default) selects the pre-registered configurations of `docs/POC.md`, Section 4.
`--snapshot-id latest` reuses the last download.

The report `poc_results/POC_RESULTS.md`, `summary.json` and the figures are written to `poc_results/`.
The script refuses any end date in the 2020-2025 holdout. `--provider synthetic` checks the pipeline
without a download (the report then says that it is synthetic). On GitHub, the workflow
**POC on real data** runs the same command; start it from the Actions tab.

## Run the API

```bash
export STOCHTRADE_SECRET="a long random value"          # never commit it
export COOKIE_SECURE=0                                   # only for local http://
uvicorn stochtrade.api.main:app_from_env --factory --reload
```

Open http://127.0.0.1:8000/docs. Runs need a snapshot in `./snapshots` (the POC script creates one).
With `QUEUE_BACKEND=rq` and a Redis server, start a worker with `rq worker stochtrade`.

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | `sqlite+aiosqlite:///./stochtrade.db` | Database (PostgreSQL in production) |
| `STOCHTRADE_SECRET` | random per process | Token secret; set it in every deployment |
| `SNAPSHOT_DIR` | `./snapshots` | Immutable data snapshots |
| `QUEUE_BACKEND` | `inline` | `inline`, `deferred` (tests) or `rq` |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis for RQ |
| `COOKIE_SECURE` | `1` | Session cookies only over HTTPS |

## Modules

| Module | Responsibility | SRS |
|---|---|---|
| `config.py` | Experiment parameters, validation, feasibility preview | FR-02, NFR-08 |
| `data.py`, `data_yfinance.py` | Providers, immutable snapshots, quality checks, balanced panel | FR-03, FR-04 |
| `states.py` | Period returns, categories, joint states, contexts | FR-05 |
| `markov.py` | Transition counts, empirical probabilities, support, back-off | FR-06, FR-07 |
| `estimates.py` | Representative returns, conditional moments, ridge | FR-08 |
| `optimize.py` | Long-only maximum-Sharpe allocation (CVXPY, checked by SciPy) | FR-09 |
| `rebalance.py` | Exact-cent rebalancing, costs, cash | FR-10 |
| `backtest.py` | Folds, purging, strategies B1-B5, simulation | FR-11, FR-12 |
| `holdout.py` | Holdout lock and finalize ledger | FR-11 |
| `metrics.py` | Performance, Brier skill, block bootstrap, tests | FR-13 |
| `pipeline.py` | End-to-end experiment used by jobs and the POC | FR-15 |
| `api/` | FastAPI app, FastAPI Users, experiments, runs, RQ jobs | FR-01, FR-15, NFR-04 |
