# StochTrade: Proof of Concept (POC)

**Team:** Baraa Haj, Seba Amasha, Aseel Abu Saleh · **Supervisors:** Dr. Dvir Ross, Dr. Marcelo Sihman
**Status:** code complete and tested; results on real market data are produced by the GitHub workflow
*POC on real data* and added in [`poc/POC_RESULTS.md`](poc/POC_RESULTS.md).

## 1. Purpose

The POC shows, before the design is written (SDD), that the parts of StochTrade with the highest
technical risk work: the research core on real data, and a multi-user web system that runs long
computations in the background. Its findings feed the decisions of the SDD.

## 2. Questions and pass criteria

| # | Question | Pass criterion | How it is checked |
|---|---|---|---|
| Q1 | Can we obtain, store and validate the data? | 2005-2019 daily prices of SPY, TLT and GLD in an immutable snapshot with provenance; quality report produced | Workflow run; FR-03/FR-04 tests |
| Q2 | Does the code implement the SRS exactly? | Every numeric acceptance criterion of FR-02 to FR-13 reproduced, including the worked example of Section 3.5 to the cent | 93 automated tests |
| Q3 | Do contexts have enough transitions? | Support per context measured for 3 ETFs (lecturer's request) and for 2 ETFs (SRS default); share of back-off decisions reported | Report, Section 2 and 3 |
| Q4 | Is there any look-ahead? | Purging reproduces SRS Table 25; changing prices after a decision never changes it; on random data no forecast shows skill | Tests; real-data check in the report |
| Q5 | Does the research run end to end? | Walk-forward 2013-2019 with costs, baselines B1-B5, Brier skill score and block-bootstrap intervals | Report, Section 3 |
| Q6 | Does the multi-user platform work? | Sign-up and sign-in; private workspaces (other users get 404); CSRF; experiments and runs; background jobs through RQ and Redis; cancellation; restart recovery | API tests (two accounts) and the Redis queue test in CI |
| Q7 | Is it fast enough? | One full run well under the 10 minutes of NFR-02 | Run times in the report |

## 3. Scope

**In the POC:** data retrieval and snapshots, quality checks, states, the joint-state Markov model with
support and back-off, conditional moments, long-only maximum-Sharpe allocation, exact-cent rebalancing
with costs, walk-forward with purging and the holdout lock, baselines B1-B5, Brier skill and bootstrap
intervals; FastAPI with FastAPI Users, experiments, runs, RQ jobs.

**Not in the POC (later milestones):** the React interface (the screen prototype covers it), long-short
and open-to-close simulation (Should), PostgreSQL (the POC uses SQLite through the same ORM), hosting
and HTTPS, interactive merging, and the holdout itself, which stays locked until June 2027.

## 4. Pre-registered configurations

Fixed before any real-data result was seen. All: 2005-2019, decision at the close and fill at the next
open, P = 1 session, k = 1, quantile categories, n_min = 100 and n_floor = 30, costs 5 + 5 bps, band 2 points.

| Run | Assets | Categories | Joint states | Why |
|---|---|---|---|---|
| A | SPY, TLT, GLD | s = 3 | 27 | Lecturer's request: start with three ETFs |
| B | SPY, TLT, GLD | s = 2 | 8 | Same assets with fewer states, in case A lacks support |
| C | SPY, TLT | s = 3 | 9 | SRS default; same setting as the worked example |

## 5. Design of the POC code

```
provider (yfinance) -> snapshot (immutable, SHA-256) -> quality check -> balanced panel
  -> periods and joint states -> folds with purging -> per fold: boundaries, counts, representative returns
  -> per decision: context -> p(j|c) with back-off -> mu, Sigma -> max-Sharpe weights -> exact-cent rebalance
  -> equity, metrics, Brier skill, block bootstrap -> report

browser / API client -> FastAPI (FastAPI Users cookie sessions, CSRF) -> database (users, experiments, runs)
  -> RQ queue (Redis) -> worker -> the same pipeline -> result stored with the run
```

The same `run_experiment` function serves the background job and the POC script, so what the POC
measures is what the platform will run. Module map: [`../backend/README.md`](../backend/README.md).

## 6. Verification

`pytest` runs 93 tests on every push (GitHub Actions, workflow *CI*, with a real Redis service); line
coverage is 93% (NFR-07 asks for 70%). Highlights:

| Requirement | Test |
|---|---|
| FR-06-E, FR-08-C, FR-09-A/B/C, FR-10-A | `test_worked_example.py`: Tables 21-24, e.g. SPY 51.60% / TLT 48.40%, cost $13.77, cash $0.00 |
| FR-05, FR-06, FR-07 | `test_states_markov.py`: categories, sequences, back-off to order 0, support report |
| FR-08, FR-09 | `test_estimates_optimize.py`: singular covariances, 80/20 and 40/40/20 cases, 60 random fixtures against a grid search and an independent solver |
| FR-10 | `test_rebalance.py`: band, per-share fees, 1,000 random portfolios never reach negative cash |
| FR-11, FR-12 | `test_walkforward.py`: Table 25 dates, purging, holdout lock, holdout in the middle, perturbation and truncation invariance, B2/B3/B5 checks, no skill on random data |
| FR-02-FR-04, FR-13 | `test_data_config_metrics.py`: validation per field, snapshots, quality report, Brier 0.31 / BSS 0.535, binomial p = 0.694 |
| FR-01, FR-15, NFR-04 | `test_api.py`, `test_queue_rq.py`: two accounts, 404 for foreign resources, sign-out invalidates the session, CSRF, job limits, cancellation, restart recovery |

## 7. Findings so far

Found while building and testing, before any real-data result. Each is a decision for the SDD.

1. **Last decisions of the holdout cannot be settled.** With the history ending on 31 December 2025
   (SRS Table 9), the decisions of 30 and 31 December 2025 are held into January 2026. The code reports
   them as unsettled rather than inventing prices. The SDD should either extend the history to the first
   sessions of 2026 or state this in Table 25. The same applies to the POC's last two decisions of 2019,
   which would need January 2020 prices from the locked holdout.
2. **Units of the ridge term.** The SRS gives eps = 1e-8 in the units of its tables (percent). With
   returns stored as decimals the equivalent is 1e-12; using 1e-8 changed the worked example from 51.60%
   to 51.61%. The SDD will state units for every numeric constant.
3. **Solver scaling.** Daily expected returns near 1e-6 made the solver report infeasibility. The problem
   is rescaled before solving (the direction is scale-invariant), with an independent solver as fallback.
4. **Validation errors must not echo input.** A non-finite number was rejected correctly, but the default
   error response repeated it and could not be encoded (HTTP 500). A custom handler now returns one
   message per field without the input.
5. **Turnover of daily decisions.** On synthetic data the daily strategy turns its portfolio over about
   200 times a year, so costs dominate. The real-data report measures this; options for the SDD include
   P = 5 or 21 and a wider band.
6. **Support with three ETFs.** With s = 3 the 27 contexts average about 140 transitions over 2005-2019
   and fewer in early folds; runs B and C show the alternatives.

Results on real data and their conclusions: [`poc/POC_RESULTS.md`](poc/POC_RESULTS.md).

## 8. Reproduce

```bash
cd backend && pip install -e ".[dev]"
pytest --cov=stochtrade
python scripts/run_poc.py --provider yfinance
```

On GitHub: Actions -> *POC on real data* -> *Run workflow*. The report appears on the run page and in
the artifact `poc-results`. Market data are not committed to the repository (provider terms, OI-13).
