# StochTrade: Proof of Concept (POC)

**Team:** Baraa Haj, Seba Amasha, Aseel Abu Saleh · **Supervisors:** Dr. Dvir Ross, Dr. Marcelo Sihman
**Status:** code complete and tested. Round 1 on real market data (27 December 2026):
[`poc/POC_RESULTS.md`](poc/POC_RESULTS.md). Round 2, pre-registered in Section 4 and run the same day:
[`poc/round2/POC_RESULTS.md`](poc/round2/POC_RESULTS.md).

## 1. Purpose

The POC shows, before the design is written (SDD), that the parts of StochTrade with the highest
technical risk work: the research core on real data, and a multi-user web system that runs long
computations in the background. Its findings feed the decisions of the SDD.

## 2. Questions and pass criteria

| # | Question | Pass criterion | How it is checked |
|---|---|---|---|
| Q1 | Can we obtain, store and validate the data? | 2005-2019 daily prices of SPY, TLT and GLD in an immutable snapshot with provenance; quality report produced | Workflow run; FR-03/FR-04 tests |
| Q2 | Does the code implement the SRS exactly? | Every numeric acceptance criterion of FR-02 to FR-13 reproduced, including the worked example of Section 3.5 to the cent | 103 automated tests |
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

All runs: 2005-2019, decision at the close and fill at the next open, k = 1, quantile categories,
n_min = 100 and n_floor = 30, costs 5 + 5 bps, band 2 points. The holdout 2020-2025 stays locked.

### Round 1 (P = 1 session)

Fixed before any real-data result was seen.

| Run | Assets | Categories | Joint states | Why |
|---|---|---|---|---|
| A | SPY, TLT, GLD | s = 3 | 27 | Lecturer's request: start with three ETFs |
| B | SPY, TLT, GLD | s = 2 | 8 | Same assets with fewer states, in case A lacks support |
| C | SPY, TLT | s = 3 | 9 | SRS default; same setting as the worked example |

### Round 2

Written on 27 December 2026, after the results of round 1 and before any result of round 2. In round 1
the daily strategy traded so often that costs took about 10% to 23% a year (an estimate at the time), and the state did not improve
the forecast. The SRS allows P from 1 to 63 sessions and uses 2013-2019 to compare configurations, so the
question of round 2 is whether decisions every five sessions with two categories do better.

| Run | Assets | P | Categories | Joint states | Why |
|---|---|---|---|---|---|
| D (main) | SPY, TLT | 5 | s = 2 | 4 | Fewer trades, and the most observations per context a weekly chain can have |
| E | SPY, TLT, GLD | 5 | s = 2 | 8 | Does gold add anything? Fewer observations per context, so the evidence is weaker |
| F | SPY, TLT | 1 | s = 2 | 4 | Separates the effect of P (D against F) from the effect of s (F against C) |

How the results will be read, for every run:

1. **Forecast:** the BSS of the joint-state chain is above 0 and its 95% CI excludes 0 (as in H1).
2. **Portfolio:** the Sharpe ratio after costs minus that of B3 is above 0 and its 95% CI excludes 0 (as in H2).
3. If D does not meet both, the conclusion is that weekly decisions did not show useful state information
   on 2013-2019. That is a valid result (SRS NG-03). A better number in E or F does not replace D as the
   main run; it is reported as exploratory.
4. Any further configuration is written here before it is run. With round 2, six configurations have been
   evaluated; this count goes into the finalize record (FR-11).

"Weekly" means a fixed grid of five sessions, not calendar weeks, so one of five possible starting days is used.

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

`pytest` runs 103 tests on every push (GitHub Actions, workflow *CI*, with a real Redis service); line
coverage is 92% (NFR-07 asks for 70%). Highlights:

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

Findings 1 to 6 were made while building and testing, before any real-data result; 7 to 9 come from round 1
and 10 to 12 from round 2.
Each is a decision for the SDD.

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
7. **Round 1: the daily strategy lost money on 2013-2019.** Annual return after costs: A -17.09%, B -8.86%,
   C -3.37%, against 9.77% for equal weight in SPY and TLT. The BSS was -0.0075, -0.0003 and 0.0005, so the
   state gave no useful forecast. The look-ahead check compared 879 decisions and found no difference.
8. **The placebo rule of H5 also reacts to a negative BSS.** In runs A and C the CI of the placebo lies below 0,
   which means worse than the reference, not leakage. The rule is part of the signed SRS and is unchanged
   here; whether to change it is a question for Dr. Dvir Ross.
9. **The holdout lock follows the calendar.** Changing `holdout_start_year` or `holdout_end_year` used to turn
   reserved years into ordinary test folds. Any run that would evaluate a year of 2020-2025 now needs a
   finalize record, whatever the setting.
10. **Round 2: weekly decisions fixed the cost problem, not the forecast.** Run D earned 8.71% a year after costs
    (9.60% before), with turnover of 8 times a year instead of 101 in run C. It did not meet either criterion of
    Section 4: BSS -0.0024, CI [-0.0106, 0.0066]; Sharpe ratio minus that of B3 -0.061, CI [-0.192, 0.045]. Equal
    weight earned 9.87%. Weekly decisions with two categories did not show useful state information on 2013-2019.
11. **Gold did not help, and both changes reduced trading.** Run E earned 5.05%, with 81% of its decisions in
    low-support contexts and a BSS whose CI lies below 0. Run F (daily, s = 2) earned 3.17% after costs and 9.47%
    before; its transitions depend on the state (chi-square p = 0.0013), but its BSS, 0.0011, has a CI that includes 0.
12. **The adjustment issues are rounding.** The largest is 0.019 bps (0.00019%) of one day's return. Round 2 read
    the prices directly from the Yahoo chart service instead of through yfinance. Repeating round 1 on them gave
    A -16.90%, B -8.86% and C -3.10%, so differences this small can move a few days across a category boundary.

The reports of round 2 and later also give the return before costs, the chi-square test of whether the next
state depends on the current one (SRS Section 2.6), and the size of inconsistent adjustment factors.

## 8. Reproduce

```bash
cd backend && pip install -e ".[dev]"
pytest --cov=stochtrade
python scripts/run_poc.py --provider yfinance --round 2 --out poc_results/round2
python scripts/run_poc.py --snapshot-id latest --round 1 --out poc_results/round1    # same prices
```

On GitHub: Actions -> *POC on real data* -> *Run workflow*, and choose the branch. Both reports appear on the
run page and in the artifact `poc-results`. Market data are not committed to the repository (provider terms, OI-13).
