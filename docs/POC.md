# StochTrade: Proof of Concept (POC)

**Team:** Baraa Haj, Seba Amasha, Aseel Abu Saleh · **Supervisors:** Dr. Dvir Ross, Dr. Marcelo Sihman
**Status:** complete. Code with 151 automated tests (green on GitHub Actions), after the review fixes of
Section 10. Round 1 on real market data (GitHub workflow *POC on real data*, 24 December 2026):
[`poc/POC_RESULTS.md`](poc/POC_RESULTS.md). Round 2, pre-registered in Section 4 (27 December 2026):
[`poc/round2/POC_RESULTS.md`](poc/round2/POC_RESULTS.md).

## 1. Purpose

The POC shows, before the design is written (SDD), that the parts of StochTrade with the highest
technical risk work: the research core on real data, and a multi-user web system that runs long
computations in the background. Its findings feed the decisions of the SDD.

## 2. Answers in brief

| # | Question | Answer | Evidence |
|---|---|---|---|
| Q1 | Can we obtain, store and validate the data? | **Yes.** 3,775 sessions each of SPY, TLT and GLD (2005-2019) in an immutable snapshot; no missing sessions; 70 inconsistent adjustment factors detected and reported (Section 7.1) | Report, Section 1 |
| Q2 | Does the code implement the SRS? | **Yes for the research core.** The acceptance criteria of FR-05 to FR-12 that the POC covers are automated tests, and the worked example of Section 3.5 is reproduced to the cent. Not yet covered: the H1-H5 report of FR-13-D and a few criteria listed in Section 10 | 151 tests, green on GitHub |
| Q3 | Do contexts have enough transitions? | **Yes for 2 ETFs and for 3 ETFs with s = 2; borderline for 3 ETFs with s = 3** (minimum 49, 38% of decisions in low-support contexts) | Section 7.2 |
| Q4 | Is there any look-ahead? | **No.** 879 of 879 decisions unchanged when later data are removed; no difference was found between the strategy and its placebo | Section 7.3 |
| Q5 | Does the research run end to end? | **Yes.** Walk-forward 2013-2019 with costs, five baselines, Brier skill and bootstrap intervals | Section 7.4 |
| Q6 | Does the multi-user platform work? | **Yes.** Accounts, private workspaces (404 for other users), CSRF, experiments, runs, RQ jobs with a real Redis server, cancellation, restart recovery | `test_api.py`, `test_queue_rq.py` on GitHub |
| Q7 | Is it fast enough? | **Yes.** 2.5 to 4.1 seconds per configuration, against the 10 minutes of NFR-02 | Report, Section 3 |

The POC is a technical success. Its research diagnostics are negative at the daily horizon
(Section 7.4); following the SRS, negative results are reported, and they shape the SDD (Section 8).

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
the daily strategy traded so often that costs took about 10% to 23% a year, and the state did not improve
the forecast. The SRS allows P from 1 to 63 sessions and uses 2013-2019 to compare configurations, so the
question of round 2 is whether decisions every five sessions with two categories do better.

| Run | Assets | P | Categories | Joint states | Why |
|---|---|---|---|---|---|
| D (main) | SPY, TLT | 5 | s = 2 | 4 | Fewer trades, and the most observations per context a weekly chain can have |
| E | SPY, TLT, GLD | 5 | s = 2 | 8 | Does gold add anything? Fewer observations per context, so the evidence is weaker |
| F | SPY, TLT | 1 | s = 2 | 4 | Separates the effect of P (D against F) from the effect of s (F against C) |

How the results are read, for every run:

1. **Forecast:** the BSS of the joint-state chain is above 0 and its 95% CI excludes 0 (as in H1).
2. **Portfolio:** the Sharpe ratio after costs minus that of B3 is above 0 and its 95% CI excludes 0 (as in H2).
3. If D does not meet both, the conclusion is that weekly decisions did not show useful state information
   on 2013-2019. That is a valid result (SRS NG-03). A better number in E or F does not replace D as the
   main run; it is reported as exploratory.
4. Any further configuration is written here before it is run. With round 2, six configurations (A to F)
   have been evaluated; this count goes into the finalize record (FR-11).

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

`pytest` runs 151 tests on every push (GitHub Actions, workflow *CI*, with a real Redis service); line
coverage is 92% (NFR-07 asks for 70%). The 49 tests added after the independent review are in
`test_review_core.py` and `test_review_api.py` (Section 10). Highlights:

| Requirement | Test |
|---|---|
| FR-06-E, FR-08-C, FR-09-A/B/C, FR-10-A | `test_worked_example.py`: Tables 21-24, e.g. SPY 51.60% / TLT 48.40%, cost $13.77, cash $0.00 |
| FR-05, FR-06, FR-07 | `test_states_markov.py`: categories, sequences, back-off to order 0, support report |
| FR-08, FR-09 | `test_estimates_optimize.py`: singular covariances, 80/20 and 40/40/20 cases, 60 random fixtures against a grid search and an independent solver |
| FR-10 | `test_rebalance.py`: band, per-share fees, 1,000 random portfolios never reach negative cash |
| FR-11, FR-12 | `test_walkforward.py`: Table 25 dates, purging, holdout lock, holdout in the middle, perturbation and truncation invariance, B2/B3/B5 checks, no skill on random data |
| FR-02-FR-04, FR-13 | `test_data_config_metrics.py`: validation per field, snapshots, quality report, Brier 0.31 / BSS 0.535, binomial p = 0.694 |
| FR-01, FR-15, NFR-04 | `test_api.py`, `test_queue_rq.py`: two accounts, 404 for foreign resources, sign-out invalidates the session, CSRF, job limits, cancellation, restart recovery |

## 7. Results on real data

Training folds 2013-2019 only. The holdout (2020-2025) was neither downloaded nor evaluated, so these
are development diagnostics; the hypotheses H1-H5 are tested once on the holdout (SRS Table 7).

### 7.1 Data

Snapshot `snap-20261224T112741502110Z-79808e5e9e` from yfinance 1.9.0, 11,325 rows, no missing sessions,
no duplicates, no non-positive prices. The quality check found **70 inconsistent adjustment factors**
(adjusted close / close decreasing over time): 69 for TLT, almost all in 2005-2012, and one for SPY. They are
reported and not silently corrected, as FR-04 requires. The report of round 2 also measures their size:
the largest is 0.019 bps (0.00019%) of one day's return, so they are rounding in the provider's data and do
not explain any result (Section 7.5).

### 7.2 Enough transitions per context

| Run | Contexts | Last fold: minimum / median transitions | Decisions in low-support contexts | Back-off decisions |
|---|---|---|---|---|
| A: 3 ETFs, s = 3 | 27 | 49 / 131 (33% of contexts below 100) | 38.3% | 1.0% (folds 1-3) |
| B: 3 ETFs, s = 2 | 8 | 260 / 470 | 0% | 0% |
| C: 2 ETFs, s = 3 | 9 | 229 / 378 | 0% | 0% |

A second order (k = 2) is supported only with two ETFs and s = 2 (minimum 145 transitions); with three
ETFs and s = 3 even k = 2 leaves 99% of contexts unsupported.

### 7.3 No look-ahead

Run A on the full snapshot and on the snapshot cut at 30 June 2016 gave identical target weights for all
879 decisions up to the cut. The fold dates reproduce SRS Table 25. No Sharpe-ratio difference was found
between the strategy and its placebo (the same model trained on shuffled days) in any run, which is what
an honest pipeline shows when there is no signal; a leak would make the strategy clearly better than its
placebo.

### 7.4 Walk-forward diagnostics

| Run | Strategy Sharpe | Best baseline Sharpe | Strategy minus placebo (95% CI) | Brier skill (95% CI) | Turnover per year | Cost drag per year |
|---|---|---|---|---|---|---|
| A | -1.77 | 1.11 (B1) | 0.01 [-0.64, 0.71] | -0.0074 [-0.0098, -0.0052] | 231x | about 23% |
| B | -1.00 | 1.11 (B1) | -0.13 [-0.70, 0.45] | -0.0003 [-0.0025, 0.0020] | 156x | about 16% |
| C | -0.33 | 1.38 (B2) | 0.03 [-0.48, 0.51] | 0.0006 [-0.0027, 0.0029] | 101x | about 10% |

Cost drag = turnover per year x 10 bps (5 bps fees + 5 bps slippage). For comparison, buy-and-hold SPY
earned 14.1% a year (Sharpe 1.11) and the optimizer without states (B3) earned 6.7% to 8.8% a year
(Sharpe 0.97 to 1.24). Full tables and figures: [`poc/POC_RESULTS.md`](poc/POC_RESULTS.md).

What the diagnostics say:

1. **No forecast skill at the daily horizon.** In B and C the Brier skill score is indistinguishable
   from zero; in A it is significantly negative: with 27 next states and about 130 transitions per
   context, empirical frequencies add more estimation noise than information.
2. **Costs decide the outcome.** The target weights of one decision differ from those of the previous
   decision by more than the 2-point band in 93% (A), 85% (B) and 81% (C) of decisions (computed from
   the decision tables in `details_A.json` to `details_C.json` of the workflow artifact `poc-results`),
   so the portfolio turns over 100-230 times a year. The cost of that turnover alone (about 10-23% a
   year) is larger than the return of the optimizer without states (B3, 6.7-8.8% a year) in every run,
   and larger than the return of buy-and-hold SPY (14.1%) in runs A and B.
3. **No difference was found between the strategy and its placebo.** The point estimates of the
   Sharpe-ratio difference are close to zero, but the intervals are wide (up to [-0.70, 0.71]), so the
   POC cannot rule out a difference of moderate size in either direction.
4. **The placebo control (H5) as worded in the SRS would fail without any leakage.** SRS Table 7 asks
   that the bootstrap interval of the placebo's Brier skill score include 0. In the POC it does in run B
   (-0.0005 [-0.0024, 0.0012]) but not in runs A (-0.0104 [-0.0124, -0.0082]) and C
   (-0.0035 [-0.0055, -0.0014]). The intervals lie *below* zero: a model with no signal estimates many
   conditional frequencies from finite samples, and that estimation noise makes it slightly worse than
   the order-0 reference. A leak would push the placebo *above* zero. The criterion therefore needs a
   one-sided reading (investigate leakage when the interval lies above 0); this is a question for the
   supervisors (Section 8).

### 7.5 Round 2: weekly decisions

| Run | Annual return after costs | Before costs | B3 (no states) | Turnover per year | BSS (95% CI) | Sharpe minus B3 (95% CI) |
|---|---|---|---|---|---|---|
| D: weekly, SPY + TLT, s = 2 (main) | 8.71% | 9.60% | 9.12% | 8x | -0.0024 [-0.0106, 0.0066] | -0.061 [-0.192, 0.045] |
| E: weekly, + GLD, s = 2 | 5.05% | 8.00% | 7.17% | 28x | -0.0106 [-0.0188, -0.0016] | -0.375 [-0.711, 0.070] |
| F: daily, SPY + TLT, s = 2 | 3.17% | 9.47% | 8.88% | 59x | 0.0011 [-0.0019, 0.0038] | -0.806 [-1.116, -0.540] |

1. **Weekly decisions solved the cost problem, not the forecast.** Run D trades 8 times a year instead of
   101 in run C, and costs fall below 1% a year. It meets neither criterion of Section 4: its BSS and its
   Sharpe difference against B3 both have intervals that include 0. By the rule written before the run,
   weekly decisions with two categories did not show useful state information on 2013-2019. Equal weight
   (B2) earned 9.87% a year.
2. **Gold did not help.** Run E has 8 contexts with weekly data: 81% of its test decisions are in
   low-support contexts, and its BSS interval lies below 0.
3. **The daily chain with two categories carries some information, but costs remove it.** In run F the
   next state depends on the current one (chi-square p = 0.0013 on 3,520 training transitions of the last
   fold), and before costs it earned 9.47% a year against 8.88% for B3; after costs it earned 3.17%. Its BSS
   interval includes 0, and dependence of this kind can be volatility clustering rather than predictable
   direction. This is exploratory (point 3 of Section 4).
4. **Where the numbers of round 2 come from.** Round 2 was run by Seba Amasha on 27 December 2026 with
   prices read directly from the Yahoo chart service, so its snapshot differs slightly from round 1
   (62 instead of 70 adjustment flags). Repeating round 1 on those prices gave A -16.90%, B -8.86% and
   C -3.10% a year, against -16.90%, -8.86% and -3.10% on 24 December, so the two sources agree. The
   workflow *POC on real data* then ran both rounds on one new snapshot with the repository's code
   (run #3, 30 December 2026, `snap-20261230T133110392749Z-ffade3fd89`, 72 adjustment flags). It
   reproduced round 2 (D 8.70%, E 5.08% and F 3.17% a year after costs; chi-square p = 0.0013 in F) and
   round 1 (A -16.92%, B -8.86% and C -3.14%), every look-ahead check had 0 differences, and the ledger
   counted six configurations. No conclusion changes; the tables above keep the numbers of the first runs.

## 8. Conclusions and decisions for the SDD

The POC answers all seven questions: the system is feasible, correct, free of look-ahead and fast. The
first research diagnostics are negative at the daily horizon, and they point to these design decisions,
all to be examined on the training folds only, with each tried configuration counted (FR-11):

1. **Period length.** Daily decisions cost more than the information they carry. Round 2 showed that P = 5
   removes the cost problem but not the lack of forecast skill. The SDD makes P a first-class experiment
   dimension; P = 21, if tried, is written into Section 4 before it is run and counted (FR-11).
2. **Trading only when it pays.** A wider no-trade band, or trading only when the expected gain of the
   new weights exceeds their cost, would cut turnover. This changes the method, so it needs the
   supervisors' approval.
3. **Number of states.** For three ETFs, s = 2 gives full support; with s = 3 the optional smoothing and
   shrinkage already defined in the SRS (off by default) are the natural remedy for estimation noise.
4. **The gap in the timing of FR-05.** A decision at the close uses the period that ended at that day's
   open and holds the period that starts at the next open, so the model forecasts two periods after the
   last one it knows, and the movement during the decision day is not used. The SDD should state this
   cost explicitly or revisit the timing.
5. **Data source.** The adjustment flags are rounding (at most 0.019 bps), and two ways of reading Yahoo
   data gave the same results. A citable source is still to be confirmed before the final evaluation (OI-13).
6. **End of history.** The last two holdout decisions of 2025 need January 2026 prices (finding 1 below).
7. **The H5 criterion.** Propose to the supervisors that the placebo control flag leakage when the
   interval of its Brier skill score lies above 0, rather than whenever it excludes 0 (Section 7.4).
8. **The last development fold and the holdout.** With a history that reaches 2025, the last decisions
   of 2019 are held into the first sessions of 2020. This matches SRS Table 25, but it means the last
   development fold uses a few holdout prices to measure its result; the supervisors should confirm it or
   purge those decisions.

## 9. Engineering findings

Found while building and testing; each is a decision for the SDD.

1. **Last decisions of the holdout cannot be settled.** With the history ending on 31 December 2025
   (SRS Table 9), the decisions of 30 and 31 December 2025 are held into January 2026. The code reports
   them as unsettled rather than inventing prices. The SDD should either extend the history to the first
   sessions of 2026 or state this in Table 25. The POC's last two decisions of 2019 are unsettled for the
   same reason, because January 2020 belongs to the locked holdout.
2. **Units of the ridge term.** The SRS gives eps = 1e-8 in the units of its tables (percent). With
   returns stored as decimals the equivalent is 1e-12; using 1e-8 changed the worked example from 51.60%
   to 51.61%. The SDD will state units for every numeric constant.
3. **Solver scaling.** Daily expected returns near 1e-6 made the solver report infeasibility. The problem
   is rescaled before solving (the direction is scale-invariant), with an independent solver as fallback.
4. **Validation errors must not echo input.** A non-finite number was rejected correctly, but the default
   error response repeated it and could not be encoded (HTTP 500). A custom handler now returns one
   message per field without the input.

## 10. Independent review, fixes and known limitations

After the POC was complete, an independent AI code review (Claude Code, 27 December 2026) re-ran the
tests, re-implemented run C separately (identical weights to 1e-14 and an identical Brier skill score),
and checked the code against the SRS. It confirmed the timing of FR-05, the absence of look-ahead
(also for P = 5, P = 21 and k = 2), FR-06 to FR-10, the fold dates of Table 25 and the basic API
security. It also found defects in parts the POC did not exercise: the holdout evaluation, missing
sessions, and edge cases of the platform.

**Fixed (30 December 2026), each with a test that failed before the fix:**
- A holdout run reports metrics on the holdout years only (it used to pool them with 2013-2019).
- The holdout ledger records every training configuration, every finalize action and every holdout
  evaluation, including repeated ones; the configuration count comes from the ledger, not from a typed
  number; the configuration hash ignores the experiment's name; writes are locked against concurrency.
- A holdout in the middle of the history (FR-11-E) no longer joins the periods on its two sides into one
  return, and the placebo no longer trains on holdout prices.
- A missing session no longer drops the return of the surrounding periods.
- The start date of an experiment limits the data of the run and of the preview.
- Platform robustness: a very large Markov order no longer blocks the server; a run is marked Failed
  (HTTP 503) when the queue is down instead of staying Queued; a restart no longer fails a run that a
  separate worker is still executing; the per-user run limit holds under concurrent requests; an
  all-cash strategy no longer fails the bootstrap.
- Smaller items: parameter limits exactly as SRS Table 19, the snapshot fixed when a run is submitted,
  the chosen estimator also in B4, the name of B1 when SPY is not among the assets, validation messages
  that never repeat the input, and HTTP 422 instead of 500 for an unknown snapshot.

The tests grew from 93 to 142 (coverage 92%). The fixes change no number of this report: on synthetic
data, the outputs of runs A, B and C and of variants with P = 5, k = 2 and the median estimator were
compared before and after the fixes (about 196,000 values); all are identical except B4 with the median
estimator, which is the intended fix and is not used in the POC runs.

**Added from Seba Amasha's review (27 December 2026):**
- The holdout lock follows the calendar: any run that would evaluate a year of 2020-2025, whatever the
  holdout setting of its configuration, needs a finalize record and is recorded in the ledger. Moving the
  holdout in a configuration no longer releases those years.
- The reports give the return before costs, the chi-square test of whether the next state depends on the
  current one (SRS Section 2.6), the size of inconsistent adjustment factors, and the look-ahead check for
  every configuration.
- The pre-registered round 2 (Section 4) and its results (Section 7.5).

With these, the tests number 151 (coverage 92%), and the numbers of round 1 are unchanged.

**Still open:**
- *Ledger storage.* The six configurations A to F are documented here, but the ledger written in GitHub
  Actions is not kept between runs.
  The SDD must decide where the ledger lives before June 2027.
- *Before the holdout:* the H1-H5 report of FR-13-D.
- *Before the Alpha version:* Wilson intervals stored with the run, field-level date errors, PostgreSQL
  drivers and a test on PostgreSQL, pinned dependency versions and a dependency scan in CI, dedicated
  tests for FR-08-E, the global run limit, the job timeout, session expiry and part of FR-15-C, and the
  count per state in the preview of FR-02.
- *For the supervisors:* the H5 criterion and the last development fold (Section 8, items 7 and 8).

## 11. Reproduce

```bash
cd backend && pip install -e ".[dev]"
pytest --cov=stochtrade
python scripts/run_poc.py --provider yfinance --round 2 --out poc_results/round2
python scripts/run_poc.py --snapshot-id latest --round 1 --out poc_results/round1    # same prices
```

On GitHub: Actions -> *POC on real data* -> *Run workflow*. Both reports appear on the run page and in
the artifact `poc-results`. Market data are not committed to the repository (provider terms, OI-13); the
snapshot's manifest with its SHA-256 is kept in [`poc/snapshot_manifest.json`](poc/snapshot_manifest.json).
