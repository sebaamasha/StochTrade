# StochTrade POC: results of round 2 on real market data

Generated 2026-12-27T12:44:51+00:00 by `scripts/run_poc.py` (stochtrade 0.1.0, Python 3.12.3).
Data provider: **yahoo-chart-api** v8 (query1.finance.yahoo.com, direct). 

> Every number below comes from the **training folds 2013-2019**. The holdout (2020-2025) was not downloaded and not evaluated; the hypotheses H1-H5 are tested once on it, later (SRS FR-11, Table 7). These are development diagnostics, not results of the study.

## 1. Data

Snapshot `snap-20261227T124443731615Z-27441898f0`, retrieved 2026-12-27T12:44:43.731615+00:00, SHA-256 `27441898f06ac335...`, 11325 rows. Terms of use: https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html.

| Symbol | First session | Last session | Rows |
|---|---|---|---|
| SPY | 2005-01-03 | 2019-12-31 | 3775 |
| TLT | 2005-01-03 | 2019-12-31 | 3775 |
| GLD | 2005-01-03 | 2019-12-31 | 3775 |

Quality checks (FR-04): 62 issues; duplicates 0, non-positive prices 0, missing sessions 0, inconsistent adjustment factors 62; sessions excluded from the panel: 0.

Size of the inconsistent adjustment factors, which is the error each can put into the return of one day (1 bp = 0.01%):

| Symbol | Issues | Median (bps) | Largest (bps) | Date of the largest |
|---|---|---|---|---|
| SPY | 1 | 0.013 | 0.013 | 2005-06-30 |
| TLT | 61 | 0.012 | 0.019 | 2007-08-09 |

## 2. Enough transitions per context (FR-02 preview, FR-07)

Actual transitions per context over the whole 2005-2019 snapshot. Supported: n_c >= 100; unsupported (back-off): n_c < 30. Training folds have fewer transitions than these totals.

**SPY + TLT + GLD, P = 1**

| s | k | Possible contexts | Observed | Min | Median | Share supported | Share unsupported |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 8 | 8 | 279 | 496 | 100% | 0% |
| 2 | 2 | 64 | 64 | 22 | 54 | 11% | 9% |
| 2 | 3 | 512 | 506 | 0 | 6 | 0% | 100% |
| 3 | 1 | 27 | 27 | 49 | 142 | 78% | 0% |
| 3 | 2 | 729 | 706 | 0 | 4 | 0% | 99% |
| 3 | 3 | 19683 | 3246 | 0 | 0 | 0% | 100% |

**SPY + TLT + GLD, P = 5**

| s | k | Possible contexts | Observed | Min | Median | Share supported | Share unsupported |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 8 | 8 | 50 | 100 | 50% | 0% |
| 2 | 2 | 64 | 64 | 2 | 11 | 0% | 100% |
| 2 | 3 | 512 | 360 | 0 | 1 | 0% | 100% |
| 3 | 1 | 27 | 27 | 7 | 28 | 0% | 56% |
| 3 | 2 | 729 | 430 | 0 | 1 | 0% | 100% |
| 3 | 3 | 19683 | 716 | 0 | 0 | 0% | 100% |

**SPY + TLT, P = 1**

| s | k | Possible contexts | Observed | Min | Median | Share supported | Share unsupported |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 4 | 4 | 710 | 943 | 100% | 0% |
| 2 | 2 | 16 | 16 | 145 | 203 | 100% | 0% |
| 2 | 3 | 64 | 64 | 25 | 47 | 11% | 3% |
| 3 | 1 | 9 | 9 | 243 | 405 | 100% | 0% |
| 3 | 2 | 81 | 81 | 14 | 44 | 5% | 27% |
| 3 | 3 | 729 | 704 | 0 | 4 | 0% | 100% |

**SPY + TLT, P = 5**

| s | k | Possible contexts | Observed | Min | Median | Share supported | Share unsupported |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 4 | 4 | 138 | 188 | 100% | 0% |
| 2 | 2 | 16 | 16 | 21 | 42 | 0% | 12% |
| 2 | 3 | 64 | 64 | 1 | 10 | 0% | 95% |
| 3 | 1 | 9 | 9 | 41 | 77 | 33% | 0% |
| 3 | 2 | 81 | 80 | 0 | 8 | 0% | 98% |
| 3 | 3 | 729 | 406 | 0 | 1 | 0% | 100% |

## 3. Walk-forward on the training folds 2013-2019

Decision at the close, fill at the next open, held for P sessions, costs 5 bps fees + 5 bps slippage, no-trade band 2 points, empirical frequencies, long-only, no cap. Each fold refits on an expanding window with purging (FR-11).

### D: weekly, 2 ETFs, s = 2 (SPY, TLT; main)

P = 5 sessions. Run time: 0.9 s. Config hash `17695d3b06c6baea`.

| Strategy | Annual return | Before costs | Volatility | Sharpe | Sharpe before costs | Max drawdown | Turnover / year | Costs (USD) |
|---|---|---|---|---|---|---|---|---|
| Joint-state Markov strategy | 8.71% | 9.60% | 7.01% | 1.23 | 1.34 | -7.9% | 8.2x | 7,206 |
| B1 buy-and-hold SPY | 14.23% | 14.24% | 11.51% | 1.22 | 1.22 | -16.5% | 0.1x | 100 |
| B2 equal weight 1/N | 9.87% | 9.91% | 6.90% | 1.40 | 1.41 | -7.4% | 0.3x | 275 |
| B3 optimizer without states (ablation) | 9.12% | 9.15% | 6.97% | 1.29 | 1.29 | -7.9% | 0.3x | 246 |
| B4 separate chains per asset | 8.82% | 9.47% | 6.92% | 1.26 | 1.34 | -7.2% | 5.9x | 5,365 |
| B5 placebo (shuffled training days) | 7.70% | 9.06% | 7.40% | 1.04 | 1.21 | -9.2% | 12.6x | 11,100 |

Forecast quality over 351 decisions (reference: order-0 distribution of each fold):

| Forecast | Brier score | BSS | 95% CI of BSS (block bootstrap) |
|---|---|---|---|
| Order-0 reference | 0.7399 | 0 | - |
| Joint-state chain | 0.7416 | -0.0024 | [-0.0106, 0.0066] |
| Separate chains per asset | 0.7514 | -0.0156 | [-0.0375, 0.0044] |
| Placebo (shuffled days) | 0.7466 | -0.0091 | [-0.0182, 0.0010] |
| Persistence | 1.4986 | -1.0255 | - |

Sharpe-ratio difference, joint-state strategy minus baseline (95% block-bootstrap CI):

| Baseline | Difference | 95% CI |
|---|---|---|
| B1 buy-and-hold SPY | 0.013 | [-0.705, 0.843] |
| B2 equal weight 1/N | -0.173 | [-0.323, -0.008] |
| B3 optimizer without states (ablation) | -0.061 | [-0.192, 0.045] |
| B4 separate chains per asset | -0.030 | [-0.125, 0.058] |
| B5 placebo (shuffled training days) | 0.187 | [-0.037, 0.486] |

Does the next state depend on the current one? Chi-square on the 702 training transitions of fold 7: statistic 10.0, 9 degrees of freedom, p 0.3486. A small p means dependence of any kind, for example clustered volatility, not that the direction can be predicted.

| Context | Transitions | Chi-square against order 0 | p | p (Holm) |
|---|---|---|---|---|
| LH | 222 | 4.3 | 0.2309 | 0.9236 |
| LL | 129 | 2.6 | 0.4650 | 1.0000 |
| HH | 129 | 1.8 | 0.6230 | 1.0000 |
| HL | 222 | 1.4 | 0.7048 | 1.0000 |

Support (FR-07), last fold: 4 of 4 contexts observed, minimum 129, median 176, 0% below n_min. Test decisions: 22.5% in low-support and 0.0% in unsupported contexts (0 back-off events).
Share of test decisions that backed off, per fold: fold 1: 0%, fold 2: 0%, fold 3: 0%, fold 4: 0%, fold 5: 0%, fold 6: 0%, fold 7: 0%.

Not settled: 2019-12-23, 2019-12-31 (the holding period ends in January 2020, inside the locked holdout).

![equity_D.png](equity_D.png)
![support_D.png](support_D.png)
![transitions_D.png](transitions_D.png)

### E: weekly, 3 ETFs, s = 2 (SPY, TLT, GLD)

P = 5 sessions. Run time: 1.0 s. Config hash `7910b6c8155456f4`.

| Strategy | Annual return | Before costs | Volatility | Sharpe | Sharpe before costs | Max drawdown | Turnover / year | Costs (USD) |
|---|---|---|---|---|---|---|---|---|
| Joint-state Markov strategy | 5.05% | 8.00% | 7.87% | 0.67 | 1.02 | -12.7% | 27.7x | 21,618 |
| B1 buy-and-hold SPY | 14.23% | 14.24% | 11.51% | 1.22 | 1.22 | -16.5% | 0.1x | 100 |
| B2 equal weight 1/N | 5.90% | 5.93% | 7.18% | 0.83 | 0.84 | -9.8% | 0.3x | 181 |
| B3 optimizer without states (ablation) | 7.17% | 7.20% | 6.89% | 1.04 | 1.04 | -9.2% | 0.3x | 233 |
| B4 separate chains per asset | 5.70% | 7.02% | 7.13% | 0.81 | 0.99 | -10.9% | 12.4x | 9,626 |
| B5 placebo (shuffled training days) | 6.18% | 9.28% | 7.80% | 0.81 | 1.17 | -10.1% | 28.8x | 23,083 |

Forecast quality over 351 decisions (reference: order-0 distribution of each fold):

| Forecast | Brier score | BSS | 95% CI of BSS (block bootstrap) |
|---|---|---|---|
| Order-0 reference | 0.8665 | 0 | - |
| Joint-state chain | 0.8757 | -0.0106 | [-0.0188, -0.0016] |
| Separate chains per asset | 0.8762 | -0.0112 | [-0.0199, -0.0017] |
| Placebo (shuffled days) | 0.8795 | -0.0149 | [-0.0245, -0.0065] |
| Persistence | 1.6980 | -0.9595 | - |

Sharpe-ratio difference, joint-state strategy minus baseline (95% block-bootstrap CI):

| Baseline | Difference | 95% CI |
|---|---|---|
| B1 buy-and-hold SPY | -0.550 | [-1.172, 0.380] |
| B2 equal weight 1/N | -0.170 | [-0.455, 0.214] |
| B3 optimizer without states (ablation) | -0.375 | [-0.711, 0.070] |
| B4 separate chains per asset | -0.149 | [-0.427, 0.269] |
| B5 placebo (shuffled training days) | -0.143 | [-0.463, 0.267] |

Does the next state depend on the current one? Chi-square on the 702 training transitions of fold 7: statistic 50.7, 49 degrees of freedom, p 0.4072. A small p means dependence of any kind, for example clustered volatility, not that the direction can be predicted.

| Context | Transitions | Chi-square against order 0 | p | p (Holm) |
|---|---|---|---|---|
| LHL | 111 | 9.1 | 0.2478 | 1.0000 |
| LLL | 82 | 8.2 | 0.3140 | 1.0000 |
| HHH | 83 | 7.6 | 0.3667 | 1.0000 |
| HLH | 109 | 6.8 | 0.4488 | 1.0000 |
| LLH | 47 | 6.2 | 0.5222 | 1.0000 |
| LHH | 111 | 5.4 | 0.6103 | 1.0000 |
| HLL | 113 | 5.1 | 0.6530 | 1.0000 |
| HHL | 46 | 2.3 | 0.9386 | 1.0000 |

Support (FR-07), last fold: 8 of 8 contexts observed, minimum 46, median 96, 50% below n_min. Test decisions: 80.9% in low-support and 2.8% in unsupported contexts (10 back-off events).
Share of test decisions that backed off, per fold: fold 1: 12%, fold 2: 8%, fold 3: 0%, fold 4: 0%, fold 5: 0%, fold 6: 0%, fold 7: 0%.

Not settled: 2019-12-23, 2019-12-31 (the holding period ends in January 2020, inside the locked holdout).

![equity_E.png](equity_E.png)
![support_E.png](support_E.png)
![transitions_E.png](transitions_E.png)

### F: daily, 2 ETFs, s = 2 (SPY, TLT)

P = 1 session. Run time: 1.8 s. Config hash `e26f5341584afdcc`.

| Strategy | Annual return | Before costs | Volatility | Sharpe | Sharpe before costs | Max drawdown | Turnover / year | Costs (USD) |
|---|---|---|---|---|---|---|---|---|
| Joint-state Markov strategy | 3.17% | 9.47% | 7.66% | 0.45 | 1.22 | -13.8% | 59.3x | 47,937 |
| B1 buy-and-hold SPY | 14.13% | 14.15% | 12.66% | 1.11 | 1.11 | -19.0% | 0.1x | 100 |
| B2 equal weight 1/N | 9.77% | 9.81% | 6.93% | 1.38 | 1.39 | -8.8% | 0.4x | 315 |
| B3 optimizer without states (ablation) | 8.88% | 8.92% | 6.99% | 1.25 | 1.26 | -9.0% | 0.4x | 302 |
| B4 separate chains per asset | 5.51% | 9.04% | 7.11% | 0.79 | 1.25 | -9.9% | 32.8x | 26,975 |
| B5 placebo (shuffled training days) | 1.74% | 8.64% | 7.54% | 0.27 | 1.14 | -14.9% | 65.6x | 45,349 |

Forecast quality over 1760 decisions (reference: order-0 distribution of each fold):

| Forecast | Brier score | BSS | 95% CI of BSS (block bootstrap) |
|---|---|---|---|
| Order-0 reference | 0.7408 | 0 | - |
| Joint-state chain | 0.7399 | 0.0011 | [-0.0019, 0.0038] |
| Separate chains per asset | 0.7500 | -0.0124 | [-0.0238, -0.0010] |
| Placebo (shuffled days) | 0.7409 | -0.0002 | [-0.0025, 0.0018] |
| Persistence | 1.4705 | -0.9850 | - |

Sharpe-ratio difference, joint-state strategy minus baseline (95% block-bootstrap CI):

| Baseline | Difference | 95% CI |
|---|---|---|
| B1 buy-and-hold SPY | -0.662 | [-1.483, 0.139] |
| B2 equal weight 1/N | -0.935 | [-1.291, -0.627] |
| B3 optimizer without states (ablation) | -0.806 | [-1.116, -0.540] |
| B4 separate chains per asset | -0.344 | [-0.619, -0.089] |
| B5 placebo (shuffled training days) | 0.179 | [-0.246, 0.618] |

Does the next state depend on the current one? Chi-square on the 3520 training transitions of fold 7: statistic 27.2, 9 degrees of freedom, p 0.0013. A small p means dependence of any kind, for example clustered volatility, not that the direction can be predicted.

| Context | Transitions | Chi-square against order 0 | p | p (Holm) |
|---|---|---|---|---|
| LL | 662 | 9.8 | 0.0205 | 0.0821 |
| LH | 1099 | 6.5 | 0.0887 | 0.2660 |
| HH | 661 | 6.5 | 0.0913 | 0.2660 |
| HL | 1098 | 4.4 | 0.2180 | 0.2660 |

Support (FR-07), last fold: 4 of 4 contexts observed, minimum 661, median 880, 0% below n_min. Test decisions: 0.0% in low-support and 0.0% in unsupported contexts (0 back-off events).
Share of test decisions that backed off, per fold: fold 1: 0%, fold 2: 0%, fold 3: 0%, fold 4: 0%, fold 5: 0%, fold 6: 0%, fold 7: 0%.

Not settled: 2019-12-30, 2019-12-31 (the holding period ends in January 2020, inside the locked holdout).

![equity_F.png](equity_F.png)
![support_F.png](support_F.png)
![transitions_F.png](transitions_F.png)

## 4. No look-ahead on real data (FR-11-C)

Each configuration was run on the full snapshot and on the snapshot truncated at 2016-06-30, and the decisions up to the cut-off were compared.

| Configuration | Decisions compared | Different |
|---|---|---|
| D | 175 | 0 |
| E | 175 | 0 |
| F | 879 | 0 |

## 5. Fold dates (configuration D)

| Fold | Training decisions | Purged | Test decisions |
|---|---|---|---|
| fold 1 | 2005-01-14 to 2012-12-18 | 2012-12-26 | 2013-01-03 to 2013-12-31 |
| fold 2 | 2005-01-14 to 2013-12-16 | 2013-12-23, 2013-12-31 | 2014-01-08 to 2014-12-29 |
| fold 3 | 2005-01-14 to 2014-12-19 | 2014-12-29 | 2015-01-06 to 2015-12-24 |
| fold 4 | 2005-01-14 to 2015-12-17 | 2015-12-24 | 2016-01-04 to 2016-12-29 |
| fold 5 | 2005-01-14 to 2016-12-21 | 2016-12-29 | 2017-01-06 to 2017-12-27 |
| fold 6 | 2005-01-14 to 2017-12-19 | 2017-12-27 | 2018-01-04 to 2018-12-26 |
| fold 7 | 2005-01-14 to 2018-12-18 | 2018-12-26 | 2019-01-03 to 2019-12-16 |
