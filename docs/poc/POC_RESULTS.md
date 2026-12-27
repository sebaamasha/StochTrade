# StochTrade POC: results on real market data

Generated 2026-12-27T11:34:52+00:00 by `scripts/run_poc.py` (stochtrade 0.1.0, Python 3.12.16).
Data provider: **yfinance** 1.9.0. 

> Every number below comes from the **training folds 2013-2019**. The holdout (2020-2025) was not downloaded and not evaluated; the hypotheses H1-H5 are tested once on it, later (SRS FR-11, Table 7). These are development diagnostics, not results of the study.

## 1. Data

Snapshot `snap-20261227T113444159963Z-a827a2f00d`, retrieved 2026-12-27T11:34:44.159963+00:00, SHA-256 `a827a2f00d71cdb3...`, 11325 rows. Terms of use: https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html.

| Symbol | First session | Last session | Rows |
|---|---|---|---|
| SPY | 2005-01-03 | 2019-12-31 | 3775 |
| TLT | 2005-01-03 | 2019-12-31 | 3775 |
| GLD | 2005-01-03 | 2019-12-31 | 3775 |

Quality checks (FR-04): 67 issues; duplicates 0, non-positive prices 0, missing sessions 0, inconsistent adjustment factors 67; sessions excluded from the panel: 0.

## 2. Enough transitions per context (FR-02 preview, FR-07)

Actual transitions per context over the whole 2005-2019 snapshot, P = 1. Supported: n_c >= 100; unsupported (back-off): n_c < 30. Training folds have fewer transitions than these totals.

**SPY + TLT + GLD**

| s | k | Possible contexts | Observed | Min | Median | Share supported | Share unsupported |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 8 | 8 | 279 | 496 | 100% | 0% |
| 2 | 2 | 64 | 64 | 22 | 54 | 11% | 9% |
| 2 | 3 | 512 | 506 | 0 | 6 | 0% | 100% |
| 3 | 1 | 27 | 27 | 49 | 142 | 78% | 0% |
| 3 | 2 | 729 | 706 | 0 | 4 | 0% | 99% |
| 3 | 3 | 19683 | 3246 | 0 | 0 | 0% | 100% |

**SPY + TLT**

| s | k | Possible contexts | Observed | Min | Median | Share supported | Share unsupported |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 4 | 4 | 711 | 943 | 100% | 0% |
| 2 | 2 | 16 | 16 | 145 | 203 | 100% | 0% |
| 2 | 3 | 64 | 64 | 26 | 47 | 11% | 3% |
| 3 | 1 | 9 | 9 | 243 | 405 | 100% | 0% |
| 3 | 2 | 81 | 81 | 14 | 44 | 5% | 27% |
| 3 | 3 | 729 | 704 | 0 | 4 | 0% | 100% |

## 3. Walk-forward on the training folds 2013-2019

Decision at the close, fill at the next open, P = 1 session, costs 5 bps fees + 5 bps slippage, no-trade band 2 points, empirical frequencies, long-only, no cap. Each fold refits on an expanding window with purging (FR-11).

### A: 3 ETFs, s = 3 (SPY, TLT, GLD)

Run time: 2.5 s. Config hash `d54713f24f0079b8`.

| Strategy | Annual return | Volatility | Sharpe | Max drawdown | Turnover / year | Costs (USD) |
|---|---|---|---|---|---|---|
| Joint-state Markov strategy | -17.09% | 10.20% | -1.79 | -74.6% | 232.1x | 78,837 |
| B1 buy-and-hold SPY | 14.13% | 12.66% | 1.11 | -19.0% | 0.1x | 100 |
| B2 equal weight 1/N | 5.96% | 7.03% | 0.86 | -10.7% | 0.3x | 221 |
| B3 optimizer without states (ablation) | 6.67% | 6.87% | 0.97 | -10.4% | 0.3x | 247 |
| B4 separate chains per asset | -4.81% | 8.40% | -0.55 | -37.1% | 125.6x | 68,807 |
| B5 placebo (shuffled training days) | -15.53% | 9.32% | -1.76 | -70.1% | 242.9x | 90,916 |

Forecast quality over 1760 decisions (reference: order-0 distribution of each fold):

| Forecast | Brier score | BSS | 95% CI of BSS (block bootstrap) |
|---|---|---|---|
| Order-0 reference | 0.9617 | 0 | - |
| Joint-state chain | 0.9689 | -0.0075 | [-0.0098, -0.0053] |
| Separate chains per asset | 0.9624 | -0.0008 | [-0.0025, 0.0009] |
| Placebo (shuffled days) | 0.9716 | -0.0104 | [-0.0123, -0.0082] |
| Persistence | 1.8886 | -0.9639 | - |

Sharpe-ratio difference, joint-state strategy minus baseline (95% block-bootstrap CI):

| Baseline | Difference | 95% CI |
|---|---|---|
| B1 buy-and-hold SPY | -2.895 | [-3.759, -2.034] |
| B2 equal weight 1/N | -2.645 | [-3.161, -2.136] |
| B3 optimizer without states (ablation) | -2.760 | [-3.307, -2.231] |
| B4 separate chains per asset | -1.241 | [-1.734, -0.775] |
| B5 placebo (shuffled training days) | -0.024 | [-0.680, 0.686] |

Support (FR-07), last fold: 27 of 27 contexts observed, minimum 49, median 131, 33% below n_min. Test decisions: 38.3% in low-support and 1.0% in unsupported contexts (17 back-off events).
Share of test decisions that backed off, per fold: fold 1: 3%, fold 2: 2%, fold 3: 2%, fold 4: 0%, fold 5: 0%, fold 6: 0%, fold 7: 0%.

Not settled: 2019-12-30, 2019-12-31 (their holding period ends in January 2020, inside the locked holdout).

![equity_A.png](equity_A.png)
![support_A.png](support_A.png)
![transitions_A.png](transitions_A.png)

### B: 3 ETFs, s = 2 (SPY, TLT, GLD)

Run time: 1.5 s. Config hash `30c1c7ff78304740`.

| Strategy | Annual return | Volatility | Sharpe | Max drawdown | Turnover / year | Costs (USD) |
|---|---|---|---|---|---|---|
| Joint-state Markov strategy | -8.86% | 8.90% | -1.00 | -55.2% | 155.9x | 72,079 |
| B1 buy-and-hold SPY | 14.13% | 12.66% | 1.11 | -19.0% | 0.1x | 100 |
| B2 equal weight 1/N | 5.96% | 7.03% | 0.86 | -10.7% | 0.3x | 221 |
| B3 optimizer without states (ablation) | 6.99% | 6.89% | 1.02 | -10.0% | 0.3x | 263 |
| B4 separate chains per asset | 0.54% | 7.36% | 0.11 | -15.9% | 69.7x | 45,006 |
| B5 placebo (shuffled training days) | -7.58% | 8.68% | -0.86 | -48.1% | 139.6x | 67,757 |

Forecast quality over 1760 decisions (reference: order-0 distribution of each fold):

| Forecast | Brier score | BSS | 95% CI of BSS (block bootstrap) |
|---|---|---|---|
| Order-0 reference | 0.8722 | 0 | - |
| Joint-state chain | 0.8725 | -0.0003 | [-0.0025, 0.0020] |
| Separate chains per asset | 0.8750 | -0.0032 | [-0.0077, 0.0016] |
| Placebo (shuffled days) | 0.8727 | -0.0005 | [-0.0024, 0.0012] |
| Persistence | 1.7011 | -0.9503 | - |

Sharpe-ratio difference, joint-state strategy minus baseline (95% block-bootstrap CI):

| Baseline | Difference | 95% CI |
|---|---|---|
| B1 buy-and-hold SPY | -2.106 | [-2.969, -1.310] |
| B2 equal weight 1/N | -1.856 | [-2.395, -1.355] |
| B3 optimizer without states (ablation) | -2.013 | [-2.504, -1.586] |
| B4 separate chains per asset | -1.107 | [-1.532, -0.732] |
| B5 placebo (shuffled training days) | -0.133 | [-0.703, 0.446] |

Support (FR-07), last fold: 8 of 8 contexts observed, minimum 260, median 470, 0% below n_min. Test decisions: 0.0% in low-support and 0.0% in unsupported contexts (0 back-off events).
Share of test decisions that backed off, per fold: fold 1: 0%, fold 2: 0%, fold 3: 0%, fold 4: 0%, fold 5: 0%, fold 6: 0%, fold 7: 0%.

Not settled: 2019-12-30, 2019-12-31 (their holding period ends in January 2020, inside the locked holdout).

![equity_B.png](equity_B.png)
![support_B.png](support_B.png)
![transitions_B.png](transitions_B.png)

### C: 2 ETFs, s = 3 (SPY, TLT; SRS default)

Run time: 1.5 s. Config hash `e187c508829aef84`.

| Strategy | Annual return | Volatility | Sharpe | Max drawdown | Turnover / year | Costs (USD) |
|---|---|---|---|---|---|---|
| Joint-state Markov strategy | -3.37% | 8.55% | -0.36 | -34.4% | 101.2x | 61,530 |
| B1 buy-and-hold SPY | 14.13% | 12.66% | 1.11 | -19.0% | 0.1x | 100 |
| B2 equal weight 1/N | 9.77% | 6.93% | 1.38 | -8.8% | 0.4x | 315 |
| B3 optimizer without states (ablation) | 8.81% | 6.99% | 1.24 | -9.1% | 0.3x | 285 |
| B4 separate chains per asset | 3.36% | 7.34% | 0.49 | -12.2% | 49.3x | 37,992 |
| B5 placebo (shuffled training days) | -3.04% | 7.99% | -0.35 | -29.5% | 117.1x | 71,088 |

Forecast quality over 1760 decisions (reference: order-0 distribution of each fold):

| Forecast | Brier score | BSS | 95% CI of BSS (block bootstrap) |
|---|---|---|---|
| Order-0 reference | 0.8827 | 0 | - |
| Joint-state chain | 0.8822 | 0.0005 | [-0.0027, 0.0029] |
| Separate chains per asset | 0.8877 | -0.0057 | [-0.0119, -0.0001] |
| Placebo (shuffled days) | 0.8858 | -0.0035 | [-0.0055, -0.0014] |
| Persistence | 1.7364 | -0.9671 | - |

Sharpe-ratio difference, joint-state strategy minus baseline (95% block-bootstrap CI):

| Baseline | Difference | 95% CI |
|---|---|---|
| B1 buy-and-hold SPY | -1.466 | [-2.234, -0.703] |
| B2 equal weight 1/N | -1.739 | [-2.163, -1.361] |
| B3 optimizer without states (ablation) | -1.600 | [-1.988, -1.254] |
| B4 separate chains per asset | -0.844 | [-1.157, -0.568] |
| B5 placebo (shuffled training days) | -0.012 | [-0.519, 0.478] |

Support (FR-07), last fold: 9 of 9 contexts observed, minimum 229, median 378, 0% below n_min. Test decisions: 0.0% in low-support and 0.0% in unsupported contexts (0 back-off events).
Share of test decisions that backed off, per fold: fold 1: 0%, fold 2: 0%, fold 3: 0%, fold 4: 0%, fold 5: 0%, fold 6: 0%, fold 7: 0%.

Not settled: 2019-12-30, 2019-12-31 (their holding period ends in January 2020, inside the locked holdout).

![equity_C.png](equity_C.png)
![support_C.png](support_C.png)
![transitions_C.png](transitions_C.png)

## 4. No look-ahead on real data (FR-11-C)

Configuration A was run on the full snapshot and on the snapshot truncated at 2016-06-30: 879 decisions up to the cut-off were compared, 0 differed.

## 5. Fold dates (Table 25)

| Fold | Training decisions | Purged | Test decisions |
|---|---|---|---|
| fold 1 | 2005-01-04 to 2012-12-27 | 2012-12-28, 2012-12-31 | 2013-01-02 to 2013-12-31 |
| fold 2 | 2005-01-04 to 2013-12-27 | 2013-12-30, 2013-12-31 | 2014-01-02 to 2014-12-31 |
| fold 3 | 2005-01-04 to 2014-12-29 | 2014-12-30, 2014-12-31 | 2015-01-02 to 2015-12-31 |
| fold 4 | 2005-01-04 to 2015-12-29 | 2015-12-30, 2015-12-31 | 2016-01-04 to 2016-12-30 |
| fold 5 | 2005-01-04 to 2016-12-28 | 2016-12-29, 2016-12-30 | 2017-01-03 to 2017-12-29 |
| fold 6 | 2005-01-04 to 2017-12-27 | 2017-12-28, 2017-12-29 | 2018-01-02 to 2018-12-31 |
| fold 7 | 2005-01-04 to 2018-12-27 | 2018-12-28, 2018-12-31 | 2019-01-02 to 2019-12-27 |
