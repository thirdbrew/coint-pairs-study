# Cointegration Statistical Arbitrage Under Multiple-Testing Correction

[![tests](https://github.com/thirdbrew/coint-pairs-study/actions/workflows/tests.yml/badge.svg)](https://github.com/thirdbrew/coint-pairs-study/actions/workflows/tests.yml)

A point-in-time study of pairs trading on S&P 500, 2011-2026, treating selection as the multiple testing problem it is.

Result: 1,446 out of 173,594 pairs significant by naive cointegration screen survive Benjamini-Hochberg control. Traded out of sample they return Sharpe −0.25 vs pre-registered bar of 0.50.

**Full write-up: [`reports/paper.md`](reports/paper.md)**

---

## The finding in three numbers

| | |
|---|---|
| Pairs a naive cointegration screen calls "significant" | **173,594** |
| Pairs chance alone predicts at α=0.05 | **122,920** |
| Expected max Sharpe from a 2.46M-pair search, **from luck alone** | **1.33** |

![Observed vs expected cointegrated pairs per window](reports/figures/fig1_noise_ratio.png)

Benjamini-Hochberg FDR control leaves **1,446 pairs** (0.83% of naive count). **9 out of 29 windows have nothing tradable.** Out-of-sample trading, with static hedge ratio, the surviving book returns Sharpe **−0.25** vs pre-registered bar ≥0.50.

**At 0 cost, free trading, Sharpe is still −0.19.** The cost curve never crosses 0. This is not an edge destroyed by transaction costs, there is no edge gross.

## The number that frames the whole thing

For 2.46 million pairs searched, **it would take 118 years of data to validate a Sharpe of 0.50.** Not 118 years of this strategy, but 118 years to tell it from the best of 2.46 million coin flips. Sample is 14.5.

| Bailey–López de Prado minimum backtest length, N=2,465,737 | years |
|---|---|
| to validate a Sharpe of 1.00 | 29.4 |
| to validate a Sharpe of 0.50 | 117.7 |
| **available** | **14.5** |

This is a property of the *search*, not of the sample. A consequence that is worth saying plainly. **It would not improve the strategy to test fewer pairs. It would lower the bar the strategy must clear.**

Also the null is characterized both ways. Because to only report one would be motivated selection. Here the minimum detectable Sharpe is **+0.654**, *above* the registered bar of 0.50. The sample was underpowered for its own bar. The upper 95% bound is **+0.296**. It *excludes* 0.50. So the null is informative anyway.

## Pre-registration

Three hypotheses were registered. Each frozen, **pushed to remote before the run it grades**. `prereg.grade()` won't grade an unpushed registration. A bar only on one disk, you could change it after the result is known. That's not a bar.

| stage | question | frozen | verdict |
|---|---|---|---|
| **A** selection | does cointegration selection retain edge after correction? | `73543a53` | **FAIL 0/3** |
| **C** estimation | is a time-varying hedge ratio distinguishable from static OLS? | `ec59631b` | **PASS 1/1** |
| **B** allocation | does convex allocation beat equal weighting? | `aa565e04` | **PASS 1/1**, and void |

The pass of Stage B is void *by its own registration*, written before the number existed. The equal-weight benchmark's Sharpe CI contains 0. So the optimiser improved on an estimate of noise. That's covariance fitting, not skill.

## What the three stages do

```
A  SELECTION      2,458,393 Engle-Granger tests across 29 formation windows
   statistics     -> Benjamini-Hochberg FDR at q=0.10
        |            how many "cointegrated" pairs are real vs. expected noise?
        v
C  ESTIMATION     static OLS vs 60-day rolling OLS vs Kalman random-walk beta
   econometrics   -> Model Confidence Set on Sharpe picks the surviving subset
        |            (the set is declared UP FRONT -- comparison, not hunt)
        v
B  ALLOCATION     max mu'w - (lambda/2) w'Sigma w
   optimization      s.t. ||w||_1 <= 1, |w_i| <= 0.25, ||w - w_prev||_1 <= 0.5
                   -> convex program (cvxpy/CLARABEL) vs equal weighting
```

Three corrections, each applied at the appropriate stage. **FDR** on selection. **Model Confidence Set** on model choice. **Deflated Sharpe** on performance.

## Four bugs, none found by code review

An independent adversarial review of the finished study **overturned one of its published conclusions.** This is recorded here, rather than silently patched. This is the most instructive part of the project.

1. **The trading path was leaking the future.** It flipped the registered verdict of Stage C from FAIL to PASS. The z-score was normalised with *mean of the trading-window beta*. So the signal of day 0 depended on the prices of day 125. It was hidden because, for static OLS, that mean is a constant and nothing leaks. **Stage A was causally clean by luck of estimator choice. Not by design.** And the causality probe tested the *functions* of the estimator. Not the path built on them. Now both are fixed. And both are probed end-to-end. With a meta-test at the path level.
2. **SR\*** was a restatement of the trial horizon. Trial Sharpes measured on single pairs over ~125 days. Applied to a 3,642-day book. Reported 7.29, correct 1.33.
3. **25 tickers returned the price of another company.** `FB`, `EMC`, `S` (Sprint → SentinelOne), `BEAM`, `SE` and 20 more. Retired symbols later re-assigned. Found by chasing a window that returned +72.7% on two pairs. *The first fix was worse than the bug.* Absolute price floor deleted **NVDA**. Its back-adjusted 2011 close is $0.36.
4. **The variance parameters of the Kalman filter were seeing the future.** Caught by the estimator-level probe.

Both classes of probes now pin **both ways**. A probe that passes everything is not a probe.

## Layout

```
formation.py         price panel, 29-window GGR schedule, ticker-reuse filter
selection.py         stage A: Engle-Granger + Benjamini-Hochberg
trade.py             book -> daily returns; costs, delisting, committed capital
hedge_ratio.py       stage C: three estimators
allocate.py          stage B: the convex program, net of turnover
grade_A.py           registered metrics, trial distribution, cost curve
grade_C.py           Model Confidence Set
mechanism_C.py       the absorption table
power_analysis.py    minimum detectable Sharpe, upper bound, minimum backtest length
sensitivity_filter.py  the study run with and without the one non-causal rule
breaks.py  regime.py   detected structural breaks, Chow tests, per-regime attribution
figures.py           the four charts
test_lookahead.py    causality probes, estimator AND path level (+ meta-tests)
test_data_quality.py ticker-reuse filter, pinned both ways, offline and live
universe.py  stats_lib.py  prereg.py     vendored, unmodified
data/                point-in-time S&P 500 membership (vendored, see Attribution)
reports/             selection books, graded results (JSON/CSV), the paper, figures
```

## Running it

Python 3.12. Pinned versions in `requirements.txt`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python formation.py      # downloads the panel once (~4 min), caches it in cache/
python selection.py      # stage A, ~40 min on 16 cores
python selection.py --no-price-filter --out reports/selection_nofilter   # for sensitivity_filter.py
python grade_A.py ; python grade_C.py ; python mechanism_C.py
python power_analysis.py ; python sensitivity_filter.py ; python regime.py
python allocate.py ; python figures.py
```

`reports/` already contains the selection books. So the grading scripts can be run without the 40-minute step. Except for `sensitivity_filter.py`. It needs all 29 windows of the no-filter run. Only W00 to W03 of that run are committed.

Tests:

```bash
pytest -m "not network"   # offline subset, under a minute; this is what CI runs
pytest                    # everything; the first run downloads the panel (~4 min)
```

Tests marked `network` need the real price panel. The offline tests run the ticker-reuse filter on synthetic series shaped like each failure it is there to catch. Against the real membership file. Plus the estimator-level causality probes.

**A fresh download will not reproduce all numbers to the digit.** yfinance is not a frozen source. It stops serving retired symbols over time. On a pull in October 2026, 627 out of 829 names priced instead of 639. `selection.py` would enumerate 2,429,289 tests instead of 2,458,393. (W00 to W14 each lose 3 to 6 names). One leg of a committed book (`TWX`, in W10) no longer prices. If I re-grade the committed books on that pull, Stage A Sharpe is −0.2500 vs published −0.2496. Stage B equal-weight Sharpe moves from −0.250 to −0.267. All pre-registered verdicts stay the same. The numbers in `reports/` are the ones from the original pull.

## Honest limits

Point-in-time membership fixes **selection. Not prices.** 190 out of 829 union members (22.9%) can't be priced. Coverage is **77.1%**. Loss is **time-varying**. More loss in the early windows. So the study is better-powered after ~2018. A clean fix would require CRSP or Norgate.

The result is a **non-detection. Not a disproof.** Sharpe CI is [−0.72, +0.30]. Contains 0. This is a statement about GGR-style cointegration selection, on US large caps 2011-2026. Not about pairs trading in general.

Stage C's winner, rolling OLS, also has its CI touch 0. And it's on a book whose selection stage failed its bar. Model Confidence Set rules *out* static OLS. It doesn't establish anything is *in*.

And its +0.46 is **concentrated. Not persistent.** For its two long regimes (6.8 and 5.9 years) it runs at Sharpe **0.26** and **0.18**. **12% of the sample supplies 69% of the growth.** In 4 bursts around 2018-2020. Break dates were detected. Not chosen. No Chow test is significant. But the detector finds a *halving* only 43% of the time. So that null is weak. Concentration is on the attribution table, not a test.

Uniform graded null, on the other hand. 92.9% of days in one 13.4-year regime at Sharpe −0.31.

This is a long/short strategy. So it's untradable in a cash account. This is research. No position was ever taken on this strategy.

## Attribution

Point-in-time membership of S&P 500 from [fja05680/sp500](https://github.com/fja05680/sp500) (MIT). Vendored at `data/sp500_ticker_start_end.csv`.
