# HMM Regime Detection and Regime-Conditional Allocation (SPY): detailed notes

## What it is
Gaussian hidden Markov models fit to SPY daily log returns (2000-02-01 to 2026-09-25, 6,703 days; VIX downloaded and saved but not used as a model input). The turbulent state's filtered probability drives an equity-exposure rule (1.0 calm, 0 or 0.5 turbulent), tested walk-forward with no look-ahead and compared with buy-and-hold and a 200-day SMA filter. All numbers below come from `python3 hmm_regime.py` (outputs: `results.json`, `results_table.csv`, `refit_log_*.csv`).

## Results
Full-sample fit, 2 states, returns only (LOOK-AHEAD, description only): calm = +0.09%/day mean, 0.70%/day vol (11% ann.), expected duration 79 days; turbulent = -0.10%/day, 1.94%/day vol (31% ann.), 33 days. Transitions: calm stay 0.987, turbulent stay 0.970.
BIC (returns only): k=1 21,587; k=2 18,884; k=3 18,323; k=4 18,315 (k=3 and 4 essentially tied; AIC k=4 lowest at 18,158). BIC always beat 1 state by a large margin, so return volatility clustering is real.
BIC on returns+20d-vol feature is not comparable to returns-only (different data space) and the vol feature is a deterministic function of past returns, so the Gaussian independence assumption is violated. I used it only as an alternative signal.

| Strategy (2005+) | Ann ret % | Vol % | Sharpe | MaxDD % | Exposure % | Turnover/yr | 2008 ret % | 2020 ret % |
|---|---|---|---|---|---|---|---|---|
| Buy and hold | 10.92 | 18.89 | 0.64 | -55.19 | 100 | 0 | -36.80 | 18.33 |
| SMA200 (0/1) | 8.18 | 11.58 | 0.74 | -21.02 | 80 | 6.2 | -3.95 | 9.76 |
| HMM walk-forward k=2, exposure 0 | 8.31 | 10.68 | 0.80 | -19.61 | 75 | 10.7 | -6.98 | 8.65 |
| HMM walk-forward k=2, exposure 0.5 | 9.94 | 13.21 | 0.78 | -35.64 | 87 | 5.4 | -21.72 | 14.85 |
| HMM walk-forward k=3, exposure 0 | 10.20 | 14.24 | 0.75 | -39.74 | 92 | 4.8 | -20.73 | 19.01 |
| HMM walk-forward returns+vol k=2, exposure 0 | 5.93 | 9.05 | 0.68 | -19.21 | 63 | 4.2 | -1.73 | 6.65 |
| HMM k=2 tuned threshold on prior data (starts 2008) | 7.17 | 11.16 | 0.68 | -20.38 | 77 | 10.3 | -9.80 | 5.80 |
| [LOOK-AHEAD] full-sample smoothed k=2, exposure 0 | 16.70 | 9.63 | 1.65 | -9.97 | 75 | 3.5 | +4.90 | 26.29 |

The last row is unachievable (smoothed probabilities use future data and parameters fit on the whole sample); it shows how much look-ahead flatters an HMM, Sharpe 1.65 versus 0.80 honestly. Tuned-threshold row is only exposed from 2008 (needs 3 years of prior signal), so it is not on the same window as the others; from 2008 on, Sharpe is B&H 0.64, SMA200 0.84, HMM k=2 exposure 0 0.82, tuned 0.67.
2020 Feb 19 to Mar 23: buy-and-hold -33.4%, SMA200 -17.1%, HMM k=2 exposure 0 -4.3%, exposure 0.5 -19.6%. 2008 Jun to Dec: B&H -34.5%, SMA200 0.0%, HMM -2.9%.
Label stability across 22 yearly refits (2005-2026, k=2): turbulent-state vol 1.49 to 2.10 %/day, calm 0.66 to 0.82 %/day, turbulent vol/calm vol never below 1.5, turbulent mean negative in 22 of 22 refits, turbulent persistence 0.968 to 0.996. Ordering by variance removed label switching; k=3 was less stable (turbulent vol 1.67 to 3.45, one refit with non-negative turbulent mean).
Statistical significance: 90% block-bootstrap (21-day blocks) interval for Sharpe difference vs buy-and-hold: HMM exposure 0: [-0.16, +0.46]; SMA200: [-0.18, +0.37]; HMM exposure 0.5: [+0.02, +0.26] (barely positive, but it is mostly a lower-leverage effect).

## Tech
Python, hmmlearn (Gaussian HMM, EM), forward algorithm implemented from scratch for filtered probabilities, AIC/BIC model selection, walk-forward validation, look-ahead/survivorship-style bias control, label-switching handling, transaction-cost backtesting, block bootstrap, pandas/numpy/matplotlib, yfinance.

## Limitations
- No demonstrable edge: the HMM lowers volatility and drawdown (max DD -19.6% vs -55.2%) and Sharpe rises 0.64 to 0.80, but the Sharpe gain is statistically indistinguishable from zero (bootstrap interval spans 0) and a plain 200-day SMA does about as well. Return is lower than buy-and-hold (8.3% vs 10.9%). It is mostly de-risking in the two crashes.
- Results depend on two crashes (2008, 2020); a few episodes drive everything.
- Only one threshold (0.5) and two exposure levels were pre-declared; the "tuned" variant did worse, suggesting threshold tuning adds noise.
- Free yfinance adjusted data; costs 2 bps only, no slippage on gaps, no taxes, financing or dividend timing detail.
- Test window starts 2005 after a 5-year initial train (2000 to 2004 including the dot-com bust), refit annually with parameters frozen within each year.
- Gaussian emissions understate fat tails; number of states (2 vs 3 vs 4) is ambiguous by BIC.
