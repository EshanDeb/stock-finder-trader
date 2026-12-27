# Momentum lab results (run 27 Dec 2026, data to 23 Dec 2026)

Reproduce: `python -m stock_analyzer.research.momentum_lab <eod2_data dir>`
(data: https://github.com/BennyThadikaran/eod2_data). Rs 10L start, signals at close, fills next open.

## Verdict
No change is adopted. Live rules stay frozen for the forward test.

- **Today's stock list flatters results.** Compounding slots, 2016-26: 30.3% CAGR on today's
  Total Market list vs 21.1% on a point-in-time liquid universe.
- **The edge after tax is thin.** Live rules 12.6% CAGR after tax vs Nifty 50 price index 11.2%
  (which also omits about 1%+ of dividends and has had no tax deducted).
- **One year carries a lot.** 2017 alone was about +145%.
- **Compounding slots is a risk choice, not a free gain:** 21.1% vs 14.1% CAGR, but -57% vs -40%
  drawdown, with a similar Sharpe.
- **Nifty SMA200 buy gate:** the one idea that cut drawdown consistently (-46% vs -57%). It costs
  return in some periods (from 2022: 12.0% vs 15.3% CAGR with fixed slots). Watch, do not adopt.
- **ATR > 6% filter:** rejected. Neighbouring cut-offs (7%, 8%) show no improvement.
- **Vol-adjusted (NSE-style) ranking:** rejected. Best in 2016-21, much worse in 2022-26.
- **Slope x R2 ranking, tighter trail, inverse-ATR sizing:** worse or no better.

Changing only the day of the month for the rank check moves CAGR 18.7% to 21.6% and Sharpe
0.83 to 0.93. Treat smaller differences as noise.

## Limits
Delisted stocks are mostly absent (results still optimistic). No dividends; rights and demergers
are unadjusted. Over 15 variants were tried on the same history, so the best one is partly luck.

## Full table
```
                      2016-21 cagr  2016-21 max_dd  2016-21 sharpe  2022-26 cagr  2022-26 max_dd  2022-26 sharpe  full cagr  full max_dd  full sharpe  full calmar  full trades_per_yr
variant                                                                                                                                                                               
live rules                    21.5           -40.1            1.11          15.3           -33.3            0.76       14.1        -40.1         0.93         0.35                  99
compound slots                24.6           -56.7            1.07          17.3           -38.2            0.75       21.1        -56.7         0.91         0.37                  96
c: rank nse vol-adj           30.9           -44.1            1.31          11.5           -47.4            0.56       21.5        -47.5         0.94         0.45                  86
c: rank slope x r2            16.3           -50.2            0.76          13.5           -40.5            0.62       15.8        -50.2         0.72         0.31                 116
c: monthly sma exit           25.4           -57.0            1.08          16.2           -43.1            0.71       21.0        -57.0         0.90         0.37                  89
c: exit rank 30               28.2           -53.2            1.19          11.9           -45.2            0.56       20.3        -53.2         0.88         0.38                 116
c: exit rank 80               24.0           -51.7            1.08          16.2           -40.8            0.72       20.9        -51.7         0.92         0.40                  68
c: 15 slots                   26.5           -54.5            1.11          18.7           -39.3            0.80       21.8        -54.5         0.93         0.40                  65
c: 30 slots                   23.2           -49.7            1.08          16.2           -39.1            0.73       20.3        -49.7         0.92         0.41                 171
c: trail 6 ATR                23.0           -59.2            1.03          12.8           -42.1            0.61       18.5        -59.2         0.83         0.31                 110
c: no ATR stops               28.8           -55.1            1.18          15.7           -42.8            0.69       22.1        -55.1         0.92         0.40                  76
c: inverse-ATR size           23.3           -51.9            1.14          12.8           -40.6            0.63       18.5        -51.9         0.89         0.36                 103
c: skip ATR > 6%              28.4           -52.2            1.22          18.8           -36.8            0.80       23.7        -52.2         1.01         0.45                 100
c: nifty regime gate          27.7           -46.2            1.28          15.0           -32.6            0.75       21.8        -46.2         1.03         0.47                  71
c: breadth throttle           25.2           -46.7            1.17          13.6           -38.0            0.65       19.1        -46.7         0.90         0.41                 101
rank-check day noise, cagr: 18.7 to 21.6
rank-check day noise, max_dd: -56.7 to -53.1
rank-check day noise, sharpe: 0.83 to 0.93
after tax, live rules: {'cagr': 12.6, 'max_dd': -45.0, 'sharpe': 0.81, 'calmar': 0.28, 'trades_per_yr': 99}
after tax, compound slots: {'cagr': 17.8, 'max_dd': -57.5, 'sharpe': 0.8, 'calmar': 0.31, 'trades_per_yr': 95}
after tax, c: rank nse vol-adj: {'cagr': 18.8, 'max_dd': -48.2, 'sharpe': 0.85, 'calmar': 0.39, 'trades_per_yr': 85}
after tax, c: rank slope x r2: {'cagr': 11.9, 'max_dd': -51.9, 'sharpe': 0.58, 'calmar': 0.23, 'trades_per_yr': 116}
Nifty 50 (price only): {'cagr': 11.2, 'max_dd': -38.4, 'sharpe': 0.75, 'calmar': 0.29, 'trades_per_yr': 0}
2x costs (0.5%/side): {'cagr': 18.5, 'max_dd': -58.5, 'sharpe': 0.82, 'calmar': 0.32, 'trades_per_yr': 96}
```
