# Time-Series Sales Forecasting — Cascade Outdoors

## The question I was trying to answer

Cascade Outdoors is a fictional outdoor-gear retailer, and I wanted to answer
a question every retailer asks: how much will we sell in the next six months?
I built this to show I can take a monthly sales series, test whether it is
forecastable, pick a model honestly, and produce a forecast with a real
measure of uncertainty — not just a point estimate.

Cascade Outdoors is a fictional company and the data is synthetic. I
generated the series myself so the whole pipeline is reproducible from
scratch.

## The data

Monthly sales, January 2023 to December 2025 — 36 months. Sales run from
$79,713.46 to $220,466.51, with a mean of $148,340.80 a month. The series has
three things going on at once: a steady upward trend (the business is
growing), a strong annual seasonal pattern (summer peak, winter low), and
ordinary month-to-month noise. You can see all three in the decomposition
chart in `outputs/decomposition.png`.

## What I did

1. **Looked at the data first.** I plotted the series and ran an additive
   seasonal decomposition (period 12) to separate trend, seasonality, and
   residuals.
2. **Checked stationarity.** The Augmented Dickey-Fuller test on the raw
   series gave a p-value of 0.9744 — clearly non-stationary, which is what
   you expect with a trend and seasonality. After first differencing and
   seasonal differencing, the ADF p-value was 0.0000, so the differenced
   series is stationary.
3. **Picked the model by AIC.** I grid-searched 64 candidate SARIMA orders
   on the first 30 months only, so the last 6 months stayed untouched for
   testing. The winner was SARIMA(1, 1, 0)x(0, 1, 0, 12) with AIC 368.7.
   I kept the grid small on purpose: with only 30 training months, bigger
   AR and MA orders overfit and can collapse to degenerate fits, so I
   limited the search to 0/1 terms and let AIC choose among those.
4. **Tested it on a holdout before trusting it.** I trained on the first 30
   months (Jan 2023–Jun 2025) and forecast the last 6 (Jul–Dec 2025),
   then compared against a seasonal-naive baseline — simply repeating the
   same month from last year.
5. **Refit on all 36 months and forecast Jan–Jun 2026** with 95%
   confidence intervals.
6. **Checked the residuals.** I ran a Ljung-Box test to see whether the
   residuals still had structure left in them.

## What I found

### The holdout test

| | SARIMA | Seasonal naive |
|---|---|---|
| MAPE | 4.70% | 12.00% |
| RMSE | $9,745.45 | $22,770.11 |

The model cut the forecast error by more than half compared with just
repeating last year. A MAPE of 4.70% on six unseen months is a good result
for monthly retail sales, and it is the number I trust most here because it
comes from data the model never saw during fitting.

### The 2026 forecast

| Month | Forecast | 95% confidence interval |
|---|---|---|
| 2026-01 | $146,536.99 | $126,538.86 – $166,535.11 |
| 2026-02 | $153,820.59 | $128,868.57 – $178,772.61 |
| 2026-03 | $178,348.92 | $148,593.43 – $208,104.40 |
| 2026-04 | $192,776.74 | $159,047.22 – $226,506.27 |
| 2026-05 | $210,839.12 | $173,521.35 – $248,156.89 |
| 2026-06 | $226,687.87 | $186,106.12 – $267,269.63 |
| **6-month total** | **$1,109,010.23** | **$922,675.55 – $1,295,344.91** |

The forecast keeps rising into the summer, which is what the seasonal
pattern says should happen — June is the strongest month of the first half.
The total for the half is $1,109,010.23, with a 95% interval of $922,675.55
to $1,295,344.91. (The interval for the total is the sum of the monthly
bounds, so it is a rough approximation, not a formally computed interval
for the sum.) The intervals widen as the horizon grows, which is honest:
the further out you forecast, the less certain you should be.

### Residual check

After dropping the 13-month burn-in the model needs before the differenced
series is defined, the residuals (n = 23) have a mean near zero and a
standard deviation of $10,567.55. The Ljung-Box test at lag 12 gave a
p-value of 0.3867, so I cannot reject the idea that the residuals are white
noise — the model has captured the trend and seasonality, and what is left
looks like ordinary noise. The ACF plot in `outputs/diagnostics.png` shows
the same story.

## Limitations

I want to be straight about what this does not prove:

- **Only 36 months of history.** That is three seasonal cycles, so the
  seasonal pattern is estimated from just three observations per month.
  With more years the seasonal estimates would be steadier.
- **No outside drivers.** The model only uses past sales. It does not know
  about promotions, prices, new products, or the weather, all of which move
  real retail sales. If any of those change, the forecast will be off.
- **The trend is assumed to continue.** The forecast extends the recent
  growth rate forward. If growth slows or the market turns, the forecast
  will overshoot.
- **The data is synthetic.** This project shows the method end to end, not
  a result about a real business. The numbers are only as meaningful as the
  data that went in.
- **One model.** I compared 64 SARIMA orders by AIC, but I did not try
  other families (Holt-Winters, Prophet, machine-learning approaches).
  SARIMA won on this data; it might not on another series.

## How to run it

```bash
pip install -r requirements.txt
python src/generate_data.py   # creates data/monthly_sales.csv (seed 42)
python src/analyze.py         # runs the analysis, writes outputs/
python src/checks.py          # verifies everything; all checks must pass
```

`src/checks.py` verifies four things: regenerating the data with seed 42
produces a byte-identical file; the holdout MAPE is below 10% and beats the
seasonal-naive baseline (recomputed by refitting, so a stale results file
cannot pass); the 2026 forecast has exactly 6 periods with confidence
intervals; and every number quoted in this README matches `outputs/results.json`
exactly.

## Files

- `src/generate_data.py` — builds the synthetic series (seed 42).
- `src/analyze.py` — decomposition, ADF test, AIC order selection,
  holdout evaluation, 2026 forecast, residual diagnostics, charts.
- `src/checks.py` — the verification script.
- `data/monthly_sales.csv` — the generated series (36 months).
- `outputs/results.json` — every computed number.
- `outputs/history.png` — the raw series.
- `outputs/decomposition.png` — trend / seasonal / residual.
- `outputs/holdout.png` — Jul–Dec 2025 actual vs SARIMA vs seasonal naive.
- `outputs/forecast.png` — history plus the 2026 H1 forecast and 95% band.
- `outputs/diagnostics.png` — residuals and their ACF.
