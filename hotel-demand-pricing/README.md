# Hotel Demand Forecasting & Pricing Analysis

## The question I was trying to answer

I wanted to work on a real hospitality revenue management problem: given
two hotels' booking history, how much demand is coming in the next six
months, and how does demand respond to price? Those are the two
questions a revenue manager asks every week — how many room-nights will
we sell, and what happens if we raise the rate? I built this project to
answer both from the same data, and to be honest about where the data
can answer them and where it cannot.

The data is the public **Kaggle Hotel Booking Demand** dataset
(Antonio, Almeida & Nunes 2019) — real bookings from two hotels in
Portugal, not synthetic data. It covers 119,390 bookings: 79,330 at the
City Hotel and 40,060 at the Resort Hotel, with arrivals from July 2015
to August 2017. Final outcomes are 75,166 checked out, 43,017 canceled,
and 1,207 no-shows. The average daily rate (ADR) across all bookings is
€101.83, and ADR is in euros — the hotels are in Portugal. The full
column list and my cleaning decisions are in
`data/data_dictionary.md`.

## What I did

**Demand.** I aggregated to monthly realized room-nights — the nights
actually stayed by guests who checked out — for each hotel and for both
together. That gives 26 months (Jul 2015 – Aug 2017), 255,040
room-nights in total. Then, for each of the three series:

1. Plotted the series and ran an additive seasonal decomposition
   (period 12) to separate trend, seasonality, and residuals.
2. Checked stationarity with an Augmented Dickey-Fuller test, on the
   raw series and after differencing.
3. Picked a SARIMA order by AIC over a 64-order grid (0/1 terms only),
   fitted on the first 20 months so the last 6 stayed untouched.
4. Tested the pick on the holdout — the last 6 months, Mar–Aug 2017 —
   against a seasonal-naive baseline that simply repeats the same
   month from last year.
5. Made the headline forecast from the seasonal naive — the holdout
   winner — repeating the same month from last year and scaling it by
   the recent year-over-year growth factor, with a 95% interval built
   from the naive baseline's holdout errors. SARIMA is kept only as
   the comparison model. Residuals are checked with a Ljung-Box test
   at lag 4.

**Price.** I built a month x hotel panel (52 rows) and ran a log-log
OLS regression of room-nights on mean ADR, with hotel and
calendar-month fixed effects and mean lead time as a control. The
coefficient on log ADR is the elasticity: the percentage change in
demand associated with a 1% change in price. I ran a second,
more parsimonious specification (season dummies + trend) as a
sensitivity check. For the elasticity sample I keep only bookings
with 0 < ADR <= 500 — that drops 1,963 bookings (ADR of 0 or below
is mostly complimentary stays, not a market price, and ADR above 500
is a handful of extreme outliers up to 5,400).

**Cancellations and revenue.** I cut cancellation rates by ADR band,
overall and for No-Deposit bookings only, valued realized vs
canceled room-nights at their quoted ADR, and ran a logistic
regression of cancellation on ADR controlling for lead time, hotel,
arrival month, market segment and deposit type.

## What I found

### The holdout test — the seasonal naive wins, and that is the finding

| | SARIMA MAPE | Seasonal-naive MAPE | SARIMA RMSE | Seasonal-naive RMSE |
|---|---|---|---|---|
| Overall | 15.33% | 4.97% | 2,289.38 | 669.87 |
| City Hotel | 15.72% | 6.38% | 1,219.14 | 435.87 |
| Resort Hotel | 8.98% | 4.79% | 590.38 | 336.73 |

I am reporting this plainly because it is the honest result: on this
data, the SARIMA model I picked by AIC loses to just repeating last
year, on all three series. The reason is the size of the training
window. With 20 training months, after first and seasonal
differencing there are only about 7 effective observations left to
estimate the seasonal dynamics from, so AIC cannot tell a good
seasonal order from a bad one. The order it picked for the overall
series, SARIMA(0, 1, 0)x(1, 1, 0, 12) with AIC 118.6, has a seasonal
AR term that extrapolates the 2016-to-2017 jump and overshoots July
and August 2017 badly (it forecast 14,450 and 16,920 room-nights
against actuals of 12,469 and 12,135). And the seasonal pattern here
is extremely stable year over year — August looks like August — which
is exactly the situation where "repeat last year" is hard to beat.

That is a useful answer in itself: for these hotels, the forecast to
run the business on is the seasonal naive, adjusted for trend, until
there is enough history for a SARIMA to earn its keep. A model that
loses to a one-line baseline on unseen data should not be the one you
ship, no matter how good its in-sample AIC looks.

The stationarity and residual checks: the ADF test on the raw overall
series gave a p-value of 0.1963 (non-stationary, as expected with
trend and seasonality); after first and seasonal differencing it was
0.0399. The Ljung-Box test at lag 4 gave a p-value of 0.9328 for the
overall series (0.9038 for City Hotel, 0.6832 for Resort Hotel), so
there is no sign of leftover autocorrelation — though with 13
residuals the test has little power, so that is a weak statement, not
a clean bill of health.

### The 6-month forecast — the seasonal naive, adjusted for trend

The headline forecast is the seasonal naive: for each month from
Sep 2017 to Feb 2018, I repeat the same month from the year before
(Sep 2016 – Feb 2017), then scale it by the recent year-over-year
growth factor. That factor is the trend factor 1.041 (+4.1%): total
room-nights in Mar–Aug 2017 divided by the same six months in 2016.
I use that window because it is fully covered — Jul–Aug 2015 look
partial — and it is the same window the holdout validated the
baseline on. The 95% interval is each month's forecast +/- 1.96
times the naive baseline's holdout RMSE (669.87 room-nights); the
6-month total interval assumes the monthly errors are roughly
independent, which is an approximation.

| Month | Raw naive (repeat last year) | Forecast (naive x trend) | 95% interval |
|---|---|---|---|
| 2017-09 | 11,913 | 12,396 | 11,083 – 13,709 |
| 2017-10 | 11,796 | 12,275 | 10,962 – 13,588 |
| 2017-11 | 8,857 | 9,216 | 7,903 – 10,529 |
| 2017-12 | 7,614 | 7,923 | 6,610 – 9,236 |
| 2018-01 | 7,097 | 7,385 | 6,072 – 8,698 |
| 2018-02 | 8,737 | 9,092 | 7,779 – 10,405 |
| **6-month total** | **56,014** | **58,287** | **55,071 – 61,503** |

The forecast follows the normal seasonal shape — high in September
and October, down through the winter, turning up again in February.
The City Hotel and Resort Hotel forecasts (32,994 and 25,315
room-nights) come from separate fits with their own trend factors,
so they do not add up exactly to the overall total (58,309 vs
58,287), which is expected: each series gets its own model.

For comparison, the SARIMA refit forecast 56,746 room-nights for the
same six months — close to the naive total, but I do not use it as
the forecast, because it lost the holdout. Showing the model that
lost as the headline number would contradict the recommendation in
the section above.

### Price elasticity — the coefficient is positive, and that is the point

| Specification | Elasticity | 95% CI | p-value | R-squared |
|---|---|---|---|---|
| A — hotel + calendar-month fixed effects + lead time | 0.76 | 0.14 to 1.38 | 0.016 | 0.656 |
| B — hotel + season dummies + trend | 0.59 | 0.17 to 1.02 | — | — |

Read the main estimate literally: a 1% increase in ADR is
associated with a 0.76% **increase** in room-nights. That is the
opposite of a demand curve, and it is exactly what you should expect
from observational hotel data. Hotels do revenue management: they
raise prices when they expect high demand and cut them when they
expect low demand. So in the data, price and demand move together,
and the regression picks up the hotels' pricing rule, not the guests'
response to price. The second specification gives a similar answer
(0.59, 95% CI 0.17 to 1.02), so the sign is not a quirk of one set of
controls.

So this is **not** a causal elasticity, and I do not present it as
one. The true demand response to price is negative — guests buy fewer
nights when the rate goes up — but you cannot identify it from this
variation alone, because price is set in response to demand. What
would identify it is a price experiment (showing different rates to
similar guests and comparing bookings) or an instrument that moves
price without moving demand (a cost shock, a competitor's pricing
change). The residualized scatter in `outputs/adr_vs_demand.png`
shows the same thing visually: after hotel, month and lead-time
controls, higher residual ADR still goes with higher residual demand.

### Cancellations are the cleaner price signal

| ADR band (€/night) | Bookings | Cancellation rate | No-Deposit cancellation rate | Mean lead time (days) | Realized revenue | Revenue at risk |
|---|---|---|---|---|---|---|
| under 60 | 16,029 | 25.8% | 19.6% | 84.0 | €1,929,239.68 | €737,316.32 |
| 60–90 | 38,078 | 40.9% | 26.6% | 125.3 | €5,798,208.21 | €3,562,824.29 |
| 90–120 | 30,112 | 38.5% | 29.4% | 112.5 | €6,390,966.10 | €3,977,531.85 |
| 120–160 | 20,377 | 38.6% | 33.7% | 89.3 | €5,879,738.65 | €3,795,833.81 |
| 160–500 | 12,831 | 37.9% | 35.5% | 79.1 | €5,997,153.57 | €4,198,849.84 |

The overall cancellation rate is 37.04%. Before reading the bands,
look at deposit type — it dominates everything else:

| Deposit type | Bookings | Cancellation rate |
|---|---|---|
| No Deposit | 104,641 | 28.4% |
| Non Refund | 14,587 | 99.4% |
| Refundable | 162 | 22.2% |

Non Refund bookings cancel 99.4% of the time — essentially always.
That is the opposite of what a non-refundable rate is supposed to
do, and it is a known quirk of this dataset: these are most likely
group or agency block bookings that were never real stays, recorded
as bookings and then canceled as a block. I treat it as a data
anomaly to raise with the data owner before using the data for
decisions, not as a fact about guest behavior. It also distorts the
band table: 19.6% of the 60–90 band is Non Refund, which is part of
why that band's overall cancellation rate (40.9%) looks high. That
is why the price–cancellation analysis below uses No-Deposit
bookings only: among bookings with no deposit — guests with nothing
to lose by walking away — the cancellation rate rises steadily with
price, from 19.6% under €60 to 35.5% at €160–500. Higher prices mean
less commitment. That is the actionable pricing insight here:
forecast cancellations by rate band and set overbooking buffers or
stricter cancellation windows for high-ADR, no-deposit bookings.
The 60–90 band (the largest band, 38,078 bookings, with the longest
mean lead time at 125.3 days) is where the cancellation exposure
concentrates.

#### The regression behind the bands

The band pattern could still be confounded — lead time, hotel,
season and deposit type also vary across price bands — so I ran a
logistic regression of cancellation (1/0) on ADR, controlling for
lead time, hotel (City vs Resort), arrival month, market segment
and deposit type, on 117,425 bookings (the 0 < ADR <= 500 sample,
minus the 2 bookings with market segment "Undefined", too few to
estimate a segment effect). Deposit type has to be in the model:
Non Refund bookings cancel at 99.4% and are concentrated in the
60–90 band, so leaving it out loads their cancellations onto ADR
and overstates the price effect.

| | Odds ratio | 95% CI | p-value |
|---|---|---|---|
| ADR (per €10) | 1.028 | 1.025 to 1.032 | < 0.001 |
| Non Refund (vs No Deposit) | 420 | 342 to 516 | < 0.001 |

Read plainly: each €10 increase in ADR is associated with 2.8%
higher odds of cancellation, holding lead time, hotel, arrival
month, market segment and deposit type fixed. McFadden pseudo
R-squared is 0.251, so price is one piece of the cancellation
story, not the whole story — lead time matters too (each extra day
of lead time raises the odds by about 0.4%), and City Hotel
bookings cancel at higher odds than Resort Hotel bookings. The Non
Refund odds ratio of 420 is the deposit-type anomaly in regression
form: a Non Refund booking has about 420 times the odds of
canceling as an otherwise identical No Deposit booking. The
regression strengthens the band finding rather than replacing it:
the price–cancellation link survives the controls.

### Revenue at risk

Total realized revenue over the 26 months is €25,996,260.41. The
canceled bookings were worth €16,277,756.11 at their quoted ADR.
That is revenue **at risk**, not lost revenue — some of those rooms
were almost certainly rebooked — but it is the scale of the
cancellation problem: for every €100 the hotels actually took in,
about €63 of quoted bookings canceled. Cutting the cancellation rate
by even a few points, especially in the high-ADR bands, is worth more
than a small rate increase.

### Seasonality

Demand and price move together through the year: January averages
5,666 room-nights at about €69, August averages 11,263 room-nights
at about €138. The seasonal pattern is the single biggest driver of
both series, which is why the seasonal-naive forecast is so strong
and why any elasticity estimate has to control for calendar month —
otherwise you are just measuring summer.

## Limitations — what I would do next

- **26 months is short.** It is enough to show the seasonal pattern
  and to test a model honestly, but not enough for SARIMA to beat a
  naive baseline or for tight elasticity intervals. With more years,
  I would re-run the order selection and expect the gap to close.
- **Non Refund bookings cancel 99.4% of the time.** A known quirk
  of this dataset, most likely group or agency block bookings. I
  treat it as a data anomaly to raise with the data owner, control
  for deposit type in the cancellation regression, and analyze
  No-Deposit bookings separately for the price–cancellation
  relationship. Any recommendation involving non-refundable rates
  would need that anomaly resolved first.
- **The elasticity is not causal.** See above — it measures the
  pricing rule. The next step is a price experiment or an
  instrumental-variable design, not a bigger regression.
- **The first two months look partial.** City Hotel realized only
  1,017 room-nights in Jul 2015, well below later summers; the
  recording window starts that month, so early coverage is probably
  incomplete. I kept those months in the model and they show up as
  outliers in the residual plot. The holdout is unaffected.
- **No occupancy denominator.** The data has no room inventory, so I
  forecast room-nights sold, not occupancy rate. With inventory I
  would model occupancy and RevPAR directly.
- **Segment-level elasticity.** The next cut is by market segment and
  hotel: groups and corporate bookings almost certainly respond to
  price differently from online travel-agent leisure bookings.

## How to reproduce

```bash
pip install -r requirements.txt
python src/prepare_data.py   # builds data/monthly_demand.csv, monthly_panel.csv, adr_bands.csv
python src/analyze.py        # forecasting + elasticity + cancellation logit + charts + outputs/results.json
python src/checks.py         # verifies every number; all checks must pass
```

`src/checks.py` recomputes the holdout MAPE by refitting the recorded
SARIMA orders, verifies the headline forecast is the seasonal naive
(each month equals the same month last year times the recorded trend
factor, intervals from the naive holdout RMSE), rebuilds both
elasticity regressions from the panel, refits the cancellation
logistic regression from the raw CSV, recomputes the ADR-band
cancellation rates and revenues from the raw CSV, checks the
booking-status identity, and confirms every number in this README
matches `outputs/results.json` exactly.

## Files

- `data/hotel_bookings.csv` — the Kaggle dataset (119,390 rows)
- `data/data_dictionary.md` — every column, and the cleaning decisions
- `data/monthly_demand.csv` — monthly room-nights, ADR, revenue
- `data/monthly_panel.csv` — the 52-row month x hotel elasticity panel
- `data/adr_bands.csv` — cancellation and revenue by ADR band
- `src/prepare_data.py` — loading, cleaning, aggregation
- `src/analyze.py` — forecasting, elasticity, cancellation logit, charts, results.json
- `src/checks.py` — full verification (see `outputs/checks_output.txt`)
- `outputs/` — results.json and charts: history, decomposition,
  holdout, forecast, diagnostics, adr_vs_demand, cancellation_by_adr_band,
  revenue_by_adr_band, seasonality

## Source

Antonio, N., Almeida, A., & Nunes, L. (2019). Hotel Booking Demand
Datasets. *Data in Brief*, 22, 376–378. Dataset on Kaggle as "Hotel
Booking Demand" (119,390 bookings, two hotels in Portugal, 2015–2017).
