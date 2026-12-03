# A/B Test Analysis: Redesigned Product Page — Willow & Oak Home Goods

Willow & Oak Home Goods is a fictional store and the data is synthetic — I
generated it to practice the full A/B testing workflow end to end, from
sizing the test to the ship/no-ship call. The methods are the standard
ones (two-proportion z-test, Welch's t-test, chi-square), and every number
in this README comes from the generated dataset.

## What I did

I ran an A/B test for Willow & Oak Home Goods, a small online home-goods
store, to find out whether a redesigned product page actually lifts
purchases. Half the visitors saw the old page (control) and half saw the
new page (treatment). The test ran for 14 days, from January 5 to January
18, 2026, with 20,147 visitors on the old page and 19,853 on the new page.

## How I set it up

Before looking at any results I sized the test: with a 10% baseline
conversion rate and a 1.5 percentage-point effect I wanted to detect, 80%
power at a 5% significance level needs 6,693 visitors per group. The test
collected far more than that, so it was well powered (about 99.8% power at
the actual sample size).

I checked the test was clean before trusting the result:

- **Sample ratio mismatch:** the split was 20,147 vs 19,853, chi-square
  p = 0.142, so no mismatch — the randomization worked as intended.
- **Balance:** mobile share was 62.1% on control vs 61.6% on treatment
  (p = 0.333), and days since first visit averaged 88.73 vs 89.04 days
  (p = 0.713). The two groups looked the same before the test started, so
  the difference I measured afterwards can be read as the effect of the
  page, not of who landed in each group.

## What I found

- **Purchase conversion (primary):** 9.94% on the old page vs 11.65% on
  the new page — a lift of 1.70 percentage points, 95% CI 1.10 to 2.31 percentage points,
  p < 0.001, or about 17.1% more purchases per visitor.
- **Revenue per visitor (secondary):** $6.89 on the old page vs $8.12 on
  the new page, a difference of $1.23 per visitor (95% CI $0.75 to
  $1.71), p < 0.001. The revenue result points the same way as the
  conversion result, which is what I wanted to see before recommending a
  change.

## My conclusion

Ship it. The new page converts better by a margin the test can actually
support, and it makes more money per visitor too. I would still roll it
out gradually and keep watching conversion for a few weeks in case part
of the lift is a novelty effect, and I did not break the result down by
device or customer group, so I can't say the lift holds everywhere yet.

## How to run it

```bash
pip install -r requirements.txt
python src/generate_data.py
python src/analyze.py
python src/checks.py
```

- `src/generate_data.py` builds the dataset (seed 42, so it regenerates
  identically) and saves it to `data/ab_test_data.csv`.
- `src/analyze.py` runs the power calculation, the SRM and balance checks,
  the two-proportion z-test, the revenue t-test, and saves the numbers to
  `outputs/results.json` plus three charts in `outputs/`.
- `src/checks.py` verifies the whole thing: byte-identical regeneration,
  no sample ratio mismatch, the effect recovered, the sample size met, and
  every number in this README matching the computed outputs.

## Files

- `data/ab_test_data.csv` — 40,000 visitors: user_id, timestamp, variant,
  device, days_since_first_visit, converted, revenue.
- `outputs/results.json` — every computed number.
- `outputs/results.md` — short summary with the conclusion.
- `outputs/conversion_ci.png` — conversion by variant with 95% CI bars.
- `outputs/cumulative_conversion.png` — cumulative conversion over the
  14-day test.
- `outputs/revenue_distribution.png` — revenue-per-visitor distribution.
