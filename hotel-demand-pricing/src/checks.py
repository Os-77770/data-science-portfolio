#!/usr/bin/env python3
"""Verification for the hotel demand forecasting & pricing analysis project.

Checks (each prints PASS/FAIL; exits non-zero if any fails):
  (a) Data integrity: the raw CSV has 119,390 rows and the 32 expected
      columns; the booking-status identity holds (Check-Out + Canceled +
      No-Show = total; is_canceled = Canceled + No-Show); the monthly
      demand table recomputed from the raw CSV matches
      data/monthly_demand.csv; the elasticity sample drops exactly the
      bookings with ADR <= 0 or ADR > 500.
  (b) Forecasting: refitting each recorded SARIMA order on its 20-month
      training window reproduces the holdout MAPE/RMSE in results.json;
      the seasonal-naive baseline recomputed from the series matches too.
      Note: the check verifies the numbers are correct — it does NOT
      assert SARIMA beats the naive baseline, because on this data it
      does not (the holdout result is that the naive baseline wins).
  (c) Headline forecast: the 6-month forecast in results.json is the
      seasonal naive — each month equals the same month last year times
      the recorded trend factor, the trend factor equals Mar–Aug 2017
      over Mar–Aug 2016, and the 95% intervals equal the value +/-1.96
      times the naive baseline's holdout RMSE (totals use sqrt(6)).
      Totals equal the sums of the months.
  (d) Elasticity: rebuilding both OLS specifications from
      data/monthly_panel.csv reproduces the elasticity, standard error
      and 95% confidence interval in results.json.
  (e) ADR bands and revenue: cancellation rates by ADR band and total
      realized / at-risk revenue recomputed from the raw CSV match
      results.json.
  (f) Every headline number quoted in the README matches the computed
      outputs in results.json exactly (same formatting, same value).
  (g) Cancellation logit: refitting the logistic regression from the
      raw CSV — with deposit-type dummies, No Deposit as reference —
      reproduces the ADR odds ratio, its 95% confidence interval, the
      p-value, the pseudo R-squared and the Non Refund dummy odds
      ratio in results.json.
  (h) Deposit types: cancellation rates and counts by deposit type,
      and the Non Refund share of the 60-90 ADR band, recomputed from
      the raw CSV, match results.json.
  (i) No retracted claim survives: the README and TALKING_POINTS.md
      contain no version of the false "Non Refund bookings almost
      never cancel" / "a deposit protects the booking" claim.

Run from the project root:  python src/checks.py
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")

RESULTS_PATH = os.path.join(ROOT, "outputs", "results.json")
RAW_PATH = os.path.join(ROOT, "data", "hotel_bookings.csv")
MONTHLY_PATH = os.path.join(ROOT, "data", "monthly_demand.csv")
PANEL_PATH = os.path.join(ROOT, "data", "monthly_panel.csv")
BANDS_PATH = os.path.join(ROOT, "data", "adr_bands.csv")
README_PATH = os.path.join(ROOT, "README.md")

EXPECTED_COLUMNS = [
    "hotel", "is_canceled", "lead_time", "arrival_date_year",
    "arrival_date_month", "arrival_date_week_number",
    "arrival_date_day_of_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies", "meal",
    "country", "market_segment", "distribution_channel",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "reserved_room_type",
    "assigned_room_type", "booking_changes", "deposit_type", "agent",
    "company", "days_in_waiting_list", "customer_type", "adr",
    "required_car_parking_spaces", "total_of_special_requests",
    "reservation_status", "reservation_status_date",
]
SERIES = ["Overall", "City Hotel", "Resort Hotel"]
TRAIN_MONTHS = 20

failures = []


def check(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def mape(actual, forecast):
    return float(np.mean(np.abs(actual - forecast) / np.abs(actual)) * 100)


def rmse(actual, forecast):
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def fmt_eur(x):
    return f"\u20ac{x:,.2f}"


def fmt_pct(x):
    return f"{x:.2f}%"


def main():
    with open(RESULTS_PATH) as f:
        results = json.load(f)
    with open(README_PATH) as f:
        readme = f.read()
    raw = pd.read_csv(RAW_PATH)
    monthly = pd.read_csv(MONTHLY_PATH, parse_dates=["month"])
    panel = pd.read_csv(PANEL_PATH, parse_dates=["month"])
    bands = pd.read_csv(BANDS_PATH)

    # ------------------------------------------------------------------
    # (a) Data integrity.
    # ------------------------------------------------------------------
    check("(a) raw CSV has 119,390 rows",
          len(raw) == 119390, f"{len(raw)} rows")
    check("(a) raw CSV has the 32 expected columns",
          list(raw.columns) == EXPECTED_COLUMNS,
          f"{len(raw.columns)} columns")
    status = raw["reservation_status"].value_counts().to_dict()
    identity = (status["Check-Out"] + status["Canceled"]
                + status["No-Show"] == len(raw))
    check("(a) Check-Out + Canceled + No-Show = total bookings",
          identity,
          f"{status['Check-Out']} + {status['Canceled']} + "
          f"{status['No-Show']} = {len(raw)}")
    check("(a) is_canceled = Canceled + No-Show",
          int(raw["is_canceled"].sum()) == status["Canceled"]
          + status["No-Show"],
          f"is_canceled sum {int(raw['is_canceled'].sum())}")
    check("(a) hotels are City 79,330 and Resort 40,060",
          raw["hotel"].value_counts().to_dict() == {
              "City Hotel": 79330, "Resort Hotel": 40060},
          f"{raw['hotel'].value_counts().to_dict()}")

    # Monthly demand recomputed from the raw CSV.
    raw["arrival_date"] = pd.to_datetime(
        dict(year=raw["arrival_date_year"],
             month=pd.to_datetime(raw["arrival_date_month"],
                                  format="%B").dt.month,
             day=raw["arrival_date_day_of_month"]))
    raw["room_nights"] = (raw["stays_in_weekend_nights"]
                          + raw["stays_in_week_nights"])
    raw["revenue"] = raw["adr"] * raw["room_nights"]
    raw["month"] = raw["arrival_date"].dt.to_period("M").dt.to_timestamp()
    recomputed = (raw[raw["reservation_status"] == "Check-Out"]
                  .groupby(["month", "hotel"])["room_nights"].sum())
    mismatch = 0
    for _, row in monthly.iterrows():
        if row["hotel"] == "Overall":
            continue
        key = (row["month"], row["hotel"])
        if abs(recomputed.loc[key] - row["room_nights"]) > 0.01:
            mismatch += 1
    check("(a) monthly room-nights recompute from the raw CSV",
          mismatch == 0, f"{mismatch} mismatched month-hotel cells")
    overall_recomputed = (raw[raw["reservation_status"] == "Check-Out"]
                          .groupby("month")["room_nights"].sum())
    mismatch_o = 0
    for _, row in monthly[monthly["hotel"] == "Overall"].iterrows():
        if abs(overall_recomputed.loc[row["month"]]
               - row["room_nights"]) > 0.01:
            mismatch_o += 1
    check("(a) overall monthly room-nights recompute from the raw CSV",
          mismatch_o == 0, f"{mismatch_o} mismatched months")

    dropped = int(((raw["adr"] <= 0) | (raw["adr"] > 500)).sum())
    check("(a) elasticity sample drops exactly the ADR<=0 or ADR>500 rows",
          dropped == 1963 and len(panel) == 52,
          f"dropped {dropped} rows; panel has {len(panel)} rows")

    # ------------------------------------------------------------------
    # (b) Forecasting: refit recorded orders on the training window.
    # ------------------------------------------------------------------
    for name in SERIES:
        res = results["forecasting"][name]
        y = (monthly[monthly["hotel"] == name]
             .set_index("month")["room_nights"].asfreq("MS"))
        y_train = y.iloc[:TRAIN_MONTHS]
        y_test = y.iloc[TRAIN_MONTHS:]
        fit = SARIMAX(y_train, order=tuple(res["order"]),
                      seasonal_order=tuple(res["seasonal_order"])
                      ).fit(disp=False)
        fc = fit.get_forecast(steps=len(y_test)).predicted_mean.values
        r_mape = mape(y_test.values, fc)
        r_rmse = rmse(y_test.values, fc)
        check(f"(b) {name}: recomputed holdout MAPE matches results.json",
              abs(r_mape - res["holdout"]["mape"]) < 0.05
              and abs(r_rmse - res["holdout"]["rmse"]) < 0.5,
              f"recomputed MAPE {r_mape:.2f}% vs recorded "
              f"{res['holdout']['mape']:.2f}%")
        baseline = y.iloc[TRAIN_MONTHS - 12:
                          TRAIN_MONTHS - 12 + 6].values
        b_mape = mape(y_test.values, baseline)
        b_rmse = rmse(y_test.values, baseline)
        check(f"(b) {name}: recomputed seasonal-naive MAPE matches",
              abs(b_mape - res["holdout"]["baseline_mape"]) < 0.01
              and abs(b_rmse - res["holdout"]["baseline_rmse"]) < 0.01,
              f"recomputed naive MAPE {b_mape:.2f}% vs recorded "
              f"{res['holdout']['baseline_mape']:.2f}%")

    # ------------------------------------------------------------------
    # (c) Headline forecast: seasonal naive x trend, recomputed from
    #     the monthly series. Each forecast month equals the same month
    #     last year times the trend factor; the trend factor equals
    #     Mar–Aug 2017 over Mar–Aug 2016; intervals are +/-1.96 x the
    #     naive baseline's holdout RMSE (totals use sqrt(6)).
    # ------------------------------------------------------------------
    for name in SERIES:
        fc = results["forecasting"][name]["forecast"]
        y = (monthly[monthly["hotel"] == name]
             .set_index("month")["room_nights"].asfreq("MS"))
        naive_raw = y.iloc[len(y) - 12:len(y) - 12 + 6].values.astype(float)
        trend = float(y.iloc[TRAIN_MONTHS:].sum()
                      / y.iloc[TRAIN_MONTHS - 12:
                               TRAIN_MONTHS - 12 + 6].sum())
        holdout_rmse = float(rmse(
            y.iloc[TRAIN_MONTHS:].values,
            y.iloc[TRAIN_MONTHS - 12:TRAIN_MONTHS - 12 + 6].values))
        n = len(fc["months"])
        ok_n = (n == 6 and len(fc["values"]) == 6
                and len(fc["lower_95"]) == 6
                and len(fc["upper_95"]) == 6)
        check(f"(c) {name}: forecast has exactly 6 periods",
              ok_n, f"{n} periods: {', '.join(fc['months'])}")
        check(f"(c) {name}: trend factor recomputes",
              abs(fc["trend_factor"] - trend) < 0.0005,
              f"recorded {fc['trend_factor']:.4f} vs recomputed "
              f"{trend:.4f}")
        raw_ok = all(abs(v - r) < 0.01
                     for v, r in zip(fc["naive_raw_values"], naive_raw))
        check(f"(c) {name}: naive raw values repeat the same month "
              f"last year", raw_ok,
              f"raw total {fc['naive_raw_total']:,.0f}")
        val_ok = all(abs(v - r * trend) < 0.01
                     for v, r in zip(fc["values"], naive_raw))
        check(f"(c) {name}: forecast values equal raw naive x trend",
              val_ok)
        int_ok = all(
            abs(lo - (v - 1.96 * holdout_rmse)) < 0.01
            and abs(hi - (v + 1.96 * holdout_rmse)) < 0.01
            for v, lo, hi in zip(fc["values"], fc["lower_95"],
                                 fc["upper_95"]))
        check(f"(c) {name}: 95% intervals equal value +/-1.96 x "
              f"naive holdout RMSE ({holdout_rmse:.2f})", int_ok)
        check(f"(c) {name}: forecast total equals the sum of the months",
              abs(fc["total"] - sum(fc["values"])) < 0.01
              and abs(fc["total_lower_95"]
                      - (fc["total"] - 1.96 * holdout_rmse
                         * np.sqrt(6))) < 0.01
              and abs(fc["total_upper_95"]
                      - (fc["total"] + 1.96 * holdout_rmse
                         * np.sqrt(6))) < 0.01,
              f"total {fc['total']:,.0f} room-nights")

    # ------------------------------------------------------------------
    # (d) Elasticity: rebuild both OLS specifications from the panel.
    # ------------------------------------------------------------------
    panel = panel.sort_values(["month", "hotel"]).reset_index(drop=True)
    panel["hotel_city"] = (panel["hotel"] == "City Hotel").astype(int)
    panel["season"] = panel["calendar_month"].map(
        lambda m: "summer" if m in (6, 7, 8) else
                  "winter" if m in (12, 1, 2) else "shoulder")

    def refit(X, y):
        Xc = sm.add_constant(X, has_constant="add")
        m = sm.OLS(y, Xc).fit(cov_type="HC1")
        lo, hi = m.conf_int(alpha=0.05).loc["log_adr"]
        return (float(m.params["log_adr"]), float(m.bse["log_adr"]),
                float(lo), float(hi), float(m.rsquared))

    month_dummies = pd.get_dummies(panel["calendar_month"], prefix="m",
                                   drop_first=True, dtype=float)
    X_a = pd.concat([panel[["log_adr", "hotel_city", "mean_lead_time"]],
                     month_dummies], axis=1)
    coef, se, lo, hi, r2 = refit(X_a, panel["log_demand"])
    spec_a = results["elasticity"]["spec_a_month_fe"]
    check("(d) spec A elasticity reproduces from the panel",
          abs(coef - spec_a["elasticity"]) < 0.01
          and abs(lo - spec_a["ci_lower_95"]) < 0.01
          and abs(hi - spec_a["ci_upper_95"]) < 0.01
          and abs(r2 - spec_a["r_squared"]) < 0.01,
          f"recomputed {coef:.3f} (95% CI {lo:.3f} to {hi:.3f}) vs "
          f"recorded {spec_a['elasticity']:.3f}")

    season_dummies = pd.get_dummies(panel["season"], prefix="s",
                                    drop_first=True, dtype=float)
    X_b = pd.concat([panel[["log_adr", "hotel_city", "t"]],
                     season_dummies], axis=1)
    coef_b, se_b, lo_b, hi_b, r2_b = refit(X_b, panel["log_demand"])
    spec_b = results["elasticity"]["spec_b_season_trend"]
    check("(d) spec B elasticity reproduces from the panel",
          abs(coef_b - spec_b["elasticity"]) < 0.01
          and abs(lo_b - spec_b["ci_lower_95"]) < 0.01
          and abs(hi_b - spec_b["ci_upper_95"]) < 0.01,
          f"recomputed {coef_b:.3f} (95% CI {lo_b:.3f} to {hi_b:.3f}) vs "
          f"recorded {spec_b['elasticity']:.3f}")

    # ------------------------------------------------------------------
    # (e) ADR bands and revenue recomputed from the raw CSV.
    # ------------------------------------------------------------------
    sample = raw[(raw["adr"] > 0) & (raw["adr"] <= 500)].copy()
    sample["adr_band"] = pd.cut(
        sample["adr"], bins=[0, 60, 90, 120, 160, 500],
        labels=["under 60", "60-90", "90-120", "120-160", "160-500"])
    sample["revenue"] = sample["adr"] * sample["room_nights"]
    band_mismatch = 0
    for _, row in bands.iterrows():
        g = sample[sample["adr_band"] == row["adr_band"]]
        no_dep = g[g["deposit_type"] == "No Deposit"]
        if (abs(g["is_canceled"].mean() - row["cancel_rate"]) > 0.001
                or abs(no_dep["is_canceled"].mean()
                       - row["cancel_rate_no_deposit"]) > 0.001
                or abs(g[g["reservation_status"] == "Check-Out"]
                       ["revenue"].sum() - row["realized_revenue"]) > 0.01
                or abs(g[g["reservation_status"] == "Canceled"]
                       ["revenue"].sum() - row["at_risk_revenue"]) > 0.01
                or len(g) != row["n_bookings"]):
            band_mismatch += 1
    check("(e) ADR-band cancellation rates and revenues recompute",
          band_mismatch == 0, f"{band_mismatch} mismatched bands")
    total_realized = float(raw[raw["reservation_status"] == "Check-Out"]
                           ["revenue"].sum())
    total_at_risk = float(raw[raw["reservation_status"] == "Canceled"]
                          ["revenue"].sum())
    rev = results["revenue"]
    check("(e) total realized revenue matches",
          abs(total_realized - rev["total_realized_revenue"]) < 0.01,
          f"{fmt_eur(total_realized)}")
    check("(e) total revenue at risk from cancellations matches",
          abs(total_at_risk - rev["total_at_risk_revenue"]) < 0.01,
          f"{fmt_eur(total_at_risk)}")

    # ------------------------------------------------------------------
    # (f) README numbers match results.json exactly.
    # ------------------------------------------------------------------
    f = results["formatted"]
    expected = [
        ("overall holdout MAPE", f["overall_holdout_mape"]),
        ("overall holdout RMSE", f["overall_holdout_rmse"]),
        ("overall baseline MAPE", f["overall_baseline_mape"]),
        ("overall baseline RMSE", f["overall_baseline_rmse"]),
        ("city holdout MAPE", f["city_holdout_mape"]),
        ("resort holdout MAPE", f["resort_holdout_mape"]),
        ("forecast total", f["forecast_total"]),
        ("forecast total lower", f["forecast_total_lower"]),
        ("forecast total upper", f["forecast_total_upper"]),
        ("forecast naive raw total", f["forecast_naive_raw_total"]),
        ("forecast trend factor", f["forecast_trend_factor"]),
        ("forecast trend pct", f["forecast_trend_pct"]),
        ("city forecast total", f["city_forecast_total"]),
        ("resort forecast total", f["resort_forecast_total"]),
        ("SARIMA forecast total", f["sarima_forecast_total"]),
        ("overall model order", f["overall_order"]),
        ("overall AIC", f["overall_aic"]),
        ("ADF raw p-value", f["overall_adf_raw_p"]),
        ("ADF differenced p-value", f["overall_adf_diff_p"]),
        ("Ljung-Box p-value", f["overall_ljung_box_p"]),
        ("city Ljung-Box p-value", f["city_ljung_box_p"]),
        ("resort Ljung-Box p-value", f["resort_ljung_box_p"]),
        ("elasticity A", f["elasticity_a"]),
        ("elasticity A CI", f["elasticity_a_ci"]),
        ("elasticity A p-value", f["elasticity_a_p"]),
        ("elasticity A R-squared", f["elasticity_a_r2"]),
        ("elasticity B", f["elasticity_b"]),
        ("elasticity B CI", f["elasticity_b_ci"]),
        ("logit odds ratio", f["logit_or"]),
        ("logit odds ratio CI", f["logit_or_ci"]),
        ("logit odds ratio pct", f["logit_or_pct"]),
        ("logit pseudo R-squared", f["logit_pseudo_r2"]),
        ("logit n", f["logit_n"]),
        ("logit Non Refund odds ratio", f["logit_dep_nonrefund_or"]),
        ("logit Non Refund odds ratio CI",
         f["logit_dep_nonrefund_or_ci"]),
        ("No Deposit cancellation rate", f["dep_no_deposit_rate"]),
        ("No Deposit bookings", f["dep_no_deposit_n"]),
        ("Non Refund cancellation rate", f["dep_nonrefund_rate"]),
        ("Non Refund bookings", f["dep_nonrefund_n"]),
        ("Refundable cancellation rate", f["dep_refundable_rate"]),
        ("Refundable bookings", f["dep_refundable_n"]),
        ("Non Refund share of 60-90 band",
         f["dep_nonrefund_share_60_90"]),
        ("total realized revenue", f["total_realized_revenue"]),
        ("total at-risk revenue", f["total_at_risk_revenue"]),
        ("overall cancellation rate", f["overall_cancel_rate"]),
        ("total room-nights", f["total_room_nights"]),
    ]
    fc = results["forecasting"]["Overall"]["forecast"]
    for m, v, lo_, hi_, r in zip(fc["months"], fc["values"],
                                 fc["lower_95"], fc["upper_95"],
                                 fc["naive_raw_values"]):
        expected.append((f"forecast {m}", f"{v:,.0f}"))
        expected.append((f"forecast {m} lower", f"{lo_:,.0f}"))
        expected.append((f"forecast {m} upper", f"{hi_:,.0f}"))
        expected.append((f"forecast {m} raw naive", f"{r:,.0f}"))
    for b in rev["bands"]:
        expected.append((f"band {b['adr_band']} cancel rate",
                         f"{b['cancel_rate'] * 100:.1f}%"))
        expected.append((f"band {b['adr_band']} no-deposit cancel rate",
                         f"{b['cancel_rate_no_deposit'] * 100:.1f}%"))
        expected.append((f"band {b['adr_band']} realized revenue",
                         fmt_eur(b["realized_revenue"])))
        expected.append((f"band {b['adr_band']} at-risk revenue",
                         fmt_eur(b["at_risk_revenue"])))
    expected.append(("mean ADR", fmt_eur(float(raw["adr"].mean()))))
    expected.append(("raw bookings", "119,390"))
    expected.append(("city hotel bookings", "79,330"))
    expected.append(("resort hotel bookings", "40,060"))
    expected.append(("checked-out bookings", "75,166"))
    expected.append(("canceled bookings", "43,017"))
    expected.append(("no-show bookings", "1,207"))
    expected.append(("dropped ADR rows", "1,963"))

    missing = [f"{label} ({text})" for label, text in expected
               if text not in readme]
    check("(f) every README number matches results.json",
          not missing,
          f"{len(expected)} numbers checked"
          + ("" if not missing else f"; missing: {', '.join(missing)}"))

    # ------------------------------------------------------------------
    # (g) Cancellation logit: refit from the raw CSV, with the
    # deposit-type dummies (No Deposit is the reference).
    # ------------------------------------------------------------------
    lg = results["cancellation_logit"]
    ls = raw[(raw["adr"] > 0) & (raw["adr"] <= 500)
             & (raw["market_segment"] != "Undefined")].copy()
    ls["adr10"] = ls["adr"] / 10.0
    ls["hotel_city"] = (ls["hotel"] == "City Hotel").astype(int)
    ls["dep_nonrefund"] = (ls["deposit_type"] == "Non Refund").astype(float)
    ls["dep_refundable"] = (ls["deposit_type"] == "Refundable").astype(float)
    month_d = pd.get_dummies(
        pd.to_datetime(ls["arrival_date_month"], format="%B").dt.month,
        prefix="m", drop_first=True, dtype=float)
    seg_d = pd.get_dummies(ls["market_segment"], prefix="seg",
                           drop_first=True, dtype=float)
    X_l = pd.concat([ls[["adr10", "lead_time", "hotel_city",
                         "dep_nonrefund", "dep_refundable"]], month_d,
                     seg_d], axis=1)
    X_l = sm.add_constant(X_l, has_constant="add")
    y_l = ls["is_canceled"].astype(float)
    model_l = sm.Logit(y_l, X_l).fit(disp=False, maxiter=200)
    check("(g) cancellation logit converges",
          bool(model_l.mle_retvals.get("converged")))
    lo_l, hi_l = model_l.conf_int(alpha=0.05).loc["adr10"]
    or_l = float(np.exp(model_l.params["adr10"]))
    nr_l = float(np.exp(model_l.params["dep_nonrefund"]))
    nr_lo_l, nr_hi_l = model_l.conf_int(alpha=0.05).loc["dep_nonrefund"]
    check("(g) cancellation logit ADR odds ratio reproduces",
          abs(or_l - lg["adr10_or"]) < 0.001
          and abs(float(np.exp(lo_l)) - lg["adr10_or_ci_lower_95"]) < 0.001
          and abs(float(np.exp(hi_l)) - lg["adr10_or_ci_upper_95"]) < 0.001
          and abs(float(model_l.pvalues["adr10"]) - lg["adr10_pvalue"])
          < 1e-10
          and abs(float(model_l.prsquared) - lg["pseudo_r2"]) < 0.001
          and int(model_l.nobs) == lg["n"],
          f"recomputed OR {or_l:.4f} (95% CI "
          f"{float(np.exp(lo_l)):.4f} to {float(np.exp(hi_l)):.4f}) vs "
          f"recorded {lg['adr10_or']:.4f}")
    check("(g) cancellation logit Non Refund dummy odds ratio reproduces",
          abs(nr_l - lg["dep_nonrefund_or"]) < 0.5
          and abs(float(np.exp(nr_lo_l))
                  - lg["dep_nonrefund_or_ci_lower_95"]) < 0.5
          and abs(float(np.exp(nr_hi_l))
                  - lg["dep_nonrefund_or_ci_upper_95"]) < 0.5,
          f"recomputed Non Refund OR {nr_l:.1f} (95% CI "
          f"{float(np.exp(nr_lo_l)):.1f} to "
          f"{float(np.exp(nr_hi_l)):.1f}) vs "
          f"recorded {lg['dep_nonrefund_or']:.1f}")

    # ------------------------------------------------------------------
    # (h) Deposit types: rates, counts and the 60-90 Non Refund share
    # recomputed from the raw CSV.
    # ------------------------------------------------------------------
    dep = results["deposit_types"]
    dep_ok = True
    dep_detail = []
    for row in dep["types"]:
        g = raw[raw["deposit_type"] == row["deposit_type"]]
        rate_ok = abs(float(g["is_canceled"].mean())
                      - row["cancel_rate"]) < 0.0005
        n_ok = len(g) == row["n"]
        c_ok = int(g["is_canceled"].sum()) == row["canceled"]
        dep_ok = dep_ok and rate_ok and n_ok and c_ok
        dep_detail.append(f"{row['deposit_type']}: "
                          f"{float(g['is_canceled'].mean()) * 100:.1f}% "
                          f"(n={len(g):,})")
    s60 = raw[(raw["adr"] > 0) & (raw["adr"] <= 500)]
    band60 = s60[(s60["adr"] > 60) & (s60["adr"] <= 90)]
    share60 = float((band60["deposit_type"] == "Non Refund").mean())
    share_ok = abs(share60
                   - dep["nonrefund_share_by_band"]["60-90"]) < 0.0005
    dep_ok = dep_ok and share_ok
    check("(h) deposit-type rates and 60-90 Non Refund share recompute",
          dep_ok,
          "; ".join(dep_detail)
          + f"; 60-90 Non Refund share {share60 * 100:.1f}%")

    # ------------------------------------------------------------------
    # (i) No retracted claim survives in the README or talking points.
    # ------------------------------------------------------------------
    forbidden = [
        "almost never cancel",
        "protects the booking",
        "require deposits",
        "non-refundable option is what protects",
        "deposits at high rates",
    ]
    tp_path = os.path.join(ROOT, "TALKING_POINTS.md")
    talking_points = ""
    tp_present = os.path.exists(tp_path)
    if tp_present:
        with open(tp_path) as fh:
            talking_points = fh.read()
    hits = []
    for phrase in forbidden:
        if phrase.lower() in readme.lower():
            hits.append(f"README: '{phrase}'")
        if tp_present and phrase.lower() in talking_points.lower():
            hits.append(f"TALKING_POINTS.md: '{phrase}'")
    detail = ("clean" if not hits else "; ".join(hits))
    if not tp_present:
        detail += " (TALKING_POINTS.md absent — zip extract, README only)"
    check("(i) no retracted deposit claim in README or talking points",
          not hits, detail)

    print()
    if failures:
        print(f"FAILED: {len(failures)} check(s): {', '.join(failures)}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
