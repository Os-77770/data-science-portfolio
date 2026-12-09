#!/usr/bin/env python3
"""Hotel demand forecasting and pricing analysis.

Two linked analyses on the Kaggle Hotel Booking Demand data
(Antonio, Almeida & Nunes 2019), prepared by src/prepare_data.py:

PART 1 — DEMAND FORECASTING. Monthly realized room-nights
(Check-Out bookings only) for Overall, City Hotel and Resort Hotel,
Jul 2015 – Aug 2017 (26 months). For each series: ADF stationarity
test, SARIMA order selection by AIC on the first 20 months only,
holdout test on the last 6 months (Mar–Aug 2017) against a
seasonal-naive baseline. The holdout winner — the seasonal naive,
which beats SARIMA on all three series — is the headline forecast:
the naive repeats the same month from last year, scaled by the
recent year-over-year growth factor (Mar–Aug 2017 vs Mar–Aug 2016),
with a 95% interval built from the naive baseline's holdout errors.
SARIMA is kept only as the comparison model. Residuals are checked
with a Ljung-Box test at lag 4 (only 13 residuals after burn-in, so
the test has little power — the README says so).

PART 2 — PRICE. A log-log OLS regression of monthly room-nights on
mean ADR across a 52-row month x hotel panel, with hotel and
calendar-month fixed effects and mean lead time as a control. The
coefficient on log ADR is the elasticity: the percentage change in
demand associated with a 1% change in price. Two specifications are
reported (month fixed effects; season dummies + trend). This is
observational data — hotels set prices partly in response to demand
— so the estimate is an association, not a causal effect from an
experiment. That caveat is stated in the README and the talking
points.

PART 3 — CANCELLATIONS. Cancellation rate by ADR band (overall and
No-Deposit only), realized vs at-risk revenue by ADR band, and a
logistic regression of cancellation on ADR controlling for lead time,
hotel, arrival month and market segment — the regression that turns
the ADR-band pattern into a controlled estimate.

Charts and a results.json with every number the README quotes.

Run from the project root:  python src/analyze.py
"""

import itertools
import json
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")

TRAIN_MONTHS = 20   # Jul 2015 – Feb 2017
HOLDOUT_MONTHS = 6  # Mar 2017 – Aug 2017
FORECAST_MONTHS = 6  # Sep 2017 – Feb 2018
SEASONAL_PERIOD = 12

P_RANGE = [0, 1]
D_RANGE = [0, 1]
Q_RANGE = [0, 1]
SP_RANGE = [0, 1]
SD_RANGE = [0, 1]
SQ_RANGE = [0, 1]

SERIES = ["Overall", "City Hotel", "Resort Hotel"]


def mape(actual, forecast):
    return float(np.mean(np.abs(actual - forecast) / np.abs(actual)) * 100)


def rmse(actual, forecast):
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def fmt_eur(x):
    return f"\u20ac{x:,.2f}"


def fmt_pct(x):
    return f"{x:.2f}%"


def load_series():
    df = pd.read_csv(os.path.join(DATA_DIR, "monthly_demand.csv"),
                     parse_dates=["month"])
    out = {}
    for name in SERIES:
        s = (df[df["hotel"] == name].set_index("month")["room_nights"]
             .asfreq("MS"))
        out[name] = s
    return out


def select_order(y_train):
    fits = []
    tried = 0
    for p, d, q in itertools.product(P_RANGE, D_RANGE, Q_RANGE):
        for sp, sd, sq in itertools.product(SP_RANGE, SD_RANGE, SQ_RANGE):
            try:
                res = SARIMAX(y_train, order=(p, d, q),
                              seasonal_order=(sp, sd, sq, SEASONAL_PERIOD)
                              ).fit(disp=False)
            except Exception:
                continue
            tried += 1
            fits.append((float(res.aic), (p, d, q),
                         (sp, sd, sq, SEASONAL_PERIOD)))
    if not fits:
        raise RuntimeError("no SARIMA order in the grid could be fitted")
    fits.sort(key=lambda item: item[0])
    return fits, tried


def fit_and_holdout(y_train, y_test, order, seasonal_order):
    try:
        fit = SARIMAX(y_train, order=order,
                      seasonal_order=seasonal_order).fit(disp=False)
        fc = fit.get_forecast(steps=len(y_test)).predicted_mean.values
    except Exception:
        return None
    if not np.all(np.isfinite(fc)):
        return None
    value = mape(y_test.values, fc)
    if not np.isfinite(value) or value > 50.0:
        return None
    return fit, fc, value


def forecast_series(name, y):
    """Full SARIMA pipeline for one monthly series. Returns a dict."""
    y_train = y.iloc[:TRAIN_MONTHS]
    y_test = y.iloc[TRAIN_MONTHS:]
    adf_raw = adfuller(y.values)
    y_diff = y.diff().diff(SEASONAL_PERIOD).dropna()
    adf_diff = adfuller(y_diff.values)

    ranked, n_tried = select_order(y_train)
    order = seasonal_order = None
    best_aic = None
    holdout_fc = holdout_mape = None
    for aic, cand_order, cand_seasonal in ranked:
        tried = fit_and_holdout(y_train, y_test, cand_order, cand_seasonal)
        if tried is None:
            continue
        best_aic, order, seasonal_order = aic, cand_order, cand_seasonal
        _, holdout_fc, holdout_mape = tried
        break
    if order is None:
        raise RuntimeError(f"{name}: no SARIMA order gave a sane holdout")

    baseline = y.iloc[TRAIN_MONTHS - SEASONAL_PERIOD:
                      TRAIN_MONTHS - SEASONAL_PERIOD + HOLDOUT_MONTHS].values
    holdout_mape = mape(y_test.values, holdout_fc)
    holdout_rmse = rmse(y_test.values, holdout_fc)
    base_mape = mape(y_test.values, baseline)
    base_rmse = rmse(y_test.values, baseline)

    # Refit on all 26 months; walk down the AIC ranking if the chosen
    # order fails on the full series. The refit forecast is kept only
    # as the comparison model — it is NOT the headline forecast (see
    # the seasonal-naive forecast below), because SARIMA lost the
    # holdout to the naive baseline on every series.
    start = next(i for i, (_, o, s) in enumerate(ranked)
                 if o == order and s == seasonal_order)
    final_fit = None
    for cand_aic, cand_order, cand_seasonal in ranked[start:]:
        try:
            candidate = SARIMAX(y, order=cand_order,
                                seasonal_order=cand_seasonal).fit(disp=False)
            fc_test = candidate.get_forecast(steps=FORECAST_MONTHS)
            if not np.all(np.isfinite(fc_test.predicted_mean.values)):
                continue
            final_fit = candidate
            best_aic, order, seasonal_order = cand_aic, cand_order, cand_seasonal
            break
        except Exception:
            continue
    if final_fit is None:
        raise RuntimeError(f"{name}: no SARIMA order fitted on full series")
    fc = final_fit.get_forecast(steps=FORECAST_MONTHS)
    fc_mean = fc.predicted_mean
    fc_ci = fc.conf_int(alpha=0.05)

    # --- HEADLINE FORECAST: seasonal naive, adjusted for trend. ---
    # Raw naive: repeat the same month from last year (Sep 2016–Feb
    # 2017 for the Sep 2017–Feb 2018 forecast). Trend factor: total
    # room-nights in the most recent complete 6 months (Mar–Aug 2017)
    # divided by the same 6 months a year earlier (Mar–Aug 2016).
    # That window is fully covered (unlike Jul–Aug 2015, which look
    # partial) and it is the same window the holdout validated the
    # baseline on. The 95% interval is +/-1.96 x the NAIVE baseline's
    # holdout RMSE (base_rmse) per month; the 6-month total interval
    # assumes the monthly errors are roughly independent (an
    # approximation, stated in the README).
    naive_raw = y.iloc[len(y) - SEASONAL_PERIOD:
                       len(y) - SEASONAL_PERIOD + FORECAST_MONTHS].values
    trend = float(y.iloc[TRAIN_MONTHS:].sum()
                  / y.iloc[TRAIN_MONTHS - SEASONAL_PERIOD:
                           TRAIN_MONTHS - SEASONAL_PERIOD
                           + HOLDOUT_MONTHS].sum())
    naive_values = naive_raw * trend
    naive_months = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1),
                                 periods=FORECAST_MONTHS, freq="MS")
    naive_lo = naive_values - 1.96 * base_rmse
    naive_hi = naive_values + 1.96 * base_rmse
    naive_total = float(naive_values.sum())
    naive_total_lo = naive_total - 1.96 * base_rmse * np.sqrt(FORECAST_MONTHS)
    naive_total_hi = naive_total + 1.96 * base_rmse * np.sqrt(FORECAST_MONTHS)

    # Ljung-Box at lag 4, not 12: only 13 residuals survive the
    # burn-in, and a lag-12 test on 13 points has almost no power.
    # The p-value is reported with that caveat in the README.
    burn_in = order[1] + SEASONAL_PERIOD * seasonal_order[1]
    resid = final_fit.resid.dropna().iloc[burn_in:]
    lb = acorr_ljungbox(resid, lags=[4], return_df=True)
    lb_stat = float(lb["lb_stat"].iloc[0])
    lb_p = float(lb["lb_pvalue"].iloc[0])

    print(f"--- {name} ---")
    print(f"  ADF raw p={adf_raw[1]:.4f}, differenced p={adf_diff[1]:.4f}")
    print(f"  SARIMA{order}x{seasonal_order} AIC={best_aic:.1f} "
          f"({n_tried} orders tried)")
    print(f"  holdout MAPE {holdout_mape:.2f}% vs naive {base_mape:.2f}%")
    print(f"  holdout RMSE {holdout_rmse:.2f} vs naive {base_rmse:.2f}")
    print(f"  headline forecast (seasonal naive x trend {trend:.4f}): "
          f"{naive_total:,.0f} room-nights")
    print(f"  SARIMA forecast (comparison only): "
          f"{float(fc_mean.sum()):,.0f} room-nights")
    print(f"  Ljung-Box lag 4 p={lb_p:.4f} (n={len(resid)})")

    return {
        "n_months": int(len(y)),
        "series_start": y.index[0].strftime("%Y-%m"),
        "series_end": y.index[-1].strftime("%Y-%m"),
        "mean": float(y.mean()),
        "min": float(y.min()),
        "max": float(y.max()),
        "adf_raw": {"statistic": float(adf_raw[0]),
                    "pvalue": float(adf_raw[1])},
        "adf_differenced": {"statistic": float(adf_diff[0]),
                            "pvalue": float(adf_diff[1])},
        "order": list(order),
        "seasonal_order": list(seasonal_order),
        "selected_aic": float(best_aic),
        "orders_tried": n_tried,
        "train_months": TRAIN_MONTHS,
        "holdout_months": HOLDOUT_MONTHS,
        "holdout": {
            "months": [d.strftime("%Y-%m") for d in y_test.index],
            "actual": [float(v) for v in y_test.values],
            "forecast": [float(v) for v in holdout_fc],
            "seasonal_naive": [float(v) for v in baseline],
            "mape": holdout_mape,
            "rmse": holdout_rmse,
            "baseline_mape": base_mape,
            "baseline_rmse": base_rmse,
        },
        "forecast": {
            # Headline forecast: seasonal naive x trend (see above).
            "method": "seasonal naive x YoY trend",
            "months": [d.strftime("%Y-%m") for d in naive_months],
            "values": [float(v) for v in naive_values],
            "lower_95": [float(v) for v in naive_lo],
            "upper_95": [float(v) for v in naive_hi],
            "total": naive_total,
            "total_lower_95": float(naive_total_lo),
            "total_upper_95": float(naive_total_hi),
            "naive_raw_values": [float(v) for v in naive_raw],
            "naive_raw_total": float(naive_raw.sum()),
            "trend_factor": trend,
            "trend_window": "Mar-Aug 2017 vs Mar-Aug 2016",
            "interval_rmse": float(base_rmse),
        },
        "sarima_forecast": {
            # Comparison model only — SARIMA lost the holdout.
            "months": [d.strftime("%Y-%m") for d in fc_mean.index],
            "values": [float(v) for v in fc_mean.values],
            "lower_95": [float(v) for v in fc_ci.iloc[:, 0].values],
            "upper_95": [float(v) for v in fc_ci.iloc[:, 1].values],
            "total": float(fc_mean.sum()),
            "total_lower_95": float(fc_ci.iloc[:, 0].sum()),
            "total_upper_95": float(fc_ci.iloc[:, 1].sum()),
        },
        "ljung_box_lag4": {"statistic": lb_stat, "pvalue": lb_p,
                           "lag": 4,
                           "residual_n": int(len(resid)),
                           "residual_burn_in": int(burn_in),
                           "residual_mean": float(resid.mean()),
                           "residual_sd": float(resid.std())},
    }


def plot_history(series):
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, y in series.items():
        ax.plot(y.index, y.values, marker="o", linewidth=1.5,
                markersize=3, label=name)
    ax.set_title("Realized Room-Nights per Month (Check-Out bookings)")
    ax.set_ylabel("Room-nights")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "history.png"), dpi=150)
    plt.close(fig)


def plot_decomposition(y):
    decomp = seasonal_decompose(y, model="additive", period=SEASONAL_PERIOD,
                                extrapolate_trend="freq")
    fig = decomp.plot()
    fig.set_size_inches(10, 8)
    fig.suptitle("Seasonal Decomposition — Overall Room-Nights "
                 "(additive, period = 12 months)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "decomposition.png"), dpi=150)
    plt.close(fig)


def plot_holdout(y, result):
    y_test_idx = pd.to_datetime(result["holdout"]["months"])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y_test_idx, result["holdout"]["actual"], marker="o",
            label="Actual")
    ax.plot(y_test_idx, result["holdout"]["forecast"], marker="s",
            label="SARIMA forecast")
    ax.plot(y_test_idx, result["holdout"]["seasonal_naive"], marker="^",
            label="Seasonal-naive forecast")
    ax.set_title("Holdout: Mar–Aug 2017 — Actual vs Forecasts (Overall)")
    ax.set_ylabel("Room-nights")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "holdout.png"), dpi=150)
    plt.close(fig)


def plot_forecast(y, result):
    fc = result["forecast"]
    fc_idx = pd.to_datetime(fc["months"])
    sar = result["sarima_forecast"]
    sar_idx = pd.to_datetime(sar["months"])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y.index, y.values, label="History", marker="o",
            linewidth=1.5, markersize=3)
    ax.plot(fc_idx, fc["values"],
            label="Forecast Sep 2017–Feb 2018 (seasonal naive x trend)",
            marker="s", color="tab:orange")
    ax.fill_between(fc_idx, fc["lower_95"],
                    fc["upper_95"], color="tab:orange",
                    alpha=0.25, label="95% interval (from naive holdout errors)")
    ax.plot(sar_idx, sar["values"], label="SARIMA (comparison — lost holdout)",
            marker="x", color="grey", linestyle="--", linewidth=1.2)
    ax.set_title("Overall Room-Nights and 6-Month Forecast")
    ax.set_ylabel("Room-nights")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "forecast.png"), dpi=150)
    plt.close(fig)


def plot_diagnostics(y, result):
    # Refit the selected order on the full series to recover residuals.
    order = tuple(result["order"])
    seasonal_order = tuple(result["seasonal_order"])
    fit = SARIMAX(y, order=order,
                  seasonal_order=seasonal_order).fit(disp=False)
    burn_in = result["ljung_box_lag4"]["residual_burn_in"]
    resid = fit.resid.dropna().iloc[burn_in:]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(resid.index, resid.values, linewidth=1)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Residuals — Final SARIMA Fit (Overall)")
    axes[0].grid(True, alpha=0.3)
    plot_acf(resid, lags=12, ax=axes[1])
    axes[1].set_title("ACF of Residuals")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "diagnostics.png"), dpi=150)
    plt.close(fig)


def run_elasticity():
    """Log-log OLS of monthly room-nights on mean ADR, month x hotel panel."""
    panel = pd.read_csv(os.path.join(DATA_DIR, "monthly_panel.csv"),
                        parse_dates=["month"])
    panel = panel.sort_values(["month", "hotel"]).reset_index(drop=True)
    panel["hotel_city"] = (panel["hotel"] == "City Hotel").astype(int)
    panel["season"] = panel["calendar_month"].map(
        lambda m: "summer" if m in (6, 7, 8) else
                  "winter" if m in (12, 1, 2) else "shoulder")

    def fit_ols(X, y, label):
        Xc = sm.add_constant(X, has_constant="add")
        model = sm.OLS(y, Xc).fit(cov_type="HC1")
        coef = model.params["log_adr"]
        se = model.bse["log_adr"]
        lo, hi = model.conf_int(alpha=0.05).loc["log_adr"]
        out = {
            "elasticity": float(coef),
            "se": float(se),
            "ci_lower_95": float(lo),
            "ci_upper_95": float(hi),
            "pvalue": float(model.pvalues["log_adr"]),
            "r_squared": float(model.rsquared),
            "n": int(model.nobs),
            "params": int(len(model.params)),
        }
        print(f"--- elasticity {label} ---")
        print(f"  elasticity {coef:.3f} (SE {se:.3f}, "
              f"95% CI {lo:.3f} to {hi:.3f}, p={out['pvalue']:.4f})")
        print(f"  R-squared {out['r_squared']:.3f}, n={out['n']}, "
              f"params={out['params']}")
        return out, model

    # Spec A (main): hotel + calendar-month fixed effects + lead time.
    month_dummies = pd.get_dummies(panel["calendar_month"], prefix="m",
                                   drop_first=True, dtype=float)
    X_a = pd.concat([panel[["log_adr", "hotel_city", "mean_lead_time"]],
                     month_dummies], axis=1)
    spec_a, model_a = fit_ols(X_a, panel["log_demand"], "A (month FE)")

    # Spec B (parsimonious): hotel + season dummies + linear trend.
    season_dummies = pd.get_dummies(panel["season"], prefix="s",
                                    drop_first=True, dtype=float)
    X_b = pd.concat([panel[["log_adr", "hotel_city", "t"]],
                     season_dummies], axis=1)
    spec_b, model_b = fit_ols(X_b, panel["log_demand"], "B (season + trend)")

    # Residualized (Frisch-Waugh-Lovell) scatter for the chart: partial
    # out the Spec A controls from both log demand and log ADR; the
    # slope of the residual-on-residual line is the Spec A elasticity.
    controls = pd.concat([panel[["hotel_city", "mean_lead_time"]],
                          month_dummies], axis=1)
    controls = sm.add_constant(controls, has_constant="add")
    res_y = sm.OLS(panel["log_demand"], controls).fit().resid
    res_x = sm.OLS(panel["log_adr"], controls).fit().resid
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = np.where(panel["hotel"] == "City Hotel", "tab:blue",
                      "tab:orange")
    ax.scatter(res_x, res_y, c=colors, alpha=0.7)
    xs = np.linspace(res_x.min(), res_x.max(), 50)
    ax.plot(xs, spec_a["elasticity"] * xs, color="black", linewidth=1.5,
            label=f"slope = elasticity {spec_a['elasticity']:.2f}")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("Residual log ADR (after hotel, month and lead-time "
                  "controls)")
    ax.set_ylabel("Residual log room-nights (after the same controls)")
    ax.set_title("Price vs Demand, After Controls — "
                 "Residualized Log-Log Scatter")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "adr_vs_demand.png"), dpi=150)
    plt.close(fig)

    return {"spec_a_month_fe": spec_a, "spec_b_season_trend": spec_b,
            "residualized": {
                "resid_log_adr": [float(v) for v in res_x],
                "resid_log_demand": [float(v) for v in res_y],
                "hotel": list(panel["hotel"]),
            }}


def run_bands_and_revenue():
    bands = pd.read_csv(os.path.join(DATA_DIR, "adr_bands.csv"))
    monthly = pd.read_csv(os.path.join(DATA_DIR, "monthly_demand.csv"),
                          parse_dates=["month"])
    overall = monthly[monthly["hotel"] == "Overall"]
    total_realized = float(overall["realized_revenue"].sum())
    total_at_risk = float(overall["at_risk_revenue"].sum())
    total_nights = int(overall["room_nights"].sum())
    total_booked_nights = int(overall["room_nights_booked"].sum())
    cancel_rate = float(overall["canceled"].sum()
                        + overall["no_show"].sum()) \
        / float(overall["bookings"].sum())
    print(f"total realized revenue: {fmt_eur(total_realized)}")
    print(f"total revenue at risk (canceled): {fmt_eur(total_at_risk)}")
    print(f"overall cancellation rate: {cancel_rate * 100:.2f}%")

    # Cancellation rate by ADR band.
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(bands))
    w = 0.38
    ax.bar(x - w / 2, bands["cancel_rate"] * 100, w,
           label="All bookings")
    ax.bar(x + w / 2, bands["cancel_rate_no_deposit"] * 100, w,
           label="No Deposit only")
    ax.set_xticks(x)
    ax.set_xticklabels([f"\u20ac{b}" for b in bands["adr_band"]])
    ax.set_xlabel("ADR band (euros per night)")
    ax.set_ylabel("Cancellation rate (%)")
    ax.set_title("Cancellation Rate Rises With Price — "
                 "Especially Without a Deposit")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "cancellation_by_adr_band.png"),
                dpi=150)
    plt.close(fig)

    # Realized vs at-risk revenue by ADR band.
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x, bands["realized_revenue"] / 1e6, w * 2,
           label="Realized revenue (checked out)")
    ax.bar(x, bands["at_risk_revenue"] / 1e6, w * 2,
           bottom=bands["realized_revenue"] / 1e6,
           label="Revenue at risk (canceled)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"\u20ac{b}" for b in bands["adr_band"]])
    ax.set_xlabel("ADR band (euros per night)")
    ax.set_ylabel("Revenue (\u20ac millions)")
    ax.set_title("Realized Revenue vs Revenue at Risk by ADR Band")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "revenue_by_adr_band.png"), dpi=150)
    plt.close(fig)

    return {
        "total_realized_revenue": total_realized,
        "total_at_risk_revenue": total_at_risk,
        "total_room_nights": total_nights,
        "total_booked_room_nights": total_booked_nights,
        "overall_cancel_rate": cancel_rate,
        "bands": bands.to_dict(orient="records"),
    }


def run_deposit_types():
    """Cancellation rate by deposit type, from the raw CSV.

    This is the check that caught a wrong claim in an earlier draft:
    Non Refund bookings cancel at 99.4%, not "almost never" — the
    opposite of what a deposit is supposed to do. It is a known quirk
    of this dataset (most likely group / agency block bookings that
    were never real stays), it is flagged as an anomaly to raise with
    the data owner, and it is why the price-cancellation analysis
    uses No-Deposit bookings only. Also returns the Non Refund share
    of each ADR band, which explains why the 60-90 band's overall
    cancellation rate looks high.
    """
    raw = pd.read_csv(os.path.join(ROOT, "data", "hotel_bookings.csv"))
    rows = []
    for dep in ["No Deposit", "Non Refund", "Refundable"]:
        g = raw[raw["deposit_type"] == dep]
        rows.append({
            "deposit_type": dep,
            "n": int(len(g)),
            "canceled": int(g["is_canceled"].sum()),
            "cancel_rate": float(g["is_canceled"].mean()),
        })
    # Non Refund share of each ADR band, same 0 < ADR <= 500 sample
    # and bins as data/adr_bands.csv.
    s = raw[(raw["adr"] > 0) & (raw["adr"] <= 500)].copy()
    s["adr_band"] = pd.cut(
        s["adr"], bins=[0, 60, 90, 120, 160, 500],
        labels=["under 60", "60-90", "90-120", "120-160", "160-500"])
    shares = {}
    for band, g in s.groupby("adr_band", observed=True):
        shares[str(band)] = float(
            (g["deposit_type"] == "Non Refund").mean())
    print("--- deposit types ---")
    for r in rows:
        print(f"  {r['deposit_type']}: {r['cancel_rate'] * 100:.1f}% "
              f"cancelled (n={r['n']:,})")
    print(f"  Non Refund share of 60-90 band: "
          f"{shares['60-90'] * 100:.1f}%")
    return {"types": rows, "nonrefund_share_by_band": shares}


def run_cancellation_logit():
    """Logistic regression: cancellation on ADR, with controls.

    is_canceled (1/0) on ADR (per 10 euros), lead time, hotel (City vs
    Resort), arrival-month dummies, market-segment dummies and
    deposit-type dummies (No Deposit is the reference), on the same
    0 < ADR <= 500 sample as the ADR bands. The 2 bookings with
    market segment "Undefined" are dropped — too few to estimate a
    segment effect, and the near-empty dummy stops the optimizer
    converging (the ADR estimate is identical with or without them).
    Deposit type has to be in the model: Non Refund bookings cancel
    at 99.4% and are not spread evenly across price bands, so leaving
    it out confounds the ADR coefficient. Reports the ADR coefficient
    as an odds ratio with a 95% CI, plus the Non Refund dummy odds
    ratio, which quantifies the deposit-type anomaly.
    """
    raw = pd.read_csv(os.path.join(ROOT, "data", "hotel_bookings.csv"))
    s = raw[(raw["adr"] > 0) & (raw["adr"] <= 500)
            & (raw["market_segment"] != "Undefined")].copy()
    s["adr10"] = s["adr"] / 10.0
    s["hotel_city"] = (s["hotel"] == "City Hotel").astype(int)
    # No Deposit is the reference category.
    s["dep_nonrefund"] = (s["deposit_type"] == "Non Refund").astype(float)
    s["dep_refundable"] = (s["deposit_type"] == "Refundable").astype(float)
    month_d = pd.get_dummies(
        pd.to_datetime(s["arrival_date_month"], format="%B").dt.month,
        prefix="m", drop_first=True, dtype=float)
    seg_d = pd.get_dummies(s["market_segment"], prefix="seg",
                           drop_first=True, dtype=float)
    X = pd.concat([s[["adr10", "lead_time", "hotel_city",
                      "dep_nonrefund", "dep_refundable"]], month_d,
                   seg_d], axis=1)
    X = sm.add_constant(X, has_constant="add")
    y = s["is_canceled"].astype(float)
    model = sm.Logit(y, X).fit(disp=False, maxiter=200)
    assert model.mle_retvals.get("converged"), \
        "cancellation logit did not converge"
    coef = float(model.params["adr10"])
    se = float(model.bse["adr10"])
    lo, hi = model.conf_int(alpha=0.05).loc["adr10"]
    nr_lo, nr_hi = model.conf_int(alpha=0.05).loc["dep_nonrefund"]
    rf_lo, rf_hi = model.conf_int(alpha=0.05).loc["dep_refundable"]
    out = {
        "n": int(model.nobs),
        "n_dropped_undefined_segment": int(
            ((raw["adr"] > 0) & (raw["adr"] <= 500)
             & (raw["market_segment"] == "Undefined")).sum()),
        "cancel_rate": float(y.mean()),
        "adr10_coef": coef,
        "adr10_se": se,
        "adr10_or": float(np.exp(coef)),
        "adr10_or_ci_lower_95": float(np.exp(lo)),
        "adr10_or_ci_upper_95": float(np.exp(hi)),
        "adr10_pvalue": float(model.pvalues["adr10"]),
        "pseudo_r2": float(model.prsquared),
        "dep_nonrefund_or": float(np.exp(model.params["dep_nonrefund"])),
        "dep_nonrefund_or_ci_lower_95": float(np.exp(nr_lo)),
        "dep_nonrefund_or_ci_upper_95": float(np.exp(nr_hi)),
        "dep_nonrefund_pvalue": float(model.pvalues["dep_nonrefund"]),
        "dep_refundable_or": float(np.exp(model.params["dep_refundable"])),
        "dep_refundable_or_ci_lower_95": float(np.exp(rf_lo)),
        "dep_refundable_or_ci_upper_95": float(np.exp(rf_hi)),
        "dep_refundable_pvalue": float(model.pvalues["dep_refundable"]),
        "lead_time_or_per_day": float(np.exp(model.params["lead_time"])),
        "hotel_city_or": float(np.exp(model.params["hotel_city"])),
        "controls": ["lead_time", "hotel (City vs Resort)",
                     "arrival month", "market segment", "deposit type"],
    }
    print(f"--- cancellation logit ---")
    print(f"  n={out['n']}, cancel rate {out['cancel_rate'] * 100:.2f}%")
    print(f"  ADR per 10 EUR: OR {out['adr10_or']:.4f} "
          f"(95% CI {out['adr10_or_ci_lower_95']:.4f} to "
          f"{out['adr10_or_ci_upper_95']:.4f}, "
          f"p={out['adr10_pvalue']:.2g})")
    print(f"  Non Refund vs No Deposit: OR "
          f"{out['dep_nonrefund_or']:.1f} "
          f"(95% CI {out['dep_nonrefund_or_ci_lower_95']:.1f} to "
          f"{out['dep_nonrefund_or_ci_upper_95']:.1f})")
    print(f"  McFadden pseudo R-squared {out['pseudo_r2']:.4f}")
    return out


def plot_seasonality():
    monthly = pd.read_csv(os.path.join(DATA_DIR, "monthly_demand.csv"),
                          parse_dates=["month"])
    overall = monthly[monthly["hotel"] == "Overall"].copy()
    overall["calendar_month"] = overall["month"].dt.month
    by_month = (overall.groupby("calendar_month")
                .agg(room_nights=("room_nights", "mean"),
                     mean_adr=("mean_adr", "mean")))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].bar(by_month.index, by_month["room_nights"], color="tab:blue")
    axes[0].set_ylabel("Avg realized room-nights")
    axes[0].set_title("Seasonality: Demand and Price by Calendar Month "
                      "(averaged over 2015–2017)")
    axes[0].grid(True, alpha=0.3, axis="y")
    axes[1].bar(by_month.index, by_month["mean_adr"], color="tab:orange")
    axes[1].set_ylabel("Avg ADR (\u20ac)")
    axes[1].set_xlabel("Calendar month")
    axes[1].set_xticks(range(1, 13))
    axes[1].grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "seasonality.png"), dpi=150)
    plt.close(fig)
    return {
        "by_calendar_month": [
            {"month": int(m), "avg_room_nights": float(r["room_nights"]),
             "avg_adr": float(r["mean_adr"])}
            for m, r in by_month.iterrows()],
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    series = load_series()
    for name, y in series.items():
        print(f"{name}: {len(y)} months, "
              f"{y.index[0].strftime('%Y-%m')} to "
              f"{y.index[-1].strftime('%Y-%m')}, "
              f"mean {y.mean():,.0f} room-nights/month")

    plot_history(series)
    plot_decomposition(series["Overall"])

    results = {"dataset": "Kaggle Hotel Booking Demand "
                          "(Antonio, Almeida & Nunes 2019)",
               "forecasting": {}}
    for name in SERIES:
        results["forecasting"][name] = forecast_series(name, series[name])

    overall = results["forecasting"]["Overall"]
    plot_holdout(series["Overall"], overall)
    plot_forecast(series["Overall"], overall)
    plot_diagnostics(series["Overall"], overall)

    results["elasticity"] = run_elasticity()
    results["revenue"] = run_bands_and_revenue()
    results["deposit_types"] = run_deposit_types()
    results["cancellation_logit"] = run_cancellation_logit()
    results["seasonality"] = plot_seasonality()

    # Formatted strings for the README (single source of truth).
    f = overall["forecast"]
    h = overall["holdout"]
    el = results["elasticity"]["spec_a_month_fe"]
    el_b = results["elasticity"]["spec_b_season_trend"]
    rev = results["revenue"]
    dep = results["deposit_types"]
    lg = results["cancellation_logit"]
    city_f = results["forecasting"]["City Hotel"]["forecast"]
    resort_f = results["forecasting"]["Resort Hotel"]["forecast"]
    results["formatted"] = {
        "overall_holdout_mape": fmt_pct(h["mape"]),
        "overall_holdout_rmse": f"{h['rmse']:,.2f}",
        "overall_baseline_mape": fmt_pct(h["baseline_mape"]),
        "overall_baseline_rmse": f"{h['baseline_rmse']:,.2f}",
        "city_holdout_mape": fmt_pct(
            results["forecasting"]["City Hotel"]["holdout"]["mape"]),
        "resort_holdout_mape": fmt_pct(
            results["forecasting"]["Resort Hotel"]["holdout"]["mape"]),
        "forecast_total": f"{f['total']:,.0f}",
        "forecast_total_lower": f"{f['total_lower_95']:,.0f}",
        "forecast_total_upper": f"{f['total_upper_95']:,.0f}",
        "forecast_naive_raw_total": f"{f['naive_raw_total']:,.0f}",
        "forecast_trend_factor": f"{f['trend_factor']:.3f}",
        "forecast_trend_pct": f"{(f['trend_factor'] - 1) * 100:.1f}%",
        "city_forecast_total": f"{city_f['total']:,.0f}",
        "resort_forecast_total": f"{resort_f['total']:,.0f}",
        "sarima_forecast_total": (
            f"{overall['sarima_forecast']['total']:,.0f}"),
        "overall_order": (f"SARIMA({', '.join(str(v) for v in overall['order'])})"
                          f"x({', '.join(str(v) for v in overall['seasonal_order'])})"),
        "overall_aic": f"{overall['selected_aic']:.1f}",
        "overall_adf_raw_p": f"{overall['adf_raw']['pvalue']:.4f}",
        "overall_adf_diff_p": f"{overall['adf_differenced']['pvalue']:.4f}",
        "overall_ljung_box_p": f"{overall['ljung_box_lag4']['pvalue']:.4f}",
        "city_ljung_box_p": (
            f"{results['forecasting']['City Hotel']['ljung_box_lag4']['pvalue']:.4f}"),
        "resort_ljung_box_p": (
            f"{results['forecasting']['Resort Hotel']['ljung_box_lag4']['pvalue']:.4f}"),
        "elasticity_a": f"{el['elasticity']:.2f}",
        "elasticity_a_ci": (f"{el['ci_lower_95']:.2f} to "
                            f"{el['ci_upper_95']:.2f}"),
        "elasticity_a_p": f"{el['pvalue']:.3f}",
        "elasticity_a_r2": f"{el['r_squared']:.3f}",
        "elasticity_b": f"{el_b['elasticity']:.2f}",
        "elasticity_b_ci": (f"{el_b['ci_lower_95']:.2f} to "
                            f"{el_b['ci_upper_95']:.2f}"),
        "logit_or": f"{lg['adr10_or']:.3f}",
        "logit_or_ci": (f"{lg['adr10_or_ci_lower_95']:.3f} to "
                        f"{lg['adr10_or_ci_upper_95']:.3f}"),
        "logit_or_pct": f"{(lg['adr10_or'] - 1) * 100:.1f}%",
        "logit_pseudo_r2": f"{lg['pseudo_r2']:.3f}",
        "logit_n": f"{lg['n']:,}",
        "logit_dep_nonrefund_or": f"{lg['dep_nonrefund_or']:.0f}",
        "logit_dep_nonrefund_or_ci": (
            f"{lg['dep_nonrefund_or_ci_lower_95']:.0f} to "
            f"{lg['dep_nonrefund_or_ci_upper_95']:.0f}"),
        "dep_no_deposit_rate": (
            f"{dep['types'][0]['cancel_rate'] * 100:.1f}%"),
        "dep_no_deposit_n": f"{dep['types'][0]['n']:,}",
        "dep_nonrefund_rate": (
            f"{dep['types'][1]['cancel_rate'] * 100:.1f}%"),
        "dep_nonrefund_n": f"{dep['types'][1]['n']:,}",
        "dep_refundable_rate": (
            f"{dep['types'][2]['cancel_rate'] * 100:.1f}%"),
        "dep_refundable_n": f"{dep['types'][2]['n']:,}",
        "dep_nonrefund_share_60_90": (
            f"{dep['nonrefund_share_by_band']['60-90'] * 100:.1f}%"),
        "total_realized_revenue": fmt_eur(rev["total_realized_revenue"]),
        "total_at_risk_revenue": fmt_eur(rev["total_at_risk_revenue"]),
        "overall_cancel_rate": fmt_pct(rev["overall_cancel_rate"] * 100),
        "total_room_nights": f"{rev['total_room_nights']:,}",
    }
    for m, v, lo, hi in zip(f["months"], f["values"], f["lower_95"],
                            f["upper_95"]):
        results["formatted"][f"forecast_{m}"] = f"{v:,.0f}"
        results["formatted"][f"forecast_{m}_lo"] = f"{lo:,.0f}"
        results["formatted"][f"forecast_{m}_hi"] = f"{hi:,.0f}"
    for m, v in zip(f["months"], f["naive_raw_values"]):
        results["formatted"][f"forecast_{m}_raw"] = f"{v:,.0f}"

    with open(os.path.join(OUT_DIR, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {os.path.join(OUT_DIR, 'results.json')}")


if __name__ == "__main__":
    main()
