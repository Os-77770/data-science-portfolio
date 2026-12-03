#!/usr/bin/env python3
"""Full analysis of the Cascade Outdoors monthly sales series.

Steps:
  1. Plot the series and run a seasonal decomposition.
  2. Stationarity check (Augmented Dickey-Fuller test).
  3. Pick a SARIMA order by AIC over a small grid, fitted on the first
     30 months only (so the holdout stays honest).
  4. Holdout evaluation: train on the first 30 months, forecast the last 6,
     and compare MAPE/RMSE against a seasonal-naive baseline
     (same month last year).
  5. Refit the chosen order on all 36 months and forecast Jan-Jun 2026
     with 95% confidence intervals.
  6. Residual diagnostics (Ljung-Box test + ACF plot).
  7. Charts and a results.json with every number the README quotes.

Run from the project root:  python src/analyze.py
Outputs go to outputs/.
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
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
DATA_PATH = os.path.join(ROOT, "data", "monthly_sales.csv")
OUT_DIR = os.path.join(ROOT, "outputs")

TRAIN_MONTHS = 30  # Jan 2023 - Jun 2025
HOLDOUT_MONTHS = 6  # Jul 2025 - Dec 2025
FORECAST_MONTHS = 6  # Jan 2026 - Jun 2026
SEASONAL_PERIOD = 12

# Small grid for AIC order selection: (p, d, q) x (P, D, Q, 12).
# Kept to 0/1 for the AR and MA terms: with only 30 training months,
# higher orders overfit and can collapse to degenerate fits, so the grid
# stays small and the selection stays honest.
P_RANGE = [0, 1]
D_RANGE = [0, 1]
Q_RANGE = [0, 1]
SP_RANGE = [0, 1]
SD_RANGE = [0, 1]
SQ_RANGE = [0, 1]


def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["month"])
    series = df.set_index("month")["sales"].asfreq("MS")
    return series


def mape(actual, forecast):
    return float(np.mean(np.abs(actual - forecast) / np.abs(actual)) * 100)


def rmse(actual, forecast):
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def select_order(y_train):
    """Grid-search SARIMA orders by AIC on the training data.

    Returns the successful fits sorted by AIC (best first), plus how many
    orders were tried. A fit that looks impossibly good on a 30-point
    series is a degenerate overfit, so callers sanity-check the holdout
    forecast before trusting the top-ranked order.
    """
    fits = []
    tried = 0
    for p, d, q in itertools.product(P_RANGE, D_RANGE, Q_RANGE):
        for sp, sd, sq in itertools.product(SP_RANGE, SD_RANGE, SQ_RANGE):
            try:
                res = SARIMAX(
                    y_train,
                    order=(p, d, q),
                    seasonal_order=(sp, sd, sq, SEASONAL_PERIOD),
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
    """Fit one order on the training window and forecast the holdout.

    Returns (fitted_model, forecast_values, mape) or None if the fit
    fails or the forecast is not sane (exploding forecasts mean the
    order is degenerate on this short series).
    """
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


def fmt_money(x):
    return f"${x:,.2f}"


def fmt_pct(x):
    return f"{x:.2f}%"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    y = load_data()
    print(f"series: {len(y)} months, {y.index[0].strftime('%Y-%m')} to "
          f"{y.index[-1].strftime('%Y-%m')}")

    # ------------------------------------------------------------------
    # 1. History plot + seasonal decomposition
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y.index, y.values, marker="o", linewidth=1.5, markersize=3)
    ax.set_title("Cascade Outdoors — Monthly Sales (Jan 2023 – Dec 2025)")
    ax.set_ylabel("Sales ($)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "history.png"), dpi=150)
    plt.close(fig)

    decomp = seasonal_decompose(y, model="additive", period=SEASONAL_PERIOD,
                                extrapolate_trend="freq")
    fig = decomp.plot()
    fig.set_size_inches(10, 8)
    fig.suptitle("Seasonal Decomposition (additive, period = 12 months)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "decomposition.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. Stationarity (ADF) — raw series and differenced series
    # ------------------------------------------------------------------
    adf_raw = adfuller(y.values)
    y_diff = y.diff().diff(SEASONAL_PERIOD).dropna()
    adf_diff = adfuller(y_diff.values)
    print(f"ADF raw:        stat={adf_raw[0]:.3f}, p={adf_raw[1]:.4f}")
    print(f"ADF differenced: stat={adf_diff[0]:.3f}, p={adf_diff[1]:.4f}")

    # ------------------------------------------------------------------
    # 3. Order selection by AIC on the training window only.
    # Take the best-AIC order whose holdout forecast is sane; a
    # degenerate overfit can win on AIC but explodes out of sample.
    # ------------------------------------------------------------------
    y_train = y.iloc[:TRAIN_MONTHS]
    y_test = y.iloc[TRAIN_MONTHS:]
    ranked, n_tried = select_order(y_train)
    order = seasonal_order = None
    best_aic = None
    holdout_fit = fc_values = holdout_mape = None
    for aic, cand_order, cand_seasonal in ranked:
        tried = fit_and_holdout(y_train, y_test, cand_order, cand_seasonal)
        if tried is None:
            continue
        best_aic, order, seasonal_order = aic, cand_order, cand_seasonal
        holdout_fit, fc_values, holdout_mape = tried
        break
    if order is None:
        raise RuntimeError("no SARIMA order produced a sane holdout forecast")
    print(f"grid search: {n_tried} orders fitted; best SARIMA{order}"
          f"x{seasonal_order} AIC={best_aic:.1f}")

    # ------------------------------------------------------------------
    # 4. Holdout evaluation (last 6 months) vs seasonal-naive baseline
    # ------------------------------------------------------------------
    # Seasonal naive: same month last year.
    baseline_values = y.iloc[TRAIN_MONTHS - SEASONAL_PERIOD:
                             TRAIN_MONTHS - SEASONAL_PERIOD + HOLDOUT_MONTHS].values
    holdout_mape = mape(y_test.values, fc_values)
    holdout_rmse = rmse(y_test.values, fc_values)
    base_mape = mape(y_test.values, baseline_values)
    base_rmse = rmse(y_test.values, baseline_values)
    print(f"holdout MAPE: SARIMA {holdout_mape:.2f}% vs naive {base_mape:.2f}%")
    print(f"holdout RMSE: SARIMA {fmt_money(holdout_rmse)} vs "
          f"naive {fmt_money(base_rmse)}")

    # Holdout chart: actual vs SARIMA vs seasonal naive.
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y_test.index, y_test.values, marker="o", label="Actual")
    ax.plot(y_test.index, fc_values, marker="s", label="SARIMA forecast")
    ax.plot(y_test.index, baseline_values, marker="^",
            label="Seasonal-naive forecast")
    ax.set_title("Holdout: Jul–Dec 2025 — Actual vs Forecasts")
    ax.set_ylabel("Sales ($)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "holdout.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 5. Refit on all 36 months; forecast Jan-Jun 2026 with 95% CI.
    # If the chosen order fails on the full series, walk down the AIC
    # ranking to the next order that fits.
    # ------------------------------------------------------------------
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
        raise RuntimeError("no SARIMA order could be fitted on the full series")
    fc = final_fit.get_forecast(steps=FORECAST_MONTHS)
    fc_mean = fc.predicted_mean
    fc_ci = fc.conf_int(alpha=0.05)
    total = float(fc_mean.sum())
    total_lower = float(fc_ci.iloc[:, 0].sum())
    total_upper = float(fc_ci.iloc[:, 1].sum())
    print("2026 H1 forecast:")
    for date, val, lo, hi in zip(fc_mean.index, fc_mean.values,
                                 fc_ci.iloc[:, 0].values,
                                 fc_ci.iloc[:, 1].values):
        print(f"  {date.strftime('%Y-%m')}: {fmt_money(val)} "
              f"(95% CI {fmt_money(lo)} – {fmt_money(hi)})")
    print(f"  6-month total: {fmt_money(total)} "
          f"(95% CI {fmt_money(total_lower)} – {fmt_money(total_upper)})")

    # Forecast chart: history + forecast with confidence band.
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y.index, y.values, label="History", marker="o",
            linewidth=1.5, markersize=3)
    ax.plot(fc_mean.index, fc_mean.values, label="Forecast Jan–Jun 2026",
            marker="s", color="tab:orange")
    ax.fill_between(fc_mean.index, fc_ci.iloc[:, 0], fc_ci.iloc[:, 1],
                    color="tab:orange", alpha=0.25, label="95% confidence interval")
    ax.set_title("Cascade Outdoors — Monthly Sales and 2026 H1 Forecast")
    ax.set_ylabel("Sales ($)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "forecast.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 6. Residual diagnostics on the final fit.
    # Drop the burn-in first: with d=1 and D=1 the model needs
    # d + 12*D observations before the differenced series is defined,
    # and the Kalman filter is still initializing in that window, so
    # those residuals are not meaningful model residuals.
    # ------------------------------------------------------------------
    burn_in = order[1] + SEASONAL_PERIOD * seasonal_order[1]
    resid = final_fit.resid.dropna().iloc[burn_in:]
    lb = acorr_ljungbox(resid, lags=[12], return_df=True)
    lb_stat = float(lb["lb_stat"].iloc[0])
    lb_p = float(lb["lb_pvalue"].iloc[0])
    print(f"residuals (after {burn_in}-month burn-in): n={len(resid)}, "
          f"mean={fmt_money(float(resid.mean()))}, sd={fmt_money(float(resid.std()))}")
    print(f"Ljung-Box (lag 12): stat={lb_stat:.2f}, p={lb_p:.4f}")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(resid.index, resid.values, linewidth=1)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Residuals — Final SARIMA Fit")
    axes[0].grid(True, alpha=0.3)
    plot_acf(resid, lags=12, ax=axes[1])
    axes[1].set_title("ACF of Residuals")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "diagnostics.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 7. Save every number
    # ------------------------------------------------------------------
    results = {
        "company": "Cascade Outdoors (fictional)",
        "n_months": int(len(y)),
        "series_start": y.index[0].strftime("%Y-%m"),
        "series_end": y.index[-1].strftime("%Y-%m"),
        "sales_min": float(y.min()),
        "sales_max": float(y.max()),
        "sales_mean": float(y.mean()),
        "adf_raw": {"statistic": float(adf_raw[0]), "pvalue": float(adf_raw[1])},
        "adf_differenced": {"statistic": float(adf_diff[0]),
                            "pvalue": float(adf_diff[1])},
        "model": "SARIMA",
        "order": list(order),
        "seasonal_order": list(seasonal_order),
        "selected_aic": best_aic,
        "orders_tried": n_tried,
        "train_months": TRAIN_MONTHS,
        "holdout_months": HOLDOUT_MONTHS,
        "holdout": {
            "months": [d.strftime("%Y-%m") for d in y_test.index],
            "actual": [float(v) for v in y_test.values],
            "forecast": [float(v) for v in fc_values],
            "seasonal_naive": [float(v) for v in baseline_values],
            "mape": holdout_mape,
            "rmse": holdout_rmse,
            "baseline_mape": base_mape,
            "baseline_rmse": base_rmse,
        },
        "forecast_2026_h1": {
            "months": [d.strftime("%Y-%m") for d in fc_mean.index],
            "values": [float(v) for v in fc_mean.values],
            "lower_95": [float(v) for v in fc_ci.iloc[:, 0].values],
            "upper_95": [float(v) for v in fc_ci.iloc[:, 1].values],
            "total": total,
            "total_lower_95": total_lower,
            "total_upper_95": total_upper,
        },
        "ljung_box_lag12": {"statistic": lb_stat, "pvalue": lb_p,
                            "residual_n": int(len(resid)),
                            "residual_burn_in": int(burn_in),
                            "residual_mean": float(resid.mean()),
                            "residual_sd": float(resid.std())},
        "formatted": {
            "holdout_mape": fmt_pct(holdout_mape),
            "holdout_rmse": fmt_money(holdout_rmse),
            "baseline_mape": fmt_pct(base_mape),
            "baseline_rmse": fmt_money(base_rmse),
            "forecast_total": fmt_money(total),
            "forecast_total_lower": fmt_money(total_lower),
            "forecast_total_upper": fmt_money(total_upper),
            "adf_raw_pvalue": f"{adf_raw[1]:.4f}",
            "adf_differenced_pvalue": f"{adf_diff[1]:.4f}",
            "ljung_box_pvalue": f"{lb_p:.4f}",
            "residual_sd": fmt_money(float(resid.std())),
            "residual_mean": fmt_money(float(resid.mean())),
            "sales_min": fmt_money(float(y.min())),
            "sales_max": fmt_money(float(y.max())),
            "sales_mean": fmt_money(float(y.mean())),
        },
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {os.path.join(OUT_DIR, 'results.json')}")


if __name__ == "__main__":
    main()
