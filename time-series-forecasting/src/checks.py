#!/usr/bin/env python3
"""Verification for the Cascade Outdoors time-series project.

Checks (each prints PASS/FAIL; exits non-zero if any fails):
  (a) Regenerating the data with seed 42 produces a byte-identical CSV.
  (b) Holdout MAPE is below 10% AND better than the seasonal-naive
      baseline. Recomputed independently by refitting the selected
      SARIMA order on the 30-month training window, so a stale
      results.json cannot pass.
  (c) The 2026 H1 forecast has exactly 6 periods, each with a 95%
      confidence interval, and the totals equal the sums of the parts.
  (d) Every headline number quoted in the README matches the computed
      outputs in results.json exactly (same formatting, same value).

Run from the project root:  python src/checks.py
"""

import json
import os
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)

import generate_data
from analyze import load_data, mape, rmse

RESULTS_PATH = os.path.join(ROOT, "outputs", "results.json")
DATA_PATH = os.path.join(ROOT, "data", "monthly_sales.csv")
README_PATH = os.path.join(ROOT, "README.md")

failures = []


def check(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def fmt_money(x):
    return f"${x:,.2f}"


def fmt_pct(x):
    return f"{x:.2f}%"


def main():
    with open(RESULTS_PATH) as f:
        results = json.load(f)
    with open(README_PATH) as f:
        readme = f.read()

    # ------------------------------------------------------------------
    # (a) Seed-42 regeneration is byte-identical.
    # ------------------------------------------------------------------
    df = generate_data.generate()
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tmp:
        tmp_path = tmp.name
    df.to_csv(tmp_path, index=False, float_format="%.2f")
    with open(tmp_path, "rb") as f:
        regenerated = f.read()
    with open(DATA_PATH, "rb") as f:
        saved = f.read()
    os.unlink(tmp_path)
    check("(a) seed-42 regeneration is byte-identical",
          regenerated == saved,
          f"{len(saved)} bytes" if regenerated == saved
          else "regenerated file differs from data/monthly_sales.csv")

    # The CSV itself is well formed: 36 months, two columns.
    check("(a) data has 36 months and columns month, sales",
          list(df.columns) == ["month", "sales"] and len(df) == 36,
          f"{len(df)} rows, columns {list(df.columns)}")

    # ------------------------------------------------------------------
    # (b) Holdout MAPE < 10% and better than the seasonal-naive baseline.
    # Recomputed by refitting the selected order on the training window.
    # ------------------------------------------------------------------
    holdout = results["holdout"]
    order = tuple(results["order"])
    seasonal_order = tuple(results["seasonal_order"])
    y = load_data()
    y_train = y.iloc[: results["train_months"]]
    y_test = y.iloc[results["train_months"]:]
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    refit = SARIMAX(y_train, order=order,
                    seasonal_order=seasonal_order).fit(disp=False)
    recomputed_fc = refit.get_forecast(
        steps=results["holdout_months"]).predicted_mean.values
    recomputed_mape = mape(y_test.values, recomputed_fc)
    recomputed_rmse = rmse(y_test.values, recomputed_fc)
    check("(b) recomputed holdout MAPE matches results.json",
          abs(recomputed_mape - holdout["mape"]) < 0.01
          and abs(recomputed_rmse - holdout["rmse"]) < 0.01,
          f"recomputed MAPE {recomputed_mape:.2f}% vs "
          f"recorded {holdout['mape']:.2f}%")
    check("(b) holdout MAPE below 10%",
          holdout["mape"] < 10.0,
          f"MAPE {holdout['mape']:.2f}%")
    check("(b) holdout MAPE beats seasonal-naive baseline",
          holdout["mape"] < holdout["baseline_mape"],
          f"SARIMA {holdout['mape']:.2f}% vs naive "
          f"{holdout['baseline_mape']:.2f}%")
    check("(b) holdout RMSE beats seasonal-naive baseline",
          holdout["rmse"] < holdout["baseline_rmse"],
          f"SARIMA {fmt_money(holdout['rmse'])} vs naive "
          f"{fmt_money(holdout['baseline_rmse'])}")

    # ------------------------------------------------------------------
    # (c) Six forecast periods, each with a 95% confidence interval.
    # ------------------------------------------------------------------
    fc = results["forecast_2026_h1"]
    n = len(fc["months"])
    check("(c) forecast has exactly 6 periods",
          n == 6 and len(fc["values"]) == 6
          and len(fc["lower_95"]) == 6 and len(fc["upper_95"]) == 6,
          f"{n} periods: {', '.join(fc['months'])}")
    intervals_ok = all(
        np.isfinite(v) and np.isfinite(lo) and np.isfinite(hi)
        and lo <= v <= hi
        for v, lo, hi in zip(fc["values"], fc["lower_95"], fc["upper_95"])
    )
    check("(c) every forecast has a finite 95% interval containing it",
          intervals_ok)
    check("(c) forecast total equals the sum of the monthly values",
          abs(fc["total"] - sum(fc["values"])) < 0.01
          and abs(fc["total_lower_95"] - sum(fc["lower_95"])) < 0.01
          and abs(fc["total_upper_95"] - sum(fc["upper_95"])) < 0.01,
          f"total {fmt_money(fc['total'])}")

    # ------------------------------------------------------------------
    # (d) README numbers match the computed outputs exactly.
    # ------------------------------------------------------------------
    expected = [
        ("holdout MAPE", fmt_pct(holdout["mape"])),
        ("holdout RMSE", fmt_money(holdout["rmse"])),
        ("baseline MAPE", fmt_pct(holdout["baseline_mape"])),
        ("baseline RMSE", fmt_money(holdout["baseline_rmse"])),
        ("forecast total", fmt_money(fc["total"])),
        ("forecast total lower 95%", fmt_money(fc["total_lower_95"])),
        ("forecast total upper 95%", fmt_money(fc["total_upper_95"])),
        ("ADF raw p-value", f"{results['adf_raw']['pvalue']:.4f}"),
        ("ADF differenced p-value",
         f"{results['adf_differenced']['pvalue']:.4f}"),
        ("Ljung-Box p-value",
         f"{results['ljung_box_lag12']['pvalue']:.4f}"),
        ("sales minimum", fmt_money(results["sales_min"])),
        ("sales maximum", fmt_money(results["sales_max"])),
        ("sales mean", fmt_money(results["sales_mean"])),
        ("residual sd",
         fmt_money(results["ljung_box_lag12"]["residual_sd"])),
        ("selected AIC", f"{results['selected_aic']:.1f}"),
        ("model order",
         f"SARIMA({', '.join(str(v) for v in results['order'])})"
         f"x({', '.join(str(v) for v in results['seasonal_order'])})"),
    ]
    for month, value, lo, hi in zip(fc["months"], fc["values"],
                                    fc["lower_95"], fc["upper_95"]):
        expected.append((f"forecast {month}", fmt_money(value)))
        expected.append((f"forecast {month} lower 95%", fmt_money(lo)))
        expected.append((f"forecast {month} upper 95%", fmt_money(hi)))

    all_found = True
    missing = []
    for label, text in expected:
        if text not in readme:
            all_found = False
            missing.append(f"{label} ({text})")
    check("(d) every README number matches results.json",
          all_found,
          f"{len(expected)} numbers checked"
          + ("" if all_found else f"; missing: {', '.join(missing)}"))

    print()
    if failures:
        print(f"FAILED: {len(failures)} check(s): {', '.join(failures)}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
