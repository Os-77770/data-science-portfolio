#!/usr/bin/env python3
"""Generate the synthetic monthly sales series for Cascade Outdoors.

Cascade Outdoors is a fictional outdoor-gear retailer. The series runs
January 2023 - December 2025 (36 months) and is built from three parts:

  * a steady upward trend (the business is growing),
  * a fixed annual seasonal pattern (summer peak, winter low),
  * random month-to-month noise.

The random seed is fixed (42), so running this script always produces the
exact same file. Output: data/monthly_sales.csv with columns month, sales.
"""

import os

import numpy as np
import pandas as pd

SEED = 42
START = "2023-01-01"
N_MONTHS = 36

# Trend: the business grows from about $118k/month to about $178k/month.
TREND_START = 118_000
TREND_PER_MONTH = 1_700

# Seasonal offset by calendar month ($). Outdoor gear sells best in the
# summer (hiking/camping season) and slowest in deep winter. These are
# centred in the code below so they average to zero over a full year.
SEASONAL = {
    1: -32_000,  # January
    2: -28_000,  # February
    3: -12_000,  # March
    4: 2_000,    # April
    5: 18_000,   # May
    6: 32_000,   # June
    7: 38_000,   # July
    8: 34_000,   # August
    9: 14_000,   # September
    10: 4_000,   # October
    11: -8_000,  # November
    12: -18_000,  # December
}

# Month-to-month noise (standard deviation, $).
NOISE_SD = 8_000


def generate(seed=SEED):
    """Build the series and return it as a DataFrame."""
    rng = np.random.default_rng(seed)
    months = pd.date_range(START, periods=N_MONTHS, freq="MS")
    m = np.arange(N_MONTHS)

    trend = TREND_START + TREND_PER_MONTH * m

    seasonal_raw = np.array([SEASONAL[month.month] for month in months],
                            dtype=float)
    seasonal = seasonal_raw - seasonal_raw.mean()

    noise = rng.normal(0, NOISE_SD, N_MONTHS)

    sales = trend + seasonal + noise
    return pd.DataFrame({
        "month": months.strftime("%Y-%m"),
        "sales": np.round(sales, 2),
    })


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "monthly_sales.csv")
    df = generate()
    df.to_csv(out_path, index=False, float_format="%.2f")
    print(f"wrote {out_path} ({len(df)} months)")
    print(f"sales range: ${df['sales'].min():,.2f} - ${df['sales'].max():,.2f}")


if __name__ == "__main__":
    main()
