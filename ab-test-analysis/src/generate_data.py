#!/usr/bin/env python3
"""Generate the synthetic A/B test dataset for Willow & Oak Home Goods.

Fictional company, synthetic data. Fixed seed (42) so the file regenerates
byte-identically every time. Run from the project root:

    python src/generate_data.py [--output PATH]

Default output is data/ab_test_data.csv.

Design: 40,000 visitors, 50/50 random assignment. The redesigned product
page (treatment) converts at a true 11.5% against 10.0% for the old page
(control) -- a real, detectable lift. Each visitor also gets a pre-period
device type (mobile/desktop) and days since first visit, used later for the
balance check. Revenue is $0 when a visitor does not buy; buyers get a
lognormal order value (mean about $70).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_TOTAL = 40_000
CONTROL_RATE = 0.10
TREATMENT_RATE = 0.115
MOBILE_SHARE = 0.62
TEST_START = "2026-01-05"
TEST_DAYS = 14
# Order values: lognormal with mean ~$70 and sd ~$35.
LOGNORM_MU = 4.137
LOGNORM_SIGMA = 0.472


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    n = N_TOTAL
    # Draw order is fixed so regeneration is identical.
    is_treatment = rng.random(n) < 0.5
    variant = np.where(is_treatment, "treatment", "control")
    device = np.where(rng.random(n) < MOBILE_SHARE, "mobile", "desktop")
    days_since_first_visit = np.minimum(
        rng.exponential(90, n), 365
    ).round().astype(int)
    start = pd.Timestamp(TEST_START)
    minutes = rng.integers(0, TEST_DAYS * 24 * 60, n)
    timestamp = start + pd.to_timedelta(minutes, unit="m")
    p = np.where(is_treatment, TREATMENT_RATE, CONTROL_RATE)
    converted = (rng.random(n) < p).astype(int)
    order_value = rng.lognormal(LOGNORM_MU, LOGNORM_SIGMA, n).round(2)
    revenue = np.where(converted == 1, order_value, 0.0)
    return pd.DataFrame({
        "user_id": [f"U{i + 1:06d}" for i in range(n)],
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M"),
        "variant": variant,
        "device": device,
        "days_since_first_visit": days_since_first_visit,
        "converted": converted,
        "revenue": revenue,
    })


def main():
    parser = argparse.ArgumentParser(
        description="Generate the synthetic A/B test dataset.")
    parser.add_argument("--output", default=None,
                        help="Output CSV path (default: data/ab_test_data.csv)")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = Path(args.output) if args.output else root / "data" / "ab_test_data.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(out, index=False, float_format="%.2f")
    n_c = int((df["variant"] == "control").sum())
    n_t = int((df["variant"] == "treatment").sum())
    print(f"wrote {out} ({len(df)} rows: {n_c} control, {n_t} treatment)")
    print(f"control conversion: "
          f"{df.loc[df['variant'] == 'control', 'converted'].mean():.4f}")
    print(f"treatment conversion: "
          f"{df.loc[df['variant'] == 'treatment', 'converted'].mean():.4f}")


if __name__ == "__main__":
    main()
