#!/usr/bin/env python3
"""Load the Kaggle Hotel Booking Demand data and build the analysis tables.

Input:  data/hotel_bookings.csv — the public Kaggle Hotel Booking Demand
        dataset (Antonio, Almeida & Nunes 2019), 119,390 bookings from two
        hotels in Portugal (City Hotel, Resort Hotel), arrivals Jul 2015 –
        Aug 2017. Obtained via the TidyTuesday mirror of the same file
        (rfordatascience/tidytuesday, 2020-02-11), which republishes the
        Kaggle CSV unchanged.

Cleaning decisions (each is explicit so the results can be reproduced):
  * arrival_date is rebuilt from arrival_date_year / arrival_date_month /
    arrival_date_day_of_month.
  * room_nights = stays_in_weekend_nights + stays_in_week_nights.
  * children has 4 missing values; filled with 0 (a booking with no
    children recorded).
  * A booking is "realized" when reservation_status is Check-Out.
    is_canceled is 1 for Canceled and No-Show bookings.
  * For the price-elasticity sample I keep only bookings with
    0 < ADR <= 500. ADR of 0 or below (1,960 bookings, mostly
    complimentary stays) is not a market price, and ADR above 500
    (276 bookings, up to 5,400) is a handful of extreme outliers that
    would dominate a mean. The dropped rows are counted and reported.

Outputs:
  * data/monthly_demand.csv — one row per month (overall + per hotel):
    bookings, realized room-nights, mean ADR, realized revenue and
    revenue at risk from cancellations.
  * data/monthly_panel.csv — one row per month x hotel for the
    elasticity regression: log room-nights, log ADR, mean lead time,
    online-TA share.
  * data/adr_bands.csv — cancellation rate and revenue by ADR band.

Run from the project root:  python src/prepare_data.py
"""

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
DATA_PATH = os.path.join(ROOT, "data", "hotel_bookings.csv")
OUT_DIR = os.path.join(ROOT, "data")

ADR_MIN = 0.0      # keep ADR strictly above this
ADR_MAX = 500.0    # keep ADR at or below this (extreme-outlier cut)
ADR_BANDS = [0, 60, 90, 120, 160, 500]
ADR_BAND_LABELS = ["under 60", "60-90", "90-120", "120-160", "160-500"]


def load_raw():
    df = pd.read_csv(DATA_PATH)
    df["arrival_date"] = pd.to_datetime(
        dict(year=df["arrival_date_year"],
             month=pd.to_datetime(df["arrival_date_month"],
                                  format="%B").dt.month,
             day=df["arrival_date_day_of_month"]))
    df["room_nights"] = (df["stays_in_weekend_nights"]
                         + df["stays_in_week_nights"])
    df["children"] = df["children"].fillna(0)
    df["month"] = df["arrival_date"].dt.to_period("M").dt.to_timestamp()
    df["is_realized"] = (df["reservation_status"] == "Check-Out").astype(int)
    df["revenue"] = df["adr"] * df["room_nights"]
    return df


def main():
    df = load_raw()
    n_raw = len(df)
    print(f"raw bookings: {n_raw}")
    print(f"columns: {len(df.columns)}")
    print(f"hotels: {df['hotel'].value_counts().to_dict()}")
    print(f"arrival months: {df['month'].min().strftime('%Y-%m')} to "
          f"{df['month'].max().strftime('%Y-%m')} "
          f"({df['month'].nunique()} months)")
    status = df["reservation_status"].value_counts().to_dict()
    print(f"reservation_status: {status}")
    assert (status["Check-Out"] + status["Canceled"]
            + status["No-Show"] == n_raw), "status counts do not sum to total"
    assert int(df["is_canceled"].sum()) == status["Canceled"] \
        + status["No-Show"], "is_canceled does not match Canceled + No-Show"

    # --- elasticity sample: drop non-positive ADR and extreme outliers ---
    bad_adr = df[(df["adr"] <= ADR_MIN) | (df["adr"] > ADR_MAX)]
    print(f"dropped from elasticity sample: {len(bad_adr)} bookings "
          f"with ADR <= {ADR_MIN:.0f} or ADR > {ADR_MAX:.0f} "
          f"({len(bad_adr) / n_raw * 100:.2f}%)")
    panel_df = df[(df["adr"] > ADR_MIN) & (df["adr"] <= ADR_MAX)].copy()

    # --- monthly demand table (overall + per hotel), all bookings ---
    rows = []
    for (month, hotel), g in df.groupby(["month", "hotel"]):
        realized = g[g["reservation_status"] == "Check-Out"]
        canceled = g[g["reservation_status"] == "Canceled"]
        rows.append({
            "month": month,
            "hotel": hotel,
            "bookings": len(g),
            "checked_out": int((g["reservation_status"] == "Check-Out").sum()),
            "canceled": int((g["reservation_status"] == "Canceled").sum()),
            "no_show": int((g["reservation_status"] == "No-Show").sum()),
            "room_nights": int(realized["room_nights"].sum()),
            "room_nights_booked": int(g["room_nights"].sum()),
            "mean_adr": float(g["adr"].mean()),
            "mean_adr_realized": float(realized["adr"].mean()),
            "realized_revenue": float(realized["revenue"].sum()),
            "at_risk_revenue": float(canceled["revenue"].sum()),
        })
    monthly = pd.DataFrame(rows).sort_values(["month", "hotel"])
    # overall row per month
    overall = (monthly.groupby("month")
               .agg(bookings=("bookings", "sum"),
                    checked_out=("checked_out", "sum"),
                    canceled=("canceled", "sum"),
                    no_show=("no_show", "sum"),
                    room_nights=("room_nights", "sum"),
                    room_nights_booked=("room_nights_booked", "sum"),
                    mean_adr=("mean_adr", "mean"),
                    realized_revenue=("realized_revenue", "sum"),
                    at_risk_revenue=("at_risk_revenue", "sum"))
               .reset_index())
    # mean ADR overall must be booking-weighted, not the mean of hotel means
    overall_adr = (df.groupby("month")["adr"].mean().rename("mean_adr_w")
                   .reset_index())
    overall = overall.drop(columns=["mean_adr"]).merge(
        overall_adr, on="month")
    overall = overall.rename(columns={"mean_adr_w": "mean_adr"})
    overall["hotel"] = "Overall"
    cols = ["month", "hotel", "bookings", "checked_out", "canceled",
            "no_show", "room_nights", "room_nights_booked", "mean_adr",
            "realized_revenue", "at_risk_revenue"]
    monthly = pd.concat([monthly[cols], overall[cols]],
                        ignore_index=True).sort_values(["month", "hotel"])
    monthly.to_csv(os.path.join(OUT_DIR, "monthly_demand.csv"),
                   index=False, float_format="%.2f")
    print(f"monthly_demand.csv: {len(monthly)} rows "
          f"({monthly['month'].nunique()} months x 3 series)")

    # --- monthly panel for the elasticity regression (per hotel) ---
    panel_rows = []
    for (month, hotel), g in panel_df.groupby(["month", "hotel"]):
        realized = g[g["reservation_status"] == "Check-Out"]
        panel_rows.append({
            "month": month,
            "hotel": hotel,
            "n_bookings": len(g),
            "room_nights": int(realized["room_nights"].sum()),
            "bookings_realized": int(len(realized)),
            "mean_adr": float(g["adr"].mean()),
            "mean_lead_time": float(g["lead_time"].mean()),
            "share_online_ta": float(
                (g["market_segment"] == "Online TA").mean()),
            "share_direct": float(
                (g["market_segment"] == "Direct").mean()),
            "cancel_rate": float(g["is_canceled"].mean()),
        })
    panel = pd.DataFrame(panel_rows).sort_values(["month", "hotel"])
    panel["log_demand"] = np.log(panel["room_nights"])
    panel["log_adr"] = np.log(panel["mean_adr"])
    panel["calendar_month"] = panel["month"].dt.month
    panel["t"] = np.arange(len(panel)) // 2  # month index 0..25
    panel.to_csv(os.path.join(OUT_DIR, "monthly_panel.csv"),
                 index=False, float_format="%.4f")
    print(f"monthly_panel.csv: {len(panel)} rows "
          f"({panel['month'].nunique()} months x 2 hotels)")

    # --- cancellation rate and revenue by ADR band (elasticity sample) ---
    panel_df["adr_band"] = pd.cut(panel_df["adr"], bins=ADR_BANDS,
                                  labels=ADR_BAND_LABELS)
    band_rows = []
    for band, g in panel_df.groupby("adr_band", observed=True):
        realized = g[g["reservation_status"] == "Check-Out"]
        canceled = g[g["reservation_status"] == "Canceled"]
        no_dep = g[g["deposit_type"] == "No Deposit"]
        band_rows.append({
            "adr_band": str(band),
            "n_bookings": len(g),
            "cancel_rate": float(g["is_canceled"].mean()),
            "cancel_rate_no_deposit": float(no_dep["is_canceled"].mean())
            if len(no_dep) else float("nan"),
            "n_no_deposit": len(no_dep),
            "mean_lead_time": float(g["lead_time"].mean()),
            "mean_adr": float(g["adr"].mean()),
            "realized_revenue": float(realized["revenue"].sum()),
            "at_risk_revenue": float(canceled["revenue"].sum()),
        })
    bands = pd.DataFrame(band_rows)
    bands.to_csv(os.path.join(OUT_DIR, "adr_bands.csv"),
                 index=False, float_format="%.4f")
    print(f"adr_bands.csv: {len(bands)} bands")
    print(bands[["adr_band", "n_bookings", "cancel_rate",
                 "cancel_rate_no_deposit"]].to_string(index=False))

    total_realized = float(df[df["reservation_status"] == "Check-Out"]
                           ["revenue"].sum())
    total_at_risk = float(df[df["reservation_status"] == "Canceled"]
                          ["revenue"].sum())
    print(f"total realized revenue: ${total_realized:,.2f}")
    print(f"total revenue at risk from cancellations: "
          f"${total_at_risk:,.2f}")
    print(f"overall cancellation rate: "
          f"{df['is_canceled'].mean() * 100:.2f}%")


if __name__ == "__main__":
    main()
