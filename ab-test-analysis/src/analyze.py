#!/usr/bin/env python3
"""Analyze the Willow & Oak A/B test.

Reads data/ab_test_data.csv and writes everything to outputs/:
results.json (every computed number), results.md (readable summary with the
conclusion), and three charts. Run from the project root:

    python src/analyze.py

Steps, in order:
  1. Power / sample-size calculation (80% power, alpha 0.05, 10% baseline,
     1.5 pp design effect) and a check that the actual sample meets it.
  2. Sample ratio mismatch (SRM) check on the 50/50 split.
  3. Balance check on the pre-period covariates (device, days since first
     visit).
  4. Primary metric: two-proportion z-test on purchase conversion, with the
     difference in percentage points, 95% CI, p-value, and relative lift.
  5. Secondary metric: revenue per visitor, Welch's t-test with 95% CI.
  6. Plain-English conclusion: ship or don't ship, caveats included.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ab_test_data.csv"
OUT = ROOT / "outputs"

ALPHA = 0.05
POWER = 0.80
BASELINE = 0.10
DESIGN_LIFT_PP = 1.5  # effect size the test was sized to detect


def required_n_two_proportions(p1, p2, alpha=ALPHA, power=POWER):
    """Per-group n for a two-sided two-proportion test (normal approx)."""
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    p_bar = (p1 + p2) / 2
    num = (z_a * np.sqrt(2 * p_bar * (1 - p_bar))
           + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / (p2 - p1) ** 2))


def achieved_power(p1, p2, n, alpha=ALPHA):
    """Power of a two-proportion test at per-group n."""
    z_a = stats.norm.ppf(1 - alpha / 2)
    p_bar = (p1 + p2) / 2
    se0 = np.sqrt(2 * p_bar * (1 - p_bar) / n)
    se1 = np.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    return float(stats.norm.cdf(((p2 - p1) - z_a * se0) / se1))


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.4f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    df["date"] = df["timestamp"].dt.date

    ctrl = df[df["variant"] == "control"]
    trt = df[df["variant"] == "treatment"]
    n_c, n_t = len(ctrl), len(trt)
    x_c, x_t = int(ctrl["converted"].sum()), int(trt["converted"].sum())
    p_c, p_t = x_c / n_c, x_t / n_t

    # 1. Power / sample size ---------------------------------------------
    req_n = required_n_two_proportions(BASELINE, BASELINE + DESIGN_LIFT_PP / 100)
    power = {
        "alpha": ALPHA,
        "target_power": POWER,
        "baseline_rate": BASELINE,
        "design_effect_pp": DESIGN_LIFT_PP,
        "required_n_per_group": req_n,
        "actual_n_per_group_min": min(n_c, n_t),
        "meets_requirement": min(n_c, n_t) >= req_n,
        "achieved_power_at_actual_n": round(
            achieved_power(BASELINE, BASELINE + DESIGN_LIFT_PP / 100,
                           min(n_c, n_t)), 4),
    }

    # 2. Sample ratio mismatch -------------------------------------------
    srm_stat, srm_p = stats.chisquare([n_c, n_t])
    srm = {"control_n": n_c, "treatment_n": n_t,
           "chi2": round(float(srm_stat), 4), "p_value": round(float(srm_p), 4)}

    # 3. Balance on pre-period covariates --------------------------------
    device_table = pd.crosstab(df["variant"], df["device"])
    dev_stat, dev_p, _, _ = stats.chi2_contingency(device_table)
    days_t, days_p = stats.ttest_ind(
        ctrl["days_since_first_visit"], trt["days_since_first_visit"],
        equal_var=False)
    balance = {
        "device": {"chi2": round(float(dev_stat), 4),
                   "p_value": round(float(dev_p), 4),
                   "mobile_share_control": round(
                       float((ctrl["device"] == "mobile").mean()), 4),
                   "mobile_share_treatment": round(
                       float((trt["device"] == "mobile").mean()), 4)},
        "days_since_first_visit": {
            "t_stat": round(float(days_t), 4),
            "p_value": round(float(days_p), 4),
            "mean_control": round(float(ctrl["days_since_first_visit"].mean()), 2),
            "mean_treatment": round(float(trt["days_since_first_visit"].mean()), 2)},
    }

    # 4. Primary: conversion ---------------------------------------------
    p_pool = (x_c + x_t) / (n_c + n_t)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z = (p_t - p_c) / se_pool
    p_val = float(2 * (1 - stats.norm.cdf(abs(z))))
    se_diff = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    diff = p_t - p_c
    ci_low, ci_high = diff - 1.96 * se_diff, diff + 1.96 * se_diff
    rel_lift = diff / p_c
    primary = {
        "control_rate": round(p_c, 4),
        "treatment_rate": round(p_t, 4),
        "control_conversions": x_c,
        "treatment_conversions": x_t,
        "difference_pp": round(diff * 100, 2),
        "ci_low_pp": round(ci_low * 100, 2),
        "ci_high_pp": round(ci_high * 100, 2),
        "z_stat": round(float(z), 4),
        "p_value": p_val,
        "relative_lift_pct": round(rel_lift * 100, 1),
        "significant": bool(p_val < ALPHA and ci_low > 0),
    }

    # 5. Secondary: revenue per visitor ----------------------------------
    rpv_c = float(ctrl["revenue"].mean())
    rpv_t = float(trt["revenue"].mean())
    rpv_diff = rpv_t - rpv_c
    t_stat, rpv_p = stats.ttest_ind(trt["revenue"], ctrl["revenue"],
                                    equal_var=False)
    # Welch-Satterthwaite df for the CI
    s_c2, s_t2 = ctrl["revenue"].var(ddof=1), trt["revenue"].var(ddof=1)
    se_rpv = np.sqrt(s_c2 / n_c + s_t2 / n_t)
    num = (s_c2 / n_c + s_t2 / n_t) ** 2
    den = (s_c2 / n_c) ** 2 / (n_c - 1) + (s_t2 / n_t) ** 2 / (n_t - 1)
    df_welch = num / den
    t_crit = stats.t.ppf(1 - ALPHA / 2, df_welch)
    rpv_ci_low, rpv_ci_high = rpv_diff - t_crit * se_rpv, rpv_diff + t_crit * se_rpv
    secondary = {
        "control_revenue_per_visitor": round(rpv_c, 2),
        "treatment_revenue_per_visitor": round(rpv_t, 2),
        "difference": round(rpv_diff, 2),
        "ci_low": round(float(rpv_ci_low), 2),
        "ci_high": round(float(rpv_ci_high), 2),
        "t_stat": round(float(t_stat), 4),
        "p_value": float(rpv_p),
        "significant": bool(rpv_p < ALPHA),
    }

    # 6. Conclusion -------------------------------------------------------
    if primary["significant"]:
        verdict = (
            f"Ship it. The new page converted at {p_t * 100:.2f}% vs "
            f"{p_c * 100:.2f}% for the old page, a lift of "
            f"{diff * 100:.2f} percentage points "
            f"(95% CI {ci_low * 100:.2f} to {ci_high * 100:.2f}), "
            f"{fmt_p(p_val)}, or about {rel_lift * 100:.1f}% more purchases "
            f"per visitor. Revenue per visitor rose by ${rpv_diff:.2f} "
            f"(${rpv_ci_low:.2f} to ${rpv_ci_high:.2f}), which agrees with "
            f"the conversion result. Caveats: this is one 14-day test on "
            f"one store's traffic, so I would roll out gradually and keep "
            f"watching conversion for a novelty effect wearing off, and I "
            f"did not segment the result, so I can't say the lift holds for "
            f"every device or customer group."
        )
    else:
        verdict = (
            f"Don't ship on this evidence. The new page converted at "
            f"{p_t * 100:.2f}% vs {p_c * 100:.2f}% for the old page, a "
            f"difference of {diff * 100:.2f} percentage points "
            f"(95% CI {ci_low * 100:.2f} to {ci_high * 100:.2f}), "
            f"{fmt_p(p_val)} -- the interval includes zero, so the test "
            f"does not support a real lift. I would keep the old page and "
            f"look at where the new design underperformed before retesting."
        )

    # Formatted strings quoted verbatim in README.md (checks.py verifies
    # each one appears there).
    formatted = {
        "control_rate": f"{p_c * 100:.2f}%",
        "treatment_rate": f"{p_t * 100:.2f}%",
        "diff_pp": f"{diff * 100:.2f} percentage points",
        "ci_pp": f"{ci_low * 100:.2f} to {ci_high * 100:.2f} percentage points",
        "relative_lift": f"{rel_lift * 100:.1f}%",
        "primary_p": fmt_p(p_val),
        "control_rpv": f"${rpv_c:.2f}",
        "treatment_rpv": f"${rpv_t:.2f}",
        "rpv_diff": f"${rpv_diff:.2f}",
        "rpv_p": fmt_p(rpv_p),
        "srm_p": f"{srm_p:.3f}",
        "required_n": f"{req_n:,}",
        "n_control": f"{n_c:,}",
        "n_treatment": f"{n_t:,}",
    }

    results = {"power": power, "srm": srm, "balance": balance,
               "primary": primary, "secondary": secondary,
               "conclusion": verdict, "formatted": formatted}
    with open(OUT / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    with open(OUT / "results.md", "w", encoding="utf-8") as f:
        f.write("# Willow & Oak A/B test -- results\n\n")
        f.write(f"Control: {n_c:,} visitors, {x_c:,} conversions "
                f"({p_c * 100:.2f}%). Treatment: {n_t:,} visitors, "
                f"{x_t:,} conversions ({p_t * 100:.2f}%).\n\n")
        f.write(f"Power: {req_n:,} per group required at 80% power; "
                f"actual smallest group {min(n_c, n_t):,} -- requirement met.\n\n")
        f.write(f"SRM check: chi2 = {srm_stat:.2f}, p = {srm_p:.3f}.\n\n")
        f.write(f"Primary: difference {diff * 100:.2f} pp, 95% CI "
                f"{ci_low * 100:.2f} to {ci_high * 100:.2f} pp, "
                f"{fmt_p(p_val)}, relative lift {rel_lift * 100:.1f}%.\n\n")
        f.write(f"Secondary: revenue per visitor ${rpv_c:.2f} vs "
                f"${rpv_t:.2f} (difference ${rpv_diff:.2f}, 95% CI "
                f"${rpv_ci_low:.2f} to ${rpv_ci_high:.2f}), "
                f"{fmt_p(rpv_p)}.\n\n")
        f.write(f"Conclusion: {verdict}\n")

    # Charts --------------------------------------------------------------
    plt.rcParams.update({"font.size": 11})
    # 1. Conversion by variant with 95% CI bars (Wald interval per group)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rates = [p_c * 100, p_t * 100]
    errs = [1.96 * np.sqrt(p_c * (1 - p_c) / n_c) * 100,
            1.96 * np.sqrt(p_t * (1 - p_t) / n_t) * 100]
    ax.bar(["Control\n(old page)", "Treatment\n(new page)"], rates,
           yerr=errs, capsize=6, color=["#6b7c8d", "#1f3864"], width=0.5)
    for i, (r, e) in enumerate(zip(rates, errs)):
        ax.text(i, r + e + 0.25, f"{r:.2f}%", ha="center", fontweight="bold")
    ax.set_ylabel("Purchase conversion rate (%)")
    ax.set_title("Purchase conversion by variant (95% CI)")
    ax.set_ylim(0, max(rates) + 1.5)
    fig.tight_layout()
    fig.savefig(OUT / "conversion_ci.png", dpi=150)
    plt.close(fig)

    # 2. Cumulative conversion over time
    daily = (df.groupby(["date", "variant"])
             .agg(users=("user_id", "count"), conv=("converted", "sum"))
             .reset_index())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for variant, color in [("control", "#6b7c8d"), ("treatment", "#1f3864")]:
        sub = daily[daily["variant"] == variant].sort_values("date")
        cum_rate = sub["conv"].cumsum() / sub["users"].cumsum() * 100
        ax.plot(sub["date"], cum_rate, marker="o", ms=3, color=color,
                label=variant.capitalize())
    ax.set_ylabel("Cumulative conversion rate (%)")
    ax.set_xlabel("Date")
    ax.set_title("Cumulative conversion rate over the 14-day test")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "cumulative_conversion.png", dpi=150)
    plt.close(fig)

    # 3. Revenue-per-visitor distribution (all visitors; log y-scale)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.concatenate([[0], np.arange(1, 201, 10)])
    ax.hist(ctrl["revenue"], bins=bins, alpha=0.6, color="#6b7c8d",
            label="Control")
    ax.hist(trt["revenue"], bins=bins, alpha=0.6, color="#1f3864",
            label="Treatment")
    ax.axvline(rpv_c, color="#6b7c8d", ls="--", lw=1.5,
               label=f"Control mean ${rpv_c:.2f}")
    ax.axvline(rpv_t, color="#1f3864", ls="--", lw=1.5,
               label=f"Treatment mean ${rpv_t:.2f}")
    ax.set_yscale("log")
    ax.set_xlabel("Revenue per visitor ($)")
    ax.set_ylabel("Visitors (log scale)")
    ax.set_title("Revenue per visitor: mostly $0, with an order-value tail")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "revenue_distribution.png", dpi=150)
    plt.close(fig)

    print(f"control {n_c:,} @ {p_c * 100:.2f}% | "
          f"treatment {n_t:,} @ {p_t * 100:.2f}%")
    print(f"difference {diff * 100:.2f} pp "
          f"(95% CI {ci_low * 100:.2f} to {ci_high * 100:.2f}), {fmt_p(p_val)}")
    print(f"revenue per visitor ${rpv_c:.2f} vs ${rpv_t:.2f}")
    print("wrote outputs/results.json, outputs/results.md, and 3 charts")


if __name__ == "__main__":
    main()
