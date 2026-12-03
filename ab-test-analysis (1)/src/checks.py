#!/usr/bin/env python3
"""Verification checks for the A/B test project.

Each check prints PASS or FAIL and the script exits non-zero if any fail.
Run from the project root:

    python src/checks.py

Checks:
  (a) regenerating the data with seed 42 produces a byte-identical CSV.
  (b) the SRM chi-square p-value is above 0.05 (no sample ratio mismatch).
  (c) the true effect is recovered: the conversion difference CI excludes
      zero and the p-value is below 0.05.
  (d) the power calculation's required n per group is met by the actual n.
  (e) every formatted number in outputs/results.json appears verbatim in
      README.md, so the README quotes exactly what was computed.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ab_test_data.csv"
RESULTS = ROOT / "outputs" / "results.json"
README = ROOT / "README.md"

FAILURES = []


def report(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'} - {name}: {detail}")
    if not ok:
        FAILURES.append(name)


def check_regeneration():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "regen.csv"
        r = subprocess.run(
            [sys.executable, str(ROOT / "src" / "generate_data.py"),
             "--output", str(tmp)],
            capture_output=True, text=True)
        if r.returncode != 0:
            return False, f"generator failed: {r.stderr.strip()}"
        a = DATA.read_bytes()
        b = tmp.read_bytes()
        return a == b, (f"byte-identical ({len(a):,} bytes)"
                        if a == b else "regenerated file differs")


def check_srm(df):
    n_c = int((df["variant"] == "control").sum())
    n_t = int((df["variant"] == "treatment").sum())
    _, p = stats.chisquare([n_c, n_t])
    return p > 0.05, f"SRM chi-square p = {p:.3f} (n={n_c:,}/{n_t:,})"


def check_effect(df):
    ctrl = df[df["variant"] == "control"]
    trt = df[df["variant"] == "treatment"]
    n_c, n_t = len(ctrl), len(trt)
    p_c = ctrl["converted"].mean()
    p_t = trt["converted"].mean()
    p_pool = (ctrl["converted"].sum() + trt["converted"].sum()) / (n_c + n_t)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z = (p_t - p_c) / se_pool
    p_val = float(2 * (1 - stats.norm.cdf(abs(z))))
    se_diff = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    diff = p_t - p_c
    lo, hi = diff - 1.96 * se_diff, diff + 1.96 * se_diff
    ok = lo > 0 and p_val < 0.05
    return ok, (f"diff {diff * 100:.2f} pp, 95% CI {lo * 100:.2f} to "
                f"{hi * 100:.2f} pp, p = {p_val:.2e}")


def check_power(df, results):
    req = results["power"]["required_n_per_group"]
    n_min = min(int((df["variant"] == "control").sum()),
                int((df["variant"] == "treatment").sum()))
    return n_min >= req, f"required {req:,} per group, actual smallest {n_min:,}"


def check_readme_numbers(results):
    text = README.read_text(encoding="utf-8")
    missing = [k for k, v in results["formatted"].items() if v not in text]
    if missing:
        return False, f"missing from README: {', '.join(missing)}"
    return True, (f"all {len(results['formatted'])} formatted numbers "
                  "appear in README.md")


def main():
    if not DATA.exists():
        print("FAIL - data file missing: run python src/generate_data.py first")
        sys.exit(1)
    if not RESULTS.exists():
        print("FAIL - results missing: run python src/analyze.py first")
        sys.exit(1)
    df = pd.read_csv(DATA)
    results = json.loads(RESULTS.read_text(encoding="utf-8"))

    report("regeneration byte-identical", *check_regeneration())
    report("SRM no mismatch", *check_srm(df))
    report("true effect recovered", *check_effect(df))
    report("power requirement met", *check_power(df, results))
    report("README numbers match outputs", *check_readme_numbers(results))

    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) FAILED")
        sys.exit(1)
    print("\nAll checks PASS")


if __name__ == "__main__":
    main()
