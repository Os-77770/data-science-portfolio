#!/usr/bin/env python3
"""Verification checks for the vendor reconciliation audit project.

Each check prints PASS or FAIL and the script exits non-zero if any fail.
Run from the project root:

    python src/checks.py

Checks:
  (a) regenerating the data with seed 42 produces byte-identical CSVs.
  (b) every invoice is in exactly one reconciliation status: the status
      counts sum to the invoice count, and re-running the classification
      from the raw CSVs reproduces the counts in results.json.
  (c) recomputed line-item totals equal the invoice totals exactly, to
      the cent.
  (d) the reconciliation identity holds: invoiced - paid equals unmatched
      + unpaid duplicates + underpaid shortfalls - overpaid excess -
      orphan payments, to the cent. (A duplicate that was paid in full
      is invoiced and paid, so it cancels out of the difference.)
  (e) the issue log row count equals the count of flagged discrepancies,
      counted independently from the raw data.
  (f) every formatted number in outputs/results.json appears verbatim in
      README.md, so the README quotes exactly what was computed.
  (g) the four buckets (recover, owed, reject, investigate) sum to the
      gross flagged value.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
RESULTS = OUT / "results.json"
README = ROOT / "README.md"

FAILURES = []


def report(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'} - {name}: {detail}")
    if not ok:
        FAILURES.append(name)


def to_cents(series):
    return (series * 100).round().astype(int)


def check_regeneration():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        r = subprocess.run(
            [sys.executable, str(ROOT / "src" / "generate_data.py"),
             "--output-dir", str(tmp)],
            capture_output=True, text=True)
        if r.returncode != 0:
            return False, f"generator failed: {r.stderr.strip()}"
        for name in ["contract_prices.csv", "invoices.csv",
                     "invoice_lines.csv", "payments.csv"]:
            a = (DATA / name).read_bytes()
            b = (tmp / name).read_bytes()
            if a != b:
                return False, f"{name} differs on regeneration"
        return True, "all 4 CSVs byte-identical"


def classify(invoices, payments):
    """Re-run the status classification from the raw CSVs (independent
    of reconcile.py's SQL) and return a status -> count dict."""
    paid = payments.groupby("invoice_id")["amount_paid_cents"].sum()
    seen_numbers = {}
    counts = {"matched": 0, "overpaid": 0, "underpaid": 0,
              "duplicate": 0, "unmatched": 0}
    for _, inv in invoices.iterrows():
        key = (inv["vendor_id"], inv["invoice_number"])
        if key in seen_numbers:
            counts["duplicate"] += 1
            continue
        seen_numbers[key] = inv["invoice_id"]
        if inv["invoice_id"] not in paid.index:
            counts["unmatched"] += 1
        elif paid[inv["invoice_id"]] > inv["invoice_total_cents"]:
            counts["overpaid"] += 1
        elif paid[inv["invoice_id"]] < inv["invoice_total_cents"]:
            counts["underpaid"] += 1
        else:
            counts["matched"] += 1
    return counts


def check_statuses(invoices, payments, results):
    counts = classify(invoices, payments)
    total = sum(counts.values())
    expected = {k: results["status"][k]["count"]
                for k in counts}
    ok = total == len(invoices) and counts == expected
    detail = (f"{total} invoices in exactly one status "
              f"({counts})" if ok else
              f"counts {counts} != results {expected} "
              f"or total {total} != {len(invoices)}")
    return ok, detail


def check_line_totals(invoices, lines):
    sums = lines.groupby("invoice_id")["line_total_cents"].sum()
    merged = invoices.set_index("invoice_id")["invoice_total_cents"]
    diff = (sums - merged).abs()
    bad = diff[diff > 0]
    ok = len(bad) == 0
    return ok, (f"all {len(merged)} invoice totals match their lines "
                "exactly, to the cent"
                if ok else f"{len(bad)} invoices off by more than zero")


def check_identity(results):
    # Recompute the identity from the results components, independently
    # of reconcile.py: only UNPAID duplicates count toward the gap.
    ident = results["reconciliation_identity"]
    st = results["status"]
    recomputed = round(
        st["unmatched"]["invoiced"]
        + st["duplicate"]["unpaid_total"]
        + st["underpaid"]["shortfall"]
        - st["overpaid"]["excess"]
        - results["orphan_payments"]["total"], 2)
    gap = round(results["total_invoiced"] - results["total_paid"], 2)
    ok = (abs(ident["difference"]) < 0.005
          and abs(recomputed - gap) < 0.005
          and abs(recomputed - ident["explained_by_discrepancies"]) < 0.005)
    return ok, (f"invoiced - paid {ident['invoiced_minus_paid']} = "
                f"explained {ident['explained_by_discrepancies']}, "
                f"difference {ident['difference']} "
                f"(recomputed {recomputed:.2f})")


def check_buckets(results):
    b = results["buckets"]
    total = round(b["recover_from_vendors"] + b["owed_to_vendors"]
                  + b["reject_not_paid"] + b["investigate"], 2)
    gross = results["gross_flagged_value"]
    ok = abs(total - gross) < 0.005
    return ok, (f"buckets sum to ${total:,.2f} = gross flagged value "
                f"${gross:,.2f} (recover "
                f"${b['recover_from_vendors']:,.2f} + owed "
                f"${b['owed_to_vendors']:,.2f} + reject "
                f"${b['reject_not_paid']:,.2f} + investigate "
                f"${b['investigate']:,.2f})"
                if ok else
                f"buckets sum to ${total:,.2f} but gross flagged value "
                f"is ${gross:,.2f}")


def check_issue_log_count(invoices, lines, payments, contract, results):
    # Count flagged discrepancies independently from the raw data.
    priced = lines.merge(
        invoices[["invoice_id", "vendor_id"]], on="invoice_id", how="left")
    priced = priced.merge(
        contract, on=["vendor_id", "item"], how="left")
    n_pricing = int((priced["unit_price_cents"]
                     > priced["contract_cents"]).sum())
    dup_numbers = int(invoices.duplicated(
        subset=["vendor_id", "invoice_number"], keep="first").sum())
    counts = classify(invoices, payments)
    orphans = int((~payments["invoice_id"].isin(
        invoices["invoice_id"])).sum())
    expected = (n_pricing + dup_numbers + counts["overpaid"]
                + counts["underpaid"] + counts["unmatched"] + orphans)
    actual = results["issue_log_rows"]
    ok = expected == actual
    return ok, (f"{actual} issue-log rows = {n_pricing} pricing + "
                f"{dup_numbers} duplicates + {counts['overpaid']} "
                f"overpaid + {counts['underpaid']} underpaid + "
                f"{counts['unmatched']} unmatched + {orphans} orphans"
                if ok else
                f"expected {expected} flagged discrepancies, "
                f"issue log has {actual}")


def check_readme_numbers(results):
    text = README.read_text(encoding="utf-8")
    missing = [k for k, v in results["formatted"].items() if v not in text]
    if missing:
        return False, f"missing from README: {', '.join(missing)}"
    return True, (f"all {len(results['formatted'])} formatted numbers "
                  "appear in README.md")


def main():
    for name in ["contract_prices.csv", "invoices.csv",
                 "invoice_lines.csv", "payments.csv"]:
        if not (DATA / name).exists():
            print(f"FAIL - data file missing: run python "
                  f"src/generate_data.py first ({name})")
            sys.exit(1)
    if not RESULTS.exists():
        print("FAIL - results missing: run python src/reconcile.py first")
        sys.exit(1)
    invoices = pd.read_csv(DATA / "invoices.csv")
    lines = pd.read_csv(DATA / "invoice_lines.csv")
    payments = pd.read_csv(DATA / "payments.csv")
    contract = pd.read_csv(DATA / "contract_prices.csv")
    invoices["invoice_total_cents"] = to_cents(invoices["invoice_total"])
    lines["unit_price_cents"] = to_cents(lines["unit_price"])
    lines["line_total_cents"] = to_cents(lines["line_total"])
    payments["amount_paid_cents"] = to_cents(payments["amount_paid"])
    contract["contract_cents"] = to_cents(contract["contract_unit_price"])
    results = json.loads(RESULTS.read_text(encoding="utf-8"))

    report("regeneration byte-identical", *check_regeneration())
    report("one status per invoice", *check_statuses(
        invoices, payments, results))
    report("line totals match invoices", *check_line_totals(
        invoices, lines))
    report("reconciliation identity holds", *check_identity(results))
    report("issue log count matches flagged",
           *check_issue_log_count(invoices, lines, payments, contract,
                                  results))
    report("README numbers match outputs", *check_readme_numbers(results))
    report("buckets sum to gross flagged value",
           *check_buckets(results))

    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) FAILED")
        sys.exit(1)
    print("\nAll checks PASS")


if __name__ == "__main__":
    main()
