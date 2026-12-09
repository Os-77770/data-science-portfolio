#!/usr/bin/env python3
"""Reconcile Cedar & Main Markets vendor invoices against payments and the
contract price list.

Run from the project root:

    python src/reconcile.py

I load the four CSVs into SQLite and do the matching with SQL joins, so
every step is auditable in the queries below:

  1. Each invoice gets exactly one status -- matched, overpaid, underpaid,
     duplicate, or unmatched. A duplicate is any invoice after the first
     one carrying the same vendor invoice number; a payment is matched to
     an invoice on invoice_id, and anything paid exactly equal to the
     invoiced total counts as matched. A duplicate that was paid in full
     is a duplicate payment to recover; a duplicate that was never paid
     was received and correctly not paid, and goes on the reject list.
  2. Every invoice line is compared to the contract price list; any line
     priced above contract is flagged.
  3. The issue log gets one row per discrepancy, with the invoice, the
     vendor, the amount, and the price-list or agreement reference.
  4. The flagged dollars are split into four buckets by what to do with
     them -- recover from vendors, owed to vendors, reject (not paid),
     and investigate -- and the buckets sum to the gross flagged value.

Outputs (all under outputs/):
  - results.json                : every headline number, plus the exact
                                  formatted strings quoted in README.md.
  - reconciliation_summary.csv  : one row per status, with invoice counts,
                                  invoiced and paid totals, and the net
                                  difference, plus a TOTAL row.
  - issue_log.csv               : one row per discrepancy.
  - discrepancy_by_type.png     : dollar value of each discrepancy type.

Money is handled in integer cents end to end, so the reconciliation
identity (invoiced - paid = unmatched + unpaid duplicates + underpaid
shortfalls - overpaid excess - orphan payments) holds exactly.
"""
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"


def to_cents(series):
    """Dollar floats -> integer cents."""
    return (series * 100).round().astype(int)


def cents_to_dollars(cents):
    return round(cents / 100, 2)


def fmt_money(cents):
    return f"${cents / 100:,.2f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    invoices = pd.read_csv(DATA / "invoices.csv")
    lines = pd.read_csv(DATA / "invoice_lines.csv")
    payments = pd.read_csv(DATA / "payments.csv")
    contract = pd.read_csv(DATA / "contract_prices.csv")

    invoices["invoice_total_cents"] = to_cents(invoices["invoice_total"])
    lines["unit_price_cents"] = to_cents(lines["unit_price"])
    lines["line_total_cents"] = to_cents(lines["line_total"])
    payments["amount_paid_cents"] = to_cents(payments["amount_paid"])
    contract["contract_cents"] = to_cents(contract["contract_unit_price"])

    # --- SQLite: the matching is SQL joins, not pandas merges ---
    con = sqlite3.connect(":memory:")
    invoices.to_sql("invoices", con, index=False)
    lines.to_sql("invoice_lines", con, index=False)
    payments.to_sql("payments", con, index=False)
    contract.to_sql("contract_prices", con, index=False)

    # One status per invoice. The first record for a vendor invoice number
    # is the original; any later record with the same number is a duplicate.
    status_sql = """
    WITH ranked AS (
        SELECT invoice_id, invoice_number, vendor_id, vendor_name,
               invoice_date, invoice_total_cents,
               ROW_NUMBER() OVER (
                   PARTITION BY vendor_id, invoice_number
                   ORDER BY invoice_id) AS rn
        FROM invoices
    ),
    paid AS (
        SELECT invoice_id, SUM(amount_paid_cents) AS paid_cents
        FROM payments GROUP BY invoice_id
    )
    SELECT r.invoice_id, r.invoice_number, r.vendor_id, r.vendor_name,
           r.invoice_date, r.invoice_total_cents,
           COALESCE(p.paid_cents, 0) AS paid_cents,
           CASE
               WHEN r.rn > 1 THEN 'duplicate'
               WHEN p.paid_cents IS NULL THEN 'unmatched'
               WHEN p.paid_cents > r.invoice_total_cents THEN 'overpaid'
               WHEN p.paid_cents < r.invoice_total_cents THEN 'underpaid'
               ELSE 'matched'
           END AS status
    FROM ranked r LEFT JOIN paid p ON p.invoice_id = r.invoice_id
    ORDER BY r.invoice_id
    """
    recon = pd.read_sql_query(status_sql, con)

    # Pricing above contract: every line against the price list.
    pricing_sql = """
    SELECT l.invoice_id, l.line_no, l.item, l.quantity,
           l.unit_price_cents, l.line_total_cents,
           c.contract_cents, c.price_list_reference,
           i.vendor_id, i.vendor_name, i.invoice_number, i.invoice_date
    FROM invoice_lines l
    JOIN invoices i ON i.invoice_id = l.invoice_id
    JOIN contract_prices c
      ON c.vendor_id = i.vendor_id AND c.item = l.item
    WHERE l.unit_price_cents > c.contract_cents
    ORDER BY l.invoice_id, l.line_no
    """
    pricing = pd.read_sql_query(pricing_sql, con)
    con.close()

    # --- headline totals (orphan payments count toward total paid) ---
    paid_invoice_ids = set(recon["invoice_id"])
    orphan = payments[~payments["invoice_id"].isin(paid_invoice_ids)]
    orphan_total = int(orphan["amount_paid_cents"].sum())
    total_invoiced = int(recon["invoice_total_cents"].sum())
    total_paid = int(recon["paid_cents"].sum()) + orphan_total

    # --- summary by status ---
    summary_rows = []
    for status in ["matched", "overpaid", "underpaid", "duplicate",
                   "unmatched"]:
        sub = recon[recon["status"] == status]
        summary_rows.append({
            "status": status,
            "invoice_count": int(len(sub)),
            "total_invoiced": cents_to_dollars(
                int(sub["invoice_total_cents"].sum())),
            "total_paid": cents_to_dollars(int(sub["paid_cents"].sum())),
            "net_difference": cents_to_dollars(
                int(sub["invoice_total_cents"].sum())
                - int(sub["paid_cents"].sum())),
        })
    summary = pd.DataFrame(summary_rows)
    total_row = pd.DataFrame([{
        "status": "TOTAL",
        "invoice_count": int(len(recon)),
        "total_invoiced": cents_to_dollars(total_invoiced),
        "total_paid": cents_to_dollars(total_paid),
        "net_difference": cents_to_dollars(total_invoiced - total_paid),
    }])
    summary = pd.concat([summary, total_row], ignore_index=True)
    summary.to_csv(OUT / "reconciliation_summary.csv", index=False,
                   float_format="%.2f")

    # --- issue log: one row per discrepancy ---
    issues = []
    for _, r in pricing.iterrows():
        overcharge = (int(r["unit_price_cents"])
                      - int(r["contract_cents"])) * int(r["quantity"])
        issues.append({
            "issue_id": f"ISS-{len(issues) + 1:03d}",
            "issue_type": "pricing_above_contract",
            "invoice_id": r["invoice_id"],
            "invoice_number": r["invoice_number"],
            "vendor_name": r["vendor_name"],
            "invoice_date": r["invoice_date"],
            "amount": cents_to_dollars(overcharge),
            "detail": (f"{r['item']} invoiced at "
                       f"{fmt_money(int(r['unit_price_cents']))} vs "
                       f"contract {fmt_money(int(r['contract_cents']))} "
                       f"(x {int(r['quantity'])})"),
            "contract_reference": r["price_list_reference"],
        })
    orig_invoice_no = dict(zip(invoices["invoice_id"],
                               invoices["invoice_number"]))
    orig_date = dict(zip(invoices["invoice_id"], invoices["invoice_date"]))
    for _, r in recon[recon["status"] == "duplicate"].iterrows():
        orig_id = next(
            i for i in invoices["invoice_id"]
            if orig_invoice_no[i] == r["invoice_number"]
            and i != r["invoice_id"])
        paid = int(r["paid_cents"]) > 0
        issues.append({
            "issue_id": f"ISS-{len(issues) + 1:03d}",
            "issue_type": ("duplicate_payment" if paid
                           else "duplicate_invoice"),
            "invoice_id": r["invoice_id"],
            "invoice_number": r["invoice_number"],
            "vendor_name": r["vendor_name"],
            "invoice_date": r["invoice_date"],
            "amount": cents_to_dollars(int(r["invoice_total_cents"])),
            "detail": (
                f"Invoice number {r['invoice_number']} billed twice; "
                f"original {orig_id} dated {orig_date[orig_id]} was "
                f"already paid, and this duplicate was also paid in full "
                f"— recover {fmt_money(int(r['invoice_total_cents']))} "
                f"from the vendor" if paid else
                f"Invoice number {r['invoice_number']} billed twice; "
                f"original {orig_id} dated {orig_date[orig_id]} was "
                f"already paid, and this duplicate was correctly not "
                f"paid — reject it with the vendor so it is not paid "
                f"later"),
            "contract_reference": "Vendor Agreement §7.1 (duplicate billing)",
        })
    for _, r in recon[recon["status"] == "overpaid"].iterrows():
        excess = int(r["paid_cents"]) - int(r["invoice_total_cents"])
        issues.append({
            "issue_id": f"ISS-{len(issues) + 1:03d}",
            "issue_type": "overpaid",
            "invoice_id": r["invoice_id"],
            "invoice_number": r["invoice_number"],
            "vendor_name": r["vendor_name"],
            "invoice_date": r["invoice_date"],
            "amount": cents_to_dollars(excess),
            "detail": (f"Paid {fmt_money(int(r['paid_cents']))} against "
                       f"invoiced {fmt_money(int(r['invoice_total_cents']))}"),
            "contract_reference": "Payment Terms §4.3",
        })
    for _, r in recon[recon["status"] == "underpaid"].iterrows():
        shortfall = int(r["invoice_total_cents"]) - int(r["paid_cents"])
        issues.append({
            "issue_id": f"ISS-{len(issues) + 1:03d}",
            "issue_type": "underpaid",
            "invoice_id": r["invoice_id"],
            "invoice_number": r["invoice_number"],
            "vendor_name": r["vendor_name"],
            "invoice_date": r["invoice_date"],
            "amount": cents_to_dollars(shortfall),
            "detail": (f"Paid {fmt_money(int(r['paid_cents']))} against "
                       f"invoiced {fmt_money(int(r['invoice_total_cents']))}"),
            "contract_reference": "Payment Terms §4.3",
        })
    for _, r in recon[recon["status"] == "unmatched"].iterrows():
        issues.append({
            "issue_id": f"ISS-{len(issues) + 1:03d}",
            "issue_type": "unmatched_invoice",
            "invoice_id": r["invoice_id"],
            "invoice_number": r["invoice_number"],
            "vendor_name": r["vendor_name"],
            "invoice_date": r["invoice_date"],
            "amount": cents_to_dollars(int(r["invoice_total_cents"])),
            "detail": "No payment recorded for this invoice",
            "contract_reference": "Payment Terms §4.1",
        })
    paid_invoice_ids = set(recon["invoice_id"])
    for _, p in payments.iterrows():
        if p["invoice_id"] not in paid_invoice_ids:
            issues.append({
                "issue_id": f"ISS-{len(issues) + 1:03d}",
                "issue_type": "orphan_payment",
                "invoice_id": p["invoice_id"],
                "invoice_number": "",
                "vendor_name": "",
                "invoice_date": "",
                "amount": cents_to_dollars(int(p["amount_paid_cents"])),
                "detail": (f"Payment {p['payment_id']} of "
                           f"{fmt_money(int(p['amount_paid_cents']))} on "
                           f"{p['payment_date']} has no matching invoice"),
                "contract_reference": "Payment Terms §4.3",
            })
    issue_log = pd.DataFrame(issues)
    issue_log.to_csv(OUT / "issue_log.csv", index=False, float_format="%.2f")

    # --- headline numbers ---
    overpaid = recon[recon["status"] == "overpaid"]
    underpaid = recon[recon["status"] == "underpaid"]
    duplicates = recon[recon["status"] == "duplicate"]
    dup_paid = duplicates[duplicates["paid_cents"] > 0]
    dup_unpaid = duplicates[duplicates["paid_cents"] == 0]
    unmatched = recon[recon["status"] == "unmatched"]
    matched = recon[recon["status"] == "matched"]
    overpaid_excess = int((overpaid["paid_cents"]
                           - overpaid["invoice_total_cents"]).sum())
    underpaid_shortfall = int((underpaid["invoice_total_cents"]
                               - underpaid["paid_cents"]).sum())
    duplicate_total = int(duplicates["invoice_total_cents"].sum())
    duplicate_paid_total = int(dup_paid["invoice_total_cents"].sum())
    duplicate_unpaid_total = int(dup_unpaid["invoice_total_cents"].sum())
    unmatched_total = int(unmatched["invoice_total_cents"].sum())
    pricing_overcharge = int(
        ((pricing["unit_price_cents"] - pricing["contract_cents"])
         * pricing["quantity"]).sum())
    issue_total = int(round(issue_log["amount"].sum() * 100))

    # Reconciliation identity: invoiced - paid must equal the parts. Only
    # UNPAID duplicates count toward the gap -- a duplicate that was paid
    # in full is invoiced and paid, so it cancels out of the difference.
    explained = (unmatched_total + duplicate_unpaid_total
                 + underpaid_shortfall - overpaid_excess - orphan_total)
    identity_diff = (total_invoiced - total_paid) - explained

    # Buckets: the flagged dollars split by what to do with them. Money
    # going in opposite directions is never added together.
    bucket_recover = overpaid_excess + pricing_overcharge \
        + duplicate_paid_total
    bucket_owed = underpaid_shortfall + unmatched_total
    bucket_reject = duplicate_unpaid_total
    bucket_investigate = orphan_total

    n_vendors = int(invoices["vendor_id"].nunique())
    pricing_invoices = int(pricing["invoice_id"].nunique())
    vendors_with_issues = int(
        issue_log.loc[issue_log["vendor_name"] != "", "vendor_name"].nunique())

    results = {
        "company": "Cedar & Main Markets",
        "period": "2025-01-01 to 2025-12-31",
        "vendors": n_vendors,
        "total_invoices": int(len(recon)),
        "total_invoiced": cents_to_dollars(total_invoiced),
        "total_payments": int(len(payments)),
        "total_paid": cents_to_dollars(total_paid),
        "status": {
            "matched": {
                "count": int(len(matched)),
                "invoiced": cents_to_dollars(
                    int(matched["invoice_total_cents"].sum())),
                "paid": cents_to_dollars(int(matched["paid_cents"].sum())),
            },
            "overpaid": {
                "count": int(len(overpaid)),
                "invoiced": cents_to_dollars(
                    int(overpaid["invoice_total_cents"].sum())),
                "paid": cents_to_dollars(int(overpaid["paid_cents"].sum())),
                "excess": cents_to_dollars(overpaid_excess),
            },
            "underpaid": {
                "count": int(len(underpaid)),
                "invoiced": cents_to_dollars(
                    int(underpaid["invoice_total_cents"].sum())),
                "paid": cents_to_dollars(int(underpaid["paid_cents"].sum())),
                "shortfall": cents_to_dollars(underpaid_shortfall),
            },
            "duplicate": {
                "count": int(len(duplicates)),
                "invoiced": cents_to_dollars(duplicate_total),
                "paid_count": int(len(dup_paid)),
                "paid_total": cents_to_dollars(duplicate_paid_total),
                "unpaid_count": int(len(dup_unpaid)),
                "unpaid_total": cents_to_dollars(duplicate_unpaid_total),
            },
            "unmatched": {
                "count": int(len(unmatched)),
                "invoiced": cents_to_dollars(unmatched_total),
            },
        },
        "pricing_above_contract": {
            "lines_flagged": int(len(pricing)),
            "invoices_affected": pricing_invoices,
            "overcharge_total": cents_to_dollars(pricing_overcharge),
        },
        "orphan_payments": {
            "count": int(len(orphan)),
            "total": cents_to_dollars(orphan_total),
        },
        "issue_log_rows": int(len(issue_log)),
        "vendors_with_issues": vendors_with_issues,
        "buckets": {
            "recover_from_vendors": cents_to_dollars(bucket_recover),
            "owed_to_vendors": cents_to_dollars(bucket_owed),
            "reject_not_paid": cents_to_dollars(bucket_reject),
            "investigate": cents_to_dollars(bucket_investigate),
        },
        "gross_flagged_value": cents_to_dollars(issue_total),
        "reconciliation_identity": {
            "invoiced_minus_paid": cents_to_dollars(
                total_invoiced - total_paid),
            "explained_by_discrepancies": cents_to_dollars(explained),
            "difference": cents_to_dollars(identity_diff),
        },
    }

    # Exact strings quoted in README.md (checks.py verifies each appears).
    results["formatted"] = {
        "total_invoices": f"{results['total_invoices']:,}",
        "total_invoiced": fmt_money(total_invoiced),
        "total_paid": fmt_money(total_paid),
        "total_payments": f"{results['total_payments']:,}",
        "matched_count": f"{len(matched):,}",
        "matched_share": f"{100 * len(matched) / len(recon):.1f}%",
        "overpaid_count": f"{len(overpaid)}",
        "overpaid_excess": fmt_money(overpaid_excess),
        "underpaid_count": f"{len(underpaid)}",
        "underpaid_shortfall": fmt_money(underpaid_shortfall),
        "duplicate_count": f"{len(duplicates)}",
        "duplicate_total": fmt_money(duplicate_total),
        "duplicate_paid_count": f"{len(dup_paid)}",
        "duplicate_paid_total": fmt_money(duplicate_paid_total),
        "duplicate_unpaid_count": f"{len(dup_unpaid)}",
        "duplicate_unpaid_total": fmt_money(duplicate_unpaid_total),
        "unmatched_count": f"{len(unmatched)}",
        "unmatched_total": fmt_money(unmatched_total),
        "pricing_lines": f"{len(pricing)}",
        "pricing_invoices": f"{pricing_invoices}",
        "pricing_overcharge": fmt_money(pricing_overcharge),
        "orphan_count": f"{len(orphan)}",
        "orphan_total": fmt_money(orphan_total),
        "issue_log_rows": f"{len(issue_log)}",
        "vendors_with_issues": f"{vendors_with_issues}",
        "bucket_recover": fmt_money(bucket_recover),
        "bucket_owed": fmt_money(bucket_owed),
        "bucket_reject": fmt_money(bucket_reject),
        "bucket_investigate": fmt_money(bucket_investigate),
        "gross_flagged_value": fmt_money(issue_total),
        "invoiced_minus_paid": fmt_money(total_invoiced - total_paid),
    }
    with open(OUT / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # --- chart: discrepancy dollars by type ---
    by_type = issue_log.groupby("issue_type")["amount"].sum().sort_values(
        ascending=False)
    labels = {
        "unmatched_invoice": "Unmatched\n(no payment)",
        "duplicate_payment": "Duplicate\npayment (paid)",
        "duplicate_invoice": "Duplicate\nbilling (unpaid)",
        "underpaid": "Underpaid\n(shortfall)",
        "pricing_above_contract": "Priced above\ncontract",
        "overpaid": "Overpaid\n(excess)",
        "orphan_payment": "Orphan\npayment",
    }
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar([labels.get(t, t) for t in by_type.index], by_type.values,
           color="#1F3864")
    ax.set_ylabel("Dollars")
    ax.set_title("Discrepancy value by type — Cedar & Main Markets, 2025")
    for i, v in enumerate(by_type.values):
        ax.text(i, v + max(by_type.values) * 0.02, f"${v:,.0f}",
                ha="center", fontsize=9)
    ax.set_ylim(0, max(by_type.values) * 1.15)
    fig.tight_layout()
    fig.savefig(OUT / "discrepancy_by_type.png", dpi=150)
    plt.close(fig)

    print(f"invoices: {len(recon):,} | invoiced "
          f"{fmt_money(total_invoiced)} | paid {fmt_money(total_paid)}")
    print(f"matched {len(matched):,} | overpaid {len(overpaid)} | "
          f"underpaid {len(underpaid)} | duplicate {len(duplicates)} "
          f"({len(dup_paid)} paid, {len(dup_unpaid)} unpaid) | "
          f"unmatched {len(unmatched)}")
    print(f"pricing lines above contract: {len(pricing)} "
          f"({fmt_money(pricing_overcharge)} overcharged)")
    print(f"issue log: {len(issue_log)} rows, "
          f"{fmt_money(issue_total)} gross flagged value")
    print(f"buckets: recover {fmt_money(bucket_recover)} | owed "
          f"{fmt_money(bucket_owed)} | reject {fmt_money(bucket_reject)} "
          f"| investigate {fmt_money(bucket_investigate)}")
    print(f"reconciliation identity difference: "
          f"{fmt_money(identity_diff)}")
    print(f"wrote {OUT / 'results.json'}")
    print(f"wrote {OUT / 'reconciliation_summary.csv'}")
    print(f"wrote {OUT / 'issue_log.csv'}")
    print(f"wrote {OUT / 'discrepancy_by_type.png'}")


if __name__ == "__main__":
    main()
