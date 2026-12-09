#!/usr/bin/env python3
"""Generate the synthetic vendor invoice and payment data for Cedar & Main Markets.

Fictional company, synthetic data. Fixed seed (42) so the files regenerate
byte-identically every time. Run from the project root:

    python src/generate_data.py

Outputs (all under data/):
  - contract_prices.csv : the contracted price list, one row per item.
  - invoices.csv        : one row per invoice (909 records: 900 originals
                          plus 9 duplicate billings).
  - invoice_lines.csv   : one row per invoice line, with the invoiced
                          unit price and line total.
  - payments.csv        : one row per payment (897 records: 891 payments
                          against original invoices, 4 payments against
                          duplicate billings that were paid in full, plus
                          2 orphan payments with no matching invoice).

Design: 10 vendors, each with a contracted price list. 900 invoices spread
over Jan-Dec 2025, 1-4 lines each, priced at contract unless a discrepancy
was planted. Planted discrepancies (disjoint sets, a few percent of
invoices, chosen with the seeded RNG):
  - 18 lines priced above contract (unit price 5-15% over the contract
    price, on otherwise-matched invoices).
  - 9 duplicate invoices: the same vendor invoice number billed twice.
    4 of the 9 duplicate billings were paid in full (duplicate payments
    to recover); the other 5 were correctly not paid.
  - 9 invoices with no payment at all (unmatched).
  - 14 invoices paid short (underpaid).
  - 9 invoices paid over the invoiced amount (overpaid).
  - 2 payments with no matching invoice (orphan payments).
Money is exact to the cent throughout (Decimal), so the reconciliation
identity holds exactly.
"""
import argparse
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_INVOICES = 900
N_DUPLICATES = 9
N_DUPLICATES_PAID = 4
N_UNMATCHED = 9
N_UNDERPAID = 14
N_OVERPAID = 9
N_PRICING_LINES = 18
N_ORPHAN_PAYMENTS = 2
YEAR_START = "2025-01-01"
CENT = Decimal("0.01")

# vendor_id, vendor name, price-list section, [(item, contract unit price)]
VENDORS = [
    ("NGP", "Northgate Produce Co.", "Price List 2025, §1", [
        ("Roma Tomatoes (case)", "18.50"),
        ("Yellow Onions 50 lb", "22.75"),
        ("Iceberg Lettuce (case)", "14.25"),
        ("Russet Potatoes 50 lb", "19.80"),
    ]),
    ("BBD", "Bluebird Dairy", "Price List 2025, §2", [
        ("Whole Milk (gallon)", "3.85"),
        ("Cheddar Cheese 5 lb", "21.40"),
        ("Butter 1 lb", "4.60"),
        ("Large Eggs 15 dozen", "28.90"),
    ]),
    ("SCR", "Summit Coffee Roasters", "Price List 2025, §3", [
        ("House Blend Beans 5 lb", "42.00"),
        ("Decaf Beans 5 lb", "43.50"),
        ("Espresso Beans 5 lb", "47.25"),
    ]),
    ("HPP", "Harbor Paper & Packaging", "Price List 2025, §4", [
        ("Paper Towels 12-pack", "16.95"),
        ("Toilet Paper 24-pack", "21.50"),
        ("Kraft Bags 500 ct", "38.75"),
        ("Napkins 2000 ct", "12.40"),
    ]),
    ("GGB", "Golden Grain Bakery Supply", "Price List 2025, §5", [
        ("All-Purpose Flour 50 lb", "24.60"),
        ("Granulated Sugar 25 lb", "19.35"),
        ("Active Yeast 1 lb", "8.95"),
    ]),
    ("CBD", "Cascade Beverage Distributors", "Price List 2025, §6", [
        ("Sparkling Water 24-pack", "13.80"),
        ("Orange Juice 12-pack", "26.40"),
        ("Cold Brew 12-pack", "31.75"),
    ]),
    ("PMC", "Prairie Meat Company", "Price List 2025, §7", [
        ("Ground Beef 10 lb", "38.50"),
        ("Chicken Breast 10 lb", "34.25"),
        ("Pork Loin 10 lb", "29.90"),
    ]),
    ("LSS", "Lakeside Seafood", "Price List 2025, §8", [
        ("Atlantic Salmon Fillet 5 lb", "46.00"),
        ("Cod Fillet 5 lb", "32.50"),
        ("Shrimp 5 lb", "41.75"),
    ]),
    ("ECS", "Evergreen Cleaning Supply", "Price List 2025, §9", [
        ("All-Purpose Cleaner (gallon)", "11.25"),
        ("Dish Soap (gallon)", "9.80"),
        ("Paper Hand Towels 12-pack", "15.60"),
    ]),
    ("MFC", "Maplewood Floral Co.", "Price List 2025, §10", [
        ("Mixed Bouquets (dozen)", "36.00"),
        ("Potted Herbs (dozen)", "28.50"),
    ]),
]


def money(x):
    """Round a Decimal to the cent."""
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(YEAR_START)

    # --- contract price list (fixed, no RNG) ---
    contract_rows = []
    catalog = {}  # vendor_id -> list of (item, Decimal price, reference)
    for vid, vname, section, items in VENDORS:
        catalog[vid] = []
        for j, (item, price) in enumerate(items, start=1):
            ref = f"{section}.{j}"
            contract_rows.append({
                "vendor_id": vid,
                "vendor_name": vname,
                "item": item,
                "contract_unit_price": float(Decimal(price)),
                "price_list_reference": ref,
            })
            catalog[vid].append((item, Decimal(price), ref))
    contract = pd.DataFrame(contract_rows)

    # --- base invoices: draw order is fixed so regeneration is identical ---
    inv_dates = start + pd.to_timedelta(
        rng.integers(0, 365, N_INVOICES), unit="D")
    inv_vendor_idx = rng.integers(0, len(VENDORS), N_INVOICES)
    line_counts = rng.choice([1, 2, 3, 4], size=N_INVOICES,
                             p=[0.4, 0.3, 0.2, 0.1])

    # Disjoint discrepancy sets from one permutation.
    perm = rng.permutation(N_INVOICES)
    dup_idx = sorted(perm[0:N_DUPLICATES].tolist())
    unmatched_idx = sorted(
        perm[N_DUPLICATES:N_DUPLICATES + N_UNMATCHED].tolist())
    underpaid_idx = sorted(
        perm[N_DUPLICATES + N_UNMATCHED:
             N_DUPLICATES + N_UNMATCHED + N_UNDERPAID].tolist())
    overpaid_idx = sorted(
        perm[N_DUPLICATES + N_UNMATCHED + N_UNDERPAID:
             N_DUPLICATES + N_UNMATCHED + N_UNDERPAID + N_OVERPAID].tolist())
    flagged_idx = set(dup_idx) | set(unmatched_idx) | set(
        underpaid_idx) | set(overpaid_idx)

    invoices, lines = [], []
    per_vendor_counter = {v[0]: 0 for v in VENDORS}
    for i in range(N_INVOICES):
        vid, vname, section, _ = VENDORS[int(inv_vendor_idx[i])]
        per_vendor_counter[vid] += 1
        inv_id = f"CMM-INV-{i + 1:04d}"
        inv_no = f"{vid}-{5000 + per_vendor_counter[vid]}"
        inv_date = inv_dates[i]
        n_lines = int(line_counts[i])
        items = catalog[vid]
        replace = n_lines > len(items)
        chosen = rng.choice(len(items), size=n_lines, replace=replace)
        total = Decimal("0")
        for ln, item_pos in enumerate(chosen, start=1):
            item, price, _ = items[int(item_pos)]
            qty = int(rng.integers(1, 61))
            line_total = money(price * qty)
            total += line_total
            lines.append({
                "invoice_id": inv_id,
                "line_no": ln,
                "item": item,
                "quantity": qty,
                "unit_price": float(price),
                "line_total": float(line_total),
            })
        invoices.append({
            "invoice_id": inv_id,
            "invoice_number": inv_no,
            "vendor_id": vid,
            "vendor_name": vname,
            "invoice_date": inv_date.strftime("%Y-%m-%d"),
            "invoice_total": float(money(total)),
        })

    # --- pricing above contract: 18 lines on otherwise-clean invoices ---
    eligible = [k for k, ln in enumerate(lines)
                if int(ln["invoice_id"].split("-")[-1]) - 1 not in flagged_idx]
    pricing_pos = sorted(
        rng.choice(eligible, size=N_PRICING_LINES, replace=False).tolist())
    pricing_lines = set()
    for pos in pricing_pos:
        ln = lines[pos]
        item = ln["item"]
        vid = next(inv["vendor_id"] for inv in invoices
                   if inv["invoice_id"] == ln["invoice_id"])
        contract_price = next(p for it, p, _ in catalog[vid] if it == item)
        factor = Decimal(str(round(float(rng.uniform(1.05, 1.15)), 4)))
        new_price = money(contract_price * factor)
        ln["unit_price"] = float(new_price)
        ln["line_total"] = float(money(new_price * ln["quantity"]))
        pricing_lines.add(pos)
    # Re-total the invoices whose lines changed.
    totals = {}
    for ln in lines:
        totals[ln["invoice_id"]] = totals.get(
            ln["invoice_id"], Decimal("0")) + Decimal(str(ln["line_total"]))
    for inv in invoices:
        inv["invoice_total"] = float(money(totals[inv["invoice_id"]]))

    # --- duplicate invoices: same vendor invoice number billed twice ---
    dup_records, dup_lines = [], []
    for j, i in enumerate(dup_idx):
        orig = invoices[i]
        new_id = f"CMM-INV-{N_INVOICES + j + 1:04d}"
        dup_date = (pd.Timestamp(orig["invoice_date"])
                    + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        dup_records.append({
            "invoice_id": new_id,
            "invoice_number": orig["invoice_number"],
            "vendor_id": orig["vendor_id"],
            "vendor_name": orig["vendor_name"],
            "invoice_date": dup_date,
            "invoice_total": orig["invoice_total"],
        })
        for ln in lines:
            if ln["invoice_id"] == orig["invoice_id"]:
                dup_lines.append({
                    "invoice_id": new_id,
                    "line_no": ln["line_no"],
                    "item": ln["item"],
                    "quantity": ln["quantity"],
                    "unit_price": ln["unit_price"],
                    "line_total": ln["line_total"],
                })
    invoices.extend(dup_records)
    lines.extend(dup_lines)

    # --- payments: one per original invoice except the unmatched ones ---
    payments = []
    underpaid_set = set(underpaid_idx)
    overpaid_set = set(overpaid_idx)
    unmatched_set = set(unmatched_idx)
    pay_no = 0
    for i in range(N_INVOICES):
        if i in unmatched_set:
            continue
        inv = invoices[i]
        total = Decimal(str(inv["invoice_total"]))
        if i in underpaid_set:
            shortfall = money(Decimal(
                str(round(float(rng.uniform(20, 350)), 2))))
            amount = total - shortfall
        elif i in overpaid_set:
            excess = money(Decimal(
                str(round(float(rng.uniform(15, 300)), 2))))
            amount = total + excess
        else:
            amount = total
        pay_no += 1
        pay_date = (pd.Timestamp(inv["invoice_date"]) + pd.Timedelta(
            days=int(rng.integers(5, 21)))).strftime("%Y-%m-%d")
        payments.append({
            "payment_id": f"CMM-PAY-{pay_no:04d}",
            "invoice_id": inv["invoice_id"],
            "payment_date": pay_date,
            "amount_paid": float(money(amount)),
        })
    # Orphan payments: no matching invoice.
    for amount in ["412.75", "189.20"]:
        pay_no += 1
        payments.append({
            "payment_id": f"CMM-PAY-{pay_no:04d}",
            "invoice_id": f"CMM-INV-{9900 + pay_no}",
            "payment_date": "2025-11-14",
            "amount_paid": float(Decimal(amount)),
        })
    # Duplicate payments: the first N_DUPLICATES_PAID duplicate billings
    # were paid in full, so they are duplicate payments to recover. The
    # remaining duplicates were correctly not paid. (Drawn after every
    # other RNG use, so no other data is disturbed.)
    for j in range(N_DUPLICATES_PAID):
        dup = dup_records[j]
        pay_no += 1
        pay_date = (pd.Timestamp(dup["invoice_date"]) + pd.Timedelta(
            days=int(rng.integers(5, 21)))).strftime("%Y-%m-%d")
        payments.append({
            "payment_id": f"CMM-PAY-{pay_no:04d}",
            "invoice_id": dup["invoice_id"],
            "payment_date": pay_date,
            "amount_paid": float(Decimal(str(dup["invoice_total"]))),
        })

    return (contract, pd.DataFrame(invoices), pd.DataFrame(lines),
            pd.DataFrame(payments))


def main():
    parser = argparse.ArgumentParser(
        description="Generate the synthetic vendor invoice dataset.")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory (default: data/)")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    outdir = Path(args.output_dir) if args.output_dir else root / "data"
    outdir.mkdir(parents=True, exist_ok=True)
    contract, invoices, lines, payments = generate()
    contract.to_csv(outdir / "contract_prices.csv", index=False,
                    float_format="%.2f")
    invoices.to_csv(outdir / "invoices.csv", index=False, float_format="%.2f")
    lines.to_csv(outdir / "invoice_lines.csv", index=False,
                 float_format="%.2f")
    payments.to_csv(outdir / "payments.csv", index=False, float_format="%.2f")
    print(f"wrote {outdir / 'contract_prices.csv'} "
          f"({len(contract)} price-list rows)")
    print(f"wrote {outdir / 'invoices.csv'} ({len(invoices)} invoices)")
    print(f"wrote {outdir / 'invoice_lines.csv'} ({len(lines)} lines)")
    print(f"wrote {outdir / 'payments.csv'} ({len(payments)} payments)")
    print(f"total invoiced: ${invoices['invoice_total'].sum():,.2f}")
    print(f"total paid: ${payments['amount_paid'].sum():,.2f}")


if __name__ == "__main__":
    main()
