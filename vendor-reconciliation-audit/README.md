# Vendor Invoice & Payment Reconciliation Audit — Cedar & Main Markets

Cedar & Main Markets is a fictional grocery chain and the data is synthetic
— I generated it to practice a full vendor reconciliation audit end to end,
from loading invoices and payments into SQL to a priced issue log I could
hand to a vendor. The methods are the standard ones (invoice-to-payment
matching, price-list comparison, a reconciliation identity), and every
number in this README comes from the generated dataset.

## What I did

I reconciled a year of vendor invoices for Cedar & Main Markets, a fictional
10-vendor grocery chain, against what the company actually paid and against
the contracted price list. The year covers 909 invoices from 10 vendors,
January through December 2025, totaling $1,447,581.92 invoiced. The company
made 897 payments totaling $1,423,933.96. My job was to account for every
invoice, find the ones that did not match, and put a dollar value on each
problem.

## How I set it up

I loaded the invoices, invoice lines, payments, and the contract price list
into SQLite and did the matching with SQL joins, so each step is auditable
in the queries:

- **Invoice to payment:** I matched payments to invoices on invoice_id.
  I match on the exact cent — a payment equal to the invoiced total
  counts as matched. Anything paid over is overpaid, anything paid short
  is underpaid, and anything with no payment at all is unmatched.
- **Duplicates:** I grouped invoices by vendor invoice number. The first
  record for a number is the original; any later record carrying the same
  number is a duplicate billing. A duplicate that was paid in full is a
  duplicate payment to recover from the vendor; a duplicate that was
  never paid was received and correctly not paid, and goes on the reject
  list so it is not paid later.
- **Pricing:** I joined every invoice line to the contract price list on
  vendor and item. Any line priced above its contract price is flagged,
  with the overcharge worked out as (invoiced price − contract price) ×
  quantity.
- **Reconciliation identity:** invoiced minus paid has to equal the parts
  — unmatched invoices plus unpaid duplicate billings plus underpaid
  shortfalls, minus overpaid excess, minus orphan payments. (A duplicate
  that was paid in full is invoiced and paid, so it cancels out of the
  difference.) I check that identity in the verification script, and it
  holds exactly, to the cent.

## What I found

- **Matched:** 868 of the 909 invoices matched their payment exactly,
  95.5% of invoices. Those are clean — nothing to chase.
- **Overpaid:** 9 invoices were paid over the invoiced amount, $1,508.97
  in excess payments to recover.
- **Underpaid:** 14 invoices were paid short, $2,734.88 still owed to
  vendors.
- **Duplicate billing:** 9 invoices were billed twice — the same vendor
  invoice number appearing a second time — worth $16,095.65 in total.
  4 of them ($4,315.75) were paid in full, so those are duplicate
  payments to recover from the vendors. The other 5 ($11,779.90) were
  received and correctly not paid — reject them with the vendors so they
  do not get paid later.
- **Unmatched:** 9 invoices ($11,244.10) unpaid past the normal 5–20 day
  payment window; confirm receipt of goods and pay or dispute.
- **Priced above contract:** 18 lines on 18 invoices were priced above
  the contract price list, $1,720.02 in overcharges. The biggest single
  one was a house blend coffee line invoiced at $47.52 against a $42.00
  contract price, $287.04 over on that line alone.
- **Orphan payments:** 2 payments totaling $601.95 have no matching
  invoice — money that went out with nothing to tie it to.

The issue log has 61 rows, one per discrepancy, each linked to its invoice,
vendor, amount, and price-list or agreement reference. The gross flagged
value is $33,905.57. That number adds up money going in opposite
directions, so I split it into buckets by what to do with each dollar:

| Bucket | Amount | What it means |
|---|---|---|
| Recover from vendors | $7,544.74 | Overpaid excess ($1,508.97) + above-contract pricing ($1,720.02) + duplicate payments ($4,315.75) |
| Owed to vendors | $13,978.98 | Underpaid shortfalls ($2,734.88) + unpaid invoices ($11,244.10) |
| Reject, not paid | $11,779.90 | Duplicate invoices received and correctly not paid |
| Investigate | $601.95 | Orphan payments with no matching invoice |
| **Gross flagged value** | **$33,905.57** | **Sum of the four buckets** |

![Discrepancy value by type](outputs/discrepancy_by_type.png)

The gap between invoiced and paid is $23,647.96, and it is fully explained
by the discrepancies — the reconciliation identity balances to the cent.
All 10 vendors have at least one flagged item, so this is not one bad
vendor; it is a process gap.

## My conclusion

The billing is mostly clean — 95.5% of invoices match — but the 61 flagged
items split cleanly by action. Recover $7,544.74 from vendors: the 4
duplicate payments ($4,315.75) first, since those are the clearest
overpayments, then the $1,720.02 in above-contract pricing, which is a
contract-compliance conversation, and the $1,508.97 in overpaid excess.
Pay the $13,978.98 owed to vendors: the 9 unmatched invoices ($11,244.10)
after confirming receipt of goods, and the $2,734.88 in underpaid
shortfalls so vendors are paid correctly. Reject the 5 unpaid duplicate
billings ($11,779.90) with the vendors so they never get paid. The 2
orphan payments ($601.95) need the payment records traced back before
anything is written off.

## How to run it

```bash
pip install -r requirements.txt
python src/generate_data.py
python src/reconcile.py
python src/checks.py
```

- `src/generate_data.py` builds the dataset (seed 42, so it regenerates
  identically) and saves four CSVs to `data/`.
- `src/reconcile.py` loads the CSVs into SQLite, runs the matching and
  pricing joins, and saves the numbers to `outputs/results.json`, the
  reconciliation summary and issue log to `outputs/`, and a chart of
  discrepancy value by type.
- `src/checks.py` verifies the whole thing: byte-identical regeneration,
  every invoice in exactly one status, line items re-adding to invoice
  totals exactly to the cent, the reconciliation identity balancing, the
  issue log row count matching the flagged discrepancies, the four buckets
  summing to the gross flagged value, and every number in this README
  matching the computed outputs.

## Files

- `data/contract_prices.csv` — 32 price-list rows: vendor, item, contract
  unit price, price-list reference.
- `data/invoices.csv` — 909 invoices: invoice_id, invoice_number, vendor,
  date, invoice total.
- `data/invoice_lines.csv` — 1,850 lines: invoice_id, item, quantity,
  invoiced unit price, line total.
- `data/payments.csv` — 897 payments: payment_id, invoice_id, payment
  date, amount paid.
- `outputs/results.json` — every computed number.
- `outputs/reconciliation_summary.csv` — one row per status, with invoice
  counts, invoiced and paid totals, and the net difference.
- `outputs/issue_log.csv` — 61 rows, one per discrepancy.
- `outputs/discrepancy_by_type.png` — discrepancy dollars by type.
