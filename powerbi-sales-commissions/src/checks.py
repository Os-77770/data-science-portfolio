#!/usr/bin/env python3
"""Reconciliation checks for the Harbor & Pine Retail dataset.

Every check recomputes its number independently from the CSVs (Decimal
math, exact to the cent) and compares it against the stored values.
All checks must PASS. Writes outputs/checks_output.txt and
outputs/summary.txt (headline figures used in the README).
"""
import csv
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

results = []


def check(name, ok, detail=""):
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def load(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    fact = load("fact_sales.csv")
    dim_date = load("dim_date.csv")
    dim_district = load("dim_district.csv")
    dim_store = load("dim_store.csv")
    dim_product = load("dim_product.csv")
    dim_sp = load("dim_salesperson.csv")
    target = load("fact_target.csv")
    perms = load("rls_permissions.csv")
    dim_month = load("dim_month.csv")

    # ---- 1. row counts -----------------------------------------------------
    check("row count fact_sales >= 20,000", len(fact) >= 20000, f"rows={len(fact):,}")
    check("row count dim_date = 365", len(dim_date) == 365, f"rows={len(dim_date)}")
    check("row count dim_district = 3", len(dim_district) == 3, f"rows={len(dim_district)}")
    check("row count dim_store = 12", len(dim_store) == 12, f"rows={len(dim_store)}")
    check("row count dim_product = 24", len(dim_product) == 24, f"rows={len(dim_product)}")
    check("row count dim_salesperson = 24", len(dim_sp) == 24, f"rows={len(dim_sp)}")
    check("row count fact_target = 144", len(target) == 144, f"rows={len(target)}")
    check("row count dim_month = 12", len(dim_month) == 12, f"rows={len(dim_month)}")
    check("dim_month year_month values match fact_target months",
          {r["year_month"] for r in dim_month} == {r["year_month"] for r in target},
          f"months={len({r['year_month'] for r in dim_month})}")

    # ---- 2. fact totals tie to quantity x price (independent recompute) ----
    total_sales = sum(Decimal(r["sales_amount"]) for r in fact)
    recomputed_sales = sum(Decimal(r["unit_price"]) * int(r["quantity"]) for r in fact)
    check("total sales ties to quantity x unit_price",
          total_sales == recomputed_sales,
          f"stored=${total_sales:,.2f} recomputed=${recomputed_sales:,.2f}")
    total_cost = sum(Decimal(r["cost_amount"]) for r in fact)
    prod_cost = {r["product_id"]: Decimal(r["unit_cost"]) for r in dim_product}
    recomputed_cost = sum(prod_cost[r["product_id"]] * int(r["quantity"]) for r in fact)
    check("total cost ties to quantity x unit_cost",
          total_cost == recomputed_cost,
          f"stored=${total_cost:,.2f} recomputed=${recomputed_cost:,.2f}")

    # ---- 3. commission math: amount = sales x salesperson tier rate -------
    rate_by_sp = {r["salesperson_id"]: Decimal(r["commission_rate"]) for r in dim_sp}
    tier_rate = {"Lead": Decimal("0.07"), "Senior": Decimal("0.05"), "Associate": Decimal("0.03")}
    bad_rate = [r for r in dim_sp if Decimal(r["commission_rate"]) != tier_rate[r["commission_tier"]]]
    check("dim_salesperson rate matches tier", not bad_rate,
          f"mismatched rows={len(bad_rate)}")
    bad_comm, bad_fact_rate = 0, 0
    total_comm = Decimal("0")
    for r in fact:
        rate = rate_by_sp[r["salesperson_id"]]
        if Decimal(r["commission_rate"]) != rate:
            bad_fact_rate += 1
        # same convention as the generator's money(): ROUND_HALF_UP
        expected = (Decimal(r["sales_amount"]) * rate).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP)
        if Decimal(r["commission_amount"]) != expected:
            bad_comm += 1
        total_comm += Decimal(r["commission_amount"])
    check("commission_amount = sales_amount x tier rate on every row",
          bad_comm == 0, f"mismatched rows={bad_comm}")
    check("fact commission_rate matches dim_salesperson rate",
          bad_fact_rate == 0, f"mismatched rows={bad_fact_rate}")
    recomputed_comm = sum((Decimal(r["sales_amount"]) * rate_by_sp[r["salesperson_id"]])
                          .quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) for r in fact)
    check("total commission ties to recomputed commission",
          total_comm == recomputed_comm,
          f"stored=${total_comm:,.2f} recomputed=${recomputed_comm:,.2f}")

    # ---- 4. no orphaned foreign keys ---------------------------------------
    store_ids = {r["store_id"] for r in dim_store}
    product_ids = {r["product_id"] for r in dim_product}
    sp_ids = {r["salesperson_id"] for r in dim_sp}
    date_keys = {int(r["date_key"]) for r in dim_date}
    district_ids = {r["district_id"] for r in dim_district}
    orphans = {
        "fact store_id": sum(1 for r in fact if r["store_id"] not in store_ids),
        "fact product_id": sum(1 for r in fact if r["product_id"] not in product_ids),
        "fact salesperson_id": sum(1 for r in fact if r["salesperson_id"] not in sp_ids),
        "fact date_key": sum(1 for r in fact if int(r["date_key"]) not in date_keys),
        "salesperson store_id": sum(1 for r in dim_sp if r["store_id"] not in store_ids),
        "store district_id": sum(1 for r in dim_store if r["district_id"] not in district_ids),
        "target store_id": sum(1 for r in target if r["store_id"] not in store_ids),
    }
    check("referential integrity: 0 orphaned foreign keys",
          all(v == 0 for v in orphans.values()),
          ", ".join(f"{k}={v}" for k, v in orphans.items()))

    # ---- 5. date coverage --------------------------------------------------
    keys = sorted(date_keys)
    expected = [int((date(2025, 1, 1) + timedelta(days=i)).strftime("%Y%m%d")) for i in range(365)]
    check("dim_date covers every day of 2025, no gaps or duplicates",
          keys == expected and len(set(keys)) == 365,
          f"first={keys[0]} last={keys[-1]}")
    fact_months = sorted({int(r["date_key"]) // 100 for r in fact})
    check("fact_sales covers all 12 months of 2025",
          fact_months == [202501 + i for i in range(12)],
          f"months={len(fact_months)}")
    fact_keys = {int(r["date_key"]) for r in fact}
    check("every fact date exists in dim_date", fact_keys <= date_keys,
          f"fact distinct dates={len(fact_keys)}")

    # ---- 6. target coverage ------------------------------------------------
    tkeys = [(r["store_id"], r["year_month"]) for r in target]
    check("fact_target has one row per store x month, no duplicates",
          len(tkeys) == len(set(tkeys)) == 144,
          f"rows={len(tkeys)} unique={len(set(tkeys))}")
    check("all fact_target amounts are positive",
          all(Decimal(r["target_amount"]) > 0 for r in target), "")
    total_target = sum(Decimal(r["target_amount"]) for r in target)
    attainment = total_sales / total_target
    check("overall sales vs target is in a sane band (80-120%)",
          Decimal("0.80") <= attainment <= Decimal("1.20"),
          f"attainment={attainment:.1%} sales=${total_sales:,.2f} target=${total_target:,.2f}")

    # ---- 7. money / quantity sanity ----------------------------------------
    check("all quantities > 0", all(int(r["quantity"]) > 0 for r in fact), "")
    check("all unit prices and sales amounts > 0",
          all(Decimal(r["unit_price"]) > 0 and Decimal(r["sales_amount"]) > 0 for r in fact), "")
    check("all commission amounts >= 0",
          all(Decimal(r["commission_amount"]) >= 0 for r in fact), "")
    check("sale_id values are unique",
          len({r["sale_id"] for r in fact}) == len(fact), "")
    txn_store, txn_date, txn_sp, txn_bad = {}, {}, {}, 0
    for r in fact:
        t = r["transaction_id"]
        if t in txn_store and (txn_store[t], txn_date[t], txn_sp[t]) != \
                (r["store_id"], r["date_key"], r["salesperson_id"]):
            txn_bad += 1
        txn_store[t], txn_date[t], txn_sp[t] = r["store_id"], r["date_key"], r["salesperson_id"]
    check("one transaction = one store, one date, one salesperson",
          txn_bad == 0, f"transactions={len(txn_store):,} inconsistent={txn_bad}")

    # ---- 8. RLS permission table sanity ------------------------------------
    perm_emails = {r["email"] for r in perms}
    check("rls_permissions: 12 store managers + 3 district managers + 1 corporate",
          len(perms) == 16 and len(perm_emails) == 16, f"rows={len(perms)}")
    bad_perm = [r for r in perms
                if r["role"] == "Store Manager" and r["store_id"] not in store_ids
                or r["role"] == "District Manager" and r["district_id"] not in district_ids]
    check("rls_permissions rows point at real stores/districts",
          not bad_perm, f"bad rows={len(bad_perm)}")

    # ---- write outputs -----------------------------------------------------
    with open(OUT / "checks_output.txt", "w", encoding="utf-8") as f:
        for name, ok, detail in results:
            f.write(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}\n")

    # headline figures for the README
    n_txn = len(txn_store)
    avg_ticket = total_sales / n_txn
    by_store = defaultdict(Decimal)
    for r in fact:
        by_store[r["store_id"]] += Decimal(r["sales_amount"])
    top_store = max(by_store, key=by_store.get)
    store_name = {r["store_id"]: r["store_name"] for r in dim_store}[top_store]
    by_sp = defaultdict(Decimal)
    comm_by_sp = defaultdict(Decimal)
    for r in fact:
        by_sp[r["salesperson_id"]] += Decimal(r["sales_amount"])
        comm_by_sp[r["salesperson_id"]] += Decimal(r["commission_amount"])
    top_sp = max(by_sp, key=by_sp.get)
    sp_name = {r["salesperson_id"]: r["full_name"] for r in dim_sp}[top_sp]
    by_month = defaultdict(Decimal)
    for r in fact:
        by_month[int(r["date_key"]) // 100] += Decimal(r["sales_amount"])
    best_month = max(by_month, key=by_month.get)
    month_name = {int(r["date_key"]): r["month_name"] for r in dim_date}[best_month * 100 + 1]
    gross_margin = (total_sales - total_cost) / total_sales
    summary = (
        f"fact_sales rows: {len(fact):,}\n"
        f"transactions: {n_txn:,}\n"
        f"total sales: ${total_sales:,.2f}\n"
        f"total cost: ${total_cost:,.2f}\n"
        f"gross margin: {gross_margin:.1%}\n"
        f"total commission: ${total_comm:,.2f}\n"
        f"overall commission rate: {total_comm / total_sales:.2%}\n"
        f"average ticket: ${avg_ticket:,.2f}\n"
        f"total target: ${total_target:,.2f}\n"
        f"overall sales vs target: {attainment:.1%}\n"
        f"top store: {store_name} (${by_store[top_store]:,.2f})\n"
        f"top salesperson: {sp_name} (sales ${by_sp[top_sp]:,.2f}, commission ${comm_by_sp[top_sp]:,.2f})\n"
        f"best month: {month_name} 2025 (${by_month[best_month]:,.2f})\n"
    )
    with open(OUT / "summary.txt", "w", encoding="utf-8") as f:
        f.write(summary)
    print("\n" + summary)

    failed = [n for n, ok, _ in results if not ok]
    print(f"{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
