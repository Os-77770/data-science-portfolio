#!/usr/bin/env python3
"""Generate the synthetic Harbor & Pine Retail dataset (seed 42).

One row per sale line in fact_sales, plus dimension tables and monthly
store targets. All money is Decimal with two places so the
reconciliation checks in checks.py can demand exact matches.

Chain, stores, people and products are fictional. The data is synthetic:
no real sales figures are used anywhere.
"""
import csv
import random
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

SEED = 42
YEAR = 2025
OUT = Path(__file__).resolve().parent.parent / "data"
OUT.mkdir(parents=True, exist_ok=True)

rng = random.Random(SEED)


def money(x: Decimal) -> Decimal:
    return x.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


# ---------------------------------------------------------------- districts
DISTRICTS = [
    ("D01", "North", "Maya Thompson"),
    ("D02", "Central", "James Okafor"),
    ("D03", "South", "Priya Nair"),
]

# store_id, store_name, city, district_id, size_sqft, monthly_target_base
STORES = [
    ("S01", "Harbor & Pine - Traverse City", "Traverse City", "D01", 8200, 118000),
    ("S02", "Harbor & Pine - Petoskey", "Petoskey", "D01", 6400, 92000),
    ("S03", "Harbor & Pine - Marquette", "Marquette", "D01", 7100, 101000),
    ("S04", "Harbor & Pine - Sault Ste. Marie", "Sault Ste. Marie", "D01", 5900, 86000),
    ("S05", "Harbor & Pine - Grand Rapids", "Grand Rapids", "D02", 12400, 168000),
    ("S06", "Harbor & Pine - Lansing", "Lansing", "D02", 9800, 138000),
    ("S07", "Harbor & Pine - Ann Arbor", "Ann Arbor", "D02", 11300, 154000),
    ("S08", "Harbor & Pine - Flint", "Flint", "D02", 7600, 108000),
    ("S09", "Harbor & Pine - Detroit", "Detroit", "D03", 14200, 189000),
    ("S10", "Harbor & Pine - Dearborn", "Dearborn", "D03", 10900, 148000),
    ("S11", "Harbor & Pine - Troy", "Troy", "D03", 9600, 134000),
    ("S12", "Harbor & Pine - Kalamazoo", "Kalamazoo", "D03", 8800, 122000),
]

FIRST_NAMES = [
    "Aisha", "Marcus", "Elena", "David", "Fatima", "Noah", "Grace",
    "Omar", "Lily", "Caleb", "Zara", "Ethan", "Mia", "Jordan", "Sofia",
    "Liam", "Nadia", "Henry", "Ava", "Lucas", "Ruby", "Adam", "Ivy",
    "Sam",
]
LAST_NAMES = [
    "Khan", "Johnson", "Garcia", "Smith", "Ali", "Brown", "Chen",
    "Hassan", "Lee", "Patel", "Rossi", "Nguyen", "Kim", "Lopez",
    "Singh", "Murphy", "Ahmed", "Taylor", "Brooks", "Diaz", "Fisher",
    "Wells", "Grant", "Cole",
]

# salesperson_id, tier -> commission rate
TIER_RATE = {"Lead": Decimal("0.07"), "Senior": Decimal("0.05"), "Associate": Decimal("0.03")}
# 4 Leads, 8 Seniors, 12 Associates across the 24 salespeople
TIERS = (["Lead"] * 4 + ["Senior"] * 8 + ["Associate"] * 12)

# product_id, name, category, subcategory, unit_price, unit_cost
PRODUCTS = [
    ("PR01", "Men's Cotton Crew Tee", "Apparel", "Tops", "24.00", "13.20"),
    ("PR02", "Women's Denim Jacket", "Apparel", "Outerwear", "89.00", "48.95"),
    ("PR03", "Kids' Graphic Hoodie", "Apparel", "Tops", "38.00", "20.90"),
    ("PR04", "Wool Blend Scarf", "Apparel", "Accessories", "32.00", "17.60"),
    ("PR05", "Running Shoes", "Apparel", "Footwear", "119.00", "65.45"),
    ("PR06", "Linen Button-Down Shirt", "Apparel", "Tops", "54.00", "29.70"),
    ("PR07", "Ceramic Dinner Set (16 pc)", "Home Goods", "Kitchen", "129.00", "70.95"),
    ("PR08", "Cotton Throw Blanket", "Home Goods", "Bedding", "49.00", "26.95"),
    ("PR09", "LED Table Lamp", "Home Goods", "Lighting", "69.00", "37.95"),
    ("PR10", "Stainless Cookware Set", "Home Goods", "Kitchen", "199.00", "109.45"),
    ("PR11", "Wall Mirror 24in", "Home Goods", "Decor", "79.00", "43.45"),
    ("PR12", "Bath Towel Set (4 pc)", "Home Goods", "Bath", "44.00", "24.20"),
    ("PR13", "Wireless Noise-Cancel Headphones", "Electronics", "Audio", "149.00", "81.95"),
    ("PR14", "Smart Speaker", "Electronics", "Smart Home", "99.00", "54.45"),
    ("PR15", "Portable Charger 20k mAh", "Electronics", "Accessories", "39.00", "21.45"),
    ("PR16", "Bluetooth Speaker", "Electronics", "Audio", "59.00", "32.45"),
    ("PR17", "Fitness Tracker", "Electronics", "Wearables", "89.00", "48.95"),
    ("PR18", "Streaming Stick 4K", "Electronics", "Video", "49.00", "26.95"),
    ("PR19", "Yoga Mat Pro", "Sporting Goods", "Fitness", "59.00", "32.45"),
    ("PR20", "Insulated Water Bottle 32oz", "Sporting Goods", "Outdoor", "29.00", "15.95"),
    ("PR21", "Dumbbell Set 20lb", "Sporting Goods", "Fitness", "79.00", "43.45"),
    ("PR22", "Camping Lantern", "Sporting Goods", "Outdoor", "34.00", "18.70"),
    ("PR23", "Tennis Racket", "Sporting Goods", "Racquet Sports", "99.00", "54.45"),
    ("PR24", "Gym Duffel Bag", "Sporting Goods", "Bags", "64.00", "35.20"),
]

CATEGORY_WEIGHT = {"Apparel": 0.30, "Home Goods": 0.25, "Electronics": 0.25, "Sporting Goods": 0.20}

# Monthly seasonality applied to both traffic and targets (Dec is the peak)
SEASON = {1: 0.85, 2: 0.88, 3: 0.95, 4: 0.97, 5: 1.02, 6: 1.05,
          7: 1.05, 8: 1.02, 9: 0.98, 10: 1.03, 11: 1.18, 12: 1.35}
# Day-of-week traffic multiplier (Mon=0 ... Sun=6)
DOW = {0: 0.90, 1: 0.92, 2: 0.95, 3: 1.00, 4: 1.10, 5: 1.55, 6: 1.25}

HOLIDAYS_2025 = {
    date(2025, 1, 1): "New Year's Day",
    date(2025, 1, 20): "Martin Luther King Jr. Day",
    date(2025, 2, 17): "Presidents' Day",
    date(2025, 5, 26): "Memorial Day",
    date(2025, 6, 19): "Juneteenth",
    date(2025, 7, 4): "Independence Day",
    date(2025, 9, 1): "Labor Day",
    date(2025, 10, 13): "Columbus Day",
    date(2025, 11, 11): "Veterans Day",
    date(2025, 11, 27): "Thanksgiving Day",
    date(2025, 12, 25): "Christmas Day",
}


def write_csv(name, fieldnames, rows):
    path = OUT / name
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def main():
    # ---- dim_date: every day of 2025 -------------------------------------
    dim_date, d = [], date(YEAR, 1, 1)
    while d.year == YEAR:
        dim_date.append({
            "date_key": int(d.strftime("%Y%m%d")),
            "date": d.isoformat(),
            "year": d.year,
            "quarter": (d.month - 1) // 3 + 1,
            "month": d.month,
            "month_name": d.strftime("%B"),
            "day": d.day,
            "day_of_week": d.weekday() + 1,  # 1=Mon ... 7=Sun
            "day_name": d.strftime("%A"),
            "is_weekend": 1 if d.weekday() >= 5 else 0,
            "is_holiday": 1 if d in HOLIDAYS_2025 else 0,
            "holiday_name": HOLIDAYS_2025.get(d, ""),
        })
        d += timedelta(days=1)
    write_csv("dim_date.csv", list(dim_date[0].keys()), dim_date)

    # ---- dim_district ------------------------------------------------------
    write_csv("dim_district.csv",
              ["district_id", "district_name", "region_manager"],
              [{"district_id": i, "district_name": n, "region_manager": m}
               for i, n, m in DISTRICTS])

    # ---- dim_month: one row per month (the conformed month dimension) ------
    # Both fact tables join here on year_month, so a month slicer filters
    # sales and targets together even though the facts sit at different
    # grains (sale line vs store-month).
    month_names = ["January", "February", "March", "April", "May", "June",
                   "July", "August", "September", "October", "November", "December"]
    write_csv("dim_month.csv",
              ["year_month", "year", "month", "month_name", "quarter"],
              [{"year_month": f"{YEAR}-{m:02d}", "year": YEAR, "month": m,
                "month_name": month_names[m - 1], "quarter": (m - 1) // 3 + 1}
               for m in range(1, 13)])

    # ---- dim_store ---------------------------------------------------------
    store_rows = []
    for sid, name, city, did, sqft, _base in STORES:
        store_rows.append({
            "store_id": sid, "store_name": name, "city": city,
            "district_id": did, "open_date": "2019-03-15" if sid <= "S06" else "2021-06-01",
            "size_sqft": sqft,
        })
    write_csv("dim_store.csv", list(store_rows[0].keys()), store_rows)

    # ---- dim_product -------------------------------------------------------
    write_csv("dim_product.csv",
              ["product_id", "product_name", "category", "subcategory", "unit_price", "unit_cost"],
              [{"product_id": p, "product_name": n, "category": c, "subcategory": s,
                "unit_price": up, "unit_cost": uc}
               for p, n, c, s, up, uc in PRODUCTS])

    # ---- dim_salesperson ---------------------------------------------------
    tiers = TIERS[:]
    rng.shuffle(tiers)
    firsts = rng.sample(FIRST_NAMES, 24)
    lasts = rng.sample(LAST_NAMES, 24)
    sp_rows, sp_by_store = [], {}
    for i, (sid, *_rest) in enumerate(STORES):
        for j in range(2):
            k = i * 2 + j
            pid = f"P{k + 1:02d}"
            tier = tiers[k]
            sp_rows.append({
                "salesperson_id": pid,
                "first_name": firsts[k],
                "last_name": lasts[k],
                "full_name": f"{firsts[k]} {lasts[k]}",
                "store_id": sid,
                "hire_date": f"{rng.choice([2019, 2020, 2021, 2022, 2023])}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                "commission_tier": tier,
                "commission_rate": str(TIER_RATE[tier]),
            })
            sp_by_store.setdefault(sid, []).append(pid)
    write_csv("dim_salesperson.csv", list(sp_rows[0].keys()), sp_rows)
    rate_by_sp = {r["salesperson_id"]: Decimal(r["commission_rate"]) for r in sp_rows}

    # ---- fact_sales --------------------------------------------------------
    by_cat = {}
    for p in PRODUCTS:
        by_cat.setdefault(p[2], []).append(p)
    cat_names = list(CATEGORY_WEIGHT.keys())
    cat_w = [CATEGORY_WEIGHT[c] for c in cat_names]

    fact_rows, txn_seq, sale_seq = [], 0, 0
    day = date(YEAR, 1, 1)
    while day.year == YEAR:
        for sid, _name, _city, _did, sqft, _base in STORES:
            # ~6 sale lines per store-day on average, scaled by size,
            # weekday and season; holiday weeks lift traffic slightly
            lam = 4.6 * (sqft / 9000) * DOW[day.weekday()] * SEASON[day.month]
            if day in HOLIDAYS_2025:
                lam *= 0.7  # holiday itself is quiet; the days around it are busy
            # Poisson-like transaction count around lam
            n_txn = max(0, round(rng.gauss(lam, 1.6)))
            for _ in range(n_txn):
                txn_seq += 1
                txn_id = f"T{txn_seq:06d}"
                # one salesperson owns the whole transaction
                sp = rng.choice(sp_by_store[sid])
                rate = rate_by_sp[sp]
                for _ in range(rng.choices([1, 2, 3], weights=[0.60, 0.30, 0.10])[0]):
                    sale_seq += 1
                    cat = rng.choices(cat_names, weights=cat_w)[0]
                    prod = rng.choice(by_cat[cat])
                    qty = rng.choices([1, 2, 3], weights=[0.72, 0.20, 0.08])[0]
                    unit_price = money(Decimal(prod[4]) * Decimal(str(rng.uniform(0.95, 1.05))))
                    sales = money(unit_price * qty)
                    cost = money(Decimal(prod[5]) * qty)
                    commission = money(sales * rate)
                    fact_rows.append({
                        "sale_id": f"S{sale_seq:07d}",
                        "transaction_id": txn_id,
                        "date_key": int(day.strftime("%Y%m%d")),
                        "store_id": sid,
                        "product_id": prod[0],
                        "salesperson_id": sp,
                        "quantity": qty,
                        "unit_price": f"{unit_price:.2f}",
                        "sales_amount": f"{sales:.2f}",
                        "cost_amount": f"{cost:.2f}",
                        "commission_rate": str(rate),
                        "commission_amount": f"{commission:.2f}",
                    })
        day += timedelta(days=1)

    write_csv("fact_sales.csv", list(fact_rows[0].keys()), fact_rows)

    # ---- fact_target: monthly target per store -----------------------------
    # Targets are set as a stretch on each store's own typical monthly
    # run-rate (its realized average month), so attainment lands in a
    # realistic 85-115% band instead of an unreachable blowout. The
    # per-store stretch factor is the "plan" — some stores are asked to
    # grow faster than others. Targets keep the same seasonal shape as
    # the business (Dec is the peak month).
    store_factor = {sid: rng.uniform(0.92, 1.12) for sid, *_ in STORES}
    monthly = {}
    for r in fact_rows:
        monthly.setdefault((r["store_id"], r["date_key"] // 100), Decimal("0"))
        monthly[(r["store_id"], r["date_key"] // 100)] += Decimal(r["sales_amount"])
    target_rows = []
    for sid, _name, _city, _did, _sqft, _base in STORES:
        avg_month = sum(v for (s, _m), v in monthly.items() if s == sid) / 12
        for m in range(1, 13):
            # re-scale the seasonal shape so the 12 targets sum to
            # avg_month * stretch * 12 (keeps the yearly plan honest)
            tgt = money(avg_month * Decimal(str(store_factor[sid]))
                        * Decimal(str(SEASON[m])) / Decimal(str(sum(SEASON.values()) / 12)))
            tgt = (tgt / Decimal(100)).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * 100
            target_rows.append({"store_id": sid, "year_month": f"{YEAR}-{m:02d}",
                                "target_amount": f"{tgt:.2f}"})
    write_csv("fact_target.csv", ["store_id", "year_month", "target_amount"], target_rows)

    # ---- rls_permissions: who may see what --------------------------------
    perm_rows = []
    sp_by_id = {r["salesperson_id"]: r for r in sp_rows}
    tier_rank = {"Associate": 1, "Senior": 2, "Lead": 3}
    for sid, name, _city, did, _sqft, _base in STORES:
        # the higher-tier salesperson of the store is its manager
        mgr = max((sp_by_id[p] for p in sp_by_store[sid]),
                  key=lambda r: tier_rank[r["commission_tier"]])
        perm_rows.append({
            "email": f"{mgr['first_name'].lower()}.{mgr['last_name'].lower()}@harborpine.example",
            "role": "Store Manager",
            "district_id": did,
            "store_id": sid,
        })
    for did, dname, rm in DISTRICTS:
        first, last = rm.split()
        perm_rows.append({
            "email": f"{first.lower()}.{last.lower()}@harborpine.example",
            "role": "District Manager",
            "district_id": did,
            "store_id": "",
        })
    # corporate viewer sees everything (role with no row-level filter)
    perm_rows.append({"email": "dana.lee@harborpine.example", "role": "Corporate",
                      "district_id": "", "store_id": ""})
    write_csv("rls_permissions.csv",
              ["email", "role", "district_id", "store_id"], perm_rows)

    total_sales = sum(Decimal(r["sales_amount"]) for r in fact_rows)
    total_comm = sum(Decimal(r["commission_amount"]) for r in fact_rows)
    print(f"fact_sales rows: {len(fact_rows):,}; transactions: {txn_seq:,}")
    print(f"total sales: ${total_sales:,.2f}; total commission: ${total_comm:,.2f}")


if __name__ == "__main__":
    main()
