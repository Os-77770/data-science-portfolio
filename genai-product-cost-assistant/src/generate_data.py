"""Generate the synthetic documents and cost database for this project.

Everything here is fictional: invented suppliers, prices, and events, made
with a fixed seed so the data regenerates identically. No real company data
is used anywhere.
"""

import os
import random
import sqlite3

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(BASE, "data", "documents")
DB_PATH = os.path.join(BASE, "data", "db", "costs.db")

DOCUMENTS = {
    "01_master_supply_agreement_copperline.txt": """MASTER SUPPLY AGREEMENT - COPPERLINE METALS
Effective date: January 1, 2025. Parties: Buyer and Copperline Metals LLC.
Supplier: Copperline Metals LLC, 1200 Foundry Way, Cleveland, OH.
Products covered: cold-rolled steel coil and hot-rolled steel plate.

Pricing - Clause 4.2 Steel Index Adjustment: The unit price for steel coil
is USD 2.40 per kilogram from January through May 2025. From June 1, 2025,
the unit price adjusts to USD 2.59 per kilogram, an increase of 8 percent,
following the published steel index movement for the first quarter of 2025.
The adjusted price of USD 2.59 per kilogram applies for the remainder of
the contract term through December 31, 2025. No further index adjustment
is scheduled in 2025. Steel plate is priced separately at USD 1.85 per
kilogram for the full year with no adjustment.

Payment terms: Net 30 days from invoice date. Late payment carries a
1.5 percent monthly charge. Delivery: FOB destination, freight included
in the unit price. Minimum order quantity is 500 kilograms per shipment.

Audit rights: The buyer may audit Copperline Metals invoices and weigh
tickets once per calendar year with 30 days written notice. Renewal: this
agreement renews automatically for successive 12 month terms unless
either party gives 90 days written notice of non-renewal.
""",
    "02_rate_sheet_vantage_packaging.txt": """VANTAGE PACKAGING CO - RATE SHEET 2025
Effective: January 1, 2025 through December 31, 2025.

Corrugated shipping boxes, standard size: USD 1.20 per unit.
Corrugated shipping boxes, large size: USD 2.10 per unit.
Protective foam inserts: USD 0.45 per unit.
Pallet wrap, per roll: USD 18.50 per roll.

Fuel surcharge: From September 1, 2025, a fuel surcharge of 3 percent
applies to all Vantage Packaging invoices. The surcharge is calculated
on the invoice subtotal before tax. The surcharge was introduced because
of rising diesel prices in the third quarter of 2025. Invoices from
January through August 2025 carry no fuel surcharge. The surcharge rate
is reviewed quarterly and may change with 30 days notice.

Delivery: Orders placed before noon ship the next business day. Delivery
is free for orders over USD 500. Orders under USD 500 carry a USD 25
delivery fee. Payment terms: Net 30 days.
""",
    "03_cost_memo_northpeak_volume.txt": """INTERNAL COST MEMO - NORTHPEAK POLYMERS VOLUME CHANGE
Date: April 8, 2025. From: Procurement. Subject: NorthPeak order volumes.

NorthPeak Polymers supplies resin pellets and polymer film used in our
production line. Starting in April 2025, our monthly order volume for
resin pellets falls by about 35 percent. The reason is a production
schedule change: one production line moves to a two-shift pattern in
April, which reduces resin consumption. The unit price for resin pellets
does not change. It stays at USD 3.10 per kilogram for the full year.
Polymer film volume is unchanged.

Effect on cost: because the unit price is flat, the monthly spend with
NorthPeak Polymers drops in April purely from lower volume, not from a
price change. This is a volume variance, not a price variance. The
production schedule change is expected to last through the end of 2025,
so monthly volumes stay at the lower level from April onward.
""",
    "04_logistics_rate_notice_bluerock.txt": """BLUEROCK LOGISTICS - RATE CHANGE NOTICE
Date: February 15, 2025. Effective: March 1, 2025.

BlueRock Logistics provides freight shipments and warehousing for our
inbound materials. From March 1, 2025, the per-shipment freight rate
increases from USD 410 per shipment to USD 455 per shipment, an increase
of USD 45 per shipment. The warehousing rate is unchanged at USD 12.00
per pallet per month.

Reason given by BlueRock: higher driver wages and toll increases on the
main freight corridor. The new rate of USD 455 per shipment applies to
all shipments from March 1, 2025 onward. Shipments in January and
February 2025 were billed at the old rate of USD 410 per shipment.
""",
    "05_price_list_summit_chemicals.txt": """SUMMIT CHEMICALS - PRICE LIST 2025
Effective: January 1, 2025 through December 31, 2025.

Industrial solvent, per liter: USD 6.75.
Industrial adhesive, per kilogram: USD 9.40.
Cleaning compound, per liter: USD 4.20.

Summit Chemicals pricing is fixed for the whole of 2025. There are no
price increases, no surcharges, and no fuel adjustments scheduled in
2025. The price list above applies to every month from January through
December 2025. Payment terms: Net 30 days. Delivery is included in the
listed prices for orders over USD 300.
""",
    "06_supplier_agreement_ironwood.txt": """SUPPLIER AGREEMENT - IRONWOOD PAPER CO
Effective date: January 1, 2025. Supplier: Ironwood Paper Co.

Products: kraft paper at USD 0.85 per kilogram and tissue paper at
USD 1.30 per kilogram, January through September 2025. From October 1,
2025, the price of kraft paper rises to USD 0.89 per kilogram and tissue
paper rises to USD 1.37 per kilogram, an increase of about 5 percent.
The increase follows a mill price increase announced by Ironwood in
September 2025.

Seasonal volume: order volumes for kraft paper rise by about 25 percent
in November and December 2025 for the holiday packaging season. Tissue
paper volume is steady through the year. Payment terms: Net 30 days.
""",
    "07_procurement_policy_variance_review.txt": """PROCUREMENT POLICY - MONTHLY COST VARIANCE REVIEW
Effective: January 1, 2025.

Every month, the procurement team reviews supplier costs against the
previous month. A variance is flagged for review when a supplier's total
monthly cost moves by more than 5 percent or by more than USD 2,000,
whichever is reached first.

For each flagged variance, the reviewer must identify the cause and
classify it as one of three types: a price variance (the unit price
changed), a volume variance (the quantity ordered changed), or a
surcharge variance (a surcharge was added or changed). The explanation
must name the supplier, the months compared, the dollar change, and the
contract clause or event that caused it. The review is documented in a
one-page variance note and filed with the monthly cost report.
""",
    "08_cost_memo_q2_2025_review.txt": """INTERNAL COST MEMO - Q2 2025 COST REVIEW
Date: July 10, 2025. From: Procurement. Subject: Second quarter review.

Total supplier spend in the second quarter of 2025 was higher than in
the first quarter. The largest driver was Copperline Metals. Its unit
price for steel coil rose from USD 2.40 to USD 2.59 per kilogram on
June 1, 2025, an 8 percent increase under clause 4.2 of the master
supply agreement, the steel index adjustment. June spend with Copperline
rose accordingly even though order quantities were steady.

Other items in the quarter: BlueRock Logistics freight cost rose from
March because the per-shipment rate went from USD 410 to USD 455.
NorthPeak Polymers spend fell from April because order volume dropped
about 35 percent after the production schedule change; the unit price
did not change. Summit Chemicals spend was flat all quarter, with no
price changes.
""",
    "09_surcharge_schedule_general.txt": """GENERAL SURCHARGE SCHEDULE
Effective: January 1, 2025.

A fuel surcharge may be applied by a supplier when diesel prices move
sharply. The surcharge is stated as a percentage of the invoice subtotal
before tax. Each supplier sets its own surcharge rate and start date,
and must give 30 days written notice before a surcharge starts.

Current surcharges in effect: Vantage Packaging applies a 3 percent fuel
surcharge from September 1, 2025. No other supplier currently applies a
fuel surcharge. A handling fee of USD 15 per order applies to rush
orders only. Surcharges are shown as a separate line on the invoice so
they can be checked against the agreed rate.
""",
    "10_master_supply_agreement_general_terms.txt": """MASTER SUPPLY AGREEMENT - GENERAL TERMS
Effective date: January 1, 2025.

Payment terms: Net 30 days from invoice date for all suppliers under a
master supply agreement. Invoices are paid by bank transfer. Disputed
amounts must be raised within 15 days of the invoice date.

Renewal: each master supply agreement renews automatically for successive
12 month terms unless either party gives 90 days written notice before
the renewal date. Termination for convenience requires 90 days written
notice. Termination for material breach requires 30 days written notice
and a chance to cure.

Audit rights: the buyer may audit a supplier's invoices, delivery notes,
and price calculations once per calendar year with 30 days written
notice. The supplier must keep records for three years.
""",
}

SUPPLIERS = [
    (1, "Copperline Metals", "Raw Materials", "MSA-2025-COP"),
    (2, "Vantage Packaging", "Packaging", "RS-2025-VAN"),
    (3, "NorthPeak Polymers", "Raw Materials", "MSA-2025-NPK"),
    (4, "BlueRock Logistics", "Logistics", "RN-2025-BLR"),
    (5, "Summit Chemicals", "Chemicals", "PL-2025-SUM"),
    (6, "Ironwood Paper Co", "Paper", "SA-2025-IRW"),
]

PRODUCTS = [
    (1, 1, "Cold-rolled steel coil", "kg", 2.40),
    (2, 1, "Hot-rolled steel plate", "kg", 1.85),
    (3, 2, "Corrugated shipping boxes", "unit", 1.20),
    (4, 2, "Protective foam inserts", "unit", 0.45),
    (5, 3, "Resin pellets", "kg", 3.10),
    (6, 3, "Polymer film", "kg", 2.60),
    (7, 4, "Freight shipment", "shipment", 410.00),
    (8, 4, "Warehousing", "pallet-month", 12.00),
    (9, 5, "Industrial solvent", "liter", 6.75),
    (10, 5, "Industrial adhesive", "kg", 9.40),
    (11, 6, "Kraft paper", "kg", 0.85),
    (12, 6, "Tissue paper", "kg", 1.30),
]

# (supplier_id, event_date, description)
COST_EVENTS = [
    (1, "2025-06-01", "Steel index adjustment: steel coil unit price rose from USD 2.40 to USD 2.59 per kg (+8%) under MSA clause 4.2."),
    (2, "2025-09-01", "Fuel surcharge of 3% introduced on all invoices (diesel prices rose in Q3 2025)."),
    (3, "2025-04-01", "Production schedule change: resin pellet order volume fell about 35% from April onward; unit price unchanged."),
    (4, "2025-03-01", "Per-shipment freight rate rose from USD 410 to USD 455 (+USD 45) due to driver wages and toll increases."),
    (6, "2025-10-01", "Mill price increase: kraft paper USD 0.85 to USD 0.89 per kg and tissue paper USD 1.30 to USD 1.37 per kg (+5%)."),
]

MONTHS = ["2025-%02d" % m for m in range(1, 13)]

BASE_QTY = {
    1: 1000.0, 2: 600.0, 3: 8000.0, 4: 4000.0, 5: 900.0, 6: 700.0,
    7: 22.0, 8: 40.0, 9: 300.0, 10: 150.0, 11: 1200.0, 12: 800.0,
}

SEASONAL = {1: 0.95, 2: 0.97, 3: 1.00, 4: 1.02, 5: 1.03, 6: 1.05,
            7: 1.04, 8: 1.02, 9: 1.00, 10: 1.05, 11: 1.12, 12: 1.08}


def unit_price(product_id, month):
    """Unit price for a product in a given month (YYYY-MM)."""
    m = int(month[5:7])
    if product_id == 1 and m >= 6:
        return 2.59
    if product_id == 7 and m >= 3:
        return 455.00
    if product_id == 11 and m >= 10:
        return 0.89
    if product_id == 12 and m >= 10:
        return 1.37
    return dict((p[0], p[4]) for p in PRODUCTS)[product_id]


def quantity(product_id, month, rng):
    m = int(month[5:7])
    q = BASE_QTY[product_id] * SEASONAL[m]
    if product_id == 5 and m >= 4:  # NorthPeak resin volume drop
        q *= 0.65
    if product_id == 11 and m >= 11:  # Ironwood seasonal kraft volume
        q *= 1.25
    q *= rng.uniform(0.97, 1.03)
    return round(q, 2)


def surcharge_pct(supplier_id, month):
    m = int(month[5:7])
    if supplier_id == 2 and m >= 9:
        return 0.03
    return 0.0


def main():
    os.makedirs(DOCS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    for name, text in DOCUMENTS.items():
        with open(os.path.join(DOCS_DIR, name), "w") as f:
            f.write(text.strip() + "\n")

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    rng = random.Random(42)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE suppliers (
            id INTEGER PRIMARY KEY, name TEXT, category TEXT, contract_ref TEXT);
        CREATE TABLE products (
            id INTEGER PRIMARY KEY, supplier_id INTEGER, name TEXT,
            unit TEXT, base_price REAL,
            FOREIGN KEY (supplier_id) REFERENCES suppliers(id));
        CREATE TABLE monthly_costs (
            id INTEGER PRIMARY KEY, supplier_id INTEGER, product_id INTEGER,
            month TEXT, quantity REAL, unit_price REAL, surcharge_pct REAL,
            amount REAL,
            FOREIGN KEY (supplier_id) REFERENCES suppliers(id),
            FOREIGN KEY (product_id) REFERENCES products(id));
        CREATE TABLE cost_events (
            id INTEGER PRIMARY KEY, supplier_id INTEGER, event_date TEXT,
            description TEXT,
            FOREIGN KEY (supplier_id) REFERENCES suppliers(id));
    """)
    cur.executemany("INSERT INTO suppliers VALUES (?,?,?,?)", SUPPLIERS)
    cur.executemany("INSERT INTO products VALUES (?,?,?,?,?)", PRODUCTS)
    cur.executemany(
        "INSERT INTO cost_events (supplier_id, event_date, description) VALUES (?,?,?)",
        COST_EVENTS)
    for pid, sid, _name, _unit, _price in PRODUCTS:
        for month in MONTHS:
            q = quantity(pid, month, rng)
            p = unit_price(pid, month)
            s = surcharge_pct(sid, month)
            amount = round(q * p * (1 + s), 2)
            cur.execute(
                "INSERT INTO monthly_costs (supplier_id, product_id, month, "
                "quantity, unit_price, surcharge_pct, amount) "
                "VALUES (?,?,?,?,?,?,?)",
                (sid, pid, month, q, p, s, amount))
    conn.commit()
    n_costs = cur.execute("SELECT COUNT(*) FROM monthly_costs").fetchone()[0]
    total = cur.execute("SELECT ROUND(SUM(amount),2) FROM monthly_costs").fetchone()[0]
    conn.close()
    print("documents: %d" % len(DOCS_DIR and DOCUMENTS))
    print("monthly_costs rows: %d" % n_costs)
    print("total 2025 spend: $%s" % format(total, ",.2f"))


if __name__ == "__main__":
    main()
