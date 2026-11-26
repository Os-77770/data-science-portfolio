# Star Schema Design — Harbor & Pine Retail Sales & Commissions

## Grain

| Table | Grain | Rows |
|---|---|---|
| `fact_sales` | One row per **sale line** (one product on one transaction) | 35,157 |
| `fact_target` | One row per **store per month** | 144 |

A transaction is 1–3 sale lines (23,369 transactions). A sale line
never spans stores, dates, or salespeople — those are all single-valued
on the row, which is what makes the star work: every filter on a
dimension slices the fact cleanly.

## Tables and keys

```
dim_date ─────────┐
  date_key  PK    │  (int, YYYYMMDD)
  date            │
  year, quarter, month, month_name, day, day_of_week, day_name,
  is_weekend, is_holiday, holiday_name

dim_month ────────┐
  year_month  PK  │  (text, YYYY-MM)          dim_district ─────┐
  year, month, month_name, quarter                             │
                                                               ▼
dim_store ────────┐                                   district_id  PK
  store_id  PK    │                                   district_name
  store_name      │                                   region_manager
  city            │
  district_id  FK ────────────────────────────────────┘
  open_date, size_sqft

dim_product ──────┐
  product_id  PK  │
  product_name, category, subcategory, unit_price, unit_cost

dim_salesperson ──┐
  salesperson_id  PK
  first_name, last_name, full_name
  store_id  FK -> dim_store
  hire_date, commission_tier, commission_rate

fact_sales
  sale_id            PK
  transaction_id     (groups 1-3 lines into one ticket)
  date_key           FK -> dim_date
  store_id           FK -> dim_store
  product_id         FK -> dim_product
  salesperson_id     FK -> dim_salesperson
  quantity, unit_price, sales_amount, cost_amount,
  commission_rate, commission_amount

fact_target
  store_id      FK -> dim_store   ┐ composite key
  year_month    FK -> dim_month   ┘
  target_amount
```

## Relationships (all single-direction, one-to-many)

| From (one side) | To (many side) | On | Notes |
|---|---|---|---|
| `dim_date[date_key]` | `fact_sales[date_key]` | date_key | Day-level analysis, YTD |
| `dim_month[year_month]` | `fact_sales[year_month]` | year_month | Derived in Power Query from `date_key` (see `power_query/fact_sales.m`) |
| `dim_month[year_month]` | `fact_target[year_month]` | year_month | **Conformed month dimension** — the two facts share it, so one month slicer filters sales *and* targets together |
| `dim_store[store_id]` | `fact_sales[store_id]` | store_id | |
| `dim_store[store_id]` | `fact_target[store_id]` | store_id | |
| `dim_district[district_id]` | `dim_store[district_id]` | district_id | Snowflake branch off `dim_store` (see below) |
| `dim_product[product_id]` | `fact_sales[product_id]` | product_id | |
| `dim_salesperson[salesperson_id]` | `fact_sales[salesperson_id]` | salesperson_id | |

Cross-filter direction is single everywhere (dimension → fact). No
bidirectional relationships: they hide where a filter comes from and
they break RLS (a bidirectional filter can leak rows across a role).

## Two design decisions worth defending

**1. Why a separate `dim_month` instead of relating targets to `dim_date`?**

The facts sit at different grains: sales are daily, targets are
monthly. `fact_target` has no day to join on, so it cannot join
`dim_date` directly. The options were (a) a `TREATAS` measure that
pushes the date filter into the target table with no physical
relationship, or (b) a conformed month dimension both facts join.
I chose (b): it is visible in the model diagram, it works in every
visual without measure tricks, and a month slicer on `dim_month`
filters both facts at once. The `dim_date` table stays for day-level
work (daily trend, weekday patterns, YTD). One consequence to know:
a slicer on `dim_date` filters `fact_sales` only, not `fact_target` —
the report's date filtering is done on `dim_month` for that reason,
and the drill-through pages pass `store_id` plus `year_month`.

**2. Why is `dim_district` a snowflake instead of flattened into `dim_store`?**

Districts have their own attributes (region manager) and their own
security role (district managers see a whole district). Keeping
`dim_district` as its own table makes the RLS filter a single clean
expression on `dim_district[district_id]` instead of a filter buried
inside the store table. The cost is one extra join, which is nothing
at this size. If the model grew a second fact that also needed
district (say, a store-level inventory fact), the district dimension
is already there to conform to.

## What is deliberately NOT in the model

- **No `dim_customer`.** The source data has no customer identifiers,
  so a customer dimension would be invented. The commission question
  is about salespeople, not customers.
- **No pre-aggregated month table.** Monthly totals are measures
  (`Total Sales`, `Total Target`), not a table — the model stays
  additive and the measures stay correct under any filter.
- **No bidirectional relationships and no inactive relationships.**
  Every relationship is active and single-direction, so `USERELATIONSHIP`
  is never needed and filter flow is always dimension → fact.
- **`commission_rate` is stored on the fact row** (copied from
  `dim_salesperson` at load) as well as on the dimension. That is
  deliberate: it is the audit trail. The reconciliation script proves
  every fact row's rate equals the salesperson's current rate
  (`checks.py`, 0 mismatches), and if a rate ever changed mid-year
  the fact would still show what was actually paid on that sale.
