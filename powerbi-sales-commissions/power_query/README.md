# Power Query — how to load this model

Power BI Desktop cannot run on this Linux machine, so the queries are
supplied as `.m` files: paste each one into a blank query
(Home → Transform Data → New Source → Blank Query → Advanced Editor),
then set `FolderPath` on the first line of each file to the folder
holding `data/` on your machine.

## Load order

Dimensions first (they have no dependencies), then the facts:

1. `dim_date.m`
2. `dim_month.m`
3. `dim_district.m`
4. `dim_store.m`
5. `dim_product.m`
6. `dim_salesperson.m`
7. `fact_sales.m`
8. `fact_target.m`

## After loading

1. **Mark the date table:** select `dim_date`, then Table tools →
   Mark as Date Table → `dim_date[date]`. This is what makes
   `TOTALYTD` in `dax/measures.dax` behave correctly.
2. **Set the relationships** exactly as listed in `star_schema.md`
   (all single-direction, one-to-many, all active). If Power BI
   auto-detects anything else (it sometimes guesses a relationship
   between the two fact tables on `store_id` — wrong), delete it.
3. **Set data types / formats in the model:** `sales_amount`,
   `cost_amount`, `commission_amount`, `target_amount` → Currency,
   2 decimals; `commission_rate` → Percentage, 2 decimals;
   `date_key` → Whole Number; `quantity` → Whole Number.
4. **Paste the measures** from `dax/measures.dax` (Modeling → New
   Measure, one per block) and **set the RLS roles** from
   `rls/rls_design.md`.
5. **Run `src/checks.py` first** and confirm 29/29 PASS before
   trusting any visual. If a check fails, the source files changed
   and the model should not be published until the data is fixed.

## What each query does

| File | Source | Key steps |
|---|---|---|
| `dim_date.m` | `dim_date.csv` | Types; blank holiday names → ""; adds `year_month` ("YYYY-MM") |
| `dim_month.m` | `dim_month.csv` | Types only — the conformed month dimension |
| `dim_district.m` | `dim_district.csv` | Types; trims text |
| `dim_store.m` | `dim_store.csv` | Types; `open_date` to date; trims text |
| `dim_product.m` | `dim_product.csv` | Types; money to number; trims text |
| `dim_salesperson.m` | `dim_salesperson.csv` | Types; `hire_date` to date; trims text |
| `fact_sales.m` | `fact_sales.csv` | Types; drops invalid rows (quantity ≤ 0 or amount ≤ 0 — should be 0 rows); adds `year_month` and `gross_profit` |
| `fact_target.m` | `fact_target.csv` | Types; drops non-positive targets (should be 0 rows) |

Nothing is aggregated in Power Query. Totals are DAX measures, so
every visual stays correct under any filter, and the reconciliation
script can keep proving the model ties to the source files.
