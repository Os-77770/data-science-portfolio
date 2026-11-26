# Power BI Sales & Commissions Dashboard — Harbor & Pine Retail

I built this project to get hands-on with the full Power BI workflow
end to end: modeling a star schema, shaping data in Power Query,
writing the DAX measures a sales team actually reads, locking it down
with row-level security, and wiring drill-through from a store summary
to a salesperson detail page. The business question is one every
retail chain asks: **how much did we sell, against what target, and
what did we pay in commission to get there?**

> **Data honesty note:** The dataset is **100% synthetic** — a
> fictional 12-store retail chain ("Harbor & Pine Retail") generated
> by `src/generate_data.py` with a fixed seed (42). No real company,
> store, person, or sales figure is used. Every number below is a
> real output of the reconciliation script (`src/checks.py`) run
> against these files.
>
> **About the .pbix:** Power BI Desktop does not run on Linux, so
> there is no `.pbix` file in this repo. What is here is everything
> needed to assemble it in Power BI Desktop in about fifteen
> minutes: the CSVs, one Power Query `.m` file per table, the DAX
> measures, the RLS role definitions, and the drill-through design —
> plus the verification that proves the numbers are right before any
> visual is built.

---

## Business questions

1. How much did each store sell against its monthly target, and which
   stores are behind?
2. What did we pay in commission, by salesperson and by tier — and
   does the blended rate match the plan?
3. Which salesperson earned the most, and what share of their store's
   commission pool is that?
4. What is the average ticket, and how does the sales mix look by
   category and month?
5. Can a store manager see only their own store, and a district
   manager only their own district?

## The model (star schema)

Full design doc: `star_schema.md`. Data dictionary:
`data_dictionary.md`.

```
dim_date ──► fact_sales ◄── dim_store ◄── dim_district
dim_month ─► fact_sales      dim_store ──► fact_target
dim_month ─► fact_target     dim_product ──► fact_sales
                             dim_salesperson ──► fact_sales
```

- `fact_sales`: 35,157 rows, one row per sale line (23,369
  transactions), full year 2025. Grain is one product on one
  transaction.
- `fact_target`: 144 rows, one row per store per month.
- `dim_month` is the conformed month dimension both facts join, so
  one month slicer filters sales *and* targets together. Targets
  sit at store-month grain and have no day to join on, so they do
  not join `dim_date` — that is a deliberate design decision, not
  an oversight, and it is explained in `star_schema.md`.
- `dim_district` is a snowflake off `dim_store`: it carries the
  region manager and it is the table the District Manager RLS role
  filters on.

Commission plan (in `dim_salesperson`): Lead 7%, Senior 5%,
Associate 3%. The rate actually paid on each sale is also stored on
the fact row as the audit trail — the reconciliation script proves
every row's rate equals the salesperson's tier rate (0 mismatches).

## Power Query (`power_query/`)

One `.m` file per table, each pasteable into a blank query's
Advanced Editor. Load order, the date-table marking step, and the
relationship checklist are in `power_query/README.md`. Nothing is
aggregated in Power Query — totals are DAX measures, so every visual
stays correct under any filter. Two transformations worth noting:

- `fact_sales` gets a `year_month` column derived from `date_key`
  (the join to `dim_month`) and a `gross_profit` column
  (`sales_amount − cost_amount`).
- The load has a data-quality guard that drops rows with quantity
  ≤ 0 or a non-positive sale amount. The generator never produces
  them, so the guard should remove 0 rows — if it ever removes any,
  the source file changed and the load needs investigating.

## DAX measures (`dax/measures.dax`)

| Measure | What it answers |
|---|---|
| `Total Sales` | `SUM(fact_sales[sales_amount])` |
| `Total Cost`, `Gross Profit`, `Gross Margin %` | Margin analysis |
| `Total Commission` | `SUM(fact_sales[commission_amount])` |
| `Commission Rate` | `DIVIDE([Total Commission], [Total Sales])` — 4.30% for the year |
| `Commission by Salesperson` | Each salesperson's commission (use with salesperson on rows) |
| `Commission Rank` | `RANKX` dense rank by commission |
| `Commission Share %` | Each person's share of the commission pool in context |
| `YTD Sales` | `TOTALYTD([Total Sales], dim_date[date])` (dim_date marked as date table) |
| `Total Target` | `SUM(fact_target[target_amount])` |
| `Sales vs Target` | `DIVIDE([Total Sales], [Total Target])` — 97.0% for the year |
| `Sales vs Target Variance` | `[Total Sales] - [Total Target]` |
| `Average Ticket` | `DIVIDE([Total Sales], DISTINCTCOUNT(fact_sales[transaction_id]))` — $150.05 |
| `Commission per Transaction` | Commission per ticket |

There is deliberately no prior-year measure: the dataset is a single
year (2025), so `SAMEPERIODLASTYEAR` would always be blank. A
same-period comparison needs a second year of source data.

## Row-level security (`rls/`)

Three roles, defined in `rls/rls_design.md`, driven by the hidden
`rls_permissions` table (16 rows: 12 store managers, 3 district
managers, 1 corporate viewer):

- **Store Manager** — filters `dim_store` to their store. The
  filter flows to both facts, so their target card and sales card
  agree.
- **District Manager** — filters `dim_district` to their district.
- **Corporate** — no filter, sees all 12 stores.

A store manager opening the salesperson detail page sees only their
own store's two salespeople. The design doc includes the exact DAX
filter expressions and a test script (including "View as" in Desktop
with the test emails).

## Drill-through (`drillthrough/`)

Store Summary → Salesperson Detail, designed in
`drillthrough/drillthrough_design.md`. The detail page receives
`store_id`, `store_name`, and `year_month` from the summary page,
keeps all filters on, and has a Back button. It shows the store's
salespeople with Total Sales, Total Commission, Commission Rate,
Average Ticket, Commission Rank, and Commission Share % — and the
rank is the rank **within that store**, because the store filter
stays in context.

## Verification — I do not trust a load I have not reconciled

`src/checks.py` recomputes every number independently from the CSVs
(Decimal math, exact to the cent). All 29 checks pass:

```
[PASS] row count fact_sales >= 20,000: rows=35,157
[PASS] row count dim_date = 365: rows=365
[PASS] row count dim_store = 12: rows=12
[PASS] row count dim_salesperson = 24: rows=24
[PASS] row count fact_target = 144: rows=144
[PASS] total sales ties to quantity x unit_price: stored=$3,506,472.07 recomputed=$3,506,472.07
[PASS] total cost ties to quantity x unit_cost: stored=$1,928,372.05 recomputed=$1,928,372.05
[PASS] commission_amount = sales_amount x tier rate on every row: mismatched rows=0
[PASS] total commission ties to recomputed commission: stored=$150,607.74 recomputed=$150,607.74
[PASS] referential integrity: 0 orphaned foreign keys
[PASS] dim_date covers every day of 2025, no gaps or duplicates
[PASS] fact_sales covers all 12 months of 2025
[PASS] fact_target has one row per store x month, no duplicates
[PASS] overall sales vs target is in a sane band (80-120%): attainment=97.0%
[PASS] one transaction = one store, one date, one salesperson: transactions=23,369 inconsistent=0
[PASS] rls_permissions: 12 store managers + 3 district managers + 1 corporate
... (29/29 passed — full output in outputs/checks_output.txt)
```

One check caught a real bug while I was building this: the first
run showed 499 commission rows off by a cent. The cause was a
rounding-convention mismatch — the generator rounds half-up and my
first check script rounded half-even. The data was right; the check
was wrong. I fixed the check to use the same half-up convention and
it passes exactly now. That is the point of reconciling: the script
has to be as honest as the data.

## Findings (real outputs from the reconciled data)

- **Sales: $3,506,472.07** on 23,369 transactions (35,157 sale
  lines). **Target: $3,614,600.00 — attainment 97.0%.** The chain
  missed plan by $108,127.93, but the story is store-level: Troy
  beat target at 105.0% while Petoskey (90.3%) and Ann Arbor (90.4%)
  are the furthest behind. Those two are the stores a district
  manager would visit first.
- **By district:** South 98.9%, Central 96.3%, North 95.2%. The gap
  is small, but North is the only district under 96% — and its
  weakest store (Petoskey) is the chain's weakest overall.
- **Commission: $150,607.74 paid (4.30% blended).** By tier: Lead
  7.00% ($38,996.50), Senior 5.00% ($57,816.92), Associate 3.00%
  ($53,794.32). Associates wrote the most sales dollars
  ($1,793,112.55) but took the smallest share of the commission
  pool — that is the plan working as designed, and it is the number
  I would show a CFO before changing any rate.
- **Top salesperson: Henry Grant — $224,357.11 in sales,
  $6,731.06 in commission.** Top store: Detroit, $444,525.27.
- **Average ticket: $150.05. Gross margin: 45.0%.**
- **Mix:** Home Goods is the biggest category (31.0% of sales),
  then Electronics (27.7%), Apparel (24.7%), Sporting Goods
  (16.5%). December is the peak month ($377,863.19); January the
  lowest ($233,871).
- **Seasonality is real but modest:** monthly sales run $233k–$378k.
  The December peak is a staffing and inventory story, not a
  surprise — the targets already carry the same seasonal shape.

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # pandas, numpy (checks use stdlib + Decimal only)

python src/generate_data.py   # data/*.csv (synthetic, seed 42)
python src/checks.py          # reconciliation checks (all must PASS)
```

Then assemble the `.pbix` in Power BI Desktop following
`power_query/README.md` (load order, mark the date table, set the
relationships in `star_schema.md`, paste the measures from
`dax/measures.dax`, set the roles from `rls/rls_design.md`).

## Files

```
powerbi-sales-commissions/
├── README.md
├── TALKING_POINTS.md          (private — interview notes, not for GitHub)
├── requirements.txt
├── star_schema.md
├── data_dictionary.md
├── data/
│   ├── dim_date.csv           (365 rows)
│   ├── dim_month.csv          (12 rows)
│   ├── dim_district.csv       (3 rows)
│   ├── dim_store.csv          (12 rows)
│   ├── dim_product.csv        (24 rows)
│   ├── dim_salesperson.csv    (24 rows)
│   ├── fact_sales.csv         (35,157 rows)
│   ├── fact_target.csv        (144 rows)
│   └── rls_permissions.csv    (16 rows)
├── src/
│   ├── generate_data.py
│   └── checks.py
├── power_query/               (one .m file per table + README)
├── dax/
│   └── measures.dax
├── rls/
│   └── rls_design.md
├── drillthrough/
│   └── drillthrough_design.md
└── outputs/
    ├── checks_output.txt      (29/29 PASS)
    └── summary.txt
```
