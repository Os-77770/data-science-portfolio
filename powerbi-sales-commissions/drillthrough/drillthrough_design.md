# Drill-Through Design — Store Summary → Salesperson Detail

## The flow

```
Store Summary page                     Salesperson Detail page
┌──────────────────────────────┐       ┌──────────────────────────────┐
│ KPI cards: Total Sales,      │       │ Back button (top left)       │
│ Sales vs Target, Total       │       │                              │
│ Commission                   │       │ Title: "[Store] — Salesperson│
│                              │       │  Detail" (store name passed  │
│ Matrix: district → store     │──────▶│  through from the summary)   │
│ (right-click a store row →   │       │                              │
│  Drill through → Salesperson │       │ Table: salesperson, Total    │
│  Detail)                     │       │ Sales, Total Commission,     │
│                              │       │ Commission Rate, Avg Ticket, │
│ Bar: sales by month          │       │ Commission Rank              │
│ Donut: sales by category     │       │                              │
│                              │       │ Bar: commission by           │
│ Slicers: dim_month,          │       │ salesperson (same table,     │
│ dim_district                 │       │ visual form)                 │
└──────────────────────────────┘       │                              │
                                       │ KPI cards: store Total Sales,│
                                       │ store Total Commission,      │
                                       │ store Average Ticket         │
                                       └──────────────────────────────┘
```

## How drill-through is configured (Power BI Desktop)

On the **Salesperson Detail** page, in the Visualizations pane →
Drill through → drag these fields into the drill-through well:

| Field passed | Source | Why |
|---|---|---|
| `dim_store[store_id]` | Store Summary matrix row | The store being drilled into — filters the whole detail page to that store |
| `dim_store[store_name]` | Store Summary matrix row | Display only — used in the page title so the reader knows which store they are looking at |
| `dim_month[year_month]` | Page-level filter of the Store Summary | Carries the month selection through, so drilling from "March" shows March's detail, not the full year |

Settings on the detail page:
- **Keep all filters: ON.** The month and district slicers from the
  summary page stay applied — otherwise the detail page would silently
  show a different period than the page the user came from.
- **Cross-report: OFF.** Drill-through stays inside this report.
- Add a **Back button** (Insert → Buttons → Back) at the top left of
  the detail page. Without it, users get stuck — right-click drill
  through has no built-in way back.

The right-click entry point is the **store row of the matrix** on the
Store Summary page. A user right-clicking a *district* row gets the
district passed instead (Power BI passes whatever level they click),
which is why the drill-through well takes `store_id` specifically:
drilling from a district row still filters to that district's stores
only through the page filters, and the title will show the district's
first store — a known Power BI behavior worth knowing, not a bug in
this design. In practice, users drill from store rows.

## Measures shown on the detail page

All from `dax/measures.dax`, evaluated in the drilled store context:

| Measure | What it answers |
|---|---|
| `Total Sales` | How much this store sold (in the selected months) |
| `Total Commission` | What the store's salespeople earned |
| `Commission Rate` | Blended rate actually paid in this store |
| `Average Ticket` | Typical transaction size here |
| `Commission by Salesperson` | Each salesperson's commission (table rows) |
| `Commission Rank` | Who earned most / least in this store |
| `Commission Share %` | Each person's share of the store's commission pool |
| `Sales vs Target` | This store against its own target |

## What the detail page must NOT show

- **No other store's salespeople.** The drill-through filter on
  `store_id` guarantees this, and RLS guarantees it a second time:
  a store manager drilling through sees only their own store's two
  salespeople even if they somehow reached the page without the
  filter.
- **No company-wide ranks presented as store ranks.** `Commission
  Rank` uses `ALL ( dim_salesperson[full_name] )`, which clears the
  salesperson filter but keeps the store filter — so on the detail
  page the rank is the rank **within that store**. If the same
  measure is used on a company page, it ranks company-wide. Same
  measure, different context — that is the point of the measure, and
  it is why the detail page labels it "Rank in store".

## Test script (run in Power BI Desktop before publishing)

1. On Store Summary, filter to March 2025, right-click the Detroit
   row → Drill through → Salesperson Detail. The detail page title
   should read Detroit, the month filter should still say March,
   and the table should list Detroit's two salespeople only.
2. Add the table's Total Sales column: it must equal Detroit's
   March sales (cross-check against the fact table, or against
   `src/checks.py` output — the script's figures are the source of
   truth, not the visual).
3. Click Back: the summary page must still show March 2025 and the
   same store selection — drill-through must not reset the page.
4. View as the Detroit store manager (`nadia.ahmed@harborpine.example`,
   Store Manager role): the detail page shows Detroit's two
   salespeople. View as the North district manager
   (`maya.thompson@harborpine.example`): drilling from a North store
   works; drilling from a South store is impossible because the
   South stores are not visible to begin with.
