# Row-Level Security Design — Harbor & Pine Retail

## Principle

A store manager sees **one store**. A district manager sees **one
district**. Corporate sees **everything**. The rule is enforced in the
model, not in the visuals — no visual can show a row the role is not
allowed to see, and no slicer can be used to work around it.

## The permissions table

`data/rls_permissions.csv` loads into the model as a **hidden** table
called `rls_permissions`. It has **no relationships** to any other
table: it exists only so the role filters below can look a user up.
16 rows: 12 store managers, 3 district managers, 1 corporate viewer.
Emails use the `.example` domain — they are fictional identities for
testing, not real addresses.

| email | role | district_id | store_id |
|---|---|---|---|
| `{first}.{last}@harborpine.example` | Store Manager | (store's district) | S01 … S12, one row each |
| `maya.thompson@harborpine.example` | District Manager | D01 | — |
| `james.okafor@harborpine.example` | District Manager | D02 | — |
| `priya.nair@harborpine.example` | District Manager | D03 | — |
| `dana.lee@harborpine.example` | Corporate | — | — |

## Roles and DAX filter expressions

Create these in Modeling → Manage Roles. Each role filters **one
dimension table**; the filter then flows to the facts through the
single-direction relationships.

### 1. Store Manager — filter on `dim_store`

```dax
[store_id] IN SELECTCOLUMNS(
    FILTER (
        'rls_permissions',
        'rls_permissions'[email] = USERPRINCIPALNAME()
    ),
    "store_id", 'rls_permissions'[store_id]
)
```

Why filter `dim_store` and not `fact_sales`? The filter on the
dimension propagates to **both** facts (`fact_sales` and
`fact_target`) through their relationships to `dim_store`, so the
manager's target card and sales card agree. Filtering the fact
directly would leave the target table unfiltered and the Sales vs
Target visual would be wrong for that user.

### 2. District Manager — filter on `dim_district`

```dax
[district_id] IN SELECTCOLUMNS(
    FILTER (
        'rls_permissions',
        'rls_permissions'[email] = USERPRINCIPALNAME()
    ),
    "district_id", 'rls_permissions'[district_id]
)
```

The filter starts at `dim_district` and flows
`dim_district → dim_store → fact_sales / fact_target`. A district
manager sees all four stores in their district and nothing else —
including in the salesperson detail page (a salesperson from another
district simply does not exist for them).

### 3. Corporate — no filter

A role with **no DAX expression on any table**. Corporate sees all
12 stores. The role still has to exist (and the user assigned to it):
if a user is in no role at all, Power BI shows them nothing.

## How it behaves

| Signed in as | Stores visible | Districts visible | Sales shown |
|---|---|---|---|
| Store manager, S09 Detroit | Detroit only | South (Detroit's district, 1 store's worth of data) | Detroit's $444,525.27 |
| District manager, D01 North | Traverse City, Petoskey, Marquette, Sault Ste. Marie | North | North's $874,016.26 |
| Corporate (Dana Lee) | All 12 | All 3 | $3,506,472.07 |

A store manager opening the salesperson detail page sees only the
two salespeople of their own store. A district manager drilling
through from the store summary sees only their district's stores in
the drill-through filter — the other stores are not listed at all.

## Testing (Power BI Desktop)

1. Modeling → View as → pick the role, then "Other user" and type
   the email (e.g. `lily.taylor@harborpine.example` — the S01
   manager). The report should show one store only.
2. Check the totals: the KPI cards must show that store's numbers,
   and the Sales vs Target card must use that store's target — if
   the target card still shows the company total, the filter was
   put on the fact instead of the dimension (see "Why filter
   dim_store" above).
3. Test a user with no row in `rls_permissions`: they should see
   blank visuals, not an error — blank is the correct "no access"
   result.
4. In the Power BI service, the same roles apply automatically
   because `USERPRINCIPALNAME()` returns the signed-in user's UPN.
   Assign users to roles in the dataset settings; a user in two
   roles gets the **union** of both roles' rows.

## What RLS does not do

- It does not hide **measures** or **pages** — a manager still sees
  the page layout and the measure names, just filtered numbers.
- It does not replace the permissions table's hygiene: if a manager
  changes stores, their row in `rls_permissions` has to move with
  them, or they will see the old store (or nothing). The table is
  the single place that mapping lives, which is the point — one
  table to maintain instead of twelve hard-coded filters.
- It does not protect the **source CSVs**. Anyone with the files can
  read every row. RLS protects the published report, not the data
  folder.
