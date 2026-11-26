// dim_salesperson.m — Harbor & Pine Retail
// Load: data/dim_salesperson.csv — 24 salespeople, 2 per store.
// commission_tier (Lead / Senior / Associate) and commission_rate
// (0.07 / 0.05 / 0.03) are the commission plan. The rate on this
// table is the plan rate; the rate actually paid on each sale is
// stored on fact_sales[commission_rate] as the audit trail, and
// checks.py proves the two agree on every row (0 mismatches).
// full_name is the display name used on the salesperson detail page.
let
    FolderPath = "C:\Projects\powerbi-sales-commissions\data\",
    Source = Csv.Document(File.Contents(FolderPath & "dim_salesperson.csv"),
        [Delimiter=",", Columns=8, Encoding=65001, QuoteStyle=QuoteStyle.None]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    ChangedTypes = Table.TransformColumnTypes(PromotedHeaders, {
        {"salesperson_id", type text},
        {"first_name", type text},
        {"last_name", type text},
        {"full_name", type text},
        {"store_id", type text},
        {"hire_date", type date},
        {"commission_tier", type text},
        {"commission_rate", type number}
    }),
    TrimmedText = Table.TransformColumns(ChangedTypes, {
        {"first_name", Text.Trim, type text},
        {"last_name", Text.Trim, type text},
        {"full_name", Text.Trim, type text},
        {"commission_tier", Text.Trim, type text}
    })
in
    TrimmedText
