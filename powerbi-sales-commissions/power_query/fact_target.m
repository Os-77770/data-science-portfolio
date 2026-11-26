// fact_target.m — Harbor & Pine Retail
// Load: data/fact_target.csv — 144 rows, one per store per month.
// Grain is store-month, so this table joins dim_store on store_id and
// the conformed dim_month on year_month. It does NOT join dim_date:
// a monthly target has no day to join on (see star_schema.md).
// The (store_id, year_month) pair is the composite key — checks.py
// proves 144 unique pairs, no duplicates, all amounts positive.
let
    FolderPath = "C:\Projects\powerbi-sales-commissions\data\",
    Source = Csv.Document(File.Contents(FolderPath & "fact_target.csv"),
        [Delimiter=",", Columns=3, Encoding=65001, QuoteStyle=QuoteStyle.None]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    ChangedTypes = Table.TransformColumnTypes(PromotedHeaders, {
        {"store_id", type text},
        {"year_month", type text},
        {"target_amount", type number}
    }),
    ValidRowsOnly = Table.SelectRows(ChangedTypes, each [target_amount] > 0)
in
    ValidRowsOnly
