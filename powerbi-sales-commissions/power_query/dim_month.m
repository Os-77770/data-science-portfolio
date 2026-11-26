// dim_month.m — Harbor & Pine Retail
// Load: data/dim_month.csv — one row per month of 2025 (12 rows).
// This is the conformed month dimension: both fact_sales and
// fact_target join here on year_month, so one month slicer filters
// sales and targets together even though the facts sit at different
// grains (sale line vs store-month).
let
    FolderPath = "C:\Projects\powerbi-sales-commissions\data\",
    Source = Csv.Document(File.Contents(FolderPath & "dim_month.csv"),
        [Delimiter=",", Columns=5, Encoding=65001, QuoteStyle=QuoteStyle.None]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    ChangedTypes = Table.TransformColumnTypes(PromotedHeaders, {
        {"year_month", type text},
        {"year", Int64.Type},
        {"month", Int64.Type},
        {"month_name", type text},
        {"quarter", Int64.Type}
    })
in
    ChangedTypes
