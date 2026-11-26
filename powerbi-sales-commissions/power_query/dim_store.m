// dim_store.m — Harbor & Pine Retail
// Load: data/dim_store.csv — 12 stores, 4 per district.
// district_id is the foreign key to dim_district (snowflake branch).
// open_date is a real date column, not text, so store-age analysis
// (years open) works without extra parsing.
let
    FolderPath = "C:\Projects\powerbi-sales-commissions\data\",
    Source = Csv.Document(File.Contents(FolderPath & "dim_store.csv"),
        [Delimiter=",", Columns=6, Encoding=65001, QuoteStyle=QuoteStyle.None]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    ChangedTypes = Table.TransformColumnTypes(PromotedHeaders, {
        {"store_id", type text},
        {"store_name", type text},
        {"city", type text},
        {"district_id", type text},
        {"open_date", type date},
        {"size_sqft", Int64.Type}
    }),
    TrimmedText = Table.TransformColumns(ChangedTypes, {
        {"store_name", Text.Trim, type text},
        {"city", Text.Trim, type text}
    })
in
    TrimmedText
