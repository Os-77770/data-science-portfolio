// dim_district.m — Harbor & Pine Retail
// Load: data/dim_district.csv — 3 districts (North, Central, South).
// The district table is a snowflake off dim_store: it carries the
// region manager and it is the table the District Manager RLS role
// filters on (see rls/rls_design.md).
let
    FolderPath = "C:\Projects\powerbi-sales-commissions\data\",
    Source = Csv.Document(File.Contents(FolderPath & "dim_district.csv"),
        [Delimiter=",", Columns=3, Encoding=65001, QuoteStyle=QuoteStyle.None]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    ChangedTypes = Table.TransformColumnTypes(PromotedHeaders, {
        {"district_id", type text},
        {"district_name", type text},
        {"region_manager", type text}
    }),
    TrimmedText = Table.TransformColumns(ChangedTypes, {
        {"district_name", Text.Trim, type text},
        {"region_manager", Text.Trim, type text}
    })
in
    TrimmedText
