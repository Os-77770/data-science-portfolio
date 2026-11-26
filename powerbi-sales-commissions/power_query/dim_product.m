// dim_product.m — Harbor & Pine Retail
// Load: data/dim_product.csv — 24 products in 4 categories.
// unit_price and unit_cost load as numbers (Currency type in the
// model). Category and subcategory are kept as separate columns:
// category drives the mix visuals, subcategory is there for
// drill-down inside a category.
let
    FolderPath = "C:\Projects\powerbi-sales-commissions\data\",
    Source = Csv.Document(File.Contents(FolderPath & "dim_product.csv"),
        [Delimiter=",", Columns=6, Encoding=65001, QuoteStyle=QuoteStyle.None]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    ChangedTypes = Table.TransformColumnTypes(PromotedHeaders, {
        {"product_id", type text},
        {"product_name", type text},
        {"category", type text},
        {"subcategory", type text},
        {"unit_price", type number},
        {"unit_cost", type number}
    }),
    TrimmedText = Table.TransformColumns(ChangedTypes, {
        {"product_name", Text.Trim, type text},
        {"category", Text.Trim, type text},
        {"subcategory", Text.Trim, type text}
    })
in
    TrimmedText
