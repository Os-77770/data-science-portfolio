// fact_sales.m — Harbor & Pine Retail
// Load: data/fact_sales.csv — 35,157 sale lines (one row per product
// on a transaction), 23,369 transactions, full year 2025.
// Grain: one row per sale line. Never aggregate this table in Power
// Query — totals are DAX measures (see dax/measures.dax), so every
// visual stays correct under any filter.
//
// Transformations:
//  1. Types: keys to text/whole number, money to number.
//  2. Data-quality guard: drop rows with quantity <= 0 or a
//     non-positive sale amount. The generator never produces them
//     (checks.py proves it), so this step should remove 0 rows —
//     if it ever removes any, the source file changed and the load
//     needs investigating, not a quiet fix.
//  3. year_month ("YYYY-MM") derived from date_key — this is the key
//     that joins fact_sales to the conformed dim_month, so month
//     slicers filter sales and targets together.
//  4. gross_profit = sales_amount - cost_amount, kept as a column
//     because margin is reported at line level in the detail page.
let
    FolderPath = "C:\Projects\powerbi-sales-commissions\data\",
    Source = Csv.Document(File.Contents(FolderPath & "fact_sales.csv"),
        [Delimiter=",", Columns=12, Encoding=65001, QuoteStyle=QuoteStyle.None]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    ChangedTypes = Table.TransformColumnTypes(PromotedHeaders, {
        {"sale_id", type text},
        {"transaction_id", type text},
        {"date_key", Int64.Type},
        {"store_id", type text},
        {"product_id", type text},
        {"salesperson_id", type text},
        {"quantity", Int64.Type},
        {"unit_price", type number},
        {"sales_amount", type number},
        {"cost_amount", type number},
        {"commission_rate", type number},
        {"commission_amount", type number}
    }),
    ValidRowsOnly = Table.SelectRows(ChangedTypes, each [quantity] > 0 and [sales_amount] > 0),
    AddedYearMonth = Table.AddColumn(ValidRowsOnly, "year_month",
        each Text.Start(Text.From([date_key]), 4) & "-" & Text.Middle(Text.From([date_key]), 4, 2),
        type text),
    AddedGrossProfit = Table.AddColumn(AddedYearMonth, "gross_profit",
        each [sales_amount] - [cost_amount], type number)
in
    AddedGrossProfit
