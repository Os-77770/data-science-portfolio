// dim_date.m — Harbor & Pine Retail
// Load: data/dim_date.csv — one row per day of 2025 (365 rows).
// Point FolderPath at the data folder, then paste this into a blank
// query in Power Query (Home > Advanced Editor).
// Cleaning: ISO dates to type date, keys to whole numbers, blank
// holiday names to empty text. No rows are filtered — the calendar
// must stay complete (checks.py proves 365 days, no gaps).
let
    FolderPath = "C:\Projects\powerbi-sales-commissions\data\",
    Source = Csv.Document(File.Contents(FolderPath & "dim_date.csv"),
        [Delimiter=",", Columns=12, Encoding=65001, QuoteStyle=QuoteStyle.None]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    ChangedTypes = Table.TransformColumnTypes(PromotedHeaders, {
        {"date_key", Int64.Type},
        {"date", type date},
        {"year", Int64.Type},
        {"quarter", Int64.Type},
        {"month", Int64.Type},
        {"month_name", type text},
        {"day", Int64.Type},
        {"day_of_week", Int64.Type},
        {"day_name", type text},
        {"is_weekend", Int64.Type},
        {"is_holiday", Int64.Type},
        {"holiday_name", type text}
    }),
    CleanHoliday = Table.ReplaceValue(ChangedTypes, null, "", Replacer.ReplaceValue, {"holiday_name"}),
    // Month key used by the conformed month dimension (dim_month) and
    // by the Sales vs Target logic. Kept as text "YYYY-MM" to match
    // fact_target[year_month] exactly.
    AddedYearMonth = Table.AddColumn(CleanHoliday, "year_month",
        each Date.ToText([date], "yyyy-MM"), type text)
in
    AddedYearMonth
