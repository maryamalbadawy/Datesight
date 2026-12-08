
from pathlib import Path

import pandas as pd


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

WORKBOOK_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "DateSight_Star_Schema_Clean.xlsx"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# LOAD DATA
# =========================================================

def load_data():
    if not WORKBOOK_PATH.exists():
        raise FileNotFoundError(
            f"Workbook not found: {WORKBOOK_PATH}"
        )

    fact_trade = pd.read_excel(
        WORKBOOK_PATH,
        sheet_name="fact_trade"
    )

    fact_exporter_year = pd.read_excel(
        WORKBOOK_PATH,
        sheet_name="fact_exporter_year"
    )

    dim_country = pd.read_excel(
        WORKBOOK_PATH,
        sheet_name="dim_country"
    )

    dim_source = pd.read_excel(
        WORKBOOK_PATH,
        sheet_name="dim_source"
    )

    return (
        fact_trade,
        fact_exporter_year,
        dim_country,
        dim_source
    )


# =========================================================
# ADD COUNTRY AND SOURCE NAMES
# =========================================================

def enrich_trade_data(
    fact_trade,
    dim_country,
    dim_source
):
    exporters = dim_country[
        ["Country_Key", "Country_Name", "Is_Aggregate"]
    ].rename(
        columns={
            "Country_Key": "Exporter_Key",
            "Country_Name": "Exporter_Name",
            "Is_Aggregate": "Exporter_Is_Aggregate"
        }
    )

    importers = dim_country[
        ["Country_Key", "Country_Name", "Is_Aggregate"]
    ].rename(
        columns={
            "Country_Key": "Importer_Key",
            "Country_Name": "Importer_Name",
            "Is_Aggregate": "Importer_Is_Aggregate"
        }
    )

    sources = dim_source[
        [
            "Source_Key",
            "Source_Name",
            "Data_Status",
            "Is_Estimate"
        ]
    ]

    result = fact_trade.merge(
        exporters,
        on="Exporter_Key",
        how="left",
        validate="many_to_one"
    )

    result = result.merge(
        importers,
        on="Importer_Key",
        how="left",
        validate="many_to_one"
    )

    result = result.merge(
        sources,
        on="Source_Key",
        how="left",
        validate="many_to_one"
    )

    return result


# =========================================================
# HELPER: SAVE REPORT
# =========================================================

def save_report(dataframe, filename):
    output_path = OUTPUT_DIR / filename

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Saved: {output_path}")
    print(f"Rows: {len(dataframe):,}")
    print("-" * 60)


# =========================================================
# 1. ZERO TRADE ROWS
# =========================================================

def investigate_zero_trade_rows(df):
    result = df[
        (df["Value_kUSD"] == 0)
        & (df["Quantity_t"] == 0)
    ].copy()

    columns = [
        "Trade_ID",
        "Year_Key",
        "Exporter_Name",
        "Importer_Name",
        "Source_Name",
        "Value_kUSD",
        "Quantity_t",
        "Quantity_t_Raw",
        "Is_Estimate",
        "Note"
    ]

    result = result[columns]

    save_report(
        result,
        "anomaly_zero_trade_rows.csv"
    )

    print("\nZERO TRADE ROWS:")
    print(result.to_string(index=False))


# =========================================================
# 2. MISSING RAW QUANTITY
# =========================================================

def investigate_missing_raw_quantity(df):
    result = df[
        df["Quantity_t_Raw"].isna()
    ].copy()

    columns = [
        "Trade_ID",
        "Year_Key",
        "Exporter_Name",
        "Importer_Name",
        "Source_Name",
        "Value_kUSD",
        "Quantity_t",
        "Quantity_t_Raw",
        "Clean_Action",
        "Clean_Method",
        "Clean_Confidence",
        "Is_Estimate",
        "Note"
    ]

    result = result[columns]

    save_report(
        result,
        "anomaly_missing_raw_quantity.csv"
    )

    print("\nMISSING RAW QUANTITY:")
    print(result.to_string(index=False))


# =========================================================
# 3. ZERO RAW QUANTITY
# =========================================================

def investigate_zero_raw_quantity(df):
    result = df[
        df["Quantity_t_Raw"].eq(0)
    ].copy()

    columns = [
        "Trade_ID",
        "Year_Key",
        "Exporter_Name",
        "Importer_Name",
        "Source_Name",
        "Value_kUSD",
        "Quantity_t",
        "Quantity_t_Raw",
        "Clean_Action",
        "Clean_Method",
        "Clean_Confidence",
        "Is_Estimate",
        "Note"
    ]

    result = result[columns]

    save_report(
        result,
        "anomaly_zero_raw_quantity.csv"
    )

    print("\nZERO RAW QUANTITY:")
    print(result.to_string(index=False))


# =========================================================
# 4. MISSING EXPORTER-YEAR CHANGE
# =========================================================

def investigate_missing_exporter_change(
    fact_exporter_year,
    dim_country
):
    exporters = dim_country[
        ["Country_Key", "Country_Name"]
    ].rename(
        columns={
            "Country_Key": "Exporter_Key",
            "Country_Name": "Exporter_Name"
        }
    )

    result = fact_exporter_year[
        fact_exporter_year["Qty_Change_vs_Raw"].isna()
    ].copy()

    result = result.merge(
        exporters,
        on="Exporter_Key",
        how="left",
        validate="many_to_one"
    )

    columns = [
        "ExpYear_Key",
        "Year_Key",
        "Exporter_Key",
        "Exporter_Name",
        "Total_Quantity_Raw_t",
        "Total_Quantity_Clean_t",
        "Qty_Change_vs_Raw",
        "Total_Method",
        "Confidence"
    ]

    result = result[columns]

    save_report(
        result,
        "anomaly_missing_exporter_change.csv"
    )

    print("\nMISSING EXPORTER CHANGE:")
    print(result.to_string(index=False))


# =========================================================
# 5. AGGREGATE COUNTRIES
# =========================================================

def identify_aggregate_countries(df):
    exporter_aggregates = df[
        df["Exporter_Is_Aggregate"].astype(str).str.lower()
        .isin(["yes", "true", "1"])
    ].copy()

    importer_aggregates = df[
        df["Importer_Is_Aggregate"].astype(str).str.lower()
        .isin(["yes", "true", "1"])
    ].copy()

    exporter_aggregates["Aggregate_Role"] = "Exporter"
    importer_aggregates["Aggregate_Role"] = "Importer"

    result = pd.concat(
        [
            exporter_aggregates,
            importer_aggregates
        ],
        ignore_index=True
    )

    columns = [
        "Trade_ID",
        "Year_Key",
        "Exporter_Name",
        "Importer_Name",
        "Aggregate_Role",
        "Source_Name",
        "Value_kUSD",
        "Quantity_t",
        "Is_Estimate"
    ]

    result = result[columns]

    save_report(
        result,
        "aggregate_country_trade_rows.csv"
    )

    print("\nAGGREGATE COUNTRY ROWS:")
    print(f"Total rows: {len(result):,}")
    print(
        "Exporter aggregate rows:",
        len(exporter_aggregates)
    )
    print(
        "Importer aggregate rows:",
        len(importer_aggregates)
    )


# =========================================================
# 6. ESTIMATED ROWS SUMMARY
# =========================================================

def summarize_estimated_rows(df):
    result = (
        df.groupby(
            ["Source_Key", "Source_Name", "Is_Estimate"],
            dropna=False
        )
        .agg(
            Rows=("Trade_ID", "count"),
            Total_Value_kUSD=("Value_kUSD", "sum"),
            Total_Quantity_t=("Quantity_t", "sum")
        )
        .reset_index()
    )

    save_report(
        result,
        "estimated_rows_by_source.csv"
    )

    print("\nESTIMATED ROWS BY SOURCE:")
    print(result.to_string(index=False))


# =========================================================
# MAIN
# =========================================================

def main():
    print("=" * 65)
    print("DATESIGHT - ANOMALY INVESTIGATION")
    print("=" * 65)

    (
        fact_trade,
        fact_exporter_year,
        dim_country,
        dim_source
    ) = load_data()

    print("\nWorkbook loaded successfully.")

    enriched_trade = enrich_trade_data(
        fact_trade,
        dim_country,
        dim_source
    )

    investigate_zero_trade_rows(enriched_trade)

    investigate_missing_raw_quantity(enriched_trade)

    investigate_zero_raw_quantity(enriched_trade)

    investigate_missing_exporter_change(
        fact_exporter_year,
        dim_country
    )

    identify_aggregate_countries(enriched_trade)

    summarize_estimated_rows(enriched_trade)

    print("\n" + "=" * 65)
    print("ANOMALY INVESTIGATION COMPLETED")
    print(f"Reports directory: {OUTPUT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
