
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# PATHS & CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "DateSight_Star_Schema_Clean.xlsx"
)

COUNTRY_SHEET = "dim_country"
YEAR_SHEET = "dim_year"
EXPORTER_SHEET = "fact_exporter_year"


def print_section(title: str) -> None:
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def main() -> None:
    # 1. Check file
    print_section("DATESIGHT - EGYPT EXPORT DATA INSPECTION")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Data file not found: {DATA_FILE}"
        )

    print(f"Workbook: {DATA_FILE}")
    print(f"File size: {DATA_FILE.stat().st_size / (1024 * 1024):.2f} MB")

    # 2. Load required sheets
    excel = pd.ExcelFile(DATA_FILE)

    print_section("AVAILABLE SHEETS")
    for sheet in excel.sheet_names:
        print(f"- {sheet}")

    countries = pd.read_excel(
        DATA_FILE,
        sheet_name=COUNTRY_SHEET
    )

    years = pd.read_excel(
        DATA_FILE,
        sheet_name=YEAR_SHEET
    )

    exporter_data = pd.read_excel(
        DATA_FILE,
        sheet_name=EXPORTER_SHEET
    )

    # 3. Inspect Egypt country record
    print_section("EGYPT COUNTRY RECORD")

    egypt = countries[
        countries["Country_Name"]
        .astype(str)
        .str.strip()
        .str.contains("Egypt", case=False, na=False)
    ]

    if egypt.empty:
        print("Egypt was not found in dim_country.")
        return

    print(egypt.to_string(index=False))

    egypt_keys = egypt["Country_Key"].dropna().unique().tolist()

    if len(egypt_keys) != 1:
        print("\nWARNING: Egypt has multiple or unexpected country keys.")
        print(f"Found keys: {egypt_keys}")
        return

    egypt_key = egypt_keys[0]
    print(f"\nSelected Egypt Exporter_Key: {egypt_key}")

    # 4. Inspect year dimension
    print_section("YEAR DIMENSION")

    print(years.to_string(index=False))

    # 5. Filter Egypt exporter data
    egypt_exports = exporter_data[
        exporter_data["Exporter_Key"] == egypt_key
    ].copy()

    if egypt_exports.empty:
        print("\nNo exporter-year records found for Egypt.")
        return

    egypt_exports = egypt_exports.merge(
        years,
        on="Year_Key",
        how="left"
    )

    egypt_exports = egypt_exports.sort_values("Year_Key")

    # 6. Display historical data
    print_section("EGYPT EXPORT HISTORY")

    columns_to_display = [
        column
        for column in [
            "Year_Key",
            "Prev_Year",
            "Total_Value_kUSD",
            "Total_Quantity_Raw_t",
            "Total_Quantity_Clean_t",
            "Partners_Count",
            "Value_Coverage",
            "Coverage_Check",
            "Total_Method",
            "Confidence",
        ]
        if column in egypt_exports.columns
    ]

    print(
        egypt_exports[columns_to_display]
        .to_string(index=False)
    )

    # 7. Basic data checks
    print_section("DATA QUALITY CHECKS")

    print(f"Number of records: {len(egypt_exports)}")

    print(
        "Duplicate years:",
        egypt_exports["Year_Key"].duplicated().sum()
    )

    print(
        "Missing export values:",
        egypt_exports["Total_Value_kUSD"].isna().sum()
    )

    print(
        "Missing raw quantities:",
        egypt_exports["Total_Quantity_Raw_t"].isna().sum()
    )

    print(
        "Missing clean quantities:",
        egypt_exports["Total_Quantity_Clean_t"].isna().sum()
    )

    print("\nYear range:")
    print(
        f"{egypt_exports['Year_Key'].min()} "
        f"to {egypt_exports['Year_Key'].max()}"
    )

    print("\nExport methods:")
    if "Total_Method" in egypt_exports.columns:
        print(egypt_exports["Total_Method"].value_counts(dropna=False))

    print("\nConfidence levels:")
    if "Confidence" in egypt_exports.columns:
        print(egypt_exports["Confidence"].value_counts(dropna=False))

    # 8. Save inspection output as CSV
    output_dir = PROJECT_ROOT / "outputs" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "egypt_export_history_inspection.csv"

    egypt_exports.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print_section("OUTPUT")
    print(f"Inspection file saved to: {output_file}")
    print("\nInspection completed successfully.")


if __name__ == "__main__":
    main()
