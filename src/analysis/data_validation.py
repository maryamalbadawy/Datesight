
"""
DateSight - Data Validation
---------------------------
Purpose:
    Inspect the Excel workbook structure,
    sheet dimensions, columns, data types,
    missing values, and duplicate rows.

Input:
    data/raw/DateSight_Star_Schema_Clean.xlsx

Output:
    Console report
    outputs/reports/data_validation_summary.csv
"""

from pathlib import Path

import pandas as pd


# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "DateSight_Star_Schema_Clean.xlsx"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. LOAD EXCEL WORKBOOK
# =====================================================

def load_workbook(file_path: Path) -> dict[str, pd.DataFrame]:
    """Load all sheets from the Excel workbook."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Excel file not found: {file_path}"
        )

    print("=" * 70)
    print("DATESIGHT - DATA VALIDATION")
    print("=" * 70)

    print(f"\nWorkbook: {file_path.name}")
    print("Loading workbook...")

    workbook = pd.read_excel(
        file_path,
        sheet_name=None,
        engine="openpyxl"
    )

    print("Workbook loaded successfully!")

    return workbook


# =====================================================
# 3. INSPECT WORKBOOK STRUCTURE
# =====================================================

def inspect_workbook(
    workbook: dict[str, pd.DataFrame]
) -> None:
    """Display workbook sheets and their dimensions."""

    print("\n" + "=" * 70)
    print("1. WORKBOOK STRUCTURE")
    print("=" * 70)

    print(f"\nTotal Sheets: {len(workbook)}")

    for sheet_name, df in workbook.items():
        print(f"\nSheet: {sheet_name}")
        print(f"Rows: {df.shape[0]:,}")
        print(f"Columns: {df.shape[1]:,}")


# =====================================================
# 4. INSPECT COLUMNS AND DATA TYPES
# =====================================================

def inspect_columns(
    workbook: dict[str, pd.DataFrame]
) -> None:
    """Display column names and data types."""

    print("\n" + "=" * 70)
    print("2. COLUMN INFORMATION")
    print("=" * 70)

    for sheet_name, df in workbook.items():

        print(f"\n--- {sheet_name} ---")

        for column in df.columns:
            print(
                f"{column} : "
                f"{df[column].dtype}"
            )


# =====================================================
# 5. CHECK MISSING VALUES
# =====================================================

def inspect_missing_values(
    workbook: dict[str, pd.DataFrame]
) -> None:
    """Display missing values in each sheet."""

    print("\n" + "=" * 70)
    print("3. MISSING VALUES")
    print("=" * 70)

    for sheet_name, df in workbook.items():

        missing = df.isna().sum()
        total_missing = int(missing.sum())

        print(f"\n--- {sheet_name} ---")
        print(f"Total Missing Values: {total_missing:,}")

        columns_with_missing = missing[missing > 0]

        if columns_with_missing.empty:
            print("No missing values found.")
        else:
            print(columns_with_missing.to_string())


# =====================================================
# 6. CHECK DUPLICATE ROWS
# =====================================================

def inspect_duplicates(
    workbook: dict[str, pd.DataFrame]
) -> None:
    """Display duplicated row counts."""

    print("\n" + "=" * 70)
    print("4. DUPLICATE ROWS")
    print("=" * 70)

    for sheet_name, df in workbook.items():

        duplicate_count = int(df.duplicated().sum())

        print(f"\n{sheet_name}: {duplicate_count:,} duplicates")


# =====================================================
# 7. BUILD VALIDATION SUMMARY
# =====================================================

def build_validation_summary(
    workbook: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Create a summary table for all sheets."""

    summary = []

    for sheet_name, df in workbook.items():

        summary.append({
            "sheet_name": sheet_name,
            "row_count": len(df),
            "column_count": len(df.columns),
            "missing_values": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "memory_usage_mb": round(
                df.memory_usage(deep=True).sum()
                / (1024 ** 2),
                3
            )
        })

    return pd.DataFrame(summary)


# =====================================================
# 8. SAVE VALIDATION SUMMARY
# =====================================================

def save_validation_summary(
    summary: pd.DataFrame
) -> None:
    """Save the validation summary as CSV."""

    output_file = (
        OUTPUT_DIR
        / "data_validation_summary.csv"
    )

    summary.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 70)
    print("5. VALIDATION SUMMARY")
    print("=" * 70)

    print(summary.to_string(index=False))

    print(f"\nSummary saved to: {output_file}")


# =====================================================
# 9. MAIN EXECUTION
# =====================================================

def main() -> None:

    workbook = load_workbook(DATA_FILE)

    inspect_workbook(workbook)

    inspect_columns(workbook)

    inspect_missing_values(workbook)

    inspect_duplicates(workbook)

    summary = build_validation_summary(workbook)

    save_validation_summary(summary)

    print("\n" + "=" * 70)
    print("DATA VALIDATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
