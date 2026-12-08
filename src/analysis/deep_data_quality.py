
"""
DateSight - Deep Data Quality Analysis
=======================================

Purpose:
    1. Analyze missing values by column.
    2. Validate primary keys.
    3. Validate foreign key relationships.
    4. Inspect numerical anomalies.
    5. Investigate cleaning metadata.
    6. Inspect source documentation.

Input:
    data/raw/DateSight_Star_Schema_Clean.xlsx

Outputs:
    outputs/reports/missing_values_detail.csv
    outputs/reports/referential_integrity.csv
    outputs/reports/numerical_quality.csv
    outputs/reports/key_quality.csv
"""

from pathlib import Path

import pandas as pd


# =====================================================
# 1. PROJECT CONFIGURATION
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
# 2. LOAD DATA
# =====================================================

def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    workbook = pd.read_excel(
        DATA_FILE,
        sheet_name=None,
        engine="openpyxl"
    )

    print("=" * 75)
    print("DATESIGHT - DEEP DATA QUALITY ANALYSIS")
    print("=" * 75)

    print("\nWorkbook loaded successfully.")

    return workbook


# =====================================================
# 3. MISSING VALUE ANALYSIS
# =====================================================

def analyze_missing_values(workbook):

    results = []

    print("\n" + "=" * 75)
    print("1. MISSING VALUE ANALYSIS")
    print("=" * 75)

    for sheet_name, df in workbook.items():

        for column in df.columns:

            missing_count = int(df[column].isna().sum())

            missing_percentage = (
                missing_count / len(df) * 100
                if len(df) > 0
                else 0
            )

            results.append({
                "sheet": sheet_name,
                "column": column,
                "total_rows": len(df),
                "missing_count": missing_count,
                "missing_percentage": round(
                    missing_percentage, 2
                ),
                "data_type": str(df[column].dtype)
            })

    report = pd.DataFrame(results)

    report = report.sort_values(
        ["sheet", "missing_percentage"],
        ascending=[True, False]
    )

    report.to_csv(
        OUTPUT_DIR / "missing_values_detail.csv",
        index=False,
        encoding="utf-8-sig"
    )

    for sheet_name in workbook:

        sheet_report = report[
            report["sheet"] == sheet_name
        ]

        sheet_report = sheet_report[
            sheet_report["missing_count"] > 0
        ]

        if not sheet_report.empty:

            print(f"\n{sheet_name}")

            print(
                sheet_report[
                    [
                        "column",
                        "missing_count",
                        "missing_percentage"
                    ]
                ].to_string(index=False)
            )

    return report


# =====================================================
# 4. PRIMARY KEY VALIDATION
# =====================================================

def validate_primary_keys(workbook):

    key_definitions = {
        "dim_country": ["Country_Key"],
        "dim_year": ["Year_Key"],
        "dim_source": ["Source_Key"],
        "fact_trade": ["Trade_ID"],
        "fact_exporter_year": ["ExpYear_Key"]
    }

    results = []

    print("\n" + "=" * 75)
    print("2. PRIMARY KEY VALIDATION")
    print("=" * 75)

    for sheet_name, columns in key_definitions.items():

        df = workbook[sheet_name]

        for column in columns:

            missing = int(df[column].isna().sum())

            duplicates = int(
                df[column].duplicated().sum()
            )

            unique_values = int(
                df[column].nunique()
            )

            valid = (
                missing == 0
                and duplicates == 0
            )

            results.append({
                "table": sheet_name,
                "key": column,
                "missing_keys": missing,
                "duplicate_keys": duplicates,
                "unique_values": unique_values,
                "status": "PASS" if valid else "REVIEW"
            })

            print(
                f"\n{sheet_name}.{column}"
                f"\nMissing: {missing}"
                f"\nDuplicates: {duplicates}"
                f"\nUnique: {unique_values}"
                f"\nStatus: {'PASS' if valid else 'REVIEW'}"
            )

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT_DIR / "key_quality.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return report


# =====================================================
# 5. FOREIGN KEY VALIDATION
# =====================================================

def validate_foreign_keys(workbook):

    trade = workbook["fact_trade"]

    exporter_year = workbook["fact_exporter_year"]

    countries = workbook["dim_country"]

    years = workbook["dim_year"]

    sources = workbook["dim_source"]

    country_keys = set(countries["Country_Key"])

    year_keys = set(years["Year_Key"])

    source_keys = set(sources["Source_Key"])

    relationships = [
        (
            "fact_trade",
            "Exporter_Key",
            country_keys
        ),
        (
            "fact_trade",
            "Importer_Key",
            country_keys
        ),
        (
            "fact_trade",
            "Year_Key",
            year_keys
        ),
        (
            "fact_trade",
            "Source_Key",
            source_keys
        ),
        (
            "fact_exporter_year",
            "Exporter_Key",
            country_keys
        ),
        (
            "fact_exporter_year",
            "Year_Key",
            year_keys
        )
    ]

    results = []

    print("\n" + "=" * 75)
    print("3. FOREIGN KEY VALIDATION")
    print("=" * 75)

    for table_name, column, valid_keys in relationships:

        df = workbook[table_name]

        missing_count = int(df[column].isna().sum())

        invalid_mask = (
            df[column].notna()
            & ~df[column].isin(valid_keys)
        )

        invalid_count = int(invalid_mask.sum())

        invalid_examples = (
            df.loc[invalid_mask, column]
            .astype(str)
            .unique()[:10]
            .tolist()
        )

        status = (
            "PASS"
            if missing_count == 0 and invalid_count == 0
            else "REVIEW"
        )

        results.append({
            "table": table_name,
            "column": column,
            "missing_keys": missing_count,
            "invalid_keys": invalid_count,
            "invalid_examples": ", ".join(
                invalid_examples
            ),
            "status": status
        })

        print(
            f"\n{table_name}.{column}"
            f"\nMissing: {missing_count}"
            f"\nInvalid: {invalid_count}"
            f"\nStatus: {status}"
        )

        if invalid_examples:
            print(
                "Examples:",
                invalid_examples
            )

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT_DIR / "referential_integrity.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return report


# =====================================================
# 6. NUMERICAL QUALITY ANALYSIS
# =====================================================

def analyze_numerical_values(workbook):

    numerical_columns = {
        "fact_trade": [
            "Value_kUSD",
            "Quantity_t",
            "Quantity_t_Raw"
        ],
        "fact_exporter_year": [
            "Total_Value_kUSD",
            "Total_Quantity_Raw_t",
            "Total_Quantity_Clean_t",
            "Partners_Count",
            "Value_Coverage"
        ]
    }

    results = []

    print("\n" + "=" * 75)
    print("4. NUMERICAL QUALITY ANALYSIS")
    print("=" * 75)

    for sheet_name, columns in numerical_columns.items():

        df = workbook[sheet_name]

        for column in columns:

            series = df[column]

            negative_count = int(
                (series < 0).sum()
            )

            zero_count = int(
                (series == 0).sum()
            )

            results.append({
                "table": sheet_name,
                "column": column,
                "missing": int(series.isna().sum()),
                "negative_values": negative_count,
                "zero_values": zero_count,
                "minimum": series.min(),
                "maximum": series.max(),
                "mean": round(series.mean(), 4)
                if series.notna().any()
                else None
            })

            print(
                f"\n{sheet_name}.{column}"
                f"\nMissing: {int(series.isna().sum())}"
                f"\nNegative: {negative_count}"
                f"\nZero: {zero_count}"
                f"\nMin: {series.min()}"
                f"\nMax: {series.max()}"
            )

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT_DIR / "numerical_quality.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return report


# =====================================================
# 7. CLEANING METADATA INVESTIGATION
# =====================================================

def investigate_cleaning_metadata(workbook):

    df = workbook["fact_trade"]

    columns = [
        "Clean_Action",
        "Clean_Method",
        "Clean_Confidence",
        "Note"
    ]

    print("\n" + "=" * 75)
    print("5. CLEANING METADATA INVESTIGATION")
    print("=" * 75)

    for column in columns:

        print(f"\n--- {column} ---")

        print(
            df[column]
            .value_counts(dropna=False)
            .head(15)
            .to_string()
        )

    print("\nCleaning metadata by source:")

    grouped = (
        df.groupby("Source_Key", dropna=False)
        .agg(
            total_rows=("Trade_ID", "count"),
            missing_action=("Clean_Action", lambda x: x.isna().sum()),
            missing_method=("Clean_Method", lambda x: x.isna().sum()),
            missing_confidence=("Clean_Confidence", lambda x: x.isna().sum())
        )
    )

    print(grouped.to_string())


# =====================================================
# 8. BUSINESS KEY INVESTIGATION
# =====================================================

def investigate_business_keys(workbook):

    print("\n" + "=" * 75)
    print("6. BUSINESS KEY INVESTIGATION")
    print("=" * 75)

    trade = workbook["fact_trade"]

    candidate_key = [
        "Year_Key",
        "Exporter_Key",
        "Importer_Key",
        "Source_Key"
    ]

    duplicate_count = int(
        trade.duplicated(
            subset=candidate_key
        ).sum()
    )

    print(
        "\nRepeated combinations of:"
        "\nYear + Exporter + Importer + Source"
    )

    print(f"Repeated rows: {duplicate_count:,}")

    print(
        "\nNote: Repeated combinations are not automatically errors."
        "\nThey require investigation of the intended data grain."
    )


# =====================================================
# 9. DOCUMENTATION INSPECTION
# =====================================================

def inspect_documentation(workbook):

    print("\n" + "=" * 75)
    print("7. WORKBOOK DOCUMENTATION")
    print("=" * 75)

    for sheet_name in [
        "README_Model",
        "DQ_Summary",
        "Cleaning_Methods"
    ]:

        df = workbook[sheet_name]

        print(f"\n--- {sheet_name} ---")

        print(
            df.to_string(
                index=False,
                max_rows=30
            )
        )


# =====================================================
# 10. MAIN
# =====================================================

def main():

    workbook = load_data()

    analyze_missing_values(workbook)

    validate_primary_keys(workbook)

    validate_foreign_keys(workbook)

    analyze_numerical_values(workbook)

    investigate_cleaning_metadata(workbook)

    investigate_business_keys(workbook)

    inspect_documentation(workbook)

    print("\n" + "=" * 75)
    print("DEEP DATA QUALITY ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"\nReports directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
