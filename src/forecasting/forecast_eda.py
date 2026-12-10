
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "egypt_export_history_inspection.csv"
)

WORKBOOK_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "DateSight_Star_Schema_Clean.xlsx"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "forecasting"
REPORT_DIR = OUTPUT_DIR / "reports"
CHART_DIR = OUTPUT_DIR / "charts"

for directory in [OUTPUT_DIR, REPORT_DIR, CHART_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ==================================================
# HELPERS
# ==================================================

def section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def calculate_growth(series):
    return series.pct_change() * 100


# ==================================================
# 1. LOAD DATA
# ==================================================

def load_data():

    section("1. LOADING EGYPT EXPORT DATA")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    df = df.sort_values("Year_Key").reset_index(drop=True)

    print(f"Records loaded: {len(df)}")
    print(f"Year range: {df['Year_Key'].min()} - {df['Year_Key'].max()}")

    return df


# ==================================================
# 2. FEATURE ENGINEERING
# ==================================================

def prepare_features(df):

    section("2. FEATURE ENGINEERING")

    df["Value_Growth_Pct"] = calculate_growth(
        df["Total_Value_kUSD"]
    )

    df["Quantity_Growth_Pct"] = calculate_growth(
        df["Total_Quantity_Clean_t"]
    )

    df["Export_Unit_Value_USD_t"] = (
        df["Total_Value_kUSD"] * 1000
        / df["Total_Quantity_Clean_t"].replace(0, np.nan)
    )

    df["Unit_Value_Growth_Pct"] = calculate_growth(
        df["Export_Unit_Value_USD_t"]
    )

    print(
        df[
            [
                "Year_Key",
                "Total_Value_kUSD",
                "Total_Quantity_Clean_t",
                "Value_Growth_Pct",
                "Quantity_Growth_Pct",
                "Export_Unit_Value_USD_t",
            ]
        ].round(2).to_string(index=False)
    )

    return df


# ==================================================
# 3. INVESTIGATE 2025 GROWTH
# ==================================================

def investigate_2025(df):

    section("3. INVESTIGATING 2025 GROWTH")

    row_2024 = df[df["Year_Key"] == 2024]
    row_2025 = df[df["Year_Key"] == 2025]

    if row_2024.empty or row_2025.empty:
        print("2024 or 2025 data is unavailable.")
        return

    value_growth = row_2025["Value_Growth_Pct"].iloc[0]
    quantity_growth = row_2025["Quantity_Growth_Pct"].iloc[0]
    unit_growth = row_2025["Unit_Value_Growth_Pct"].iloc[0]

    print(f"2025 Export Value Growth: {value_growth:.2f}%")
    print(f"2025 Export Quantity Growth: {quantity_growth:.2f}%")
    print(f"2025 Unit Value Growth: {unit_growth:.2f}%")

    print("\nInterpretation:")

    if quantity_growth > value_growth:
        print(
            "Quantity grew faster than export value. "
            "Average export unit value declined."
        )

    elif value_growth > quantity_growth:
        print(
            "Export value grew faster than quantity. "
            "Average export unit value increased."
        )

    else:
        print("Value and quantity growth rates were similar.")

    print(
        "\nImportant: This is a descriptive comparison, "
        "not proof of the cause of the growth."
    )


# ==================================================
# 4. FACT TABLE RECONCILIATION
# ==================================================

def reconcile_fact_tables(df):

    section("4. FACT TABLE RECONCILIATION")

    if not WORKBOOK_FILE.exists():
        print("Workbook not found. Reconciliation skipped.")
        return

    trade = pd.read_excel(
        WORKBOOK_FILE,
        sheet_name="fact_trade"
    )

    trade = trade[
        trade["Exporter_Key"].astype(str).str.strip() == "EGY"
    ].copy()

    trade_summary = (
        trade.groupby("Year_Key", as_index=False)
        .agg(
            Trade_Value_kUSD=("Value_kUSD", "sum"),
            Trade_Quantity_Clean_t=("Quantity_t", "sum"),
            Trade_Quantity_Raw_t=("Quantity_t_Raw", "sum"),
            Trade_Partners=("Importer_Key", "nunique"),
            Trade_Records=("Trade_ID", "count"),
        )
    )

    comparison = df.merge(
        trade_summary,
        on="Year_Key",
        how="left"
    )

    comparison["Value_Difference_kUSD"] = (
        comparison["Total_Value_kUSD"]
        - comparison["Trade_Value_kUSD"]
    )

    comparison["Quantity_Difference_t"] = (
        comparison["Total_Quantity_Clean_t"]
        - comparison["Trade_Quantity_Clean_t"]
    )

    comparison["Value_Difference_Pct"] = (
        comparison["Value_Difference_kUSD"]
        / comparison["Total_Value_kUSD"].replace(0, np.nan)
    ) * 100

    comparison["Quantity_Difference_Pct"] = (
        comparison["Quantity_Difference_t"]
        / comparison["Total_Quantity_Clean_t"].replace(0, np.nan)
    ) * 100

    columns = [
        "Year_Key",
        "Total_Value_kUSD",
        "Trade_Value_kUSD",
        "Value_Difference_kUSD",
        "Value_Difference_Pct",
        "Total_Quantity_Clean_t",
        "Trade_Quantity_Clean_t",
        "Quantity_Difference_t",
        "Quantity_Difference_Pct",
        "Partners_Count",
        "Trade_Partners",
        "Trade_Records",
    ]

    print(comparison[columns].round(3).to_string(index=False))

    comparison.to_csv(
        REPORT_DIR / "egypt_fact_reconciliation.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nReconciliation report saved.")


# ==================================================
# 5. OUTLIER INVESTIGATION
# ==================================================

def investigate_outliers(df):

    section("5. OUTLIER INVESTIGATION")

    metrics = [
        "Total_Value_kUSD",
        "Total_Quantity_Clean_t",
        "Export_Unit_Value_USD_t",
    ]

    results = []

    for metric in metrics:

        q1 = df[metric].quantile(0.25)
        q3 = df[metric].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = df[
            (df[metric] < lower)
            | (df[metric] > upper)
        ]

        for _, row in outliers.iterrows():

            results.append({
                "Year_Key": row["Year_Key"],
                "Metric": metric,
                "Value": row[metric],
                "Lower_Bound": lower,
                "Upper_Bound": upper,
            })

        print(f"\n{metric}")
        print(f"Lower threshold: {lower:.2f}")
        print(f"Upper threshold: {upper:.2f}")
        print(f"Potential outliers: {len(outliers)}")

        if not outliers.empty:
            print(outliers[["Year_Key", metric]].to_string(index=False))

    outlier_df = pd.DataFrame(results)

    outlier_df.to_csv(
        REPORT_DIR / "egypt_potential_outliers.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nNote: Statistical outliers require investigation.")
    print("They must not be automatically removed.")


# ==================================================
# 6. VISUALIZATIONS
# ==================================================

def create_charts(df):

    section("6. CREATING EDA CHARTS")

    # Chart 1: Export Value Trend
    plt.figure(figsize=(11, 5))

    plt.plot(
        df["Year_Key"],
        df["Total_Value_kUSD"],
        marker="o"
    )

    plt.title("Egypt Date Export Value (2016-2025)")
    plt.xlabel("Year")
    plt.ylabel("Export Value (kUSD)")
    plt.xticks(df["Year_Key"])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(CHART_DIR / "egypt_export_value_trend.png", dpi=200)
    plt.close()

    # Chart 2: Export Quantity Trend
    plt.figure(figsize=(11, 5))

    plt.plot(
        df["Year_Key"],
        df["Total_Quantity_Clean_t"],
        marker="o"
    )

    plt.title("Egypt Date Export Quantity (2016-2025)")
    plt.xlabel("Year")
    plt.ylabel("Quantity (tons)")
    plt.xticks(df["Year_Key"])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(CHART_DIR / "egypt_export_quantity_trend.png", dpi=200)
    plt.close()

    # Chart 3: Unit Value Trend
    plt.figure(figsize=(11, 5))

    plt.plot(
        df["Year_Key"],
        df["Export_Unit_Value_USD_t"],
        marker="o"
    )

    plt.title("Egypt Export Unit Value (2016-2025)")
    plt.xlabel("Year")
    plt.ylabel("USD per ton")
    plt.xticks(df["Year_Key"])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(CHART_DIR / "egypt_export_unit_value_trend.png", dpi=200)
    plt.close()

    print(f"Charts saved to: {CHART_DIR}")


# ==================================================
# 7. SAVE ANALYTICAL DATASET
# ==================================================

def save_analysis(df):

    section("7. SAVING ANALYTICAL DATASET")

    output_file = OUTPUT_DIR / "egypt_export_eda.csv"

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Saved: {output_file}")


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 75)
    print("DATESIGHT - EGYPT EXPORT EXPLORATORY DATA ANALYSIS")
    print("=" * 75)

    df = load_data()

    df = prepare_features(df)

    investigate_2025(df)

    reconcile_fact_tables(df)

    investigate_outliers(df)

    create_charts(df)

    save_analysis(df)

    section("EDA COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
