
from pathlib import Path
import pandas as pd


# ============================================================
# DATESIGHT - EGYPT FORECAST SCENARIOS 2026-2027
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

REPORTS_DIR = ROOT_DIR / "outputs" / "forecasting" / "reports"

SENSITIVITY_FILE = (
    REPORTS_DIR / "egypt_forecast_sensitivity.csv"
)

FINAL_FORECAST_FILE = (
    REPORTS_DIR / "egypt_final_forecast_2026_2027.csv"
)

OUTPUT_FILE = (
    REPORTS_DIR / "egypt_forecast_scenarios_2026_2027.csv"
)

FORECAST_YEARS = [2026, 2027]

TARGETS = {
    "Export_Value": {
        "metric": "Export Value",
        "unit": "kUSD",
        "selected_model": "Drift",
    },
    "Export_Quantity": {
        "metric": "Export Quantity",
        "unit": "Ton",
        "selected_model": "Holt Damped Trend",
    },
}


def load_data():

    print("Loading forecast files...")

    if not SENSITIVITY_FILE.exists():
        raise FileNotFoundError(
            f"Sensitivity file not found: {SENSITIVITY_FILE}"
        )

    if not FINAL_FORECAST_FILE.exists():
        raise FileNotFoundError(
            f"Final forecast file not found: {FINAL_FORECAST_FILE}"
        )

    sensitivity = pd.read_csv(SENSITIVITY_FILE)
    final_forecast = pd.read_csv(FINAL_FORECAST_FILE)

    print(f"Sensitivity records: {len(sensitivity)}")
    print(f"Final forecast records: {len(final_forecast)}")

    return sensitivity, final_forecast


def validate_source_data(sensitivity, final_forecast):

    required_sensitivity = {
        "Target",
        "Scenario",
        "Training_Through_Year",
        "Model",
        "Forecast_Year",
        "Forecast",
    }

    required_final = {
        "Target",
        "Year_Key",
        "Forecast",
        "Model",
    }

    if not required_sensitivity.issubset(sensitivity.columns):
        raise ValueError(
            "Missing columns in sensitivity file: "
            f"{required_sensitivity - set(sensitivity.columns)}"
        )

    if not required_final.issubset(final_forecast.columns):
        raise ValueError(
            "Missing columns in final forecast file: "
            f"{required_final - set(final_forecast.columns)}"
        )

    if sensitivity["Forecast"].isna().any():
        raise ValueError("Missing sensitivity forecast values.")

    if final_forecast["Forecast"].isna().any():
        raise ValueError("Missing final forecast values.")

    sensitivity["Forecast"] = pd.to_numeric(
        sensitivity["Forecast"], errors="raise"
    )

    final_forecast["Forecast"] = pd.to_numeric(
        final_forecast["Forecast"], errors="raise"
    )

    sensitivity["Forecast_Year"] = pd.to_numeric(
        sensitivity["Forecast_Year"], errors="raise"
    ).astype(int)

    final_forecast["Year_Key"] = pd.to_numeric(
        final_forecast["Year_Key"], errors="raise"
    ).astype(int)


def build_scenarios(sensitivity, final_forecast):

    results = []

    for target, config in TARGETS.items():

        print(f"\nProcessing: {target}")

        target_data = sensitivity[
            sensitivity["Target"] == target
        ].copy()

        final_data = final_forecast[
            final_forecast["Target"] == target
        ].copy()

        with_2025 = target_data[
            target_data["Scenario"] == "With_2025"
        ]

        without_2025 = target_data[
            target_data["Scenario"] == "Without_2025"
        ]

        for year in FORECAST_YEARS:

            high_data = with_2025[
                with_2025["Forecast_Year"] == year
            ]

            low_data = without_2025[
                without_2025["Forecast_Year"] == year
            ]

            base_data = final_data[
                final_data["Year_Key"] == year
            ]

            if low_data.empty or high_data.empty or base_data.empty:
                raise ValueError(
                    f"Missing forecast records for {target}, {year}"
                )

            low_record = low_data.loc[
                low_data["Forecast"].idxmin()
            ]

            high_record = high_data.loc[
                high_data["Forecast"].idxmax()
            ]

            base_record = base_data.iloc[0]

            if len(base_data) != 1:
                raise ValueError(
                    f"Expected one Base forecast for {target}, {year}"
                )

            if base_record["Model"] != config["selected_model"]:
                raise ValueError(
                    f"Unexpected selected model for {target}: "
                    f"{base_record['Model']}"
                )

            year_scenarios = [
                {
                    "Scenario": "Low",
                    "Forecast": low_record["Forecast"],
                    "Model": low_record["Model"],
                    "Scenario_Basis": "Without_2025",
                    "Training_Through_Year": 2024,
                },
                {
                    "Scenario": "Base",
                    "Forecast": base_record["Forecast"],
                    "Model": base_record["Model"],
                    "Scenario_Basis": "Selected_Model_With_2025",
                    "Training_Through_Year": 2025,
                },
                {
                    "Scenario": "High",
                    "Forecast": high_record["Forecast"],
                    "Model": high_record["Model"],
                    "Scenario_Basis": "With_2025",
                    "Training_Through_Year": 2025,
                },
            ]

            for scenario in year_scenarios:

                results.append({
                    "Country": "Egypt",
                    "Target": target,
                    "Metric": config["metric"],
                    "Unit": config["unit"],
                    "Year_Key": year,
                    "Scenario": scenario["Scenario"],
                    "Forecast": scenario["Forecast"],
                    "Model": scenario["Model"],
                    "Scenario_Basis": scenario["Scenario_Basis"],
                    "Training_Through_Year":
                        scenario["Training_Through_Year"],
                })

    return pd.DataFrame(results)


def validate_output(df):

    print("\nValidating scenario output...")

    if len(df) != 12:
        raise ValueError(
            f"Expected 12 records, found {len(df)}"
        )

    if df.duplicated(
        subset=["Target", "Year_Key", "Scenario"]
    ).any():
        raise ValueError("Duplicate scenario records found.")

    if df["Forecast"].isna().any():
        raise ValueError("Missing forecast values.")

    if (df["Forecast"] < 0).any():
        raise ValueError("Negative forecast values found.")

    expected_scenarios = {"Low", "Base", "High"}

    for target in TARGETS:

        for year in FORECAST_YEARS:

            group = df[
                (df["Target"] == target)
                & (df["Year_Key"] == year)
            ]

            if set(group["Scenario"]) != expected_scenarios:
                raise ValueError(
                    f"Invalid scenarios: {target}, {year}"
                )

            values = group.set_index("Scenario")["Forecast"]

            if not (
                values["Low"]
                <= values["Base"]
                <= values["High"]
            ):
                raise ValueError(
                    f"Scenario order invalid: {target}, {year}"
                )

    print("Record count: PASS")
    print("Duplicate check: PASS")
    print("Missing values: PASS")
    print("Non-negative forecasts: PASS")
    print("Scenario ordering: PASS")


def main():

    print("=" * 70)
    print("DATESIGHT - FORECAST SCENARIO GENERATION")
    print("=" * 70)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    sensitivity, final_forecast = load_data()

    validate_source_data(sensitivity, final_forecast)

    scenarios = build_scenarios(
        sensitivity,
        final_forecast
    )

    validate_output(scenarios)

    scenarios = scenarios.sort_values(
        ["Target", "Year_Key", "Scenario"],
        key=lambda col: col.map({
            "Export_Value": 1,
            "Export_Quantity": 2,
            2026: 1,
            2027: 2,
            "Low": 1,
            "Base": 2,
            "High": 3,
        }).fillna(col)
        if col.name in ["Target", "Year_Key", "Scenario"]
        else col
    )

    scenarios.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
        float_format="%.3f"
    )

    print("\n" + "=" * 70)
    print("FINAL FORECAST SCENARIOS")
    print("=" * 70)

    print(
        scenarios[
            ["Target", "Year_Key", "Scenario", "Forecast", "Model"]
        ].to_string(index=False)
    )

    print("\nSaved successfully:")
    print(OUTPUT_FILE)

    print("\nFORECAST SCENARIOS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
