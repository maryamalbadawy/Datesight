
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


# ============================================================
# DATESIGHT - FINAL EGYPT EXPORT FORECAST
# Forecast Horizon: 2026 - 2027
# Training Period: 2016 - 2025
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

REPORTS_DIR = ROOT / "outputs" / "forecasting" / "reports"

EDA_FILE = (
    ROOT / "outputs" / "forecasting"
    / "egypt_export_eda.csv"
)

SELECTION_FILE = (
    REPORTS_DIR / "egypt_model_selection_summary.csv"
)

OUTPUT_FILE = (
    REPORTS_DIR / "egypt_final_forecast_2026_2027.csv"
)

FORECAST_YEARS = [2026, 2027]

TARGETS = {
    "Export_Value": "Total_Value_kUSD",
    "Export_Quantity": "Total_Quantity_Clean_t",
}


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_inputs():

    print("\nLoading historical data and selected models...")

    if not EDA_FILE.exists():
        raise FileNotFoundError(EDA_FILE)

    if not SELECTION_FILE.exists():
        raise FileNotFoundError(SELECTION_FILE)

    df = pd.read_csv(EDA_FILE)

    selection = pd.read_csv(SELECTION_FILE)

    required_columns = [
        "Year_Key",
        *TARGETS.values(),
    ]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"Missing historical column: {column}"
            )

    required_selection = [
        "Target",
        "Selected_Model",
        "MAE",
        "RMSE",
        "sMAPE_Pct",
    ]

    for column in required_selection:

        if column not in selection.columns:
            raise ValueError(
                f"Missing selection column: {column}"
            )

    df = df.sort_values("Year_Key").reset_index(drop=True)

    if df["Year_Key"].duplicated().any():
        raise ValueError("Duplicate years detected.")

    for column in required_columns:

        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Missing or invalid historical values detected."
        )

    last_year = int(df["Year_Key"].max())

    if last_year != 2025:
        raise ValueError(
            f"Expected training through 2025, found {last_year}."
        )

    if len(selection) != len(TARGETS):
        raise ValueError(
            "Expected exactly one selected model per target."
        )

    if selection["Target"].duplicated().any():
        raise ValueError(
            "Multiple selected models found for a target."
        )

    print(f"Historical observations: {len(df)}")
    print(
        f"Historical period: "
        f"{int(df['Year_Key'].min())}-{last_year}"
    )

    print("\nSelected models:")

    print(
        selection[
            ["Target", "Selected_Model"]
        ].to_string(index=False)
    )

    return df, selection


# ============================================================
# 2. FORECAST FUNCTIONS
# ============================================================

def drift_forecast(series, steps):

    change = (
        series.iloc[-1] - series.iloc[0]
    ) / (len(series) - 1)

    return np.array([
        series.iloc[-1] + change * step
        for step in range(1, steps + 1)
    ])


def holt_damped_forecast(series, steps):

    model = ExponentialSmoothing(
        series.astype(float),
        trend="add",
        damped_trend=True,
        seasonal=None,
        initialization_method="estimated",
    )

    fitted = model.fit(optimized=True)

    return fitted.forecast(steps).to_numpy()


MODELS = {
    "Drift": drift_forecast,
    "Holt Damped Trend": holt_damped_forecast,
}


# ============================================================
# 3. GENERATE FINAL FORECAST
# ============================================================

def generate_forecasts(df, selection):

    print("\n" + "=" * 75)
    print("GENERATING FINAL FORECASTS")
    print("=" * 75)

    results = []

    training_end = int(df["Year_Key"].max())

    steps = max(FORECAST_YEARS) - training_end

    for _, selected in selection.iterrows():

        target = selected["Target"]
        model_name = selected["Selected_Model"]

        if target not in TARGETS:
            raise ValueError(
                f"Unknown target: {target}"
            )

        if model_name not in MODELS:
            raise ValueError(
                f"Unsupported selected model: {model_name}"
            )

        column = TARGETS[target]

        series = df[column].astype(float).reset_index(drop=True)

        print(f"\nTarget: {target}")
        print(f"Selected model: {model_name}")
        print(f"Training through: {training_end}")

        forecasts = MODELS[model_name](
            series,
            steps=steps,
        )

        if len(forecasts) != steps:
            raise ValueError(
                f"Unexpected forecast length for {target}"
            )

        for year in FORECAST_YEARS:

            step = year - training_end

            value = float(forecasts[step - 1])

            if not np.isfinite(value):
                raise ValueError(
                    f"Invalid forecast for {target}, {year}"
                )

            if value < 0:
                raise ValueError(
                    f"Negative forecast for {target}, {year}"
                )

            results.append({

                "Country": "Egypt",

                "Target": target,

                "Metric": (
                    "Export Value"
                    if target == "Export_Value"
                    else "Export Quantity"
                ),

                "Unit": (
                    "kUSD"
                    if target == "Export_Value"
                    else "Ton"
                ),

                "Year_Key": year,

                "Forecast": value,

                "Model": model_name,

                "Training_Start_Year": int(
                    df["Year_Key"].min()
                ),

                "Training_End_Year": training_end,

                "Training_Observations": len(series),

                "MAE": float(selected["MAE"]),

                "RMSE": float(selected["RMSE"]),

                "sMAPE_Pct": float(
                    selected["sMAPE_Pct"]
                ),

                "Record_Type": "Forecast",

                "Scenario": "Base",

            })

            print(f"{year}: {value:,.2f}")

    return pd.DataFrame(results)


# ============================================================
# 4. VALIDATE FORECAST OUTPUT
# ============================================================

def validate_forecasts(results):

    print("\n" + "=" * 75)
    print("FORECAST VALIDATION")
    print("=" * 75)

    expected_records = len(TARGETS) * len(FORECAST_YEARS)

    if len(results) != expected_records:
        raise ValueError(
            f"Expected {expected_records} records, "
            f"found {len(results)}."
        )

    if results.duplicated(
        subset=["Target", "Year_Key"]
    ).any():
        raise ValueError(
            "Duplicate forecast records detected."
        )

    for target in TARGETS:

        target_df = results[
            results["Target"] == target
        ]

        actual_years = sorted(
            target_df["Year_Key"].tolist()
        )

        if actual_years != FORECAST_YEARS:
            raise ValueError(
                f"Invalid forecast years for {target}"
            )

        if target_df["Forecast"].isna().any():
            raise ValueError(
                f"Missing forecast values for {target}"
            )

    print("Record count: PASS")
    print("Forecast years: PASS")
    print("Duplicate check: PASS")
    print("Missing values: PASS")
    print("Non-negative forecasts: PASS")


# ============================================================
# 5. SAVE RESULTS
# ============================================================

def save_results(results):

    results = results.sort_values(
        ["Target", "Year_Key"]
    ).reset_index(drop=True)

    results.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 75)
    print("FINAL FORECAST RESULTS")
    print("=" * 75)

    print(
        results[
            [
                "Metric",
                "Year_Key",
                "Forecast",
                "Unit",
                "Model",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:,.2f}",
        )
    )

    print("\nSaved successfully:")
    print(OUTPUT_FILE)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("DATESIGHT - FINAL FORECAST 2026-2027")
    print("=" * 75)

    df, selection = load_inputs()

    results = generate_forecasts(
        df,
        selection,
    )

    validate_forecasts(results)

    save_results(results)

    print("\nFINAL FORECAST COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
