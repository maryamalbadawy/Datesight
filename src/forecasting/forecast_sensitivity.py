
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# ============================================================
# DATESIGHT - FORECAST SENSITIVITY ANALYSIS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "outputs" / "forecasting"
    / "egypt_export_eda.csv"
)

OUTPUT_DIR = ROOT / "outputs" / "forecasting" / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_YEARS = [2026, 2027]

TARGETS = {
    "Export_Value": "Total_Value_kUSD",
    "Export_Quantity": "Total_Quantity_Clean_t",
}


# ============================================================
# FORECAST MODELS
# ============================================================

def naive_forecast(series, steps):
    return np.repeat(float(series.iloc[-1]), steps)


def drift_forecast(series, steps):

    change = (
        (series.iloc[-1] - series.iloc[0])
        / (len(series) - 1)
    )

    return np.array([
        series.iloc[-1] + change * step
        for step in range(1, steps + 1)
    ])


def linear_forecast(series, steps):

    x = np.arange(len(series))
    y = series.to_numpy(dtype=float)

    slope, intercept = np.polyfit(x, y, 1)

    return np.array([
        intercept + slope * (len(series) - 1 + step)
        for step in range(1, steps + 1)
    ])


def holt_forecast(series, steps):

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
    "Naive": naive_forecast,
    "Drift": drift_forecast,
    "Linear Trend": linear_forecast,
    "Holt Damped Trend": holt_forecast,
}


# ============================================================
# DATA LOADING
# ============================================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required = ["Year_Key"] + list(TARGETS.values())

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    for column in required:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df = df.dropna(subset=required)
    df = df.sort_values("Year_Key").reset_index(drop=True)

    if df["Year_Key"].duplicated().any():
        raise ValueError("Duplicate years detected.")

    return df


# ============================================================
# SENSITIVITY ANALYSIS
# ============================================================

def run_sensitivity(df):

    results = []

    scenarios = {
        "With_2025": df[df["Year_Key"] <= 2025],
        "Without_2025": df[df["Year_Key"] <= 2024],
    }

    for target, column in TARGETS.items():

        print("\n" + "=" * 75)
        print(f"SENSITIVITY ANALYSIS: {target}")
        print("=" * 75)

        for scenario_name, scenario_df in scenarios.items():

            scenario_df = scenario_df.sort_values("Year_Key")

            series = (
                scenario_df[column]
                .astype(float)
                .reset_index(drop=True)
            )

            last_year = int(scenario_df["Year_Key"].max())

            # Forecast horizon required to reach 2027
            max_steps = max(TARGET_YEARS) - last_year

            print(f"\nSCENARIO: {scenario_name}")
            print(f"Training through: {last_year}")
            print(f"Training observations: {len(series)}")
            print(f"Forecast horizon: {max_steps} years")

            for model_name, model_function in MODELS.items():

                try:

                    forecasts = model_function(
                        series,
                        steps=max_steps,
                    )

                    for year in TARGET_YEARS:

                        step = year - last_year

                        forecast = float(forecasts[step - 1])

                        if not np.isfinite(forecast):
                            raise ValueError(
                                f"Invalid forecast for {year}"
                            )

                        results.append({
                            "Target": target,
                            "Scenario": scenario_name,
                            "Training_Through_Year": last_year,
                            "Model": model_name,
                            "Forecast_Year": year,
                            "Forecast": forecast,
                        })

                        print(
                            f"{model_name:22s} "
                            f"{year}: {forecast:,.2f}"
                        )

                except Exception as error:

                    print(
                        f"WARNING: {model_name} failed: {error}"
                    )

    return pd.DataFrame(results)


# ============================================================
# REPORTING
# ============================================================

def save_results(results):

    if results.empty:
        raise RuntimeError("No forecasts generated.")

    output = (
        OUTPUT_DIR / "egypt_forecast_sensitivity.csv"
    )

    results.to_csv(
        output,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 75)
    print("SENSITIVITY COMPARISON")
    print("=" * 75)

    for target in TARGETS:

        print(f"\n{target}")

        target_df = results[
            results["Target"] == target
        ]

        pivot = target_df.pivot_table(
            index="Model",
            columns=["Scenario", "Forecast_Year"],
            values="Forecast",
        )

        print(pivot.round(2).to_string())

    print(f"\nSaved: {output}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("DATESIGHT - FORECAST SENSITIVITY ANALYSIS")
    print("=" * 75)

    df = load_data()

    print(
        f"\nHistorical data: "
        f"{int(df['Year_Key'].min())} - "
        f"{int(df['Year_Key'].max())}"
    )

    results = run_sensitivity(df)

    save_results(results)

    print("\nSENSITIVITY ANALYSIS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
