
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

# ============================================================
# DATESIGHT - EGYPT EXPORT FORECAST BACKTESTING
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "outputs" / "forecasting" / "egypt_export_eda.csv"
REPORT_DIR = ROOT / "outputs" / "forecasting" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = {
    "Export_Value": "Total_Value_kUSD",
    "Export_Quantity": "Total_Quantity_Clean_t",
}

MIN_TRAIN_SIZE = 5


def load_data():
    """Load and validate Egypt's annual export history."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}\n"
            "Run forecast_eda.py first."
        )

    df = pd.read_csv(INPUT_FILE)

    required = ["Year_Key"] + list(TARGETS.values())
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["Year_Key"] = pd.to_numeric(df["Year_Key"], errors="coerce")

    for column in TARGETS.values():
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=required)
    df = df.sort_values("Year_Key").reset_index(drop=True)

    if df["Year_Key"].duplicated().any():
        raise ValueError("Duplicate years detected.")

    if len(df) <= MIN_TRAIN_SIZE:
        raise ValueError("Not enough observations for backtesting.")

    return df


def forecast_naive(train):
    """Use the latest observed value."""

    return float(train.iloc[-1])


def forecast_drift(train):
    """Extend the average historical annual change."""

    if len(train) < 2:
        return float(train.iloc[-1])

    average_change = (train.iloc[-1] - train.iloc[0]) / (len(train) - 1)

    return float(train.iloc[-1] + average_change)


def forecast_linear_trend(train):
    """Fit a simple linear trend to the training observations."""

    x = np.arange(len(train))
    y = train.to_numpy(dtype=float)

    slope, intercept = np.polyfit(x, y, 1)

    return float(intercept + slope * len(train))


def forecast_holt_damped(train):
    """Fit Holt's additive damped-trend model."""

    model = ExponentialSmoothing(
        train.astype(float),
        trend="add",
        damped_trend=True,
        seasonal=None,
        initialization_method="estimated",
    )

    fitted = model.fit(optimized=True)

    return float(fitted.forecast(1).iloc[0])


MODELS = {
    "Naive": forecast_naive,
    "Drift": forecast_drift,
    "Linear Trend": forecast_linear_trend,
    "Holt Damped Trend": forecast_holt_damped,
}


def calculate_metrics(actual, predicted):
    """Calculate forecast error metrics."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    denominator = np.abs(actual) + np.abs(predicted)

    smape_values = np.divide(
        2 * np.abs(errors),
        denominator,
        out=np.zeros_like(errors),
        where=denominator != 0,
    )

    smape = np.mean(smape_values) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "sMAPE_Pct": smape,
    }


def run_backtesting(df):
    """Run expanding-window one-year-ahead backtesting."""

    all_predictions = []
    all_metrics = []

    for target_name, target_column in TARGETS.items():

        print("\n" + "=" * 75)
        print(f"BACKTESTING TARGET: {target_name}")
        print("=" * 75)

        series = df[target_column].astype(float).reset_index(drop=True)
        years = df["Year_Key"].astype(int).tolist()

        for model_name, model_function in MODELS.items():

            actual_values = []
            predicted_values = []

            for test_index in range(MIN_TRAIN_SIZE, len(series)):

                train = series.iloc[:test_index]
                actual = float(series.iloc[test_index])
                test_year = years[test_index]

                try:
                    predicted = model_function(train)

                    if not np.isfinite(predicted):
                        raise ValueError("Model returned a non-finite prediction.")

                except Exception as error:
                    print(
                        f"WARNING: {model_name} failed for {test_year}: {error}"
                    )
                    continue

                actual_values.append(actual)
                predicted_values.append(predicted)

                all_predictions.append({
                    "Target": target_name,
                    "Model": model_name,
                    "Test_Year": test_year,
                    "Training_Through_Year": years[test_index - 1],
                    "Actual": actual,
                    "Predicted": predicted,
                    "Error": actual - predicted,
                    "Absolute_Error": abs(actual - predicted),
                })

            if not actual_values:
                continue

            metrics = calculate_metrics(
                actual_values,
                predicted_values,
            )

            all_metrics.append({
                "Target": target_name,
                "Model": model_name,
                "Test_Observations": len(actual_values),
                **metrics,
            })

    predictions_df = pd.DataFrame(all_predictions)
    metrics_df = pd.DataFrame(all_metrics)

    if metrics_df.empty:
        raise RuntimeError("No successful backtesting results were produced.")

    metrics_df = metrics_df.sort_values(
        ["Target", "RMSE"]
    ).reset_index(drop=True)

    predictions_path = REPORT_DIR / "egypt_backtest_predictions.csv"
    metrics_path = REPORT_DIR / "egypt_backtest_metrics.csv"

    predictions_df.to_csv(predictions_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)

    return predictions_df, metrics_df


def main():

    print("=" * 75)
    print("DATESIGHT - EGYPT EXPORT FORECAST BACKTESTING")
    print("=" * 75)

    df = load_data()

    print(f"\nHistorical observations: {len(df)}")
    print(f"Year range: {int(df['Year_Key'].min())} - {int(df['Year_Key'].max())}")
    print(f"Minimum training observations: {MIN_TRAIN_SIZE}")
    print("Validation method: Expanding window, one-year-ahead")

    predictions, metrics = run_backtesting(df)

    print("\n" + "=" * 75)
    print("BACKTESTING METRICS")
    print("=" * 75)

    print(
        metrics.to_string(
            index=False,
            formatters={
                "MAE": "{:,.3f}".format,
                "RMSE": "{:,.3f}".format,
                "sMAPE_Pct": "{:.2f}%".format,
            },
        )
    )

    print("\n" + "=" * 75)
    print("BEST MODEL BY TARGET (LOWEST RMSE)")
    print("=" * 75)

    for target in metrics["Target"].unique():

        target_results = metrics[metrics["Target"] == target]
        best = target_results.sort_values("RMSE").iloc[0]

        print(f"\n{target}")
        print(f"Best model: {best['Model']}")
        print(f"RMSE: {best['RMSE']:,.3f}")
        print(f"MAE: {best['MAE']:,.3f}")
        print(f"sMAPE: {best['sMAPE_Pct']:.2f}%")

    print("\n" + "=" * 75)
    print("OUTPUT FILES")
    print("=" * 75)
    print(f"Predictions: {REPORT_DIR / 'egypt_backtest_predictions.csv'}")
    print(f"Metrics:     {REPORT_DIR / 'egypt_backtest_metrics.csv'}")

    print("\nBACKTESTING COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
