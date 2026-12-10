
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_FILE = (
    ROOT / "outputs" / "forecasting" / "reports"
    / "egypt_backtest_predictions.csv"
)

OUTPUT_DIR = ROOT / "outputs" / "forecasting" / "reports"


def main():

    df = pd.read_csv(PREDICTIONS_FILE)

    df["Absolute_Error_Pct"] = (
        df["Absolute_Error"]
        / df["Actual"].abs().replace(0, np.nan)
    ) * 100

    print("=" * 75)
    print("DATESIGHT - BACKTESTING DIAGNOSTICS")
    print("=" * 75)

    for target in df["Target"].unique():

        print(f"\n{'=' * 75}")
        print(f"TARGET: {target}")
        print("=" * 75)

        target_df = df[df["Target"] == target]

        for model in target_df["Model"].unique():

            model_df = target_df[
                target_df["Model"] == model
            ].sort_values("Test_Year")

            print(f"\nMODEL: {model}")

            print(
                model_df[
                    [
                        "Test_Year",
                        "Training_Through_Year",
                        "Actual",
                        "Predicted",
                        "Error",
                        "Absolute_Error_Pct",
                    ]
                ].round(2).to_string(index=False)
            )

        print("\nBEST MODEL PERFORMANCE BY YEAR")

        best_model = (
            target_df.groupby("Model")["RMSE"]
            .min()
            if "RMSE" in target_df.columns
            else None
        )

        if target == "Export_Value":
            selected_model = "Drift"
        else:
            selected_model = "Holt Damped Trend"

        selected = target_df[
            target_df["Model"] == selected_model
        ].sort_values("Test_Year")

        print(f"\nSelected model: {selected_model}")

        print(
            selected[
                [
                    "Test_Year",
                    "Actual",
                    "Predicted",
                    "Absolute_Error_Pct",
                ]
            ].round(2).to_string(index=False)
        )

    output = OUTPUT_DIR / "egypt_backtesting_diagnostics.csv"

    df.to_csv(output, index=False, encoding="utf-8-sig")

    print(f"\nDiagnostic data saved: {output}")


if __name__ == "__main__":
    main()
