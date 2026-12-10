
from pathlib import Path

import pandas as pd


# ============================================================
# DATESIGHT - FORECAST MODEL SELECTION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

REPORTS_DIR = (
    ROOT / "outputs" / "forecasting" / "reports"
)

METRICS_FILE = (
    REPORTS_DIR / "egypt_backtest_metrics.csv"
)

SENSITIVITY_FILE = (
    REPORTS_DIR / "egypt_forecast_sensitivity.csv"
)

OUTPUT_SELECTION = (
    REPORTS_DIR / "egypt_model_selection.csv"
)

OUTPUT_SENSITIVITY = (
    REPORTS_DIR / "egypt_model_stability.csv"
)

OUTPUT_SUMMARY = (
    REPORTS_DIR / "egypt_model_selection_summary.csv"
)


TARGETS = [
    "Export_Value",
    "Export_Quantity",
]


# ============================================================
# 1. LOAD AND VALIDATE INPUT FILES
# ============================================================

def load_inputs():

    print("\nLoading model evaluation files...")

    if not METRICS_FILE.exists():
        raise FileNotFoundError(
            f"Backtesting metrics not found: {METRICS_FILE}"
        )

    if not SENSITIVITY_FILE.exists():
        raise FileNotFoundError(
            f"Sensitivity report not found: {SENSITIVITY_FILE}"
        )

    metrics = pd.read_csv(METRICS_FILE)
    sensitivity = pd.read_csv(SENSITIVITY_FILE)

    required_metrics = [
        "Target",
        "Model",
        "Test_Observations",
        "MAE",
        "RMSE",
        "sMAPE_Pct",
    ]

    required_sensitivity = [
        "Target",
        "Scenario",
        "Training_Through_Year",
        "Model",
        "Forecast_Year",
        "Forecast",
    ]

    for column in required_metrics:

        if column not in metrics.columns:
            raise ValueError(
                f"Missing metrics column: {column}"
            )

    for column in required_sensitivity:

        if column not in sensitivity.columns:
            raise ValueError(
                f"Missing sensitivity column: {column}"
            )

    for column in ["MAE", "RMSE", "sMAPE_Pct"]:

        metrics[column] = pd.to_numeric(
            metrics[column], errors="coerce"
        )

    for column in ["Forecast", "Forecast_Year"]:

        sensitivity[column] = pd.to_numeric(
            sensitivity[column], errors="coerce"
        )

    metrics = metrics.dropna(
        subset=["Target", "Model", "MAE", "RMSE", "sMAPE_Pct"]
    )

    sensitivity = sensitivity.dropna(
        subset=[
            "Target",
            "Scenario",
            "Model",
            "Forecast_Year",
            "Forecast",
        ]
    )

    metrics = metrics[
        metrics["Target"].isin(TARGETS)
    ].copy()

    sensitivity = sensitivity[
        sensitivity["Target"].isin(TARGETS)
    ].copy()

    print(f"Backtesting records: {len(metrics)}")
    print(f"Sensitivity records: {len(sensitivity)}")

    return metrics, sensitivity


# ============================================================
# 2. RANK MODELS BY BACKTESTING PERFORMANCE
# ============================================================

def rank_models(metrics):

    print("\n" + "=" * 75)
    print("MODEL PERFORMANCE RANKING")
    print("=" * 75)

    ranked_results = []

    for target in TARGETS:

        target_df = metrics[
            metrics["Target"] == target
        ].copy()

        if target_df.empty:
            raise ValueError(
                f"No backtesting results for {target}"
            )

        # Lower error is better
        target_df["RMSE_Rank"] = (
            target_df["RMSE"].rank(method="min")
        )

        target_df["MAE_Rank"] = (
            target_df["MAE"].rank(method="min")
        )

        target_df["sMAPE_Rank"] = (
            target_df["sMAPE_Pct"].rank(method="min")
        )

        # RMSE is the primary selection criterion.
        # MAE and sMAPE are secondary comparison metrics.
        target_df = target_df.sort_values(
            by=["RMSE", "sMAPE_Pct", "MAE"],
            ascending=True,
        ).reset_index(drop=True)

        target_df["Overall_Rank"] = range(
            1, len(target_df) + 1
        )

        target_df["Selected"] = (
            target_df["Overall_Rank"] == 1
        )

        target_df["Selection_Reason"] = target_df.apply(
            lambda row:
            "Lowest RMSE - Selected"
            if row["Selected"]
            else "Alternative model",
            axis=1,
        )

        ranked_results.append(target_df)

        print(f"\nTARGET: {target}")

        print(
            target_df[
                [
                    "Model",
                    "MAE",
                    "RMSE",
                    "sMAPE_Pct",
                    "Overall_Rank",
                    "Selected",
                ]
            ].round(3).to_string(index=False)
        )

    return pd.concat(
        ranked_results,
        ignore_index=True,
    )


# ============================================================
# 3. ANALYZE MODEL STABILITY
# ============================================================

def analyze_stability(sensitivity):

    print("\n" + "=" * 75)
    print("MODEL STABILITY ANALYSIS")
    print("=" * 75)

    pivot = sensitivity.pivot_table(
        index=["Target", "Model", "Forecast_Year"],
        columns="Scenario",
        values="Forecast",
        aggfunc="first",
    ).reset_index()

    required_scenarios = [
        "With_2025",
        "Without_2025",
    ]

    for scenario in required_scenarios:

        if scenario not in pivot.columns:
            raise ValueError(
                f"Missing sensitivity scenario: {scenario}"
            )

    pivot["Forecast_Difference"] = (
        pivot["With_2025"]
        - pivot["Without_2025"]
    )

    pivot["Absolute_Difference_Pct"] = (
        pivot["Forecast_Difference"].abs()
        / pivot["Without_2025"].abs().replace(0, float("nan"))
    ) * 100

    pivot["Stability_Interpretation"] = pivot[
        "Absolute_Difference_Pct"
    ].apply(
        lambda value:
        "Low Sensitivity"
        if value < 10
        else (
            "Moderate Sensitivity"
            if value < 25
            else "High Sensitivity"
        )
    )

    print(
        pivot[
            [
                "Target",
                "Model",
                "Forecast_Year",
                "With_2025",
                "Without_2025",
                "Absolute_Difference_Pct",
                "Stability_Interpretation",
            ]
        ].round(2).to_string(index=False)
    )

    return pivot


# ============================================================
# 4. FINAL MODEL SELECTION
# ============================================================

def create_selection_summary(ranked, stability):

    print("\n" + "=" * 75)
    print("FINAL MODEL SELECTION")
    print("=" * 75)

    selected_models = ranked[
        ranked["Selected"]
    ].copy()

    summary = []

    for _, row in selected_models.iterrows():

        target = row["Target"]
        model = row["Model"]

        model_stability = stability[
            (stability["Target"] == target)
            & (stability["Model"] == model)
        ]

        stability_2026 = model_stability[
            model_stability["Forecast_Year"] == 2026
        ]

        stability_2027 = model_stability[
            model_stability["Forecast_Year"] == 2027
        ]

        if stability_2026.empty or stability_2027.empty:
            raise ValueError(
                f"Incomplete sensitivity results for {target}, {model}"
            )

        row_2026 = stability_2026.iloc[0]
        row_2027 = stability_2027.iloc[0]

        summary.append({

            "Target": target,

            "Selected_Model": model,

            "Selection_Criterion": "Lowest RMSE",

            "Test_Observations": row["Test_Observations"],

            "MAE": row["MAE"],

            "RMSE": row["RMSE"],

            "sMAPE_Pct": row["sMAPE_Pct"],

            "Sensitivity_2026_Pct":
                row_2026["Absolute_Difference_Pct"],

            "Sensitivity_2027_Pct":
                row_2027["Absolute_Difference_Pct"],

            "Stability_2026":
                row_2026["Stability_Interpretation"],

            "Stability_2027":
                row_2027["Stability_Interpretation"],

        })

    summary_df = pd.DataFrame(summary)

    print("\nSelected models:")

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda value: f"{value:,.2f}",
        )
    )

    return summary_df


# ============================================================
# 5. SAVE REPORTS
# ============================================================

def save_reports(ranked, stability, summary):

    ranked.to_csv(
        OUTPUT_SELECTION,
        index=False,
        encoding="utf-8-sig",
    )

    stability.to_csv(
        OUTPUT_SENSITIVITY,
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 75)
    print("OUTPUT FILES")
    print("=" * 75)

    print(f"Model ranking: {OUTPUT_SELECTION}")
    print(f"Model stability: {OUTPUT_SENSITIVITY}")
    print(f"Selection summary: {OUTPUT_SUMMARY}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("DATESIGHT - FORECAST MODEL SELECTION")
    print("=" * 75)

    metrics, sensitivity = load_inputs()

    ranked = rank_models(metrics)

    stability = analyze_stability(sensitivity)

    summary = create_selection_summary(
        ranked,
        stability,
    )

    save_reports(
        ranked,
        stability,
        summary,
    )

    print("\nMODEL SELECTION COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
