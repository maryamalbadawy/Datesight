
"""
DateSight - Cleaning Log Audit
================================

Purpose:
    Audit suspicious zero-trade records by comparing
    fact_trade against Cleaning_Log, including business
    logic checks in addition to technical reconciliation.

Target Trade IDs:
    8137
    20421

Checks:
    1. Record existence in fact_trade.
    2. Cleaning log existence.
    3. Before/after quantity comparison.
    4. Before/after price comparison.
    5. Trade value comparison.
    6. Final cleaned quantity consistency.
    7. Quantity re-estimation business logic.
    8. Positive-value claim consistency.

Outputs:
    outputs/reports/cleaning_log_audit_detail.csv
    outputs/reports/cleaning_log_audit_summary.csv

Important:
    This script is READ-ONLY.
    It never modifies the original workbook.
"""

from pathlib import Path
import re

import pandas as pd


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

WORKBOOK_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "DateSight_Star_Schema_Clean.xlsx"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_TRADE_IDS = [8137, 20421]

TOLERANCE = 1e-6


# =====================================================
# 2. GENERAL HELPERS
# =====================================================

def to_number(value):
    """Convert a value to float; return None if unavailable."""

    if pd.isna(value):
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def is_close(value_a, value_b, tolerance=TOLERANCE):
    """Compare two numeric values safely."""

    if value_a is None or value_b is None:
        return False

    return abs(value_a - value_b) <= tolerance


def combine_text(*values):
    """Combine non-empty values into lowercase searchable text."""

    parts = []

    for value in values:
        if value is None or pd.isna(value):
            continue

        text_value = str(value).strip()

        if text_value:
            parts.append(text_value)

    return " | ".join(parts).lower()


def contains_positive_value_claim(text):
    """
    Detect statements indicating that trade value should be positive.

    Examples:
        value > 0
        value greater than 0
        value is positive
        while value > 0
    """

    if not text:
        return False

    patterns = [
        r"value\s*>\s*0",
        r"value\s+greater\s+than\s+0",
        r"value\s+is\s+positive",
        r"positive\s+value",
        r"value\s*>\s*zero",
    ]

    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in patterns
    )


def indicates_quantity_reestimation(text):
    """Detect whether the action describes quantity re-estimation."""

    if not text:
        return False

    patterns = [
        r"quantity\s+re-?estimated",
        r"re-?estimated\s+quantity",
        r"quantity\s+estimated",
        r"re-?estimation",
    ]

    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in patterns
    )


# =====================================================
# 3. LOAD WORKBOOK SHEETS
# =====================================================

def load_data():

    if not WORKBOOK_PATH.exists():
        raise FileNotFoundError(
            f"Workbook not found: {WORKBOOK_PATH}"
        )

    fact_trade = pd.read_excel(
        WORKBOOK_PATH,
        sheet_name="fact_trade",
        engine="openpyxl"
    )

    cleaning_log = pd.read_excel(
        WORKBOOK_PATH,
        sheet_name="Cleaning_Log",
        engine="openpyxl"
    )

    dim_country = pd.read_excel(
        WORKBOOK_PATH,
        sheet_name="dim_country",
        engine="openpyxl"
    )

    print("=" * 75)
    print("DATESIGHT - CLEANING LOG AUDIT")
    print("=" * 75)

    print("\nWorkbook loaded successfully.")
    print(f"fact_trade rows: {len(fact_trade):,}")
    print(f"Cleaning_Log rows: {len(cleaning_log):,}")

    return fact_trade, cleaning_log, dim_country


# =====================================================
# 4. NORMALIZE TRADE IDS
# =====================================================

def normalize_trade_ids(fact_trade, cleaning_log):

    fact_trade = fact_trade.copy()
    cleaning_log = cleaning_log.copy()

    fact_trade["Trade_ID"] = pd.to_numeric(
        fact_trade["Trade_ID"],
        errors="coerce"
    )

    cleaning_log["Trade_ID"] = pd.to_numeric(
        cleaning_log["Trade_ID"],
        errors="coerce"
    )

    return fact_trade, cleaning_log


# =====================================================
# 5. GET TARGET FACT RECORDS
# =====================================================

def get_target_records(fact_trade, dim_country):

    target = fact_trade[
        fact_trade["Trade_ID"].isin(TARGET_TRADE_IDS)
    ].copy()

    exporters = dim_country[
        ["Country_Key", "Country_Name"]
    ].rename(
        columns={
            "Country_Key": "Exporter_Key",
            "Country_Name": "Exporter_Name"
        }
    )

    importers = dim_country[
        ["Country_Key", "Country_Name"]
    ].rename(
        columns={
            "Country_Key": "Importer_Key",
            "Country_Name": "Importer_Name"
        }
    )

    target = target.merge(
        exporters,
        on="Exporter_Key",
        how="left",
        validate="many_to_one"
    )

    target = target.merge(
        importers,
        on="Importer_Key",
        how="left",
        validate="many_to_one"
    )

    print("\n" + "=" * 75)
    print("1. TARGET FACT RECORDS")
    print("=" * 75)

    if target.empty:
        print("No target records found.")

    else:
        display_columns = [
            column
            for column in [
                "Trade_ID",
                "Year_Key",
                "Exporter_Name",
                "Importer_Name",
                "Value_kUSD",
                "Quantity_t",
                "Quantity_t_Raw",
                "Clean_Action",
                "Clean_Method",
                "Clean_Confidence",
                "Note"
            ]
            if column in target.columns
        ]

        print(
            target[display_columns].to_string(index=False)
        )

    return target


# =====================================================
# 6. FIND CLEANING LOG RECORDS
# =====================================================

def get_cleaning_records(cleaning_log):

    result = cleaning_log[
        cleaning_log["Trade_ID"].isin(TARGET_TRADE_IDS)
    ].copy()

    print("\n" + "=" * 75)
    print("2. MATCHING CLEANING LOG RECORDS")
    print("=" * 75)

    if result.empty:
        print(
            "No Cleaning_Log records matched the target Trade_IDs."
        )

    else:
        display_columns = [
            column
            for column in [
                "Trade_ID",
                "Scope",
                "Year_Key",
                "Exporter_Key",
                "Importer_Key",
                "Action",
                "Reason",
                "Method",
                "Confidence",
                "Value_kUSD",
                "Qty_Before_t",
                "Qty_After_t",
                "Price_Before_USD_t",
                "Price_After_USD_t"
            ]
            if column in result.columns
        ]

        print(
            result[display_columns].to_string(index=False)
        )

    return result


# =====================================================
# 7. BUSINESS LOGIC CHECKS
# =====================================================

def check_business_logic(fact, log_rows):
    """
    Evaluate business rules independently from technical matches.

    No missing or zero value is replaced or inferred.
    """

    notes = []

    # Collect action, reason, and note text from both tables.
    fact_text = combine_text(
        fact.get("Clean_Action"),
        fact.get("Note")
    )

    log_text = ""

    if not log_rows.empty:

        log_text = " | ".join(
            combine_text(
                row.get("Action"),
                row.get("Reason"),
                row.get("Method")
            )
            for _, row in log_rows.iterrows()
        )

    combined_text = f"{fact_text} | {log_text}"

    # ---------------------------------------------
    # CHECK A: POSITIVE VALUE CLAIM CONSISTENCY
    # ---------------------------------------------

    positive_value_claim = contains_positive_value_claim(
        combined_text
    )

    fact_value = to_number(
        fact.get("Value_kUSD")
    )

    if positive_value_claim:

        if fact_value is None:

            positive_value_status = "REVIEW"

            notes.append(
                "A positive trade-value claim exists, "
                "but fact_trade.Value_kUSD is missing."
            )

        elif fact_value <= 0:

            positive_value_status = "REVIEW"

            notes.append(
                "Cleaning reason/note claims value > 0, "
                "but fact_trade.Value_kUSD is zero or negative."
            )

        else:

            positive_value_status = "PASS"

    else:

        positive_value_status = "NOT CHECKED"

    # ---------------------------------------------
    # CHECK B: QUANTITY RE-ESTIMATION LOGIC
    # ---------------------------------------------

    reestimation_claim = indicates_quantity_reestimation(
        combined_text
    )

    if reestimation_claim:

        final_quantity = to_number(
            fact.get("Quantity_t")
        )

        logged_after_quantities = (
            pd.to_numeric(
                log_rows["Qty_After_t"],
                errors="coerce"
            ).dropna().tolist()
            if "Qty_After_t" in log_rows.columns
            else []
        )

        if final_quantity is None:

            quantity_logic_status = "REVIEW"

            notes.append(
                "Quantity re-estimation is documented, "
                "but final fact_trade.Quantity_t is missing."
            )

        elif final_quantity <= 0:

            quantity_logic_status = "REVIEW"

            notes.append(
                "Quantity re-estimation is documented, "
                "but final fact_trade.Quantity_t is zero or negative."
            )

        elif logged_after_quantities and any(
            quantity <= 0
            for quantity in logged_after_quantities
        ):

            quantity_logic_status = "REVIEW"

            notes.append(
                "Quantity re-estimation is documented, "
                "but at least one logged Qty_After_t is zero or negative."
            )

        else:

            quantity_logic_status = "PASS"

    else:

        quantity_logic_status = "NOT CHECKED"

    # ---------------------------------------------
    # BUSINESS LOGIC FINAL STATUS
    # ---------------------------------------------

    business_statuses = [
        positive_value_status,
        quantity_logic_status
    ]

    if "REVIEW" in business_statuses:

        business_status = "REVIEW"

    elif "PASS" in business_statuses:

        business_status = "PASS"

    else:

        business_status = "NOT CHECKED"

    return {
        "Positive_Value_Claim_Detected": positive_value_claim,
        "Positive_Value_Claim_Consistency": positive_value_status,
        "Quantity_Reestimation_Detected": reestimation_claim,
        "Quantity_Reestimation_Logic": quantity_logic_status,
        "Business_Logic_Status": business_status,
        "Business_Logic_Notes": " | ".join(notes)
    }


# =====================================================
# 8. TECHNICAL AUDIT FOR EACH TARGET RECORD
# =====================================================

def audit_records(target, cleaning_records):

    audit_results = []

    print("\n" + "=" * 75)
    print("3. RECORD-LEVEL AUDIT")
    print("=" * 75)

    for trade_id in TARGET_TRADE_IDS:

        fact_rows = target[
            target["Trade_ID"] == trade_id
        ]

        log_rows = cleaning_records[
            cleaning_records["Trade_ID"] == trade_id
        ]

        # -----------------------------------------
        # FACT RECORD MISSING
        # -----------------------------------------

        if len(fact_rows) == 0:

            audit_results.append({
                "Trade_ID": trade_id,
                "Fact_Record_Found": False,
                "Log_Record_Found": len(log_rows) > 0,
                "Log_Record_Count": len(log_rows),
                "Quantity_Match": "NOT CHECKED",
                "Value_Match": "NOT CHECKED",
                "Price_Match": "NOT CHECKED",
                "Positive_Value_Claim_Detected": False,
                "Positive_Value_Claim_Consistency": "NOT CHECKED",
                "Quantity_Reestimation_Detected": False,
                "Quantity_Reestimation_Logic": "NOT CHECKED",
                "Business_Logic_Status": "REVIEW",
                "Business_Logic_Notes": "Fact record not found.",
                "Audit_Status": "REVIEW",
                "Audit_Notes": "Fact record not found."
            })

            continue

        # -----------------------------------------
        # DUPLICATE FACT RECORDS
        # -----------------------------------------

        if len(fact_rows) > 1:

            audit_results.append({
                "Trade_ID": trade_id,
                "Fact_Record_Found": True,
                "Log_Record_Found": len(log_rows) > 0,
                "Log_Record_Count": len(log_rows),
                "Quantity_Match": "NOT CHECKED",
                "Value_Match": "NOT CHECKED",
                "Price_Match": "NOT CHECKED",
                "Positive_Value_Claim_Detected": False,
                "Positive_Value_Claim_Consistency": "NOT CHECKED",
                "Quantity_Reestimation_Detected": False,
                "Quantity_Reestimation_Logic": "NOT CHECKED",
                "Business_Logic_Status": "REVIEW",
                "Business_Logic_Notes": "Multiple fact records found.",
                "Audit_Status": "REVIEW",
                "Audit_Notes": "Multiple fact records found."
            })

            continue

        fact = fact_rows.iloc[0]

        notes = []

        quantity_status = "NOT CHECKED"
        value_status = "NOT CHECKED"
        price_status = "NOT CHECKED"

        # -----------------------------------------
        # BUSINESS LOGIC CHECKS
        # -----------------------------------------

        business_result = check_business_logic(
            fact,
            log_rows
        )

        if business_result["Business_Logic_Notes"]:
            notes.append(
                business_result["Business_Logic_Notes"]
            )

        # -----------------------------------------
        # CLEANING LOG MISSING
        # -----------------------------------------

        if len(log_rows) == 0:

            notes.append(
                "No matching Cleaning_Log record."
            )

        else:

            # -------------------------------------
            # QUANTITY CHECK
            # -------------------------------------

            quantity_logs = (
                log_rows[
                    log_rows["Qty_After_t"].notna()
                ]
                if "Qty_After_t" in log_rows.columns
                else pd.DataFrame()
            )

            if len(quantity_logs) > 0:

                log_quantities = (
                    pd.to_numeric(
                        quantity_logs["Qty_After_t"],
                        errors="coerce"
                    )
                    .dropna()
                    .unique()
                )

                if len(log_quantities) == 1:

                    logged_quantity = float(
                        log_quantities[0]
                    )

                    final_quantity = to_number(
                        fact.get("Quantity_t")
                    )

                    if final_quantity is None:

                        quantity_status = "REVIEW"

                        notes.append(
                            "Final fact_trade quantity is missing."
                        )

                    else:

                        quantity_match = is_close(
                            logged_quantity,
                            final_quantity
                        )

                        quantity_status = (
                            "PASS" if quantity_match
                            else "REVIEW"
                        )

                        if not quantity_match:
                            notes.append(
                                "Logged final quantity differs "
                                "from fact_trade."
                            )

                else:

                    quantity_status = "REVIEW"

                    notes.append(
                        "Conflicting after-quantity values "
                        "found in Cleaning_Log."
                    )

            else:

                notes.append(
                    "No after-quantity available in log."
                )

            # -------------------------------------
            # VALUE CHECK
            # -------------------------------------

            value_logs = (
                log_rows[
                    log_rows["Value_kUSD"].notna()
                ]
                if "Value_kUSD" in log_rows.columns
                else pd.DataFrame()
            )

            if len(value_logs) > 0:

                logged_values = (
                    pd.to_numeric(
                        value_logs["Value_kUSD"],
                        errors="coerce"
                    )
                    .dropna()
                    .unique()
                )

                if len(logged_values) == 1:

                    logged_value = float(
                        logged_values[0]
                    )

                    fact_value = to_number(
                        fact.get("Value_kUSD")
                    )

                    if fact_value is None:

                        value_status = "REVIEW"

                        notes.append(
                            "Fact trade value is missing."
                        )

                    else:

                        value_match = is_close(
                            logged_value,
                            fact_value
                        )

                        value_status = (
                            "PASS" if value_match
                            else "REVIEW"
                        )

                        if not value_match:
                            notes.append(
                                "Logged trade value differs "
                                "from fact_trade."
                            )

                else:

                    value_status = "REVIEW"

                    notes.append(
                        "Conflicting trade values found."
                    )

            else:

                notes.append(
                    "No logged trade value available."
                )

            # -------------------------------------
            # PRICE CHECK
            # -------------------------------------

            price_logs = (
                log_rows[
                    log_rows["Price_After_USD_t"].notna()
                ]
                if "Price_After_USD_t" in log_rows.columns
                else pd.DataFrame()
            )

            if len(price_logs) > 0:

                logged_prices = (
                    pd.to_numeric(
                        price_logs["Price_After_USD_t"],
                        errors="coerce"
                    )
                    .dropna()
                    .unique()
                )

                if len(logged_prices) == 1:

                    logged_price = float(
                        logged_prices[0]
                    )

                    final_quantity = to_number(
                        fact.get("Quantity_t")
                    )

                    fact_value = to_number(
                        fact.get("Value_kUSD")
                    )

                    if (
                        final_quantity is not None
                        and final_quantity > 0
                        and fact_value is not None
                    ):

                        calculated_price = (
                            fact_value * 1000
                            / final_quantity
                        )

                        price_match = abs(
                            logged_price - calculated_price
                        ) <= max(
                            0.01,
                            abs(calculated_price) * 0.001
                        )

                        price_status = (
                            "PASS" if price_match
                            else "REVIEW"
                        )

                        if not price_match:
                            notes.append(
                                "Logged after-price differs "
                                "from calculated unit price."
                            )

                    else:

                        price_status = "NOT CHECKED"

                        notes.append(
                            "Cannot validate unit price because "
                            "final quantity or trade value is "
                            "missing or final quantity is zero."
                        )

                else:

                    price_status = "REVIEW"

                    notes.append(
                        "Conflicting after-price values found."
                    )

            else:

                notes.append(
                    "No after-price available in log."
                )

        # -----------------------------------------
        # FINAL AUDIT STATUS
        # -----------------------------------------

        technical_statuses = [
            quantity_status,
            value_status,
            price_status
        ]

        technical_review = (
            "REVIEW" in technical_statuses
        )

        business_review = (
            business_result["Business_Logic_Status"]
            == "REVIEW"
        )

        if (
            len(log_rows) == 0
            or technical_review
            or business_review
        ):

            final_status = "REVIEW"

        elif (
            "PASS" in technical_statuses
            or business_result["Business_Logic_Status"] == "PASS"
        ):

            final_status = "PASS"

        else:

            final_status = "REVIEW"

        if not notes:
            notes.append(
                "Available audit checks passed."
            )

        result = {
            "Trade_ID": trade_id,
            "Fact_Record_Found": True,
            "Log_Record_Found": len(log_rows) > 0,
            "Log_Record_Count": len(log_rows),
            "Quantity_Match": quantity_status,
            "Value_Match": value_status,
            "Price_Match": price_status,
            **business_result,
            "Audit_Status": final_status,
            "Audit_Notes": " | ".join(notes)
        }

        audit_results.append(result)

        print(
            f"\nTrade_ID: {trade_id}"
            f"\nQuantity Match: {quantity_status}"
            f"\nValue Match: {value_status}"
            f"\nPrice Match: {price_status}"
            f"\nQuantity Re-estimation Logic: "
            f"{business_result['Quantity_Reestimation_Logic']}"
            f"\nPositive Value Claim Consistency: "
            f"{business_result['Positive_Value_Claim_Consistency']}"
            f"\nBusiness Logic: "
            f"{business_result['Business_Logic_Status']}"
            f"\nFinal Status: {final_status}"
        )

    return pd.DataFrame(audit_results)


# =====================================================
# 9. BUILD DETAILED AUDIT REPORT
# =====================================================

def build_detail_report(
    target,
    cleaning_records,
    summary
):

    fact_columns = [
        "Trade_ID",
        "Year_Key",
        "Exporter_Name",
        "Importer_Name",
        "Value_kUSD",
        "Quantity_t",
        "Quantity_t_Raw",
        "Clean_Action",
        "Clean_Method",
        "Clean_Confidence",
        "Note"
    ]

    log_columns = [
        "Trade_ID",
        "Scope",
        "Action",
        "Reason",
        "Method",
        "Confidence",
        "Value_kUSD",
        "Qty_Before_t",
        "Qty_After_t",
        "Price_Before_USD_t",
        "Price_After_USD_t"
    ]

    fact_part = target[
        [
            column for column in fact_columns
            if column in target.columns
        ]
    ].copy()

    log_part = cleaning_records[
        [
            column for column in log_columns
            if column in cleaning_records.columns
        ]
    ].copy()

    fact_part["Record_Type"] = "FACT_TRADE"
    log_part["Record_Type"] = "CLEANING_LOG"

    common_columns = list(
        dict.fromkeys(
            list(fact_part.columns)
            + list(log_part.columns)
        )
    )

    detail = pd.concat(
        [
            fact_part.reindex(columns=common_columns),
            log_part.reindex(columns=common_columns)
        ],
        ignore_index=True
    )

    # Add audit results to every corresponding detail row.
    audit_columns = [
        column
        for column in summary.columns
        if column != "Trade_ID"
    ]

    detail = detail.merge(
        summary[
            ["Trade_ID"] + audit_columns
        ],
        on="Trade_ID",
        how="left",
        validate="many_to_one"
    )

    output_path = (
        OUTPUT_DIR
        / "cleaning_log_audit_detail.csv"
    )

    detail.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDetailed audit report saved:")
    print(output_path)

    return detail


# =====================================================
# 10. SAVE SUMMARY
# =====================================================

def save_summary(summary):

    output_path = (
        OUTPUT_DIR
        / "cleaning_log_audit_summary.csv"
    )

    summary.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 75)
    print("4. AUDIT SUMMARY")
    print("=" * 75)

    print(
        summary.to_string(index=False)
    )

    print(f"\nSummary saved: {output_path}")


# =====================================================
# 11. MAIN
# =====================================================

def main():

    fact_trade, cleaning_log, dim_country = load_data()

    fact_trade, cleaning_log = normalize_trade_ids(
        fact_trade,
        cleaning_log
    )

    target = get_target_records(
        fact_trade,
        dim_country
    )

    cleaning_records = get_cleaning_records(
        cleaning_log
    )

    summary = audit_records(
        target,
        cleaning_records
    )

    build_detail_report(
        target,
        cleaning_records,
        summary
    )

    save_summary(summary)

    print("\n" + "=" * 75)
    print("CLEANING LOG AUDIT COMPLETED")
    print("=" * 75)

    print("\nOriginal workbook was not modified.")


if __name__ == "__main__":
    main()
