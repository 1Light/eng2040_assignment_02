import numpy as np
import pandas as pd


# 1. Define the required raw snapshot columns and monitoring output fields.
REQUIRED_RAW_SNAPSHOT_COLUMNS = [
    "listing_id",
    "host_id",
    "snapshot_date",
    "night",
    "available",
    "rate",
    "currency",
    "min_stay"
]

SNAPSHOT_KEY_COLUMNS = [
    "listing_id",
    "snapshot_date",
    "night"
]

EXPECTED_MODEL_FEATURE_COUNT = 67

DATA_QUALITY_COLUMNS = [
    "snapshot_date",
    "raw_snapshot_record_count",
    "cleaned_snapshot_record_count",
    "removed_snapshot_record_count",
    "removed_snapshot_record_percentage",
    "missing_or_invalid_price_count_in_raw_snapshot_records",
    "unknown_availability_count_in_raw_snapshot_records",
    "unmatched_listing_count_in_cleaned_snapshot_records",
    "eligible_snapshot_record_count"
]

VALIDATION_RESULT_COLUMNS = [
    "snapshot_date",
    "validation_status",
    "failed_validation_stage",
    "failed_validation_check",
    "validation_message"
]


# ============================================================
# Level 1 — Before Cleaning: Raw Snapshot Data Validation
# ============================================================


# 2. Validate the raw snapshot records before cleaning.
def validate_raw_snapshots(snapshots, snapshot_date):

    # Expected condition: At least one raw snapshot record exists
    # for the simulated processing date.
    if snapshots.empty:
        return create_validation_result(
            snapshot_date,
            status="skipped"
        )

    # Expected condition: All required raw snapshot columns are present.
    missing_columns = [
        column
        for column in REQUIRED_RAW_SNAPSHOT_COLUMNS
        if column not in snapshots.columns
    ]

    if missing_columns:
        return create_validation_result(
            snapshot_date,
            status="failed",
            stage="raw_snapshot_data",
            check="missing_required_columns",
            reason=f"Missing required columns: {', '.join(missing_columns)}."
        )

    # Expected condition: Required columns have the expected data
    # types or can be converted appropriately.
    invalid_columns = []

    # Snapshot and rental night dates must be convertible to datetime.
    for column in ["snapshot_date", "night"]:
        converted_dates = pd.to_datetime(
            snapshots[column],
            errors="coerce"
        )

        if converted_dates.isna().any():
            invalid_columns.append(column)

    # Listing IDs, host IDs and currencies must contain string values
    # wherever a value is present.
    for column in ["listing_id", "host_id", "currency"]:
        non_missing_values = snapshots[column].dropna()

        if not non_missing_values.map(
            lambda value: isinstance(value, str)
        ).all():
            invalid_columns.append(column)

    # Minimum stay values must be numeric or convertible to numeric
    # wherever a value is present.
    converted_min_stay = pd.to_numeric(
        snapshots["min_stay"],
        errors="coerce"
    )

    if (
        snapshots["min_stay"].notna()
        & converted_min_stay.isna()
    ).any():
        invalid_columns.append("min_stay")

    # Missing or invalid prices and unknown availability values are
    # allowed in raw data and are recorded as data quality statistics.
    # These columns must nevertheless contain individual scalar values.
    for column in ["rate", "available"]:
        if not snapshots[column].map(pd.api.types.is_scalar).all():
            invalid_columns.append(column)

    if invalid_columns:
        return create_validation_result(
            snapshot_date,
            status="failed",
            stage="raw_snapshot_data",
            check="invalid_or_incompatible_column_data_types",
            reason=(
                "Invalid or incompatible data types in columns: "
                f"{', '.join(invalid_columns)}."
            )
        )

    # Expected condition: Every extracted snapshot record belongs
    # to the simulated processing date.
    extracted_dates = pd.to_datetime(snapshots["snapshot_date"])

    if not extracted_dates.eq(pd.Timestamp(snapshot_date)).all():
        return create_validation_result(
            snapshot_date,
            status="failed",
            stage="raw_snapshot_data",
            check="snapshot_date_does_not_match_simulated_processing_date",
            reason=(
                "One or more extracted snapshot records do not belong "
                "to the simulated processing date."
            )
        )

    return None


# ============================================================
# Level 2 — After Cleaning: Cleaned Snapshot Data Validation
# ============================================================


# 3. Validate the cleaned snapshot records and the records
# selected for prediction.
def validate_cleaned_snapshots(
    cleaned_snapshots,
    eligible_snapshots,
    cleaned_listings,
    snapshot_date
):

    # Expected condition: No duplicate combinations of listing_id,
    # snapshot_date and night remain after cleaning.
    if cleaned_snapshots.duplicated(
        subset=SNAPSHOT_KEY_COLUMNS
    ).any():
        return create_validation_result(
            snapshot_date,
            status="failed",
            stage="cleaned_snapshot_data",
            check="duplicate_snapshot_records_detected",
            reason="Duplicate snapshot records remain after cleaning."
        )

    # Expected condition: All retained EUR prices are finite,
    # non-missing and greater than zero.
    rates_eur = pd.to_numeric(
        cleaned_snapshots["rate_eur"],
        errors="coerce"
    )

    valid_prices = (
        rates_eur.notna()
        & np.isfinite(rates_eur)
        & rates_eur.gt(0)
    )

    if not valid_prices.all():
        return create_validation_result(
            snapshot_date,
            status="failed",
            stage="cleaned_snapshot_data",
            check="missing_or_invalid_eur_prices_after_cleaning",
            reason=(
                "One or more retained EUR prices are missing, "
                "infinite, zero or negative."
            )
        )

    # Expected condition: Every snapshot record selected for
    # prediction has available=True.
    if not eligible_snapshots["available"].isin([True]).all():
        return create_validation_result(
            snapshot_date,
            status="failed",
            stage="cleaned_snapshot_data",
            check="selected_rental_night_is_unavailable",
            reason=(
                "One or more selected rental nights are unavailable "
                "or have unknown availability."
            )
        )

    # Expected condition: Every selected rental night is between
    # 1 and 60 days after its snapshot date, inclusive.
    days_from_snapshot_to_rental_night = (
        eligible_snapshots["night"]
        - eligible_snapshots["snapshot_date"]
    ).dt.days

    if not days_from_snapshot_to_rental_night.between(1, 60).all():
        return create_validation_result(
            snapshot_date,
            status="failed",
            stage="cleaned_snapshot_data",
            check="rental_nights_are_outside_1_to_60_days_after_snapshot_date",
            reason=(
                "One or more selected rental nights are outside "
                "the permitted range of 1 to 60 days after the snapshot date."
            )
        )

    # Expected condition: Every listing ID selected for prediction
    # exists in the cleaned listing dataset.
    if not eligible_snapshots["listing_id"].isin(
        cleaned_listings["listing_id"]
    ).all():
        return create_validation_result(
            snapshot_date,
            status="failed",
            stage="cleaned_snapshot_data",
            check="listing_ids_not_found_in_cleaned_listing_dataset",
            reason=(
                "One or more selected listing IDs do not exist "
                "in the cleaned listing dataset."
            )
        )

    return None


# ============================================================
# Level 3 — Before Prediction: Model Input Validation
# ============================================================


# 4. Validate the preprocessed model input features before prediction.
def validate_model_inputs(
    model_inputs,
    original_record_count,
    preprocessing_config,
    snapshot_date
):

    # Expected condition: Exactly 67 model input features exist.
    if model_inputs.shape[1] != EXPECTED_MODEL_FEATURE_COUNT:
        return create_validation_result(
            snapshot_date,
            status="failed",
            stage="model_input",
            check="model_input_feature_count_is_not_67",
            reason=(
                f"Expected 67 model input features, "
                f"but found {model_inputs.shape[1]}."
            )
        )

    # Expected condition: Model input feature names and order
    # exactly match the saved preprocessing configuration.
    if model_inputs.columns.tolist() != preprocessing_config["model_features"]:
        return create_validation_result(
            snapshot_date,
            status="failed",
            stage="model_input",
            check="model_input_feature_names_or_order_do_not_match_saved_configuration",
            reason=(
                "Model input feature names or order do not match "
                "the saved preprocessing configuration."
            )
        )

    # Expected condition: All 67 model input features are float32.
    if not model_inputs.dtypes.eq(np.dtype("float32")).all():
        return create_validation_result(
            snapshot_date,
            status="failed",
            stage="model_input",
            check="model_input_features_are_not_float32",
            reason="One or more model input features are not float32."
        )

    # Expected condition: No missing model input values exist.
    if model_inputs.isna().any().any():
        return create_validation_result(
            snapshot_date,
            status="failed",
            stage="model_input",
            check="missing_values_detected_in_model_input_features",
            reason="Missing values were detected in the model input features."
        )

    # Expected condition: No positive or negative infinite model
    # input values exist.
    if np.isinf(model_inputs.to_numpy()).any():
        return create_validation_result(
            snapshot_date,
            status="failed",
            stage="model_input",
            check="infinite_values_detected_in_model_input_features",
            reason="Infinite values were detected in the model input features."
        )

    # Expected condition: The number of records after fitted
    # preprocessing equals the number of records before preprocessing.
    if len(model_inputs) != original_record_count:
        return create_validation_result(
            snapshot_date,
            status="failed",
            stage="model_input",
            check="record_count_changed_during_fitted_preprocessing",
            reason=(
                f"Record count changed from {original_record_count:,} "
                f"to {len(model_inputs):,} during fitted preprocessing."
            )
        )

    return None


# ============================================================
# Daily Data Quality Statistics
# ============================================================


# 5. Calculate the approved daily data quality statistics.
def calculate_daily_data_quality(
    snapshot_date,
    raw_snapshots,
    cleaned_snapshots=None,
    cleaned_listings=None,
    eligible_snapshots=None
):

    # snapshot_date:
    # The simulated snapshot processing date.
    snapshot_date = pd.Timestamp(snapshot_date).strftime("%Y-%m-%d")

    # raw_snapshot_record_count:
    # Number of raw snapshot records extracted before cleaning.
    raw_count = len(raw_snapshots)

    # cleaned_snapshot_record_count:
    # Number of snapshot records remaining after cleaning.
    cleaned_count = (
        len(cleaned_snapshots)
        if cleaned_snapshots is not None
        else None
    )

    # removed_snapshot_record_count:
    # Number of raw snapshot records removed during cleaning.
    removed_count = (
        raw_count - cleaned_count
        if cleaned_count is not None
        else None
    )

    # removed_snapshot_record_percentage:
    # Percentage of raw snapshot records removed during cleaning.
    removed_percentage = (
        removed_count / raw_count * 100
        if removed_count is not None and raw_count > 0
        else None
    )

    # missing_or_invalid_price_count_in_raw_snapshot_records:
    # Number of raw snapshot records containing missing,
    # non-numerical, infinite, zero or negative prices.
    invalid_price_count = None

    if "rate" in raw_snapshots.columns:
        raw_prices = pd.to_numeric(
            raw_snapshots["rate"],
            errors="coerce"
        )

        invalid_prices = (
            raw_prices.isna()
            | ~np.isfinite(raw_prices)
            | raw_prices.le(0)
        )

        invalid_price_count = int(invalid_prices.sum())

    # unknown_availability_count_in_raw_snapshot_records:
    # Number of raw snapshot records whose availability is
    # not determined as either True or False.
    unknown_availability_count = None

    if "available" in raw_snapshots.columns:
        unknown_availability_count = int(
            (~raw_snapshots["available"].isin([True, False])).sum()
        )

    # unmatched_listing_count_in_cleaned_snapshot_records:
    # Number of cleaned snapshot records whose listing IDs do not
    # exist in the cleaned listing dataset.
    unmatched_listing_count = None

    if cleaned_snapshots is not None and cleaned_listings is not None:
        unmatched_listing_count = int(
            (
                ~cleaned_snapshots["listing_id"].isin(
                    cleaned_listings["listing_id"]
                )
            ).sum()
        )

    # eligible_snapshot_record_count:
    # Number of cleaned snapshot records satisfying all four
    # prediction eligibility conditions:
    # - Available rental night.
    # - Finite and positive EUR price.
    # - Rental night between 1 and 60 days after the snapshot date.
    # - Listing ID exists in the cleaned listing dataset.
    eligible_count = (
        len(eligible_snapshots)
        if eligible_snapshots is not None
        else None
    )

    return {
        "snapshot_date": snapshot_date,
        "raw_snapshot_record_count": raw_count,
        "cleaned_snapshot_record_count": cleaned_count,
        "removed_snapshot_record_count": removed_count,
        "removed_snapshot_record_percentage": removed_percentage,
        "missing_or_invalid_price_count_in_raw_snapshot_records": (
            invalid_price_count
        ),
        "unknown_availability_count_in_raw_snapshot_records": (
            unknown_availability_count
        ),
        "unmatched_listing_count_in_cleaned_snapshot_records": (
            unmatched_listing_count
        ),
        "eligible_snapshot_record_count": eligible_count
    }


# ============================================================
# Validation Results and Messages
# ============================================================


# 6. Construct a validation result using the approved statuses,
# failure stages, failure identifiers and descriptive messages.
def create_validation_result(
    snapshot_date,
    status,
    stage=None,
    check=None,
    reason=None
):

    snapshot_date = pd.Timestamp(snapshot_date).strftime("%Y-%m-%d")

    if status == "skipped":
        message = (
            "No raw snapshot records found for the simulated date. "
            "Skipping prediction."
        )

    elif status == "failed":

        stage_names = {
            "raw_snapshot_data": "Raw snapshot data",
            "cleaned_snapshot_data": "Cleaned snapshot data",
            "model_input": "Model input"
        }

        message = (
            f"{stage_names[stage]} validation failed. "
            f"Reason: {reason} Skipping prediction."
        )

    elif status == "passed":
        message = (
            "All data validation checks passed. "
            "Proceeding with prediction."
        )

    else:
        raise ValueError(f"Unknown validation status: {status}")

    return {
        "snapshot_date": snapshot_date,
        "validation_status": status,
        "failed_validation_stage": stage,
        "failed_validation_check": check,
        "validation_message": message
    }