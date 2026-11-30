import pandas as pd

from scripts.clean_snapshots import clean_snapshots
from scripts.build_features import construct_calendar_features
from scripts.preprocess_data import apply_preprocessing
from inference.predict_booking_probability import MODEL_FEATURES

from monitoring.validate_monitoring_data import (
    validate_raw_snapshots,
    validate_cleaned_snapshots,
    validate_model_inputs,
    calculate_daily_data_quality,
    create_validation_result
)


# 1. Define the columns retained in each daily prediction file.
PREDICTION_COLUMNS = [
    "snapshot_date",
    "listing_id",
    "night",
    "rate_eur",
    "booking_probability",
    "model_version"
]


def generate_daily_predictions(
    raw_snapshots,
    snapshot_date,
    cleaned_listings,
    exchange_rates,
    predictor,
    predictions_dir
):

    snapshot_date = pd.Timestamp(snapshot_date).normalize()

    # 2. Extract only the raw snapshot records belonging to the
    # simulated processing date.
    daily_raw_snapshots = raw_snapshots[
        pd.to_datetime(
            raw_snapshots["snapshot_date"],
            errors="coerce"
        ).dt.normalize().eq(snapshot_date)
    ].copy()

    cleaned_snapshots = None
    eligible_snapshots = None

    # ============================================================
    # Level 1 — Before Cleaning: Raw Snapshot Data Validation
    # ============================================================

    # 3. Validate the extracted raw snapshot records.
    validation_result = validate_raw_snapshots(
        daily_raw_snapshots,
        snapshot_date
    )

    # Stop daily prediction if raw data validation fails or
    # no raw snapshot records exist for the simulated date.
    if validation_result is not None:
        data_quality = calculate_daily_data_quality(
            snapshot_date,
            daily_raw_snapshots
        )

        return data_quality, validation_result

    # ============================================================
    # Daily Snapshot Cleaning and Eligibility Filtering
    # ============================================================

    # 4. Clean only the extracted daily snapshot records using
    # the existing snapshot cleaning function.
    cleaned_snapshots, _ = clean_snapshots(
        daily_raw_snapshots,
        exchange_rates
    )

    # 5. Select snapshot records satisfying all four approved
    # prediction eligibility conditions.

    # Condition 1: The rental night is available.
    available_nights = cleaned_snapshots["available"].isin([True])

    # Condition 2: The EUR rental price is finite and greater than zero.
    valid_prices = (
        cleaned_snapshots["rate_eur"].notna()
        & cleaned_snapshots["rate_eur"].gt(0)
        & cleaned_snapshots["rate_eur"].lt(float("inf"))
    )

    # Condition 3: The rental night is between 1 and 60 days
    # after the snapshot date, inclusive.
    days_from_snapshot_to_rental_night = (
        cleaned_snapshots["night"]
        - cleaned_snapshots["snapshot_date"]
    ).dt.days

    valid_rental_nights = (
        days_from_snapshot_to_rental_night.between(1, 60)
    )

    # Condition 4: The listing ID exists in the cleaned listing dataset.
    matching_listings = cleaned_snapshots["listing_id"].isin(
        cleaned_listings["listing_id"]
    )

    eligible_snapshots = cleaned_snapshots[
        available_nights
        & valid_prices
        & valid_rental_nights
        & matching_listings
    ].copy()

    # ============================================================
    # Level 2 — After Cleaning: Cleaned Snapshot Data Validation
    # ============================================================

    # 6. Validate the cleaned snapshot records and the records
    # selected for prediction.
    validation_result = validate_cleaned_snapshots(
        cleaned_snapshots,
        eligible_snapshots,
        cleaned_listings,
        snapshot_date
    )

    # Stop daily prediction if cleaned data validation fails.
    if validation_result is not None:
        data_quality = calculate_daily_data_quality(
            snapshot_date,
            daily_raw_snapshots,
            cleaned_snapshots,
            cleaned_listings,
            eligible_snapshots
        )

        return data_quality, validation_result

    # ============================================================
    # Feature Construction and Fitted Preprocessing
    # ============================================================

    # 7. Join eligible snapshot records with the 14 listing features.
    features = eligible_snapshots.merge(
        cleaned_listings.drop(columns=["host_id"]),
        on="listing_id",
        how="left",
        validate="many_to_one"
    )

    # Construct the five calendar and temporal features using
    # the existing feature construction function.
    features = construct_calendar_features(features)

    # Retain the 20 original model features.
    original_features = features[MODEL_FEATURES].copy()

    original_record_count = len(original_features)

    # 8. Apply the saved fitted preprocessing configuration.
    # No preprocessing parameters are fitted or updated.
    model_inputs = apply_preprocessing(
        original_features,
        predictor.preprocessing_config
    )

    # ============================================================
    # Level 3 — Before Prediction: Model Input Validation
    # ============================================================

    # 9. Validate the 67 preprocessed model input features.
    validation_result = validate_model_inputs(
        model_inputs,
        original_record_count,
        predictor.preprocessing_config,
        snapshot_date
    )

    # Stop daily prediction if model input validation fails.
    if validation_result is not None:
        data_quality = calculate_daily_data_quality(
            snapshot_date,
            daily_raw_snapshots,
            cleaned_snapshots,
            cleaned_listings,
            eligible_snapshots
        )

        return data_quality, validation_result

    # ============================================================
    # Daily Booking Probability Prediction
    # ============================================================

    # Record that all three levels of data validation passed.
    validation_result = create_validation_result(
        snapshot_date,
        status="passed"
    )

    # 10. Generate booking probabilities using the deployed model.
    booking_probabilities = predictor.predict_preprocessed(
        model_inputs
    )

    # Associate each predicted probability with its original
    # snapshot record and the deployed model version.
    predictions = features[
        [
            "snapshot_date",
            "listing_id",
            "night",
            "rate_eur"
        ]
    ].copy()

    predictions["booking_probability"] = booking_probabilities
    predictions["model_version"] = predictor.model_version

    predictions = predictions[PREDICTION_COLUMNS]

    # ============================================================
    # Save Daily Predictions
    # ============================================================

    # 11. Save the daily predictions using the simulated
    # snapshot date as the file name.
    predictions_dir.mkdir(parents=True, exist_ok=True)

    prediction_path = (
        predictions_dir
        / f"{snapshot_date:%Y-%m-%d}.parquet"
    )

    predictions.to_parquet(
        prediction_path,
        index=False
    )

    # ============================================================
    # Daily Data Quality Statistics and Validation Results
    # ============================================================

    # 12. Calculate the nine approved daily data quality fields.
    data_quality = calculate_daily_data_quality(
        snapshot_date,
        daily_raw_snapshots,
        cleaned_snapshots,
        cleaned_listings,
        eligible_snapshots
    )

    # Return both records to the monitoring pipeline for reporting
    # and saving in the corresponding CSV files.
    return data_quality, validation_result