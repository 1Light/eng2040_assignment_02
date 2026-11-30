import sys
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd


# Define the project root and support direct test script execution.
ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from scripts.clean_listings import clean_listings
from scripts.clean_snapshots import clean_snapshots, load_exchange_rates
from scripts.training_utils import calculate_file_hash

from inference.predict_booking_probability import BookingPredictor

from monitoring.validate_monitoring_data import (
    validate_raw_snapshots,
    validate_cleaned_snapshots,
    validate_model_inputs,
    DATA_QUALITY_COLUMNS,
    VALIDATION_RESULT_COLUMNS
)

from monitoring.generate_daily_predictions import (
    generate_daily_predictions,
    PREDICTION_COLUMNS
)

from monitoring.evaluate_daily_predictions import (
    evaluate_daily_predictions,
    EVALUATED_PREDICTION_COLUMNS,
    TARGET_COLUMN
)

from monitoring.monitor_model_performance import (
    calculate_metrics,
    calculate_daily_metrics,
    calculate_rolling_metrics,
    calculate_percentage_change,
    monitor_model_performance,
    DAILY_METRICS_COLUMNS,
    ROLLING_METRICS_COLUMNS,
    PERFORMANCE_MONITORING_COLUMNS
)

from scripts import run_monitoring_pipeline


# ============================================================
# Test 1 — Data Validation and Prediction Eligibility
# ============================================================


# Expected outcome:
# Only valid snapshot records belonging to the simulated processing
# date and satisfying all four prediction eligibility conditions
# receive booking predictions. Invalid data is detected and handled
# according to the approved validation rules.
def test_data_validation_and_prediction_eligibility():

    snapshot_date = pd.Timestamp("2026-10-24")

    # Load and prepare the required listing data, exchange rates
    # and fixed deployed model.
    cleaned_listings = clean_listings(
        pd.read_parquet(ROOT / "data/raw/listings.parquet")
    )

    exchange_rates = load_exchange_rates()

    predictor = BookingPredictor(
        listings=cleaned_listings
    )

    listing_id = cleaned_listings.iloc[0]["listing_id"]
    host_id = cleaned_listings.iloc[0]["host_id"]

    # Construct controlled raw snapshot records.
    base_record = {
        "listing_id": listing_id,
        "host_id": host_id,
        "snapshot_date": snapshot_date,
        "night": snapshot_date + pd.Timedelta(days=1),
        "available": True,
        "rate": 100.0,
        "currency": "EUR",
        "min_stay": 1
    }

    raw_snapshots = pd.DataFrame([
        # Valid rental night exactly one day after the snapshot.
        base_record.copy(),

        # Valid rental night exactly 60 days after the snapshot.
        {
            **base_record,
            "night": snapshot_date + pd.Timedelta(days=60)
        },

        # Unavailable rental night.
        {
            **base_record,
            "night": snapshot_date + pd.Timedelta(days=2),
            "available": False
        },

        # Unknown availability.
        {
            **base_record,
            "night": snapshot_date + pd.Timedelta(days=3),
            "available": None
        },

        # Invalid rental price.
        {
            **base_record,
            "night": snapshot_date + pd.Timedelta(days=4),
            "rate": -10.0
        },

        # Same-day rental night.
        {
            **base_record,
            "night": snapshot_date
        },

        # Rental night outside the permitted 60-day range.
        {
            **base_record,
            "night": snapshot_date + pd.Timedelta(days=61)
        },

        # Listing ID not present in the cleaned listing dataset.
        {
            **base_record,
            "listing_id": "UNKNOWN_TEST_LISTING",
            "night": snapshot_date + pd.Timedelta(days=5)
        },

        # Duplicate snapshot record.
        base_record.copy(),

        # Valid record belonging to a different snapshot date.
        {
            **base_record,
            "snapshot_date": snapshot_date + pd.Timedelta(days=1),
            "night": snapshot_date + pd.Timedelta(days=10)
        }
    ])

    daily_raw_snapshots = raw_snapshots[
        raw_snapshots["snapshot_date"].eq(snapshot_date)
    ].copy()

    # ========================================================
    # Level 1 — Raw Snapshot Data Validation
    # ========================================================

    # Verify that valid raw snapshot data passes validation.
    assert validate_raw_snapshots(
        daily_raw_snapshots,
        snapshot_date
    ) is None

    # Verify handling of a date with no raw snapshot records.
    result = validate_raw_snapshots(
        daily_raw_snapshots.iloc[0:0],
        snapshot_date
    )

    assert result["validation_status"] == "skipped"

    assert result["failed_validation_stage"] is None
    assert result["failed_validation_check"] is None

    assert result["validation_message"] == (
        "No raw snapshot records found for the simulated date. "
        "Skipping prediction."
    )

    # Verify detection of missing required columns.
    result = validate_raw_snapshots(
        daily_raw_snapshots.drop(columns=["rate"]),
        snapshot_date
    )

    assert result["validation_status"] == "failed"
    assert result["failed_validation_stage"] == "raw_snapshot_data"
    assert result["failed_validation_check"] == "missing_required_columns"

    # Verify detection of incompatible column data types.
    invalid_raw_snapshots = daily_raw_snapshots.assign(
        min_stay="invalid"
    )

    result = validate_raw_snapshots(
        invalid_raw_snapshots,
        snapshot_date
    )

    assert result["validation_status"] == "failed"
    assert result["failed_validation_stage"] == "raw_snapshot_data"

    assert result["failed_validation_check"] == (
        "invalid_or_incompatible_column_data_types"
    )

    # Verify detection of records belonging to another snapshot date.
    result = validate_raw_snapshots(
        raw_snapshots,
        snapshot_date
    )

    assert result["validation_status"] == "failed"
    assert result["failed_validation_stage"] == "raw_snapshot_data"

    assert result["failed_validation_check"] == (
        "snapshot_date_does_not_match_simulated_processing_date"
    )

    # ========================================================
    # Level 2 — Cleaned Snapshot Data Validation
    # ========================================================

    # Clean the controlled daily snapshot records.
    cleaned_snapshots, _ = clean_snapshots(
        daily_raw_snapshots,
        exchange_rates
    )

    # The only eligible rental nights are exactly one day
    # and exactly 60 days after the simulated snapshot date.
    expected_nights = [
        snapshot_date + pd.Timedelta(days=1),
        snapshot_date + pd.Timedelta(days=60)
    ]

    eligible_snapshots = cleaned_snapshots[
        cleaned_snapshots["listing_id"].eq(listing_id)
        & cleaned_snapshots["night"].isin(expected_nights)
    ].copy()

    assert len(eligible_snapshots) == 2

    # Verify that correctly cleaned and selected records pass validation.
    assert validate_cleaned_snapshots(
        cleaned_snapshots,
        eligible_snapshots,
        cleaned_listings,
        snapshot_date
    ) is None

    # Verify detection of duplicate cleaned snapshot records.
    duplicate_snapshots = pd.concat(
        [
            cleaned_snapshots,
            cleaned_snapshots.iloc[[0]]
        ],
        ignore_index=True
    )

    result = validate_cleaned_snapshots(
        duplicate_snapshots,
        eligible_snapshots,
        cleaned_listings,
        snapshot_date
    )

    assert result["validation_status"] == "failed"
    assert result["failed_validation_stage"] == "cleaned_snapshot_data"

    assert result["failed_validation_check"] == (
        "duplicate_snapshot_records_detected"
    )

    # Verify detection of missing, zero, negative and infinite EUR prices.
    for invalid_price in [
        np.nan,
        0.0,
        -1.0,
        np.inf,
        -np.inf
    ]:

        invalid_snapshots = cleaned_snapshots.copy()

        invalid_snapshots["rate_eur"] = invalid_price

        result = validate_cleaned_snapshots(
            invalid_snapshots,
            eligible_snapshots,
            cleaned_listings,
            snapshot_date
        )

        assert result["validation_status"] == "failed"
        assert result["failed_validation_stage"] == "cleaned_snapshot_data"

        assert result["failed_validation_check"] == (
            "missing_or_invalid_eur_prices_after_cleaning"
        )

    # Verify detection of unavailable or unknown selected rental nights.
    for invalid_availability in [False, None]:

        invalid_eligible_snapshots = eligible_snapshots.assign(
            available=invalid_availability
        )

        result = validate_cleaned_snapshots(
            cleaned_snapshots,
            invalid_eligible_snapshots,
            cleaned_listings,
            snapshot_date
        )

        assert result["validation_status"] == "failed"
        assert result["failed_validation_stage"] == "cleaned_snapshot_data"

        assert result["failed_validation_check"] == (
            "selected_rental_night_is_unavailable"
        )

    # Verify detection of selected rental nights outside the
    # approved range of one to 60 days.
    for invalid_days in [0, 61]:

        invalid_eligible_snapshots = eligible_snapshots.assign(
            night=snapshot_date + pd.Timedelta(days=invalid_days)
        )

        result = validate_cleaned_snapshots(
            cleaned_snapshots,
            invalid_eligible_snapshots,
            cleaned_listings,
            snapshot_date
        )

        assert result["validation_status"] == "failed"
        assert result["failed_validation_stage"] == "cleaned_snapshot_data"

        assert result["failed_validation_check"] == (
            "rental_nights_are_outside_1_to_60_days_after_snapshot_date"
        )

    # Verify detection of selected listing IDs that do not exist.
    invalid_eligible_snapshots = eligible_snapshots.assign(
        listing_id="UNKNOWN_TEST_LISTING"
    )

    result = validate_cleaned_snapshots(
        cleaned_snapshots,
        invalid_eligible_snapshots,
        cleaned_listings,
        snapshot_date
    )

    assert result["validation_status"] == "failed"
    assert result["failed_validation_stage"] == "cleaned_snapshot_data"

    assert result["failed_validation_check"] == (
        "listing_ids_not_found_in_cleaned_listing_dataset"
    )

    # ========================================================
    # Level 3 — Model Input Validation
    # ========================================================

    # Load valid preprocessed model input features.
    preprocessing_config = predictor.preprocessing_config

    model_features = preprocessing_config["model_features"]

    model_inputs = pd.read_parquet(
        ROOT / "data/preprocessed/validation.parquet",
        columns=model_features
    ).head(10)

    original_record_count = len(model_inputs)

    # Verify that valid preprocessed model inputs pass validation.
    assert validate_model_inputs(
        model_inputs,
        original_record_count,
        preprocessing_config,
        snapshot_date
    ) is None

    # Verify detection of an incorrect model input feature count.
    result = validate_model_inputs(
        model_inputs.iloc[:, :-1],
        original_record_count,
        preprocessing_config,
        snapshot_date
    )

    assert result["validation_status"] == "failed"
    assert result["failed_validation_stage"] == "model_input"

    assert result["failed_validation_check"] == (
        "model_input_feature_count_is_not_67"
    )

    # Verify detection of incorrect feature names.
    invalid_feature_names = model_inputs.rename(
        columns={model_features[0]: "invalid_feature_name"}
    )

    result = validate_model_inputs(
        invalid_feature_names,
        original_record_count,
        preprocessing_config,
        snapshot_date
    )

    assert result["validation_status"] == "failed"

    assert result["failed_validation_check"] == (
        "model_input_feature_names_or_order_do_not_match_saved_configuration"
    )

    # Verify detection of an incorrect model input feature order.
    result = validate_model_inputs(
        model_inputs.iloc[:, ::-1],
        original_record_count,
        preprocessing_config,
        snapshot_date
    )

    assert result["validation_status"] == "failed"
    assert result["failed_validation_stage"] == "model_input"

    assert result["failed_validation_check"] == (
        "model_input_feature_names_or_order_do_not_match_saved_configuration"
    )

    # Verify detection of incorrect model input feature data types.
    result = validate_model_inputs(
        model_inputs.astype("float64"),
        original_record_count,
        preprocessing_config,
        snapshot_date
    )

    assert result["validation_status"] == "failed"

    assert result["failed_validation_check"] == (
        "model_input_features_are_not_float32"
    )

    # Verify detection of missing model input values.
    invalid_model_inputs = model_inputs.copy()

    invalid_model_inputs.iloc[0, 0] = np.float32(np.nan)

    result = validate_model_inputs(
        invalid_model_inputs,
        original_record_count,
        preprocessing_config,
        snapshot_date
    )

    assert result["validation_status"] == "failed"

    assert result["failed_validation_check"] == (
        "missing_values_detected_in_model_input_features"
    )

    # Verify detection of positive and negative infinite values.
    for invalid_value in [np.inf, -np.inf]:

        invalid_model_inputs = model_inputs.copy()

        invalid_model_inputs.iloc[0, 0] = np.float32(invalid_value)

        result = validate_model_inputs(
            invalid_model_inputs,
            original_record_count,
            preprocessing_config,
            snapshot_date
        )

        assert result["validation_status"] == "failed"

        assert result["failed_validation_check"] == (
            "infinite_values_detected_in_model_input_features"
        )

    # Verify detection of a changed record count.
    result = validate_model_inputs(
        model_inputs.iloc[:-1],
        original_record_count,
        preprocessing_config,
        snapshot_date
    )

    assert result["validation_status"] == "failed"

    assert result["failed_validation_check"] == (
        "record_count_changed_during_fitted_preprocessing"
    )

    # ========================================================
    # Daily Prediction Eligibility and Data Quality Statistics
    # ========================================================

    with TemporaryDirectory() as temporary_directory:

        predictions_dir = Path(temporary_directory)

        data_quality, validation_result = generate_daily_predictions(
            raw_snapshots=raw_snapshots,
            snapshot_date=snapshot_date,
            cleaned_listings=cleaned_listings,
            exchange_rates=exchange_rates,
            predictor=predictor,
            predictions_dir=predictions_dir
        )

        assert validation_result["validation_status"] == "passed"

        assert validation_result["validation_message"] == (
            "All data validation checks passed. Proceeding with prediction."
        )

        # Verify the approved validation and data quality fields.
        assert list(data_quality) == DATA_QUALITY_COLUMNS

        assert list(validation_result) == VALIDATION_RESULT_COLUMNS

        # Verify the expected data quality statistics.
        assert data_quality["raw_snapshot_record_count"] == 9
        assert data_quality["cleaned_snapshot_record_count"] == 7
        assert data_quality["removed_snapshot_record_count"] == 2

        assert math.isclose(
            data_quality["removed_snapshot_record_percentage"],
            2 / 9 * 100
        )

        assert data_quality[
            "missing_or_invalid_price_count_in_raw_snapshot_records"
        ] == 1

        assert data_quality[
            "unknown_availability_count_in_raw_snapshot_records"
        ] == 1

        assert data_quality[
            "unmatched_listing_count_in_cleaned_snapshot_records"
        ] == 1

        assert data_quality["eligible_snapshot_record_count"] == 2

        # Verify that only the two eligible records receive predictions.
        predictions = pd.read_parquet(
            predictions_dir / "2026-10-24.parquet"
        )

        assert predictions.columns.tolist() == PREDICTION_COLUMNS

        assert len(predictions) == 2

        assert predictions["snapshot_date"].eq(snapshot_date).all()

        assert predictions["listing_id"].eq(listing_id).all()

        assert set(predictions["night"]) == set(expected_nights)

        assert predictions["rate_eur"].eq(100.0).all()

        assert predictions["booking_probability"].between(0, 1).all()

        assert predictions["model_version"].eq("v1").all()

        # Verify that a date without raw snapshot records is skipped.
        _, skipped_result = generate_daily_predictions(
            raw_snapshots=raw_snapshots,
            snapshot_date="2026-10-26",
            cleaned_listings=cleaned_listings,
            exchange_rates=exchange_rates,
            predictor=predictor,
            predictions_dir=predictions_dir
        )

        assert skipped_result["validation_status"] == "skipped"

        assert not (
            predictions_dir / "2026-10-26.parquet"
        ).exists()

        # Verify that a raw data validation failure prevents
        # the generation of a prediction file.
        _, failed_result = generate_daily_predictions(
            raw_snapshots=raw_snapshots.drop(columns=["rate"]),
            snapshot_date="2026-10-25",
            cleaned_listings=cleaned_listings,
            exchange_rates=exchange_rates,
            predictor=predictor,
            predictions_dir=predictions_dir
        )

        assert failed_result["validation_status"] == "failed"

        assert failed_result["failed_validation_check"] == (
            "missing_required_columns"
        )

        assert not (
            predictions_dir / "2026-10-25.parquet"
        ).exists()


# ============================================================
# Test 2 — Delayed Evaluation and Target Construction
# ============================================================


# Expected outcome:
# Previously stored predictions are evaluated only after their
# complete seven-day outcome window becomes available, using
# correctly generated booked_within_7_days labels.
def test_delayed_evaluation_and_target_construction():

    snapshot_date = pd.Timestamp("2026-10-24")

    evaluation_date = snapshot_date + pd.Timedelta(days=7)

    rental_night = pd.Timestamp("2026-11-10")

    # Construct controlled predictions with known expected outcomes.
    listing_ids = [
        "POSITIVE_FIRST_DAY",
        "POSITIVE_LAST_DAY",
        "SAME_DAY_BOOKING",
        "FUTURE_BOOKING",
        "NON_QUALIFYING_STATUS",
        "CHECKOUT_BOUNDARY",
        "NO_RESERVATION",
        "UNCERTAIN_BOOKING",
        "POSITIVE_AND_UNCERTAIN"
    ]

    predictions = pd.DataFrame({
        "snapshot_date": snapshot_date,
        "listing_id": listing_ids,
        "night": rental_night,
        "rate_eur": 100.0,
        "booking_probability": np.array(
            [0.7, 0.8, 0.2, 0.3, 0.4, 0.1, 0.2, 0.5, 0.6],
            dtype=np.float32
        ),
        "model_version": "v1"
    })

    predictions = predictions[PREDICTION_COLUMNS]

    # Construct controlled reservation records covering the
    # booking outcome window and reservation matching boundaries.
    base_reservation = {
        "check_in": rental_night,
        "check_out": rental_night + pd.Timedelta(days=1),
        "status": "CONFIRMED"
    }

    raw_reservations = pd.DataFrame([
        # Booking created on the first permitted day.
        {
            **base_reservation,
            "listing_id": "POSITIVE_FIRST_DAY",
            "created_at": snapshot_date + pd.Timedelta(days=1)
        },

        # Booking created late on the final permitted day.
        {
            **base_reservation,
            "listing_id": "POSITIVE_LAST_DAY",
            "created_at": evaluation_date + pd.Timedelta(hours=23)
        },

        # Booking created on the snapshot date itself.
        {
            **base_reservation,
            "listing_id": "SAME_DAY_BOOKING",
            "created_at": snapshot_date
        },

        # Booking created after the seven-day outcome window.
        {
            **base_reservation,
            "listing_id": "FUTURE_BOOKING",
            "created_at": evaluation_date + pd.Timedelta(days=1)
        },

        # Reservation with a non-qualifying status.
        {
            **base_reservation,
            "listing_id": "NON_QUALIFYING_STATUS",
            "created_at": snapshot_date + pd.Timedelta(days=2),
            "status": "CANCELLED"
        },

        # Rental night equals the reservation checkout date.
        # Checkout dates are excluded from covered rental nights.
        {
            **base_reservation,
            "listing_id": "CHECKOUT_BOUNDARY",
            "check_in": rental_night - pd.Timedelta(days=2),
            "check_out": rental_night,
            "created_at": snapshot_date + pd.Timedelta(days=2)
        },

        # Unreliable booking creation timestamp occurring
        # after the reservation check-in date.
        {
            "listing_id": "UNCERTAIN_BOOKING",
            "check_in": snapshot_date,
            "check_out": rental_night + pd.Timedelta(days=1),
            "created_at": snapshot_date + pd.Timedelta(days=2),
            "status": "CONFIRMED"
        },

        # Reliable positive booking.
        {
            **base_reservation,
            "listing_id": "POSITIVE_AND_UNCERTAIN",
            "created_at": snapshot_date + pd.Timedelta(days=3)
        },

        # Additional unreliable booking for the same listing/night.
        # A reliable positive label takes priority over uncertainty.
        {
            "listing_id": "POSITIVE_AND_UNCERTAIN",
            "check_in": snapshot_date,
            "check_out": rental_night + pd.Timedelta(days=1),
            "created_at": snapshot_date + pd.Timedelta(days=4),
            "status": "CONFIRMED"
        }
    ])

    expected_labels = {
        "POSITIVE_FIRST_DAY": 1,
        "POSITIVE_LAST_DAY": 1,
        "SAME_DAY_BOOKING": 0,
        "FUTURE_BOOKING": 0,
        "NON_QUALIFYING_STATUS": 0,
        "CHECKOUT_BOUNDARY": 0,
        "NO_RESERVATION": 0,
        "POSITIVE_AND_UNCERTAIN": 1
    }

    with TemporaryDirectory() as temporary_directory:

        temporary_directory = Path(temporary_directory)

        predictions_dir = temporary_directory / "predictions"

        evaluated_predictions_dir = (
            temporary_directory / "evaluated_predictions"
        )

        predictions_dir.mkdir()

        prediction_path = (
            predictions_dir / "2026-10-24.parquet"
        )

        predictions.to_parquet(
            prediction_path,
            index=False
        )

        original_prediction_hash = calculate_file_hash(
            prediction_path
        )

        # Verify that evaluation is not performed before the
        # complete seven-day booking outcome window is available.
        for days_after_snapshot in range(7):

            early_evaluation = evaluate_daily_predictions(
                raw_reservations=raw_reservations,
                evaluation_date=(
                    snapshot_date
                    + pd.Timedelta(days=days_after_snapshot)
                ),
                predictions_dir=predictions_dir,
                evaluated_predictions_dir=evaluated_predictions_dir
            )

            assert early_evaluation is None

        evaluated_prediction_path = (
            evaluated_predictions_dir / "2026-10-24.parquet"
        )

        assert not evaluated_prediction_path.exists()

        # Evaluate the predictions after the complete seven-day window.
        evaluated_predictions = evaluate_daily_predictions(
            raw_reservations=raw_reservations,
            evaluation_date=evaluation_date,
            predictions_dir=predictions_dir,
            evaluated_predictions_dir=evaluated_predictions_dir
        )

        assert evaluated_predictions is not None

        assert evaluated_prediction_path.exists()

        assert (
            evaluated_predictions.columns.tolist()
            == EVALUATED_PREDICTION_COLUMNS
        )

        # Verify that exactly one uncertain label was excluded.
        assert len(evaluated_predictions) == 8

        assert "UNCERTAIN_BOOKING" not in (
            evaluated_predictions["listing_id"].tolist()
        )

        # Verify every retained booking outcome against its
        # independently defined expected label.
        actual_labels = evaluated_predictions.set_index(
            "listing_id"
        )[TARGET_COLUMN].to_dict()

        assert actual_labels == expected_labels

        # Verify that the original stored prediction file
        # remains completely unchanged.
        assert calculate_file_hash(
            prediction_path
        ) == original_prediction_hash

        # Verify that retained booking probabilities are unchanged.
        original_probabilities = predictions.set_index(
            "listing_id"
        )["booking_probability"]

        evaluated_probabilities = evaluated_predictions.set_index(
            "listing_id"
        )["booking_probability"]

        pd.testing.assert_series_equal(
            evaluated_probabilities,
            original_probabilities.loc[evaluated_probabilities.index],
            check_exact=True
        )

        # Remove all future reservation records and verify that
        # the resulting evaluated predictions remain identical.
        available_reservations = raw_reservations[
            raw_reservations["created_at"].dt.normalize().le(
                evaluation_date
            )
        ].copy()

        repeated_evaluation = evaluate_daily_predictions(
            raw_reservations=available_reservations,
            evaluation_date=evaluation_date,
            predictions_dir=predictions_dir,
            evaluated_predictions_dir=evaluated_predictions_dir
        )

        pd.testing.assert_frame_equal(
            evaluated_predictions,
            repeated_evaluation,
            check_exact=True
        )

        # Verify that the saved evaluated prediction records
        # match the returned evaluated prediction records.
        pd.testing.assert_frame_equal(
            evaluated_predictions.reset_index(drop=True),
            pd.read_parquet(evaluated_prediction_path),
            check_exact=True
        )


# ============================================================
# Test 3 — Daily and Rolling Performance Metric Calculation
# ============================================================


# Expected outcome:
# All four evaluation metrics are calculated correctly for
# individual snapshot dates and three-day rolling windows.
def test_performance_metric_calculation():

    # Construct controlled booking outcomes and probabilities.
    targets = np.array([0, 1, 0, 1])

    probabilities = np.array([0.1, 0.8, 0.6, 0.4])

    # Calculate the expected Log Loss independently.
    expected_log_loss = -(
        math.log(0.9)
        + math.log(0.8)
        + math.log(0.4)
        + math.log(0.4)
    ) / 4

    # Calculate the expected Brier Score independently.
    expected_brier_score = (
        0.1 ** 2
        + (0.8 - 1) ** 2
        + 0.6 ** 2
        + (0.4 - 1) ** 2
    ) / 4

    # Three of the four positive-negative probability comparisons
    # are correctly ranked.
    expected_roc_auc = 3 / 4

    # Positive records appear at ranks one and three.
    expected_average_precision = (
        1 / 1 + 2 / 3
    ) / 2

    expected_metrics = {
        "log_loss": expected_log_loss,
        "brier_score": expected_brier_score,
        "roc_auc": expected_roc_auc,
        "average_precision": expected_average_precision
    }

    # ========================================================
    # Verify Individual Metric Calculations
    # ========================================================

    actual_metrics = calculate_metrics(
        targets,
        probabilities
    )

    for metric, expected_value in expected_metrics.items():

        assert math.isclose(
            actual_metrics[metric],
            expected_value,
            rel_tol=1e-6,
            abs_tol=1e-8
        ), f"Incorrect calculation of {metric}."

    # ========================================================
    # Verify Daily Performance Metrics
    # ========================================================

    evaluated_predictions = pd.DataFrame({
        TARGET_COLUMN: targets,
        "booking_probability": probabilities
    })

    daily_metrics = calculate_daily_metrics(
        "2026-10-24",
        evaluated_predictions
    )

    assert list(daily_metrics) == DAILY_METRICS_COLUMNS

    assert daily_metrics["snapshot_date"] == "2026-10-24"

    assert daily_metrics["evaluated_snapshot_record_count"] == 4

    for metric, expected_value in expected_metrics.items():

        assert math.isclose(
            daily_metrics[metric],
            expected_value,
            rel_tol=1e-6,
            abs_tol=1e-8
        ), f"Incorrect daily {metric}."

    # ========================================================
    # Verify Empty and Single-Class Evaluation Data
    # ========================================================

    # Verify that all metrics are unavailable when no records exist.
    empty_metrics = calculate_metrics(
        np.array([]),
        np.array([])
    )

    assert all(
        value is None
        for value in empty_metrics.values()
    )

    for unavailable_predictions in [
        None,
        evaluated_predictions.iloc[0:0]
    ]:

        unavailable_daily_metrics = calculate_daily_metrics(
            "2026-10-24",
            unavailable_predictions
        )

        assert unavailable_daily_metrics[
            "evaluated_snapshot_record_count"
        ] == 0

        assert all(
            unavailable_daily_metrics[metric] is None
            for metric in expected_metrics
        )

    # Verify that Log Loss and Brier Score remain available
    # when only negative booking outcomes exist.
    negative_only_metrics = calculate_metrics(
        np.array([0, 0]),
        np.array([0.2, 0.4])
    )

    assert math.isclose(
        negative_only_metrics["log_loss"],
        -(math.log(0.8) + math.log(0.6)) / 2
    )

    assert math.isclose(
        negative_only_metrics["brier_score"],
        (0.2 ** 2 + 0.4 ** 2) / 2
    )

    assert negative_only_metrics["roc_auc"] is None
    assert negative_only_metrics["average_precision"] is None

    # Verify the same behavior for positive-only booking outcomes.
    positive_only_metrics = calculate_metrics(
        np.array([1, 1]),
        np.array([0.6, 0.8])
    )

    assert math.isclose(
        positive_only_metrics["log_loss"],
        -(math.log(0.6) + math.log(0.8)) / 2
    )

    assert math.isclose(
        positive_only_metrics["brier_score"],
        ((1 - 0.6) ** 2 + (1 - 0.8) ** 2) / 2
    )

    assert positive_only_metrics["roc_auc"] is None
    assert positive_only_metrics["average_precision"] is None

    # ========================================================
    # Verify Three-Day Rolling Performance Metrics
    # ========================================================

    # Distribute the four records unevenly across three dates.
    # This verifies that rolling metrics pool individual records
    # rather than average the three daily metric values.
    evaluated_predictions_by_date = {
        "2026-10-24": evaluated_predictions.iloc[[0]].copy(),
        "2026-10-25": evaluated_predictions.iloc[[1, 2]].copy(),
        "2026-10-26": evaluated_predictions.iloc[[3]].copy()
    }

    # Verify that rolling metrics are unavailable before
    # three consecutive evaluated snapshot dates exist.
    assert calculate_rolling_metrics(
        "2026-10-24",
        evaluated_predictions_by_date
    ) is None

    assert calculate_rolling_metrics(
        "2026-10-25",
        evaluated_predictions_by_date
    ) is None

    rolling_metrics = calculate_rolling_metrics(
        "2026-10-26",
        evaluated_predictions_by_date
    )

    assert rolling_metrics is not None

    assert list(rolling_metrics) == ROLLING_METRICS_COLUMNS

    assert rolling_metrics["first_snapshot_date"] == "2026-10-24"

    assert rolling_metrics["last_snapshot_date"] == "2026-10-26"

    assert rolling_metrics["evaluated_snapshot_record_count"] == 4

    # Verify that all rolling metrics match the independently
    # calculated metrics across the four pooled records.
    for metric, expected_value in expected_metrics.items():

        assert math.isclose(
            rolling_metrics[metric],
            expected_value,
            rel_tol=1e-6,
            abs_tol=1e-8
        ), f"Incorrect rolling {metric}."

    # Verify that a missing date prevents rolling evaluation.
    incomplete_window = evaluated_predictions_by_date.copy()

    del incomplete_window["2026-10-25"]

    assert calculate_rolling_metrics(
        "2026-10-26",
        incomplete_window
    ) is None

    # Verify that an empty evaluated date prevents rolling evaluation.
    incomplete_window["2026-10-25"] = (
        evaluated_predictions.iloc[0:0]
    )

    assert calculate_rolling_metrics(
        "2026-10-26",
        incomplete_window
    ) is None

    # Verify that the rolling window moves forward by one day.
    evaluated_predictions_by_date["2026-10-27"] = (
        evaluated_predictions.iloc[[0]].copy()
    )

    next_rolling_metrics = calculate_rolling_metrics(
        "2026-10-27",
        evaluated_predictions_by_date
    )

    assert next_rolling_metrics["first_snapshot_date"] == "2026-10-25"

    assert next_rolling_metrics["last_snapshot_date"] == "2026-10-27"

    assert next_rolling_metrics["evaluated_snapshot_record_count"] == 4

    for metric, expected_value in expected_metrics.items():

        assert math.isclose(
            next_rolling_metrics[metric],
            expected_value,
            rel_tol=1e-6,
            abs_tol=1e-8
        )


# ============================================================
# Test 4 — Performance Deterioration Detection
# ============================================================


# Expected outcome:
# The 20% relative deterioration threshold, monitoring statuses,
# alert priority, monitoring messages and recommended actions
# are applied correctly.
def test_performance_deterioration_detection():

    snapshot_date = "2026-10-26"
    evaluation_date = "2026-11-02"

    validation_reference_metrics = {
        "log_loss": 0.5,
        "brier_score": 0.25,
        "roc_auc": 0.8,
        "average_precision": 0.4
    }

    # ========================================================
    # Verify Relative Percentage Change Calculation
    # ========================================================

    assert calculate_percentage_change(
        0.6,
        0.5
    ) == 20.0

    assert calculate_percentage_change(
        0.4,
        0.5
    ) == -20.0

    assert calculate_percentage_change(
        0.5,
        0.5
    ) == 0.0

    assert calculate_percentage_change(
        None,
        0.5
    ) is None

    assert calculate_percentage_change(
        0.5,
        None
    ) is None

    assert calculate_percentage_change(
        0.5,
        0.0
    ) is None

    # ========================================================
    # Verify Normal Monitoring Status
    # ========================================================

    # Daily Log Loss increases by 19.99%, remaining below
    # the inclusive 20% deterioration threshold.
    daily_metrics = {
        "log_loss": 0.59995,
        "brier_score": 0.20,
        "roc_auc": 0.5,
        "average_precision": 0.1
    }

    result = monitor_model_performance(
        snapshot_date,
        evaluation_date,
        daily_metrics,
        None,
        validation_reference_metrics
    )

    assert result["monitoring_status"] == "normal"

    assert math.isclose(
        result["daily_log_loss_percentage_change_from_validation_reference"],
        19.99
    )

    assert result["monitoring_message"] == (
        "None of the available daily or three-day rolling "
        "performance indicators reached the 20% deterioration "
        "threshold relative to the validation reference."
    )

    assert result["recommended_action"] == (
        "Continue using the deployed model and monitoring "
        "its performance."
    )

    # The decline in ROC-AUC and Average Precision must not
    # independently trigger a monitoring alert.
    assert result["monitoring_status"] == "normal"

    # Verify the approved performance monitoring output fields.
    assert list(result) == PERFORMANCE_MONITORING_COLUMNS

    assert result[
        "rolling_log_loss_percentage_change_from_validation_reference"
    ] is None

    assert result[
        "rolling_brier_score_percentage_change_from_validation_reference"
    ] is None

    # ========================================================
    # Verify Warning Monitoring Status
    # ========================================================

    # An increase of exactly 20% must trigger a warning.
    daily_metrics = {
        "log_loss": 0.60,
        "brier_score": 0.25
    }

    result = monitor_model_performance(
        snapshot_date,
        evaluation_date,
        daily_metrics,
        None,
        validation_reference_metrics
    )

    assert result["monitoring_status"] == "warning"

    assert result["monitoring_message"] == (
        "Daily model performance deterioration detected. "
        "Log Loss increased by 20.00% relative to the "
        "validation reference. The acceptable relative "
        "increase is below 20%."
    )

    assert result["recommended_action"] == (
        "Investigate the daily performance deterioration "
        "and continue monitoring subsequent dates."
    )

    # Verify that Brier Score alone can trigger a warning.
    daily_metrics = {
        "log_loss": 0.50,
        "brier_score": 0.30
    }

    result = monitor_model_performance(
        snapshot_date,
        evaluation_date,
        daily_metrics,
        None,
        validation_reference_metrics
    )

    assert result["monitoring_status"] == "warning"

    assert result["monitoring_message"] == (
        "Daily model performance deterioration detected. "
        "Brier Score increased by 20.00% relative to the "
        "validation reference. The acceptable relative "
        "increase is below 20%."
    )

    # Verify that both deteriorating metrics appear in the message.
    daily_metrics = {
        "log_loss": 0.6225,
        "brier_score": 0.30575
    }

    normal_rolling_metrics = {
        "log_loss": 0.50,
        "brier_score": 0.25
    }

    result = monitor_model_performance(
        snapshot_date,
        evaluation_date,
        daily_metrics,
        normal_rolling_metrics,
        validation_reference_metrics
    )

    assert result["monitoring_status"] == "warning"

    assert result["monitoring_message"] == (
        "Daily model performance deterioration detected. "
        "Log Loss increased by 24.50% and Brier Score increased "
        "by 22.30% relative to the validation reference. "
        "The acceptable relative increase is below 20%."
    )

    # ========================================================
    # Verify Critical Monitoring Status and Alert Priority
    # ========================================================

    # Both daily and rolling performance deteriorate.
    # Critical must take priority over warning.
    rolling_metrics = {
        "log_loss": 0.65,
        "brier_score": 0.3125
    }

    result = monitor_model_performance(
        snapshot_date,
        evaluation_date,
        daily_metrics,
        rolling_metrics,
        validation_reference_metrics
    )

    assert result["monitoring_status"] == "critical"

    assert result["monitoring_message"] == (
        "Three-day rolling model performance deterioration detected. "
        "Log Loss increased by 30.00% and Brier Score increased "
        "by 25.00% relative to the validation reference. "
        "The acceptable relative increase is below 20%."
    )

    assert result["recommended_action"] == (
        "Investigate the deterioration observed across "
        "the three-day rolling window and consider "
        "retraining the model using more recent labeled data."
    )

    # Verify that rolling deterioration can trigger a critical
    # alert even when daily performance is normal.
    normal_daily_metrics = {
        "log_loss": 0.45,
        "brier_score": 0.20
    }

    for deteriorating_rolling_metrics in [
        {
            "log_loss": 0.60,
            "brier_score": 0.25
        },
        {
            "log_loss": 0.50,
            "brier_score": 0.30
        }
    ]:

        result = monitor_model_performance(
            snapshot_date,
            evaluation_date,
            normal_daily_metrics,
            deteriorating_rolling_metrics,
            validation_reference_metrics
        )

        assert result["monitoring_status"] == "critical"

    # ========================================================
    # Verify Unavailable Monitoring Status
    # ========================================================

    unavailable_daily_metrics = {
        "log_loss": None,
        "brier_score": None
    }

    result = monitor_model_performance(
        snapshot_date,
        evaluation_date,
        unavailable_daily_metrics,
        None,
        validation_reference_metrics
    )

    assert result["monitoring_status"] is None

    assert result["monitoring_message"] == (
        "Insufficient evaluated prediction records to determine "
        "whether model performance has deteriorated."
    )

    assert result["recommended_action"] == (
        "Performance could not be evaluated. No conclusion "
        "about model deterioration can be made."
    )

    percentage_change_fields = [
        "daily_log_loss_percentage_change_from_validation_reference",
        "daily_brier_score_percentage_change_from_validation_reference",
        "rolling_log_loss_percentage_change_from_validation_reference",
        "rolling_brier_score_percentage_change_from_validation_reference"
    ]

    assert all(
        result[field] is None
        for field in percentage_change_fields
    )

    # Verify that one available primary indicator is sufficient
    # to determine the monitoring status.
    partially_available_daily_metrics = {
        "log_loss": None,
        "brier_score": 0.20
    }

    result = monitor_model_performance(
        snapshot_date,
        evaluation_date,
        partially_available_daily_metrics,
        None,
        validation_reference_metrics
    )

    assert result["monitoring_status"] == "normal"

    partially_available_daily_metrics["brier_score"] = 0.30

    result = monitor_model_performance(
        snapshot_date,
        evaluation_date,
        partially_available_daily_metrics,
        None,
        validation_reference_metrics
    )

    assert result["monitoring_status"] == "warning"


# ============================================================
# Test 5 — Pipeline Reproducibility and Run History
# ============================================================


# Expected outcome:
# Running the monitoring pipeline twice produces equivalent
# monitoring artifacts, while preserving previous run records
# in results/monitoring/monitoring_pipeline_run_history.jsonl.
def test_monitoring_pipeline_reproducibility():

    # Create a temporary monitoring directory inside the project
    # root so that the pipeline can record project-relative paths.
    #
    # Official monitoring artifacts and run history are not modified.
    with TemporaryDirectory(
        dir=ROOT,
        prefix="monitoring_test_"
    ) as temporary_directory:

        monitoring_dir = Path(temporary_directory)

        predictions_dir = monitoring_dir / "predictions"

        evaluated_predictions_dir = (
            monitoring_dir / "evaluated_predictions"
        )

        history_path = (
            monitoring_dir / "monitoring_pipeline_run_history.jsonl"
        )

        # Redirect only the monitoring output paths.
        # Input datasets, deployed model and pipeline logic remain unchanged.
        temporary_output_paths = {
            "MONITORING_DIR": monitoring_dir,
            "PREDICTIONS_DIR": predictions_dir,
            "EVALUATED_PREDICTIONS_DIR": evaluated_predictions_dir,
            "RUN_HISTORY_PATH": history_path,
            "DATA_QUALITY_PATH": (
                monitoring_dir / "daily_data_quality.csv"
            ),
            "VALIDATION_RESULTS_PATH": (
                monitoring_dir / "validation_results.csv"
            ),
            "VALIDATION_REFERENCE_PATH": (
                monitoring_dir / "validation(reference)_metrics.json"
            ),
            "DAILY_METRICS_PATH": (
                monitoring_dir / "daily_metrics.csv"
            ),
            "ROLLING_METRICS_PATH": (
                monitoring_dir / "rolling_metrics.csv"
            ),
            "PERFORMANCE_MONITORING_PATH": (
                monitoring_dir / "performance_monitoring.csv"
            )
        }

        with patch.multiple(
            run_monitoring_pipeline,
            **temporary_output_paths
        ):

            # ====================================================
            # First Monitoring Pipeline Execution
            # ====================================================

            print("\nRunning the first reproducibility execution.")

            first_run = run_monitoring_pipeline.main()

            assert first_run["run_status"] == "success"

            first_results = first_run["execution_results"]

            assert first_results["requested_snapshot_date_count"] == 9

            assert first_results[
                "successfully_predicted_snapshot_date_count"
            ] == 9

            assert first_results["failed_snapshot_date_count"] == 0

            assert first_results["skipped_snapshot_date_count"] == 0

            assert first_results["rolling_window_evaluation_count"] == 7

            # Verify that all expected daily files were generated.
            assert len(list(predictions_dir.glob("*.parquet"))) == 9

            assert len(
                list(evaluated_predictions_dir.glob("*.parquet"))
            ) == 9

            # Verify the expected number of generated artifacts,
            # excluding the append-only history file.
            first_artifacts = first_results["generated_artifacts"]

            assert len(first_artifacts) == 24

            # Verify the recorded SHA-256 hash of every generated artifact.
            first_artifact_hashes = {}

            for artifact in first_artifacts:

                artifact_path = ROOT / artifact["path"]

                assert artifact_path.is_file()

                actual_hash = calculate_file_hash(
                    artifact_path
                )

                assert actual_hash == artifact["sha256"]

                first_artifact_hashes[
                    artifact["path"]
                ] = actual_hash

            # Verify the recorded input dataset hashes.
            for reference in first_run["data_references"].values():

                assert calculate_file_hash(
                    ROOT / reference["path"]
                ) == reference["sha256"]

            # Verify all recorded source code hashes.
            for reference in first_run[
                "execution_environment"
            ]["source_code_references"]:

                assert calculate_file_hash(
                    ROOT / reference["path"]
                ) == reference["sha256"]

            # Verify the expected CSV output schemas and record counts.
            expected_csv_outputs = [
                (
                    "daily_data_quality.csv",
                    DATA_QUALITY_COLUMNS,
                    9
                ),
                (
                    "validation_results.csv",
                    VALIDATION_RESULT_COLUMNS,
                    9
                ),
                (
                    "daily_metrics.csv",
                    DAILY_METRICS_COLUMNS,
                    9
                ),
                (
                    "rolling_metrics.csv",
                    ROLLING_METRICS_COLUMNS,
                    7
                ),
                (
                    "performance_monitoring.csv",
                    PERFORMANCE_MONITORING_COLUMNS,
                    9
                )
            ]

            for filename, expected_columns, expected_count in (
                expected_csv_outputs
            ):

                dataframe = pd.read_csv(
                    monitoring_dir / filename
                )

                assert dataframe.columns.tolist() == expected_columns

                assert len(dataframe) == expected_count

            # Verify the validation reference artifact.
            with (
                monitoring_dir / "validation(reference)_metrics.json"
            ).open("r") as file:

                reference_metrics = json.load(file)

            assert reference_metrics["model_version"] == "v1"

            assert reference_metrics["reference_dataset"] == "validation"

            assert reference_metrics["snapshot_record_count"] == 134122

            # Verify that the first run appended exactly one history record.
            first_history_contents = history_path.read_bytes()

            first_history_records = [
                json.loads(line)
                for line in first_history_contents.splitlines()
            ]

            assert first_history_records == [first_run]

            # Create stale daily files to verify that a rerun removes them.
            stale_prediction_path = (
                predictions_dir / "2000-01-01.parquet"
            )

            stale_evaluation_path = (
                evaluated_predictions_dir / "2000-01-01.parquet"
            )

            stale_prediction_path.touch()
            stale_evaluation_path.touch()

            # ====================================================
            # Second Monitoring Pipeline Execution
            # ====================================================

            print("\nRunning the second reproducibility execution.")

            second_run = run_monitoring_pipeline.main()

            assert second_run["run_status"] == "success"

            assert first_run["run_id"] != second_run["run_id"]

            second_results = second_run["execution_results"]

            assert second_results[
                "successfully_predicted_snapshot_date_count"
            ] == 9

            assert second_results["failed_snapshot_date_count"] == 0

            assert second_results["skipped_snapshot_date_count"] == 0

            assert second_results["rolling_window_evaluation_count"] == 7

            # Verify that stale prediction and evaluation files
            # were removed before the second execution.
            assert not stale_prediction_path.exists()

            assert not stale_evaluation_path.exists()

            # Verify the second execution's generated artifact hashes.
            second_artifact_hashes = {}

            for artifact in second_results["generated_artifacts"]:

                artifact_path = ROOT / artifact["path"]

                assert artifact_path.is_file()

                actual_hash = calculate_file_hash(
                    artifact_path
                )

                assert actual_hash == artifact["sha256"]

                second_artifact_hashes[
                    artifact["path"]
                ] = actual_hash

            # Verify that both executions generated exactly the same
            # artifacts with identical file contents.
            assert len(second_artifact_hashes) == 24

            assert (
                first_artifact_hashes == second_artifact_hashes
            ), "Monitoring artifacts changed between executions."

            # Verify that model information, input references
            # and simulation configuration remain unchanged.
            assert (
                first_run["model_information"]
                == second_run["model_information"]
            )

            assert (
                first_run["data_references"]
                == second_run["data_references"]
            )

            assert (
                first_run["simulation_configuration"]
                == second_run["simulation_configuration"]
            )

            # ====================================================
            # Verify Append-Only Run History
            # ====================================================

            second_history_contents = history_path.read_bytes()

            # The original history contents must be preserved exactly.
            assert second_history_contents.startswith(
                first_history_contents
            )

            history_records = [
                json.loads(line)
                for line in second_history_contents.splitlines()
            ]

            assert len(history_records) == 2

            assert history_records[0] == first_run

            assert history_records[1] == second_run

            assert history_records[0]["run_id"] != (
                history_records[1]["run_id"]
            )

            # Verify that both executions recorded all approved
            # top-level and execution result fields.
            for run_record in history_records:

                assert len(run_record) == 10

                assert len(
                    run_record["execution_results"]
                ) == 11

                assert run_record["duration_seconds"] >= 0

            # Verify that exactly 25 monitoring artifacts exist,
            # including the append-only run history.
            generated_files = [
                path
                for path in monitoring_dir.rglob("*")
                if path.is_file()
            ]

            assert len(generated_files) == 25


# ============================================================
# Execute All Five Monitoring Pipeline Tests
# ============================================================


def main():

    tests = [
        (
            "Test 1 — Data validation and prediction eligibility",
            test_data_validation_and_prediction_eligibility
        ),
        (
            "Test 2 — Delayed evaluation and target construction",
            test_delayed_evaluation_and_target_construction
        ),
        (
            "Test 3 — Daily and rolling performance metric calculation",
            test_performance_metric_calculation
        ),
        (
            "Test 4 — Performance deterioration detection",
            test_performance_deterioration_detection
        ),
        (
            "Test 5 — Pipeline reproducibility and run history",
            test_monitoring_pipeline_reproducibility
        )
    ]

    passed_count = 0
    failed_count = 0

    print("\n" + "=" * 70)
    print("MONITORING PIPELINE TESTS")
    print("=" * 70)

    # Execute every test independently so that a failure in one
    # test does not prevent the remaining tests from executing.
    for test_name, test_function in tests:

        print("\n" + "-" * 70)
        print(test_name)
        print("-" * 70)

        try:

            test_function()

            passed_count += 1

            print(f"[PASS] {test_name}")

        except Exception as error:

            failed_count += 1

            print(f"[FAIL] {test_name}")

            print(
                f"Reason: {type(error).__name__}: {error}"
            )

            # Display the exact line and assertion responsible
            # for the failure to support debugging.
            import traceback

            traceback.print_exc()

    # Report the final test execution summary.
    print("\n" + "=" * 70)
    print("MONITORING PIPELINE TEST SUMMARY")
    print("=" * 70)

    print(f"Total tests: {len(tests)}")
    print(f"Passed tests: {passed_count}")
    print(f"Failed tests: {failed_count}")

    if failed_count == 0:

        print("\n[PASS] All monitoring pipeline tests passed.")

    else:

        print("\n[FAIL] One or more monitoring pipeline tests failed.")

    print("=" * 70)

    return failed_count


if __name__ == "__main__":

    failed_count = main()

    sys.exit(1 if failed_count > 0 else 0)