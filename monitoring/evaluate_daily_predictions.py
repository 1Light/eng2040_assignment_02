import pandas as pd

from scripts.clean_reservations import clean_reservations
from scripts.build_targets import build_targets

from monitoring.generate_daily_predictions import PREDICTION_COLUMNS


# 1. Define the booking outcome window and evaluated prediction columns.
BOOKING_PREDICTION_WINDOW_DAYS = 7

TARGET_COLUMN = "booked_within_7_days"

EVALUATED_PREDICTION_COLUMNS = PREDICTION_COLUMNS + [
    TARGET_COLUMN
]


def evaluate_daily_predictions(
    raw_reservations,
    evaluation_date,
    predictions_dir,
    evaluated_predictions_dir
):

    # ============================================================
    # Determine the Snapshot Date Ready for Evaluation
    # ============================================================

    # 2. Determine which snapshot date has completed its full
    # seven-day booking outcome window.
    evaluation_date = pd.Timestamp(evaluation_date).normalize()

    snapshot_date = (
        evaluation_date
        - pd.Timedelta(days=BOOKING_PREDICTION_WINDOW_DAYS)
    )

    # ============================================================
    # Load Previously Stored Daily Predictions
    # ============================================================

    # 3. Load the original predictions generated for the snapshot date.
    prediction_path = (
        predictions_dir
        / f"{snapshot_date:%Y-%m-%d}.parquet"
    )

    # If no prediction file exists for this snapshot date,
    # there are no previously stored predictions to evaluate.
    if not prediction_path.exists():
        return None

    predictions = pd.read_parquet(prediction_path)

    # Verify that the stored predictions contain the expected columns.
    assert predictions.columns.tolist() == PREDICTION_COLUMNS, (
        "Unexpected columns in the stored daily prediction file."
    )

    # Verify that every prediction belongs to the snapshot date
    # whose seven-day booking outcome window has completed.
    assert predictions["snapshot_date"].eq(snapshot_date).all(), (
        "Stored predictions do not belong to the expected snapshot date."
    )

    # ============================================================
    # Select and Clean Available Reservation Records
    # ============================================================

    # 4. Select only reservation records created on or before
    # the simulated evaluation date.
    reservation_creation_dates = pd.to_datetime(
        raw_reservations["created_at"],
        errors="coerce"
    ).dt.normalize()

    available_reservations = raw_reservations[
        reservation_creation_dates.le(evaluation_date)
    ].copy()

    # 5. Clean the available reservation records using the
    # existing reservation cleaning function.
    cleaned_reservations = clean_reservations(
        available_reservations
    )

    # ============================================================
    # Construct Actual Booking Outcome Labels
    # ============================================================

    # 6. Construct booked_within_7_days labels using the existing
    # target construction logic.
    #
    # A positive label indicates that a qualifying reservation
    # covering the listing and rental night was created between
    # snapshot_date + 1 day and snapshot_date + 7 days, inclusive.
    #
    # Records with uncertain booking outcomes are excluded using
    # the same rules applied during original target construction.
    evaluated_predictions, uncertain_labels_removed = build_targets(
        predictions,
        cleaned_reservations
    )

    evaluated_predictions = evaluated_predictions[
        EVALUATED_PREDICTION_COLUMNS
    ].copy()

    # ============================================================
    # Verify Evaluated Prediction Records
    # ============================================================

    # 7. Verify that records were removed only because their
    # booking outcome labels could not be determined reliably.
    assert len(evaluated_predictions) == (
        len(predictions) - uncertain_labels_removed
    ), "Unexpected change in the number of prediction records."

    # Verify that all evaluated records belong to the expected
    # snapshot date.
    assert evaluated_predictions["snapshot_date"].eq(
        snapshot_date
    ).all(), "Unexpected snapshot dates in evaluated predictions."

    # Verify that every evaluated prediction has a binary target.
    assert evaluated_predictions[TARGET_COLUMN].isin(
        [0, 1]
    ).all(), "Invalid booking outcome labels."

    # Verify that all seven expected columns are present.
    assert evaluated_predictions.columns.tolist() == (
        EVALUATED_PREDICTION_COLUMNS
    ), "Unexpected evaluated prediction columns."

    # Verify that no duplicate snapshot records exist.
    snapshot_key_columns = [
        "listing_id",
        "snapshot_date",
        "night"
    ]

    assert not evaluated_predictions.duplicated(
        subset=snapshot_key_columns
    ).any(), "Duplicate evaluated prediction records."

    # Verify that every retained original prediction record remains
    # unchanged, including its previously stored booking probability.
    original_predictions = predictions.set_index(
        snapshot_key_columns
    )

    retained_predictions = evaluated_predictions[
        PREDICTION_COLUMNS
    ].set_index(snapshot_key_columns)

    pd.testing.assert_frame_equal(
        retained_predictions,
        original_predictions.loc[retained_predictions.index],
        check_exact=True
    )

    # ============================================================
    # Save Evaluated Daily Predictions
    # ============================================================

    # 8. Save the evaluated predictions using the original snapshot
    # date, rather than the simulated evaluation date, as the file name.
    evaluated_predictions_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    evaluated_prediction_path = (
        evaluated_predictions_dir
        / f"{snapshot_date:%Y-%m-%d}.parquet"
    )

    evaluated_predictions.to_parquet(
        evaluated_prediction_path,
        index=False
    )

    # 9. Return the evaluated prediction records for daily and
    # three-day rolling performance metric calculation.
    return evaluated_predictions