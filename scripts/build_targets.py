from pathlib import Path

import pandas as pd


# 1. Define the input and output paths.
ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS_INPUT = ROOT / "data/cleaned/snapshots.parquet"
RESERVATIONS_INPUT = ROOT / "data/cleaned/reservations.parquet"
OUTPUT = ROOT / "data/labeled/snapshots.parquet"


# 2. Construct booking targets for eligible snapshot records
#    without saving any files.
def build_targets(snapshots, reservations):
    snapshots = snapshots.copy()
    snapshot_columns = snapshots.columns.tolist()

    # Initialize the target column before assigning booking labels.
    snapshots["booked_within_7_days"] = float("nan")

    # Return an empty labeled dataset if no snapshot records exist.
    if snapshots.empty:
        snapshots["booked_within_7_days"] = (
            snapshots["booked_within_7_days"].astype("int8")
        )
        return snapshots, 0

    min_night = snapshots["night"].min()
    max_night = snapshots["night"].max()

    # Retain only relevant reservations covering at least one rental
    # night within the snapshot rental date range.
    reservations = reservations[
        (reservations["check_in"] <= max_night) &
        (reservations["check_out"] > min_night)
    ].copy()

    # Retain only reservations with qualifying reservation statuses:
    # CONFIRMED, STAYING, PAID, MODIFIED and NO_SHOW.
    qualifying_reservation_statuses = [
        "CONFIRMED", "STAYING", "PAID", "MODIFIED", "NO_SHOW"
    ]

    reservations = reservations[
        reservations["status"].isin(qualifying_reservation_statuses)
    ].copy()

    # Expand each reservation into the rental nights it covers,
    # including check-in but excluding check-out.
    if not reservations.empty:
        reservations["night"] = reservations.apply(
            lambda row: pd.date_range(
                start=max(row["check_in"], min_night),
                end=min(
                    row["check_out"] - pd.Timedelta(days=1),
                    max_night
                ),
                freq="D"
            ),
            axis=1
        )
    else:
        reservations["night"] = pd.Series(
            index=reservations.index,
            dtype="datetime64[ns]"
        )

    reservation_nights = reservations[
        ["listing_id", "night", "created_at", "booking_time_valid"]
    ].explode("night")

    reservation_nights["night"] = pd.to_datetime(
        reservation_nights["night"]
    ).astype("datetime64[ns]")

    # Give each snapshot row a temporary identifier for assigning its label.
    snapshots = snapshots.reset_index(drop=True)
    snapshots["snapshot_id"] = snapshots.index

    # Match reservations to snapshot records for the same listing
    # and rental night.
    matches = snapshots[
        ["snapshot_id", "listing_id", "snapshot_date", "night"]
    ].merge(
        reservation_nights,
        on=["listing_id", "night"],
        how="inner"
    )

    # Define the seven-day prediction window for each snapshot record,
    # starting the day after the snapshot date.
    window_start = matches["snapshot_date"] + pd.Timedelta(days=1)
    window_end = matches["snapshot_date"] + pd.Timedelta(days=7)

    reservation_creation_dates = matches["created_at"].dt.normalize()

    within_window = (
        (reservation_creation_dates >= window_start) &
        (reservation_creation_dates <= window_end)
    )

    # Assign a positive label (1) if at least one matching reservation
    # has a qualifying reservation status, booking_time_valid = True,
    # and a creation date within the seven-day prediction window.
    positive_snapshot_ids = matches.loc[
        (matches["booking_time_valid"] == True) &
        within_window,
        "snapshot_id"
    ].unique()

    snapshots.loc[
        snapshots["snapshot_id"].isin(positive_snapshot_ids),
        "booked_within_7_days"
    ] = 1

    # Exclude snapshot records without a positive label if at least
    # one matching reservation has a qualifying reservation status
    # and booking_time_valid = False.
    snapshot_ids_with_unreliable_creation_dates = matches.loc[
        matches["booking_time_valid"] == False,
        "snapshot_id"
    ].unique()

    snapshots_with_uncertain_labels = (
        snapshots["snapshot_id"].isin(
            snapshot_ids_with_unreliable_creation_dates
        ) &
        snapshots["booked_within_7_days"].isna()
    )

    uncertain_labels_removed = int(
        snapshots_with_uncertain_labels.sum()
    )

    snapshots = snapshots[
        ~snapshots_with_uncertain_labels
    ].copy()

    # Assign a negative label (0) to all remaining eligible snapshot records.
    snapshots["booked_within_7_days"] = (
        snapshots["booked_within_7_days"]
        .fillna(0)
        .astype("int8")
    )

    snapshots = snapshots.drop(columns="snapshot_id")

    # Verify that each combination of listing ID, snapshot date and
    # rental night appears only once.
    assert not snapshots.duplicated(
        subset=["listing_id", "snapshot_date", "night"]
    ).any(), "Duplicate snapshot records found."

    # Verify that every target label is 0 or 1.
    assert snapshots["booked_within_7_days"].isin([0, 1]).all(), (
        "Invalid target labels found."
    )

    # Verify that the output contains only the original input columns
    # and the new booked_within_7_days column.
    assert snapshots.columns.tolist() == (
        snapshot_columns + ["booked_within_7_days"]
    ), "Unexpected columns found in the labeled dataset."

    return snapshots, uncertain_labels_removed


# 3. Preserve the original standalone target construction pipeline.
def main():
    # Load the cleaned snapshots and reservations datasets.
    snapshots = pd.read_parquet(SNAPSHOTS_INPUT)
    reservations = pd.read_parquet(RESERVATIONS_INPUT)

    original_count = len(snapshots)

    reservation_data_cutoff = (
        reservations["created_at"].max().normalize()
    )

    # Retain only snapshot records where the rental night is available.
    snapshots = snapshots[
        snapshots["available"] == True
    ].copy()

    unavailable_removed = original_count - len(snapshots)

    # Exclude same-day rental nights because the prediction window
    # starts the following day.
    before_filter = len(snapshots)

    snapshots = snapshots[
        snapshots["night"] > snapshots["snapshot_date"]
    ].copy()

    same_day_removed = before_filter - len(snapshots)

    # Exclude snapshot records whose seven-day prediction window
    # extends beyond the reservation data cutoff.
    before_filter = len(snapshots)

    snapshots = snapshots[
        snapshots["snapshot_date"] + pd.Timedelta(days=7)
        <= reservation_data_cutoff
    ].copy()

    incomplete_windows_removed = before_filter - len(snapshots)

    # Construct booking targets using the reusable function.
    snapshots, uncertain_labels_removed = build_targets(
        snapshots, reservations
    )

    # Save the labeled snapshots without modifying the cleaned datasets.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    snapshots.to_parquet(OUTPUT, index=False)

    # Report the number of records excluded at each stage,
    # the number of positive and negative labels, and the booking rate.
    positive_count = (
        snapshots["booked_within_7_days"] == 1
    ).sum()

    negative_count = (
        snapshots["booked_within_7_days"] == 0
    ).sum()

    print("Target construction completed.")

    print("\nSnapshot records excluded:")
    print(
        f"Number of cleaned snapshot records before filtering: "
        f"{original_count:,}"
    )
    print(
        f"Records excluded due to unavailable or unknown availability: "
        f"{unavailable_removed:,}"
    )
    print(
        f"Records excluded because the rental night is on the snapshot date: "
        f"{same_day_removed:,}"
    )
    print(
        f"Records excluded due to incomplete seven-day prediction windows: "
        f"{incomplete_windows_removed:,}"
    )
    print(
        f"Snapshot records excluded due to matching reservations "
        f"with booking_time_valid = False: {uncertain_labels_removed:,}"
    )
    print(
        f"Total snapshot records excluded: "
        f"{original_count - len(snapshots):,}"
    )

    print("\nTarget construction results:")
    print(f"Reservation data cutoff: {reservation_data_cutoff.date()}")
    print(f"Number of labeled snapshot records: {len(snapshots):,}")
    print(f"Number of snapshot records with a positive label (1): {positive_count:,}")
    print(f"Number of snapshot records with a negative label (0): {negative_count:,}")
    print(f"Booking rate: {snapshots['booked_within_7_days'].mean() * 100:.2f}%")

    print(f"\nLabeled dataset saved to: {OUTPUT.relative_to(ROOT)}")


# 4. Execute the standalone pipeline only when the script is run directly.
if __name__ == "__main__":
    main()