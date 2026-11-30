from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/features/snapshots.parquet"


# Construct the five calendar and temporal features used during training and inference.
def construct_calendar_features(features):
    features = features.copy()

    # Calculate the number of calendar days from snapshot to rental night.
    features["days_from_snapshot_to_rental_night"] = (
        features["night"] - features["snapshot_date"]
    ).dt.days

    # Extract the day of the week of the rental night.
    features["day_of_week_of_rental_night"] = (
        features["night"].dt.day_of_week
    )

    # Extract the calendar month of the rental night.
    features["month_of_rental_night"] = features["night"].dt.month

    # Identify whether the rental night falls on Saturday or Sunday.
    features["rental_night_is_weekend"] = (
        features["day_of_week_of_rental_night"].isin([5, 6])
    ).astype("int8")

    # Extract the day of the week of the snapshot.
    features["day_of_week_of_snapshot"] = (
        features["snapshot_date"].dt.day_of_week
    )

    return features


def main():
    # 1. Load the labeled snapshots and cleaned listings datasets.
    snapshots = pd.read_parquet(ROOT / "data/labeled/snapshots.parquet")
    listings = pd.read_parquet(ROOT / "data/cleaned/listings.parquet")

    original_count = len(snapshots)
    original_target = snapshots["booked_within_7_days"].copy()

    # 2. Join the datasets using listing_id, ensuring that every
    # snapshot record matches exactly one listing.
    features = snapshots.merge(
        listings,
        on="listing_id",
        how="left",
        validate="many_to_one",
        indicator=True,
        suffixes=("", "_listing")
    )

    assert features["_merge"].eq("both").all(), (
        "Some snapshot records have no matching listing."
    )

    # Verify that host IDs are consistent across both datasets.
    assert features["host_id"].eq(features["host_id_listing"]).all(), (
        "Host IDs are inconsistent between snapshots and listings."
    )

    # Remove the duplicate host ID and merge indicator.
    features = features.drop(columns=["host_id_listing", "_merge"])

    # 3. Construct the five agreed features.
    features = construct_calendar_features(features)

    # 4. Retain the 20 model features, four identification and date
    # columns, and the booking target.
    model_features = [
        "country",
        "area",
        "capacity",
        "bedrooms",
        "bathrooms",
        "property_type",
        "amenity_count",
        "has_kitchen",
        "has_parking",
        "has_air_conditioning",
        "has_heating",
        "has_washing_machine",
        "has_pool",
        "has_hot_tub",
        "rate_eur",
        "days_from_snapshot_to_rental_night",
        "day_of_week_of_rental_night",
        "month_of_rental_night",
        "rental_night_is_weekend",
        "day_of_week_of_snapshot"
    ]

    identification_columns = [
        "listing_id",
        "host_id",
        "snapshot_date",
        "night"
    ]

    features = features[
        identification_columns +
        model_features +
        ["booked_within_7_days"]
    ].copy()

    # 5. Verify the feature dataset.

    # Verify that no snapshot records were lost or duplicated.
    assert len(features) == original_count, (
        "The number of snapshot records has changed."
    )

    assert not features.duplicated(
        subset=["listing_id", "snapshot_date", "night"]
    ).any(), "Duplicate snapshot records found."

    # Verify that all five constructed features have valid values.
    assert features["days_from_snapshot_to_rental_night"].gt(0).all(), (
        "Invalid days from snapshot to rental night."
    )

    assert features["day_of_week_of_rental_night"].between(0, 6).all(), (
        "Invalid day of week of rental night."
    )

    assert features["month_of_rental_night"].between(1, 12).all(), (
        "Invalid month of rental night."
    )

    assert features["rental_night_is_weekend"].isin([0, 1]).all(), (
        "Invalid rental night weekend indicator."
    )

    assert features["day_of_week_of_snapshot"].between(0, 6).all(), (
        "Invalid day of week of snapshot."
    )

    # Verify that the booking target remains unchanged.
    assert features["booked_within_7_days"].equals(
        original_target.reset_index(drop=True)
    ), "The booking target has changed."

    # Verify that the output contains exactly 25 columns.
    assert features.shape[1] == 25, (
        "Unexpected number of columns in the feature dataset."
    )

    # 6. Save the feature dataset without modifying the input datasets.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(OUTPUT, index=False)

    # 7. Report the dataset dimensions, missing values across model
    # features, and booking rate.
    print("Feature engineering completed.")

    print("\nFeature dataset dimensions:")
    print(f"Number of snapshot records: {len(features):,}")
    print(f"Number of columns: {features.shape[1]}")
    print(f"Number of model features: {len(model_features)}")

    print("\nMissing values by model feature (will be handled in preprocessing):")
    print(features[model_features].isna().sum().to_string())

    print(f"\nBooking rate: {features['booked_within_7_days'].mean() * 100:.2f}%")

    print(f"\nFeature dataset saved to: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()