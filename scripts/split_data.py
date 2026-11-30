from pathlib import Path
import json

import pandas as pd


# 1. Load the feature dataset and record the original number
# of snapshot records.
ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/features/snapshots.parquet"
OUTPUT = ROOT / "data/splits"

features = pd.read_parquet(INPUT)
original_count = len(features)


# 2. Extract and sort unique snapshot dates chronologically,
# and identify missing snapshot dates.
snapshot_dates = pd.DatetimeIndex(
    features["snapshot_date"].unique()
).sort_values()

calendar_dates = pd.date_range(
    start=snapshot_dates.min(),
    end=snapshot_dates.max(),
    freq="D"
)

missing_snapshot_dates = calendar_dates.difference(snapshot_dates)


# 3. Account for the two seven-day separations and calculate
# the approximate 70/15/15 allocation.
separation_days = 7

estimated_retained_date_count = (
    len(snapshot_dates) - 2 * separation_days
)

assert estimated_retained_date_count >= 3, (
    "Insufficient snapshot dates for the three splits."
)

train_date_count = round(estimated_retained_date_count * 0.70)
validation_date_count = round(estimated_retained_date_count * 0.15)


# 4. Determine the split boundaries by assigning snapshot dates
# chronologically and using calendar days for the excluded intervals.

# Assign the earliest observed snapshot dates to training.
train_dates = snapshot_dates[:train_date_count]

# Determine the training-validation excluded seven-day interval.
train_validation_excluded_dates = pd.date_range(
    start=train_dates.max() + pd.Timedelta(days=1),
    periods=separation_days,
    freq="D"
)

# Identify the observed snapshot dates available after the first interval.
remaining_dates = snapshot_dates[
    snapshot_dates > train_validation_excluded_dates.max()
]

# Assign the next observed snapshot dates to validation.
validation_dates = remaining_dates[:validation_date_count]

# Determine the validation-testing excluded seven-day interval.
validation_test_excluded_dates = pd.date_range(
    start=validation_dates.max() + pd.Timedelta(days=1),
    periods=separation_days,
    freq="D"
)

# Assign all remaining observed snapshot dates to testing.
test_dates = snapshot_dates[
    snapshot_dates > validation_test_excluded_dates.max()
]

# Calculate the actual number of retained observed snapshot dates.
retained_date_count = (
    len(train_dates) +
    len(validation_dates) +
    len(test_dates)
)

excluded_observed_dates = snapshot_dates.intersection(
    train_validation_excluded_dates.union(
        validation_test_excluded_dates
    )
)


# 5. Create the three splits by filtering snapshot records
# according to their assigned snapshot dates.
train = features[
    features["snapshot_date"].isin(train_dates)
].copy()

validation = features[
    features["snapshot_date"].isin(validation_dates)
].copy()

test = features[
    features["snapshot_date"].isin(test_dates)
].copy()

# Count the snapshot records excluded by each seven-day separation.
train_validation_excluded_count = features[
    "snapshot_date"
].isin(train_validation_excluded_dates).sum()

validation_test_excluded_count = features[
    "snapshot_date"
].isin(validation_test_excluded_dates).sum()

total_excluded_count = (
    train_validation_excluded_count +
    validation_test_excluded_count
)


# 6. Verify the splits.

# Verify that all three splits contain snapshot dates.
assert min(
    len(train_dates),
    len(validation_dates),
    len(test_dates)
) > 0, "One or more splits contain no snapshot dates."

# Verify that the allocated training and validation date counts are correct.
assert len(train_dates) == train_date_count
assert len(validation_dates) == validation_date_count

# Verify chronological ordering.
assert train_dates.max() < validation_dates.min()
assert validation_dates.max() < test_dates.min()

# Verify that no snapshot date belongs to multiple splits.
assert train_dates.intersection(validation_dates).empty
assert train_dates.intersection(test_dates).empty
assert validation_dates.intersection(test_dates).empty

# Verify that each excluded interval contains exactly seven calendar days.
assert len(train_validation_excluded_dates) == separation_days
assert len(validation_test_excluded_dates) == separation_days

# Verify that consecutive splits are separated by at least
# seven calendar days.
assert (
    validation_dates.min() - train_dates.max()
).days >= separation_days + 1, (
    "Insufficient separation between training and validation."
)

assert (
    test_dates.min() - validation_dates.max()
).days >= separation_days + 1, (
    "Insufficient separation between validation and testing."
)

# Verify that all original observed snapshot dates are accounted for.
assert (
    retained_date_count + len(excluded_observed_dates)
) == len(snapshot_dates), (
    "Not all original snapshot dates are accounted for."
)

# Verify that all original snapshot records are accounted for.
assert (
    len(train) + len(validation) + len(test) + total_excluded_count
) == original_count, (
    "Not all original snapshot records are accounted for."
)

# Verify that every split contains both positive and negative labels.
for split_name, dataset in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test)
]:
    assert set(dataset["booked_within_7_days"].unique()) == {0, 1}, (
        f"{split_name} split does not contain both labels."
    )


# 7. Save the three splits without modifying the original
# feature dataset.
OUTPUT.mkdir(parents=True, exist_ok=True)

train.to_parquet(OUTPUT / "train.parquet", index=False)
validation.to_parquet(OUTPUT / "validation.parquet", index=False)
test.to_parquet(OUTPUT / "test.parquet", index=False)


# 8. Save the splitting strategy, intended split proportions,
# separation duration, split boundaries and excluded date ranges.
split_config = {
    "splitting_strategy": "temporal",
    "intended_split_proportions": {
        "train": 0.70,
        "validation": 0.15,
        "test": 0.15
    },
    "separation_days": separation_days,
    "splits": {
        "train": {
            "first_snapshot_date": str(train_dates.min().date()),
            "last_snapshot_date": str(train_dates.max().date())
        },
        "validation": {
            "first_snapshot_date": str(validation_dates.min().date()),
            "last_snapshot_date": str(validation_dates.max().date())
        },
        "test": {
            "first_snapshot_date": str(test_dates.min().date()),
            "last_snapshot_date": str(test_dates.max().date())
        }
    },
    "excluded_intervals": {
        "train_validation": {
            "first_excluded_calendar_date": str(
                train_validation_excluded_dates.min().date()
            ),
            "last_excluded_calendar_date": str(
                train_validation_excluded_dates.max().date()
            )
        },
        "validation_test": {
            "first_excluded_calendar_date": str(
                validation_test_excluded_dates.min().date()
            ),
            "last_excluded_calendar_date": str(
                validation_test_excluded_dates.max().date()
            )
        }
    }
}

with open(OUTPUT / "split_config.json", "w") as file:
    json.dump(split_config, file, indent=4)


# 9. Report the splitting results.
print("Data splitting completed.")

print("\nOverall dataset:")
print(f"Number of original snapshot records: {original_count:,}")
print(f"First snapshot date: {snapshot_dates.min().date()}")
print(f"Last snapshot date: {snapshot_dates.max().date()}")
print(f"Number of calendar dates: {len(calendar_dates)}")
print(f"Number of observed snapshot dates: {len(snapshot_dates)}")
print(f"Number of missing snapshot dates: {len(missing_snapshot_dates)}")

print("\nMissing snapshot dates:")
for missing_date in missing_snapshot_dates:
    print(missing_date.date())

print("\nSplit allocation:")
print(f"Number of calendar days reserved for separation: {2 * separation_days}")
print(f"Number of excluded observed snapshot dates: {len(excluded_observed_dates)}")
print(f"Number of retained observed snapshot dates: {retained_date_count}")
print(f"Number of retained snapshot records: {original_count - total_excluded_count:,}")

# Report the agreed statistics for each split.
for split_name, dataset in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test)
]:
    print(f"\n{split_name} split:")
    print(f"First snapshot date: {dataset['snapshot_date'].min().date()}")
    print(f"Last snapshot date: {dataset['snapshot_date'].max().date()}")
    print(f"Number of unique snapshot dates: {dataset['snapshot_date'].nunique()}")
    print(f"Percentage of retained snapshot dates: {dataset['snapshot_date'].nunique() / retained_date_count * 100:.2f}%")
    print(f"Number of snapshot records: {len(dataset):,}")
    print(f"Number of unique listings: {dataset['listing_id'].nunique():,}")
    print(f"Number of snapshot records with a positive label (1): {(dataset['booked_within_7_days'] == 1).sum():,}")
    print(f"Number of snapshot records with a negative label (0): {(dataset['booked_within_7_days'] == 0).sum():,}")
    print(f"Booking rate: {dataset['booked_within_7_days'].mean() * 100:.2f}%")

# Report the training-validation excluded seven-day interval.
print("\nTraining-Validation Excluded 7-Day Interval:")
print(f"First excluded calendar date: {train_validation_excluded_dates.min().date()}")
print(f"Last excluded calendar date: {train_validation_excluded_dates.max().date()}")
print(f"Number of excluded observed snapshot dates: {len(snapshot_dates.intersection(train_validation_excluded_dates))}")
print(f"Number of excluded snapshot records: {train_validation_excluded_count:,}")

# Report the validation-testing excluded seven-day interval.
print("\nValidation-Testing Excluded 7-Day Interval:")
print(f"First excluded calendar date: {validation_test_excluded_dates.min().date()}")
print(f"Last excluded calendar date: {validation_test_excluded_dates.max().date()}")
print(f"Number of excluded observed snapshot dates: {len(snapshot_dates.intersection(validation_test_excluded_dates))}")
print(f"Number of excluded snapshot records: {validation_test_excluded_count:,}")

print(f"\nTotal number of excluded snapshot records: {total_excluded_count:,}")

print(f"\nSplit datasets saved to: {OUTPUT.relative_to(ROOT)}")
print(f"Split configuration saved to: {(OUTPUT / 'split_config.json').relative_to(ROOT)}")