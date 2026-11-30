import json
from pathlib import Path

import pandas as pd


# Step 2: Define the feature groups.
IMPUTATION_FEATURES = [
    "capacity",
    "bedrooms",
    "bathrooms",
]

NUMERICAL_FEATURES = [
    "capacity",
    "bedrooms",
    "bathrooms",
    "amenity_count",
    "rate_eur",
    "days_from_snapshot_to_rental_night",
]

CATEGORICAL_FEATURES = [
    "country",
    "area",
    "property_type",
    "day_of_week_of_rental_night",
    "month_of_rental_night",
    "day_of_week_of_snapshot",
]

BINARY_FEATURES = [
    "has_kitchen",
    "has_parking",
    "has_air_conditioning",
    "has_heating",
    "has_washing_machine",
    "has_pool",
    "has_hot_tub",
    "rental_night_is_weekend",
]

METADATA_COLUMNS = [
    "listing_id",
    "host_id",
    "snapshot_date",
    "night",
]

TARGET_COLUMN = "booked_within_7_days"


def fit_preprocessing(train):
    """Fit preprocessing parameters using only the training dataset."""

    # Step 3: Calculate median imputation parameters using unique training listings.
    training_listings = train.drop_duplicates(subset="listing_id")

    medians = {
        feature: float(training_listings[feature].median())
        for feature in IMPUTATION_FEATURES
    }

    assert all(pd.notna(value) for value in medians.values()), (
        "Unable to calculate all training medians."
    )

    # Step 4: Determine country and property type categories.
    country_categories = sorted(
        set(training_listings["country"].dropna()) | {"unknown"}
    )

    property_type_categories = sorted(
        set(training_listings["property_type"].dropna()) | {"unknown"}
    )

    # Determine individual and rare area categories using unique training listings.
    area_counts = training_listings["area"].value_counts()
    area_counts = area_counts.drop("unknown", errors="ignore")

    individual_areas = sorted(area_counts[area_counts >= 3].index.tolist())
    rare_areas = sorted(area_counts[area_counts < 3].index.tolist())

    area_categories = individual_areas + ["rare_area", "unknown"]

    # Define all categorical encoding categories.
    categorical_categories = {
        "country": country_categories,
        "area": area_categories,
        "property_type": property_type_categories,
        "day_of_week_of_rental_night": list(range(7)),
        "month_of_rental_night": list(range(1, 13)),
        "day_of_week_of_snapshot": list(range(7)),
    }

    # Step 5: Apply median imputation before fitting numerical scaling parameters.
    training_numerical = train[NUMERICAL_FEATURES].copy()
    training_numerical = training_numerical.fillna(medians)

    means = {}
    standard_deviations = {}

    for feature in NUMERICAL_FEATURES:
        means[feature] = float(training_numerical[feature].mean())

        standard_deviation = float(
            training_numerical[feature].std(ddof=0)
        )

        standard_deviations[feature] = (
            standard_deviation if standard_deviation != 0 else 1.0
        )

    # Step 6: Define the exact names and order of the model input features.
    encoded_features = [
        f"{feature}_{category}"
        for feature in CATEGORICAL_FEATURES
        for category in categorical_categories[feature]
    ]

    model_features = (
        NUMERICAL_FEATURES
        + encoded_features
        + BINARY_FEATURES
    )

    # Collect all preprocessing parameters for reuse during inference.
    config = {
        "imputation_medians": medians,
        "categorical_categories": categorical_categories,
        "individual_areas": individual_areas,
        "rare_areas": rare_areas,
        "numerical_means": means,
        "numerical_standard_deviations": standard_deviations,
        "model_features": model_features,
    }

    return config


def apply_preprocessing(dataset, config):
    """Apply fitted preprocessing parameters and return model input features."""

    # Step 7: Apply median imputation to numerical features.
    numerical = dataset[NUMERICAL_FEATURES].copy()
    numerical = numerical.fillna(config["imputation_medians"])

    # Standardize numerical features using the saved training parameters.
    for feature in NUMERICAL_FEATURES:
        mean = config["numerical_means"][feature]
        standard_deviation = config["numerical_standard_deviations"][feature]

        numerical[feature] = (
            numerical[feature] - mean
        ) / standard_deviation

    # Copy categorical features before mapping rare and unseen categories.
    categorical = dataset[CATEGORICAL_FEATURES].copy()

    # Map missing and unseen countries and property types to unknown.
    for feature in ["country", "property_type"]:
        known_categories = config["categorical_categories"][feature]

        categorical[feature] = categorical[feature].where(
            categorical[feature].isin(known_categories),
            "unknown",
        )

    # Group known rare areas and map missing or unseen areas to unknown.
    area = categorical["area"].copy()

    known_areas = (
        config["individual_areas"]
        + config["rare_areas"]
        + ["unknown"]
    )

    area = area.where(area.isin(known_areas), "unknown")
    area = area.mask(area.isin(config["rare_areas"]), "rare_area")

    categorical["area"] = area

    # Verify that calendar feature values fall within their defined ranges.
    for feature in [
        "day_of_week_of_rental_night",
        "month_of_rental_night",
        "day_of_week_of_snapshot",
    ]:
        valid_categories = config["categorical_categories"][feature]

        assert categorical[feature].isin(valid_categories).all(), (
            f"Invalid calendar values found in {feature}."
        )

    # One-hot encode categorical features using the saved categories.
    for feature in CATEGORICAL_FEATURES:
        categorical[feature] = pd.Categorical(
            categorical[feature],
            categories=config["categorical_categories"][feature],
        )

    encoded = pd.get_dummies(
        categorical,
        columns=CATEGORICAL_FEATURES,
        dtype="float32",
    )

    # Retain binary features unchanged.
    binary = dataset[BINARY_FEATURES].copy()

    # Combine all model input features in the saved feature order.
    model_inputs = pd.concat(
        [numerical, encoded, binary],
        axis=1,
    )

    model_inputs = model_inputs[config["model_features"]].astype("float32")

    return model_inputs


def main():

    # Step 1: Load the training, validation and testing datasets.
    splits_dir = Path("data/splits")
    output_dir = Path("data/preprocessed")

    datasets = {
        split: pd.read_parquet(splits_dir / f"{split}.parquet")
        for split in ["train", "validation", "test"]
    }

    original_record_counts = {
        split: len(dataset)
        for split, dataset in datasets.items()
    }

    original_targets = {
        split: dataset[TARGET_COLUMN].copy()
        for split, dataset in datasets.items()
    }

    # Steps 3–6: Fit all preprocessing parameters using training data only.
    config = fit_preprocessing(datasets["train"])

    assert len(config["model_features"]) == 67, (
        "Unexpected number of model input features."
    )

    assert len(set(config["model_features"])) == 67, (
        "Duplicate model input feature names found."
    )

    # Step 7: Apply the fitted preprocessing parameters to all three splits.
    preprocessed_datasets = {}

    for split, dataset in datasets.items():
        model_inputs = apply_preprocessing(dataset, config)

        # Retain metadata and booking targets separately from model inputs.
        preprocessed = pd.concat(
            [
                dataset[METADATA_COLUMNS],
                model_inputs,
                dataset[[TARGET_COLUMN]],
            ],
            axis=1,
        )

        preprocessed_datasets[split] = preprocessed

    # Step 8: Verify the preprocessed datasets.
    expected_columns = (
        METADATA_COLUMNS
        + config["model_features"]
        + [TARGET_COLUMN]
    )

    encoded_features = [
        f"{feature}_{category}"
        for feature in CATEGORICAL_FEATURES
        for category in config["categorical_categories"][feature]
    ]

    for split, dataset in preprocessed_datasets.items():
        model_inputs = dataset[config["model_features"]]

        # Verify record counts and uniqueness.
        assert len(dataset) == original_record_counts[split], (
            f"Record count changed in the {split} split."
        )

        assert not dataset.duplicated(
            subset=["listing_id", "snapshot_date", "night"]
        ).any(), f"Duplicate snapshot records found in the {split} split."

        # Verify that metadata and booking targets remain unchanged.
        assert dataset[METADATA_COLUMNS].equals(
            datasets[split][METADATA_COLUMNS]
        ), f"Metadata changed in the {split} split."

        assert dataset[TARGET_COLUMN].equals(original_targets[split]), (
            f"Booking targets changed in the {split} split."
        )

        # Verify that model inputs contain no missing or infinite values.
        assert not model_inputs.isna().any().any(), (
            f"Missing model input values found in the {split} split."
        )

        assert not model_inputs.isin(
            [float("inf"), float("-inf")]
        ).any().any(), f"Infinite values found in the {split} split."

        # Verify that binary and one-hot encoded features contain only 0 or 1.
        assert model_inputs[BINARY_FEATURES + encoded_features].isin(
            [0, 1]
        ).all().all(), f"Invalid binary values found in the {split} split."

        # Verify that the original binary feature values remain unchanged.
        assert (
            model_inputs[BINARY_FEATURES]
            == datasets[split][BINARY_FEATURES]
        ).all().all(), f"Binary feature values changed in the {split} split."

        # Verify that exactly one category is active for each categorical feature.
        for feature in CATEGORICAL_FEATURES:
            feature_columns = [
                f"{feature}_{category}"
                for category in config["categorical_categories"][feature]
            ]

            assert (model_inputs[feature_columns].sum(axis=1) == 1).all(), (
                f"Invalid one-hot encoding for {feature} in the {split} split."
            )

        # Verify the final column count and order.
        assert dataset.shape[1] == 72, (
            f"Unexpected column count in the {split} split."
        )

        assert dataset.columns.tolist() == expected_columns, (
            f"Unexpected column names or order in the {split} split."
        )

    # Step 9: Save the preprocessed datasets and configuration.
    output_dir.mkdir(parents=True, exist_ok=True)

    for split, dataset in preprocessed_datasets.items():
        dataset.to_parquet(
            output_dir / f"{split}.parquet",
            index=False,
        )

    config_path = output_dir / "preprocessing_config.json"

    with config_path.open("w") as file:
        json.dump(config, file, indent=4, allow_nan=False)

    # Step 10: Report the preprocessing results.
    print("\nMEDIAN IMPUTATION")
    print("-" * 60)

    print(
        "Unique training listings:",
        datasets["train"]["listing_id"].nunique(),
    )

    for feature, median in config["imputation_medians"].items():
        print(f"{feature}: {median:.4f}")

    print("\nCATEGORICAL ENCODING")
    print("-" * 60)

    for feature, categories in config["categorical_categories"].items():
        print(f"{feature}: {len(categories)} encoded features")

    print(f"Individual areas: {len(config['individual_areas'])}")
    print(f"Areas grouped into rare_area: {len(config['rare_areas'])}")
    print(f"Total one-hot encoded features: {len(encoded_features)}")

    print("\nNUMERICAL STANDARDIZATION")
    print("-" * 60)

    for feature in NUMERICAL_FEATURES:
        mean = config["numerical_means"][feature]
        standard_deviation = config["numerical_standard_deviations"][feature]

        print(
            f"{feature}: "
            f"mean = {mean:.4f}, "
            f"scaling denominator = {standard_deviation:.4f}"
        )

    print("\nFINAL FEATURE COUNTS")
    print("-" * 60)

    print(f"Standardized numerical features: {len(NUMERICAL_FEATURES)}")
    print(f"One-hot encoded features: {len(encoded_features)}")
    print(f"Unchanged binary features: {len(BINARY_FEATURES)}")
    print(f"Total model input features: {len(config['model_features'])}")
    print(f"Metadata columns: {len(METADATA_COLUMNS)}")
    print("Booking target columns: 1")
    print(f"Total dataset columns: {len(expected_columns)}")

    print("\nPREPROCESSED DATASETS")
    print("-" * 60)

    for split, dataset in preprocessed_datasets.items():
        print(f"\n{split.upper()}")
        print(f"Snapshot records: {len(dataset):,}")
        print(f"Columns: {dataset.shape[1]}")
        print(f"Unique listings: {dataset['listing_id'].nunique():,}")
        print(f"Missing model input values: {dataset[config['model_features']].isna().sum().sum():,}")
        print(f"Positive labels: {int(dataset[TARGET_COLUMN].sum()):,}")
        print(f"Negative labels: {int((dataset[TARGET_COLUMN] == 0).sum()):,}")
        print(f"Booking rate: {dataset[TARGET_COLUMN].mean():.2%}")
        print(f"Saved to: {output_dir / f'{split}.parquet'}")

    print(f"\nPreprocessing configuration saved to: {config_path}")
    print("All preprocessing verification checks passed.")


if __name__ == "__main__":
    main()