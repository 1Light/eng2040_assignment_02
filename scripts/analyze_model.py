import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    log_loss,
    brier_score_loss,
    roc_auc_score,
    average_precision_score,
)

from training_utils import calculate_file_hash, get_environment

from evaluate_model import (
    TARGET_COLUMN,
    IDENTIFYING_COLUMNS,
    PREDICTORS,
    PREDICTOR_COLORS,
    calculate_metrics,
)


DATA_DIR = Path("data/splits")
RESULTS_DIR = Path("results")

EVALUATION_DIR = RESULTS_DIR / "evaluation"
ANALYSIS_DIR = RESULTS_DIR / "analysis"

LEARNING_CURVES_DIR = ANALYSIS_DIR / "learning_curves"
CALIBRATION_DIR = ANALYSIS_DIR / "calibration"
SUBGROUP_DIR = ANALYSIS_DIR / "subgroup"

PRICE_COLUMN = "rate_eur"
DAYS_COLUMN = "days_from_snapshot_to_rental_night"
DAY_OF_WEEK_COLUMN = "day_of_week_of_rental_night"

CALIBRATION_BUCKETS = 10

TUNING_CONFIGURATIONS = [
    f"config_{number:02d}" for number in range(1, 9)
]

TUNING_SEEDS = [42, 43]
FINAL_SEEDS = [100, 101, 102]

SUBGROUP_PREDICTORS = [
    "constant_probability",
    "logistic_probability",
    "mlp_seed_100_probability",
]

WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

# 1. Load and verify the required inputs.


def load_inputs():
    datasets = {}
    dataset_references = {}

    for split in ["train", "validation", "test"]:
        path = DATA_DIR / f"{split}.parquet"
        dataset = pd.read_parquet(path)

        assert dataset[TARGET_COLUMN].isin([0, 1]).all()
        assert not dataset.duplicated(IDENTIFYING_COLUMNS).any()

        datasets[split] = dataset

        dataset_references[split] = {
            "path": str(path),
            "sha256": calculate_file_hash(path),
            "num_records": len(dataset),
        }

        print(f"{split.capitalize()} records: {len(dataset):,}")

    # Load the existing evaluation configuration and test predictions.
    evaluation_config_path = (
        EVALUATION_DIR / "evaluation_config.json"
    )

    predictions_path = (
        EVALUATION_DIR / "test_predictions.parquet"
    )

    with open(evaluation_config_path) as file:
        evaluation_config = json.load(file)

    predictions = pd.read_parquet(predictions_path)

    expected_columns = (
        IDENTIFYING_COLUMNS
        + [TARGET_COLUMN]
        + list(PREDICTORS.keys())
    )

    assert predictions.columns.tolist() == expected_columns
    assert not predictions.duplicated(IDENTIFYING_COLUMNS).any()
    assert predictions[TARGET_COLUMN].isin([0, 1]).all()

    # Verify that the saved predictions correspond to the test records.
    test_identifiers = datasets["test"][
        IDENTIFYING_COLUMNS + [TARGET_COLUMN]
    ].reset_index(drop=True)

    prediction_identifiers = predictions[
        IDENTIFYING_COLUMNS + [TARGET_COLUMN]
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        test_identifiers,
        prediction_identifiers,
        check_dtype=False,
    )

    assert len(predictions) == len(datasets["test"])

    expected_test_records = evaluation_config[
        "inputs"
    ]["datasets"]["test"]["num_records"]

    assert len(predictions) == expected_test_records

    assert (
        evaluation_config["settings"]["deployment_model"]
        == "mlp_seed_100"
    )

    for column in PREDICTORS:
        probabilities = predictions[column].to_numpy()

        assert np.isfinite(probabilities).all()
        assert ((probabilities >= 0) & (probabilities <= 1)).all()

    # Verify the training booking rate used by the constant baseline.
    training_booking_rate = datasets["train"][TARGET_COLUMN].mean()

    assert np.isclose(
        training_booking_rate,
        evaluation_config["settings"]["constant_probability"],
    )

    assert np.allclose(
        predictions["constant_probability"],
        training_booking_rate,
    )

    # Load the hyperparameter tuning summary.
    tuning_summary_path = (
        RESULTS_DIR / "tuning" / "tuning_summary.csv"
    )

    tuning_summary = pd.read_csv(tuning_summary_path)

    assert set(tuning_summary["configuration_id"]) == set(
        TUNING_CONFIGURATIONS
    )

    assert tuning_summary["configuration_id"].is_unique

    # Load all 19 training histories.
    histories = {}
    history_references = []

    for configuration in TUNING_CONFIGURATIONS:
        for seed in TUNING_SEEDS:
            path = (
                RESULTS_DIR
                / "tuning"
                / configuration
                / f"seed_{seed}"
                / "history.csv"
            )

            histories[(configuration, seed)] = pd.read_csv(path)

            history_references.append({
                "stage": "tuning",
                "configuration_id": configuration,
                "seed": seed,
                "path": str(path),
                "sha256": calculate_file_hash(path),
            })

    for seed in FINAL_SEEDS:
        path = (
            RESULTS_DIR
            / "training"
            / f"seed_{seed}"
            / "history.csv"
        )

        histories[("final", seed)] = pd.read_csv(path)

        history_references.append({
            "stage": "final_training",
            "seed": seed,
            "path": str(path),
            "sha256": calculate_file_hash(path),
        })

    assert len(histories) == 19

    # Verify the required learning curve columns.
    for history in histories.values():
        required_columns = [
            "epoch",
            "train_log_loss",
            "validation_log_loss",
        ]

        assert not history.empty
        assert set(required_columns).issubset(history.columns)
        assert history["epoch"].is_unique
        assert history["epoch"].is_monotonic_increasing

        assert np.isfinite(
            history[required_columns].to_numpy()
        ).all()

    input_references = {
        "datasets": dataset_references,
        "evaluation_artifacts": {
            "evaluation_config": {
                "path": str(evaluation_config_path),
                "sha256": calculate_file_hash(
                    evaluation_config_path
                ),
            },
            "test_predictions": {
                "path": str(predictions_path),
                "sha256": calculate_file_hash(predictions_path),
                "num_records": len(predictions),
            },
        },
        "tuning_summary": {
            "path": str(tuning_summary_path),
            "sha256": calculate_file_hash(tuning_summary_path),
        },
        "training_histories": history_references,
    }

    print(f"Verified test predictions: {predictions.shape}")
    print(f"Loaded training histories: {len(histories)}")

    return (
        datasets,
        predictions,
        histories,
        tuning_summary,
        input_references,
    )


# 2. Perform learning curve analysis.


def plot_training_history(ax, history, seed, linestyle="-"):
    ax.plot(
        history["epoch"],
        history["train_log_loss"],
        color="tab:blue",
        linestyle=linestyle,
        label=f"Train (Seed {seed})",
    )

    ax.plot(
        history["epoch"],
        history["validation_log_loss"],
        color="tab:orange",
        linestyle=linestyle,
        label=f"Validation (Seed {seed})",
    )

    # Mark the epoch with the lowest validation Log Loss.
    best_epoch = history.loc[
        history["validation_log_loss"].idxmin()
    ]

    ax.scatter(
        best_epoch["epoch"],
        best_epoch["validation_log_loss"],
        color="tab:orange",
        edgecolor="black",
        s=50,
        zorder=5,
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Log Loss")
    ax.grid(alpha=0.2)


def analyze_learning_curves(histories, tuning_summary):

    # Generate eight subplots for the hyperparameter configurations.
    fig, axes = plt.subplots(
        4,
        2,
        figsize=(15, 18),
        sharey=True,
    )

    for ax, configuration in zip(
        axes.flatten(),
        TUNING_CONFIGURATIONS,
    ):
        configuration_settings = tuning_summary.loc[
            tuning_summary["configuration_id"] == configuration
        ].iloc[0]

        for seed, linestyle in zip(TUNING_SEEDS, ["-", "--"]):
            history = histories[(configuration, seed)]

            plot_training_history(
                ax,
                history,
                seed,
                linestyle,
            )

        ax.set_title(
            f"{configuration}\n"
            f"Hidden layers: {configuration_settings['hidden_layers']}, "
            f"LR: {configuration_settings['learning_rate']:.4g}, "
            f"WD: {configuration_settings['weight_decay']:.4g}",
            fontsize=10,
        )

        ax.legend(fontsize=8)

    fig.suptitle(
        "Hyperparameter Tuning Learning Curves",
        fontsize=16,
    )

    fig.tight_layout()

    fig.savefig(
        LEARNING_CURVES_DIR / "tuning_learning_curves.png",
        dpi=300,
    )

    plt.close(fig)

    # Generate three subplots for the final training seeds.
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 5),
        sharey=True,
    )

    for ax, seed in zip(axes, FINAL_SEEDS):
        history = histories[("final", seed)]

        plot_training_history(ax, history, seed)

        title = f"Seed {seed}"

        if seed == 100:
            title += " (Deployment Model)"

        ax.set_title(title)
        ax.legend(fontsize=9)

    fig.suptitle(
        "Final Training Learning Curves",
        fontsize=16,
    )

    fig.tight_layout()

    fig.savefig(
        LEARNING_CURVES_DIR / "training_learning_curves.png",
        dpi=300,
    )

    plt.close(fig)

    print("\nLearning curve analysis completed.")
    print("Training histories analyzed: 19")
    print("Learning curve figures generated: 2")


# 3. Perform probability calibration analysis.


def analyze_calibration(predictions):
    calibration_rows = []

    fig, ax = plt.subplots(figsize=(9, 7))

    for column, name in PREDICTORS.items():
        model_predictions = predictions[
            [TARGET_COLUMN, column]
        ].copy()

        # Keep identical constant predictions in a single bucket.
        if model_predictions[column].nunique() == 1:
            model_predictions["bucket"] = 0

        else:
            model_predictions["bucket"] = pd.qcut(
                model_predictions[column],
                q=CALIBRATION_BUCKETS,
                labels=False,
                duplicates="drop",
            )

            # Handle the case where all quantile boundaries coincide.
            if model_predictions["bucket"].isna().all():
                model_predictions["bucket"] = 0

        assert model_predictions["bucket"].notna().all()

        # Calculate predicted and observed booking rates per bucket.
        bucket_statistics = (
            model_predictions
            .groupby("bucket", sort=True)
            .agg(
                num_records=(TARGET_COLUMN, "size"),
                mean_predicted_probability=(column, "mean"),
                actual_booking_rate=(TARGET_COLUMN, "mean"),
            )
            .reset_index()
        )

        bucket_statistics["bucket"] = (
            np.arange(len(bucket_statistics)) + 1
        )

        bucket_statistics.insert(0, "predictor", column)

        assert bucket_statistics["num_records"].sum() == len(
            predictions
        )

        calibration_rows.append(bucket_statistics)

        # Plot each model's calibration results in the same figure.
        ax.plot(
            bucket_statistics["mean_predicted_probability"],
            bucket_statistics["actual_booking_rate"],
            color=PREDICTOR_COLORS[column],
            label=name,
            marker="o",
            markersize=5,
            linewidth=(
                3 if column == "mlp_seed_100_probability" else 1.8
            ),
            linestyle=(
                "None" if len(bucket_statistics) == 1 else "-"
            ),
        )

        print(
            f"{name}: "
            f"{len(bucket_statistics)} calibration buckets"
        )

    calibration_results = pd.concat(
        calibration_rows,
        ignore_index=True,
    )

    # Add the perfect calibration reference line.
    maximum_probability = max(
        calibration_results["mean_predicted_probability"].max(),
        calibration_results["actual_booking_rate"].max(),
    )

    axis_limit = min(
        1.0,
        max(0.1, maximum_probability * 1.1),
    )

    ax.plot(
        [0, axis_limit],
        [0, axis_limit],
        linestyle="--",
        color="black",
        alpha=0.6,
        label="Perfect Calibration",
    )

    ax.set_title("Probability Calibration — Test Dataset")
    ax.set_xlabel("Mean Predicted Booking Probability")
    ax.set_ylabel("Actual Booking Rate")
    ax.set_xlim(0, axis_limit)
    ax.set_ylim(0, axis_limit)
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        CALIBRATION_DIR / "calibration_curve.png",
        dpi=300,
    )

    plt.close(fig)

    calibration_results.to_csv(
        CALIBRATION_DIR / "calibration_results.csv",
        index=False,
    )

    print("\nProbability calibration analysis completed.")
    print(f"Calibration results: {calibration_results.shape}")


# 4. Perform subgroup analysis.


def calculate_subgroup_metrics(labels, probabilities):

    # Use the same evaluation metrics when both classes are present.
    if len(np.unique(labels)) == 2:
        return calculate_metrics(labels, probabilities)

    # Handle mathematically undefined metrics in single-class groups.
    return {
        "log_loss": float(
            log_loss(labels, probabilities, labels=[0, 1])
        ),
        "brier_score": float(
            brier_score_loss(labels, probabilities)
        ),
        "roc_auc": np.nan,
        "average_precision": (
            float(average_precision_score(labels, probabilities))
            if np.sum(labels) > 0
            else np.nan
        ),
    }


def plot_subgroup_metrics(
    subgroup_results,
    subgroup_order,
    title,
    x_label,
    filename,
):
    fig, ax = plt.subplots(figsize=(12, 6))

    positions = np.arange(len(subgroup_order))
    bar_width = 0.36

    # Compare observed booking rates with the deployed model's
    # mean predicted probabilities for the same test records.
    model_results = (
        subgroup_results[
            subgroup_results["predictor"] == "mlp_seed_100_probability"
        ]
        .set_index("subgroup")
        .reindex(subgroup_order)
    )

    ax.bar(
        positions - bar_width / 2,
        model_results["actual_booking_rate"] * 100,
        width=bar_width,
        color="tab:gray",
        label="Actual Booking Rate",
    )

    ax.bar(
        positions + bar_width / 2,
        model_results["mean_predicted_probability"] * 100,
        width=bar_width,
        color=PREDICTOR_COLORS["mlp_seed_100_probability"],
        label="Mean Predicted Booking Probability (Seed 100)",
    )

    # Display subgroup sizes directly on the X-axis.
    subgroup_counts = (
        subgroup_results
        .drop_duplicates("subgroup")
        .set_index("subgroup")["num_records"]
    )

    tick_labels = [
        f"{subgroup}\n(n = {subgroup_counts[subgroup]:,})"
        for subgroup in subgroup_order
    ]

    ax.set_xticks(positions)
    ax.set_xticklabels(tick_labels, fontsize=9)

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Booking Rate / Probability (%)")
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        SUBGROUP_DIR / filename,
        dpi=300,
    )

    plt.close(fig)


def analyze_subgroups(datasets, predictions):
    train = datasets["train"]
    test = datasets["test"].reset_index(drop=True)

    # Define price boundaries using the training dataset only.
    price_quartiles = (
        train[PRICE_COLUMN]
        .quantile([0.25, 0.50, 0.75])
        .tolist()
    )

    assert len(set(price_quartiles)) == 3, (
        "Price quartile boundaries must be distinct."
    )

    q1, q2, q3 = price_quartiles

    price_labels = [
        f"≤ €{q1:.2f}",
        f"€{q1:.2f}–€{q2:.2f}",
        f"€{q2:.2f}–€{q3:.2f}",
        f"> €{q3:.2f}",
    ]

    price_boundaries = [
        -np.inf,
        q1,
        q2,
        q3,
        np.inf,
    ]

    # Define the days-from-snapshot groups.
    days_boundaries = [0, 7, 14, 30, 60, np.inf]

    days_labels = [
        "1–7 days",
        "8–14 days",
        "15–30 days",
        "31–60 days",
        "61+ days",
    ]

    # Attach the original feature values to the verified predictions.
    subgroup_data = predictions.reset_index(drop=True).copy()

    subgroup_data["listing_country"] = test["country"]

    subgroup_data["property_type"] = test["property_type"]

    subgroup_data["advertised_nightly_price_eur"] = pd.cut(
        test[PRICE_COLUMN],
        bins=price_boundaries,
        labels=price_labels,
        right=True,
    )

    subgroup_data[DAYS_COLUMN] = pd.cut(
        test[DAYS_COLUMN],
        bins=days_boundaries,
        labels=days_labels,
        right=True,
    )

    weekday_mapping = dict(enumerate(WEEKDAYS))

    subgroup_data[DAY_OF_WEEK_COLUMN] = (
        test[DAY_OF_WEEK_COLUMN].map(weekday_mapping)
    )

    # Define the subgroup dimensions and their display order.
    subgroup_definitions = {
        "listing_country": {
            "title": "Listing Country",
            "order": sorted(
                subgroup_data["listing_country"].unique()
            ),
        },
        "property_type": {
            "title": "Property Type",
            "order": ["apartment", "house", "other", "unknown"],
        },
        "advertised_nightly_price_eur": {
            "title": "Advertised Nightly Price (EUR)",
            "order": price_labels,
        },
        DAYS_COLUMN: {
            "title": "Days from Snapshot to Rental Night",
            "order": days_labels,
        },
        DAY_OF_WEEK_COLUMN: {
            "title": "Day of Week of Rental Night",
            "order": WEEKDAYS,
        },
    }

    all_subgroup_results = []

    for dimension, definition in subgroup_definitions.items():
        assert subgroup_data[dimension].notna().all()

        assert set(subgroup_data[dimension].unique()).issubset(
            definition["order"]
        )

        dimension_rows = []
        observed_subgroups = []

        # Calculate metrics for every subgroup represented in the test set.
        for subgroup in definition["order"]:
            group = subgroup_data[
                subgroup_data[dimension] == subgroup
            ]

            if group.empty:
                continue

            observed_subgroups.append(subgroup)

            labels = group[TARGET_COLUMN].to_numpy()

            for predictor in SUBGROUP_PREDICTORS:
                probabilities = group[predictor].to_numpy()

                metrics = calculate_subgroup_metrics(
                    labels,
                    probabilities,
                )

                dimension_rows.append({
                    "dimension": dimension,
                    "subgroup": subgroup,
                    "predictor": predictor,
                    "num_records": len(group),
                    "num_positive_labels": int(labels.sum()),
                    "actual_booking_rate": float(labels.mean()),
                    "mean_predicted_probability": float(
                        probabilities.mean()
                    ),
                    **metrics,
                })

        dimension_results = pd.DataFrame(dimension_rows)

        # Verify that each predictor covers all test records.
        record_counts = (
            dimension_results
            .groupby("predictor")["num_records"]
            .sum()
        )

        assert (record_counts == len(test)).all()

        all_subgroup_results.append(dimension_results)

        plot_subgroup_metrics(
            dimension_results,
            observed_subgroups,
            title=f"Actual vs. Predicted Booking Rates by {definition['title']}",
            x_label=definition["title"],
            filename=f"subgroup_{dimension}.png",
        )

        print(
            f"{definition['title']}: "
            f"{len(observed_subgroups)} subgroups"
        )

    subgroup_results = pd.concat(
        all_subgroup_results,
        ignore_index=True,
    )

    subgroup_results.to_csv(
        SUBGROUP_DIR / "subgroup_metrics.csv",
        index=False,
    )

    print("\nSubgroup analysis completed.")
    print(f"Subgroup results: {subgroup_results.shape}")

    print("\nTraining advertised nightly price quartiles:")
    print(f"25th percentile: EUR {q1:.2f}")
    print(f"50th percentile: EUR {q2:.2f}")
    print(f"75th percentile: EUR {q3:.2f}")

    # Return the subgroup settings for reproducibility.
    return {
        "predictors": SUBGROUP_PREDICTORS,
        "dimensions": subgroup_definitions,
        "advertised_nightly_price_quartiles_eur": {
            "25th_percentile": q1,
            "50th_percentile": q2,
            "75th_percentile": q3,
        },
        "days_from_snapshot_to_rental_night_groups": days_labels,
        "price_interval_convention": "right_closed",
        "days_interval_convention": "right_closed",
        "display_subgroup_sample_sizes": True,
        "plot_predictor": "mlp_seed_100_probability",
        "plot_metrics": ["actual_booking_rate", "mean_predicted_probability"],
        "plot_unit": "percentage",
        "undefined_metrics": "missing_values",
    }


# 5. Save the analysis configuration and results.


def main():

    # Create the approved analysis directories.
    for directory in [
        LEARNING_CURVES_DIR,
        CALIBRATION_DIR,
        SUBGROUP_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    print("Loading and verifying analysis inputs...")

    (
        datasets,
        predictions,
        histories,
        tuning_summary,
        input_references,
    ) = load_inputs()

    print("\nPerforming learning curve analysis...")
    analyze_learning_curves(histories, tuning_summary)

    print("\nPerforming probability calibration analysis...")
    analyze_calibration(predictions)

    print("\nPerforming subgroup analysis...")
    subgroup_settings = analyze_subgroups(
        datasets,
        predictions,
    )

    # Record the settings and inputs used for all three analyses.
    analysis_config = {
        "inputs": input_references,
        "settings": {
            "learning_curves": {
                "tuning_configurations": (
                    tuning_summary[
                        [
                            "configuration_id",
                            "hidden_layers",
                            "learning_rate",
                            "weight_decay",
                        ]
                    ].to_dict(orient="records")
                ),
                "tuning_seeds": TUNING_SEEDS,
                "final_training_seeds": FINAL_SEEDS,
                "metric": "log_loss",
                "mark_best_validation_epoch": True,
            },
            "calibration": {
                "predictors": list(PREDICTORS.keys()),
                "binning_strategy": "quantile",
                "num_buckets": CALIBRATION_BUCKETS,
                "duplicate_quantile_boundaries": "drop",
                "constant_predictions": "single_bucket",
            },
            "subgroup": subgroup_settings,
        },
        "environment": {
            **get_environment(torch.device("cpu")),
            "matplotlib": matplotlib.__version__,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    with open(ANALYSIS_DIR / "analysis_config.json", "w") as file:
        json.dump(analysis_config, file, indent=4)

    # Verify that all expected analysis artifacts were generated.
    expected_artifacts = [
        ANALYSIS_DIR / "analysis_config.json",
        LEARNING_CURVES_DIR / "tuning_learning_curves.png",
        LEARNING_CURVES_DIR / "training_learning_curves.png",
        CALIBRATION_DIR / "calibration_results.csv",
        CALIBRATION_DIR / "calibration_curve.png",
        SUBGROUP_DIR / "subgroup_metrics.csv",
        SUBGROUP_DIR / "subgroup_listing_country.png",
        SUBGROUP_DIR / "subgroup_property_type.png",
        SUBGROUP_DIR / "subgroup_advertised_nightly_price_eur.png",
        SUBGROUP_DIR / (
            "subgroup_days_from_snapshot_to_rental_night.png"
        ),
        SUBGROUP_DIR / (
            "subgroup_day_of_week_of_rental_night.png"
        ),
    ]

    print("\nAnalysis artifacts saved:")

    for path in expected_artifacts:
        assert path.is_file()
        assert path.stat().st_size > 0

        print(path)

    print(f"\nTotal analysis artifacts: {len(expected_artifacts)}")
    print("Analysis completed successfully.")


if __name__ == "__main__":
    main()