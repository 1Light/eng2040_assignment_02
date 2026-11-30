import json
import pickle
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
    roc_curve,
    precision_recall_curve,
)

from model import BookingModel
from training_utils import calculate_file_hash, get_environment


DATA_DIR = Path("data/preprocessed")
RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "evaluation"
PLOTS_DIR = OUTPUT_DIR / "plots"

TARGET_COLUMN = "booked_within_7_days"

IDENTIFYING_COLUMNS = [
    "listing_id",
    "host_id",
    "snapshot_date",
    "night",
]

METRIC_NAMES = [
    "log_loss",
    "brier_score",
    "roc_auc",
    "average_precision",
]

MLP_SEEDS = [100, 101, 102]
DEPLOYMENT_SEED = 100
BATCH_SIZE = 512

PREDICTORS = {
    "constant_probability": "Constant Baseline",
    "logistic_probability": "Logistic Regression",
    "mlp_seed_100_probability": "MLP (Seed 100)",
    "mlp_seed_101_probability": "MLP (Seed 101)",
    "mlp_seed_102_probability": "MLP (Seed 102)",
}

PREDICTOR_COLORS = {
    "constant_probability": "gray",
    "logistic_probability": "tab:orange",
    "mlp_seed_100_probability": "tab:blue",
    "mlp_seed_101_probability": "tab:green",
    "mlp_seed_102_probability": "tab:purple",
}


def calculate_metrics(labels, probabilities):
    """Calculate the four evaluation metrics."""

    return {
        "log_loss": float(
            log_loss(labels, probabilities, labels=[0, 1])
        ),
        "brier_score": float(
            brier_score_loss(labels, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(labels, probabilities)
        ),
        "average_precision": float(
            average_precision_score(labels, probabilities)
        ),
    }


def predict_mlp(model, features):
    """Generate booking probabilities in batches."""

    model.eval()
    probabilities = []

    with torch.inference_mode():
        for start in range(0, len(features), BATCH_SIZE):
            batch = features[start:start + BATCH_SIZE]
            logits = model(batch)
            batch_probabilities = torch.sigmoid(logits.double())

            probabilities.append(
                batch_probabilities.cpu().numpy()
            )

    return np.concatenate(probabilities)


def calculate_improvement(baseline_value, mlp_value, metric):
    """Calculate relative percentage improvement over a baseline."""

    if baseline_value == 0:
        return np.nan

    if metric in ["log_loss", "brier_score"]:
        return (baseline_value - mlp_value) / baseline_value * 100

    return (mlp_value - baseline_value) / baseline_value * 100


def plot_roc_curves(predictions, metrics):
    """Generate the combined ROC comparison figure."""

    labels = predictions[TARGET_COLUMN].to_numpy()

    fig, ax = plt.subplots(figsize=(9, 7))

    for column, name in PREDICTORS.items():
        probabilities = predictions[column].to_numpy()

        false_positive_rate, true_positive_rate, _ = roc_curve(
            labels, probabilities
        )

        auc = metrics[column]["roc_auc"]

        ax.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{name} (AUC = {auc:.4f})",
            color=PREDICTOR_COLORS[column],
            linewidth=3 if column == "mlp_seed_100_probability" else 1.8,
            linestyle="--" if column == "constant_probability" else "-",
        )

    ax.set_title("ROC Curves — Test Dataset")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_curve.png", dpi=300)
    plt.close(fig)


def plot_precision_recall_curves(predictions, metrics):
    """Generate the combined Precision-Recall comparison figure."""

    labels = predictions[TARGET_COLUMN].to_numpy()

    fig, ax = plt.subplots(figsize=(9, 7))

    for column, name in PREDICTORS.items():
        probabilities = predictions[column].to_numpy()

        precision, recall, _ = precision_recall_curve(
            labels, probabilities
        )

        ap = metrics[column]["average_precision"]

        # Represent the constant baseline using the test booking rate.
        if column == "constant_probability":
            recall = [0, 1]
            precision = [labels.mean(), labels.mean()]

        ax.step(
            recall,
            precision,
            where="post",
            label=f"{name} (AP = {ap:.4f})",
            color=PREDICTOR_COLORS[column],
            linewidth=3 if column == "mlp_seed_100_probability" else 1.8,
            linestyle="--" if column == "constant_probability" else "-",
        )

    ax.set_title("Precision-Recall Curves — Test Dataset")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "precision_recall_curve.png", dpi=300)
    plt.close(fig)


def main():

    # 1. Load the datasets and preprocessing configuration.

    train_path = DATA_DIR / "train.parquet"
    test_path = DATA_DIR / "test.parquet"
    preprocessing_path = DATA_DIR / "preprocessing_config.json"

    train_labels = pd.read_parquet(
        train_path,
        columns=[TARGET_COLUMN],
    )

    test = pd.read_parquet(test_path)

    with open(preprocessing_path) as file:
        preprocessing_config = json.load(file)

    model_features = preprocessing_config["model_features"]

    expected_columns = (
        IDENTIFYING_COLUMNS
        + model_features
        + [TARGET_COLUMN]
    )

    assert test.columns.tolist() == expected_columns
    assert not test.duplicated(IDENTIFYING_COLUMNS).any()
    assert train_labels[TARGET_COLUMN].isin([0, 1]).all()
    assert test[TARGET_COLUMN].isin([0, 1]).all()

    test_features = test[model_features].to_numpy(
        dtype=np.float32,
        copy=True,
    )
    test_labels = test[TARGET_COLUMN].to_numpy()

    assert np.isfinite(test_features).all()
    assert len(np.unique(test_labels)) == 2

    device = torch.device("cpu")

    test_tensor = torch.from_numpy(test_features).to(device)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Evaluation device: {device}")
    print(f"Training records: {len(train_labels):,}")
    print(f"Test records: {len(test):,}")
    print(f"Model input features: {len(model_features)}")
    print(f"Test booking rate: {test_labels.mean():.4%}")


    # 2. Load the Logistic Regression model and three MLP checkpoints.

    logistic_path = (
        RESULTS_DIR / "baseline" / "logistic" / "model.pkl"
    )

    logistic_config_path = logistic_path.parent / "config.json"

    with open(logistic_config_path) as file:
        logistic_config = json.load(file)

    assert logistic_config["model_features"] == model_features

    # Load only the trusted model artifact produced by our training script.
    with open(logistic_path, "rb") as file:
        logistic_model = pickle.load(file)

    assert logistic_model.n_features_in_ == len(model_features)
    assert logistic_model.classes_.tolist() == [0, 1]

    mlp_models = {}
    checkpoint_paths = {}

    for seed in MLP_SEEDS:
        checkpoint_path = (
            RESULTS_DIR / "training" / f"seed_{seed}" / "best.pt"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )

        config = checkpoint["config"]

        model = BookingModel(
            input_size=len(model_features),
            hidden_layers=config["hidden_layers"],
        ).to(device)

        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        mlp_models[seed] = model
        checkpoint_paths[seed] = checkpoint_path

        print(
            f"Loaded MLP seed {seed}: "
            f"best epoch {checkpoint['epoch']}"
        )


    # 3. Calculate the constant-probability baseline.

    training_booking_rate = float(
        train_labels[TARGET_COLUMN].mean()
    )

    print(
        f"Constant baseline probability: "
        f"{training_booking_rate:.6f}"
    )


    # 4. Generate test predictions for all five predictors.

    predictions = test[
        IDENTIFYING_COLUMNS + [TARGET_COLUMN]
    ].copy()

    predictions["constant_probability"] = training_booking_rate

    predictions["logistic_probability"] = (
        logistic_model.predict_proba(test_features)[:, 1]
    )

    for seed in MLP_SEEDS:
        predictions[f"mlp_seed_{seed}_probability"] = predict_mlp(
            mlp_models[seed],
            test_tensor,
        )

    for column in PREDICTORS:
        probabilities = predictions[column].to_numpy()

        assert np.isfinite(probabilities).all()
        assert ((probabilities >= 0) & (probabilities <= 1)).all()

    assert len(predictions) == len(test)
    assert predictions.shape[1] == 10

    print(f"Generated test predictions: {predictions.shape}")


    # 5. Calculate individual test metrics.

    predictor_metrics = {}

    for column in PREDICTORS:
        predictor_metrics[column] = calculate_metrics(
            test_labels,
            predictions[column].to_numpy(),
        )

    metric_rows = [
        {
            "model": "constant",
            "seed": None,
            **predictor_metrics["constant_probability"],
            "deployment_model": False,
        },
        {
            "model": "logistic",
            "seed": None,
            **predictor_metrics["logistic_probability"],
            "deployment_model": False,
        },
    ]

    for seed in MLP_SEEDS:
        metric_rows.append({
            "model": "mlp",
            "seed": seed,
            **predictor_metrics[f"mlp_seed_{seed}_probability"],
            "deployment_model": seed == DEPLOYMENT_SEED,
        })

    test_metrics = pd.DataFrame(metric_rows)
    test_metrics["seed"] = test_metrics["seed"].astype("Int64")

    print("\nIndividual test metrics:")
    print(test_metrics.to_string(index=False))


    # 6. Calculate aggregated MLP test metrics.

    mlp_metrics = test_metrics[test_metrics["model"] == "mlp"]

    summary_rows = []

    for metric in METRIC_NAMES:
        summary_rows.append({
            "metric": metric,
            "mean": float(mlp_metrics[metric].mean()),
            "std": float(mlp_metrics[metric].std(ddof=0)),
        })

    mlp_summary = pd.DataFrame(summary_rows)

    print("\nAggregated MLP test metrics:")
    print(mlp_summary.to_string(index=False))


    # 7. Calculate relative improvements over both baselines.

    comparison_rows = []

    for metric in METRIC_NAMES:
        constant_value = predictor_metrics[
            "constant_probability"
        ][metric]

        logistic_value = predictor_metrics[
            "logistic_probability"
        ][metric]

        mlp_value = predictor_metrics[
            f"mlp_seed_{DEPLOYMENT_SEED}_probability"
        ][metric]

        comparison_rows.append({
            "metric": metric,
            "constant_baseline": constant_value,
            "logistic_baseline": logistic_value,
            "selected_mlp": mlp_value,
            "improvement_over_constant_pct": calculate_improvement(
                constant_value, mlp_value, metric
            ),
            "improvement_over_logistic_pct": calculate_improvement(
                logistic_value, mlp_value, metric
            ),
        })

    baseline_comparison = pd.DataFrame(comparison_rows)

    print("\nBaseline comparison:")
    print(baseline_comparison.to_string(index=False))


    # 8. Generate ROC and Precision-Recall curves.

    plot_roc_curves(predictions, predictor_metrics)

    plot_precision_recall_curves(
        predictions,
        predictor_metrics,
    )


    # 9. Save the evaluation configuration and results.

    evaluation_config = {
        "inputs": {
            "datasets": {
                "train": {
                    "path": str(train_path),
                    "sha256": calculate_file_hash(train_path),
                    "num_records": len(train_labels),
                },
                "test": {
                    "path": str(test_path),
                    "sha256": calculate_file_hash(test_path),
                    "num_records": len(test),
                },
            },
            "preprocessing_config": {
                "path": str(preprocessing_path),
                "sha256": calculate_file_hash(preprocessing_path),
            },
            "models": {
                "logistic": {
                    "path": str(logistic_path),
                    "sha256": calculate_file_hash(logistic_path),
                    "config_path": str(logistic_config_path),
                    "config_sha256": calculate_file_hash(
                        logistic_config_path
                    ),
                },
                **{
                    f"mlp_seed_{seed}": {
                        "path": str(checkpoint_paths[seed]),
                        "sha256": calculate_file_hash(
                            checkpoint_paths[seed]
                        ),
                    }
                    for seed in MLP_SEEDS
                },
            },
        },
        "settings": {
            "predictors": list(PREDICTORS.keys()),
            "deployment_model": f"mlp_seed_{DEPLOYMENT_SEED}",
            "constant_probability": training_booking_rate,
            "evaluation_metrics": METRIC_NAMES,
            "primary_metric": "log_loss",
            "model_features": model_features,
            "target_column": TARGET_COLUMN,
            "batch_size": BATCH_SIZE,
            "device": str(device),
            "mlp_standard_deviation_ddof": 0,
        },
        "environment": {
            **get_environment(device),
            "matplotlib": matplotlib.__version__,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    predictions.to_parquet(
        OUTPUT_DIR / "test_predictions.parquet",
        index=False,
    )

    test_metrics.to_csv(
        OUTPUT_DIR / "test_metrics.csv",
        index=False,
    )

    mlp_summary.to_csv(
        OUTPUT_DIR / "mlp_test_summary.csv",
        index=False,
    )

    baseline_comparison.to_csv(
        OUTPUT_DIR / "baseline_comparison.csv",
        index=False,
    )

    with open(OUTPUT_DIR / "evaluation_config.json", "w") as file:
        json.dump(evaluation_config, file, indent=4)

    print("\nEvaluation artifacts saved:")
    print(OUTPUT_DIR / "evaluation_config.json")
    print(OUTPUT_DIR / "test_predictions.parquet")
    print(OUTPUT_DIR / "test_metrics.csv")
    print(OUTPUT_DIR / "mlp_test_summary.csv")
    print(OUTPUT_DIR / "baseline_comparison.csv")
    print(PLOTS_DIR / "roc_curve.png")
    print(PLOTS_DIR / "precision_recall_curve.png")

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()