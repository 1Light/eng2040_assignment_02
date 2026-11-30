import os
import time
import pickle
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    log_loss,
    brier_score_loss,
    roc_auc_score,
    average_precision_score,
)

from training_utils import (
    load_training_data,
    get_environment,
    save_json,
)

import torch


def main():

    # Step 1: Load the training and validation datasets.
    (
        train_dataset,
        validation_dataset,
        model_features,
        data_references,
    ) = load_training_data()

    train_inputs, train_targets = train_dataset.tensors
    validation_inputs, validation_targets = validation_dataset.tensors

    train_inputs = train_inputs.numpy()
    train_targets = train_targets.numpy()

    validation_inputs = validation_inputs.numpy()
    validation_targets = validation_targets.numpy()

    # Step 2: Define and record the Logistic Regression configuration.
    output_dir = Path("results/baseline/logistic")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "model": "LogisticRegression",
        "input_size": len(model_features),
        "regularization": "L2",
        "C": 1.0,
        "solver": "lbfgs",
        "max_iter": 1000,
        "tolerance": 0.0001,
        "fit_intercept": True,
        "class_weight": None,
        "hyperparameter_tuning": False,
        "model_features": model_features,
        "target_column": "booked_within_7_days",
        "data_references": data_references,
        "environment": get_environment(torch.device("cpu")),
    }

    # Step 3: Initialize and train the Logistic Regression model.
    model = LogisticRegression(
        C=config["C"],
        solver=config["solver"],
        max_iter=config["max_iter"],
        tol=config["tolerance"],
        fit_intercept=config["fit_intercept"],
        class_weight=config["class_weight"],
    )

    print("\nLOGISTIC REGRESSION TRAINING")
    print("-" * 70)

    print(f"Training records: {len(train_inputs):,}")
    print(f"Validation records: {len(validation_inputs):,}")
    print(f"Model input features: {len(model_features)}")
    print(f"Regularization: {config['regularization']}")
    print(f"C: {config['C']}")
    print(f"Solver: {config['solver']}")
    print(f"Maximum iterations: {config['max_iter']}")
    print(f"Tolerance: {config['tolerance']}")
    print(f"Class weighting: {config['class_weight']}")
    print("Device: CPU")

    training_start = time.perf_counter()

    model.fit(train_inputs, train_targets)

    training_duration = time.perf_counter() - training_start

    # Step 4: Verify that optimization converged successfully.
    num_iterations = int(model.n_iter_.max())

    converged = num_iterations < config["max_iter"]

    assert converged, (
        "Logistic Regression reached the maximum iteration limit. "
        "Convergence needs further investigation."
    )

    # Verify that the model recognizes both booking classes.
    assert model.classes_.tolist() == [0, 1], (
        "Unexpected booking classes."
    )

    # Step 5: Calculate all four validation metrics.
    validation_probabilities = model.predict_proba(
        validation_inputs
    )[:, 1]

    validation_metrics = {
        "log_loss": float(
            log_loss(validation_targets, validation_probabilities)
        ),
        "brier_score": float(
            brier_score_loss(validation_targets, validation_probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(validation_targets, validation_probabilities)
        ),
        "average_precision": float(
            average_precision_score(
                validation_targets,
                validation_probabilities,
            )
        ),
    }

    # Construct the training summary.
    summary = {
        "model": "LogisticRegression",
        "num_iterations": num_iterations,
        "converged": converged,
        "training_duration_seconds": training_duration,
        "validation_metrics": validation_metrics,
    }

    # Step 6: Save the trained model, configuration and summary.
    model_path = output_dir / "model.pkl"
    temporary_model_path = output_dir / "model.pkl.tmp"

    with temporary_model_path.open("wb") as file:
        pickle.dump(model, file)

    os.replace(temporary_model_path, model_path)

    save_json(config, output_dir / "config.json")
    save_json(summary, output_dir / "summary.json")

    # Step 7: Report the training results.
    print("\nLOGISTIC REGRESSION TRAINING RESULTS")
    print("-" * 70)

    print(f"Converged: {converged}")
    print(f"Completed iterations: {num_iterations}")
    print(f"Training duration: {training_duration:.2f} seconds")

    print("\nValidation metrics:")

    for metric, value in validation_metrics.items():
        print(f"{metric}: {value:.6f}")

    print("\nSaved artifacts:")
    print(f"Configuration: {output_dir / 'config.json'}")
    print(f"Trained model: {model_path}")
    print(f"Training summary: {output_dir / 'summary.json'}")

    print("\nLogistic Regression training completed successfully.")


if __name__ == "__main__":
    main()