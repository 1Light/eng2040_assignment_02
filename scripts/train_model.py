import ast
from pathlib import Path

import pandas as pd

from training_utils import (
    METRIC_NAMES,
    load_training_data,
    run_training,
    save_csv,
)


def main():

    # Step 1: Load the selected hyperparameter configuration.
    tuning_summary_path = Path("results/tuning/tuning_summary.csv")

    if not tuning_summary_path.exists():
        raise FileNotFoundError(
            "Tuning summary not found. Complete hyperparameter tuning first."
        )

    tuning_summary = pd.read_csv(tuning_summary_path)

    assert tuning_summary.shape == (8, 14), (
        "Unexpected tuning summary dimensions."
    )

    assert tuning_summary["configuration_id"].is_unique, (
        "Duplicate hyperparameter configurations found."
    )

    assert (tuning_summary["num_seeds"] == 2).all(), (
        "Incomplete hyperparameter tuning results."
    )

    selected_configurations = tuning_summary[
        tuning_summary["selected"] == True
    ]

    assert len(selected_configurations) == 1, (
        "Exactly one hyperparameter configuration must be selected."
    )

    selected = selected_configurations.iloc[0]

    assert selected["mean_validation_log_loss"] == (
        tuning_summary["mean_validation_log_loss"].min()
    ), "The selected configuration does not have the lowest mean validation Log Loss."

    configuration = {
        "configuration_id": str(selected["configuration_id"]),
        "hidden_layers": ast.literal_eval(selected["hidden_layers"]),
        "learning_rate": float(selected["learning_rate"]),
        "weight_decay": float(selected["weight_decay"]),
    }

    # Step 2: Define the final training seeds.
    seeds = [100, 101, 102]

    # Step 3: Define the fixed training settings.
    max_epochs = 100
    batch_size = 512
    patience = 10
    min_delta = 0.0001

    output_dir = Path("results/training")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 4: Load the training and validation datasets.
    (
        train_dataset,
        validation_dataset,
        model_features,
        data_references,
    ) = load_training_data()

    # Record the tuning summary used for configuration selection.
    from training_utils import calculate_file_hash

    data_references["tuning_summary"] = {
        "path": str(tuning_summary_path),
        "sha256": calculate_file_hash(tuning_summary_path),
    }

    # Report the selected configuration and final training settings.
    print("\nFINAL MODEL TRAINING")
    print("-" * 70)

    print(f"Selected configuration: {configuration['configuration_id']}")
    print(f"Hidden layers: {configuration['hidden_layers']}")
    print(f"Learning rate: {configuration['learning_rate']}")
    print(f"Weight decay: {configuration['weight_decay']}")
    print(f"Seeds: {seeds}")
    print(f"Total training runs: {len(seeds)}")
    print(f"Maximum epochs per run: {max_epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Early stopping patience: {patience}")
    print(f"Minimum improvement: {min_delta}")
    print(f"Results directory: {output_dir}")

    training_results = []

    # Step 5: Execute the three final training runs.
    for run_number, seed in enumerate(seeds, start=1):

        run_dir = output_dir / f"seed_{seed}"

        print(f"\nFinal training run {run_number}/{len(seeds)}")

        # Start, resume or skip the run using the shared training procedure.
        summary = run_training(
            configuration=configuration,
            seed=seed,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            model_features=model_features,
            data_references=data_references,
            run_dir=run_dir,
            max_epochs=max_epochs,
            batch_size=batch_size,
            patience=patience,
            min_delta=min_delta,
        )

        # Step 6: Collect the best checkpoint's validation metrics.
        training_result = {
            "configuration_id": summary["configuration_id"],
            "seed": summary["seed"],
            "best_epoch": summary["best_epoch"],
            "total_epochs": summary["total_epochs"],
            "stopping_reason": summary["stopping_reason"],
            "training_duration_seconds": summary[
                "training_duration_seconds"
            ],
        }

        for metric in METRIC_NAMES:
            training_result[f"validation_{metric}"] = (
                summary["best_validation_metrics"][metric]
            )

        training_results.append(training_result)

    training_summary = pd.DataFrame(training_results)

    # Step 7: Select the deployment model with the lowest validation Log Loss.
    best_index = training_summary["validation_log_loss"].idxmin()

    training_summary["selected"] = False
    training_summary.loc[best_index, "selected"] = True

    # Verify that all final training runs are represented.
    assert training_summary.shape == (3, 11), (
        "Unexpected training summary dimensions."
    )

    assert training_summary["seed"].is_unique, (
        "Duplicate final training seeds found."
    )

    assert set(training_summary["seed"]) == set(seeds), (
        "Missing final training seeds."
    )

    assert training_summary["configuration_id"].nunique() == 1, (
        "Multiple hyperparameter configurations found during final training."
    )

    assert training_summary["selected"].sum() == 1, (
        "Exactly one deployment model must be selected."
    )

    # Verify that the selected deployment checkpoint exists.
    selected_model = training_summary.loc[best_index]
    selected_seed = int(selected_model["seed"])

    selected_checkpoint_path = (
        output_dir / f"seed_{selected_seed}" / "best.pt"
    )

    assert selected_checkpoint_path.is_file(), (
        "Selected deployment checkpoint not found."
    )

    # Step 8: Save the training summary and report the results.
    summary_path = output_dir / "training_summary.csv"

    save_csv(training_summary, summary_path)

    # Display all three models ranked by validation Log Loss.
    ranked_summary = training_summary.sort_values(
        "validation_log_loss"
    )

    display_columns = [
        "seed",
        "best_epoch",
        "total_epochs",
        "validation_log_loss",
        "validation_brier_score",
        "validation_roc_auc",
        "validation_average_precision",
        "selected",
    ]

    print("\nFINAL TRAINING RESULTS")
    print("-" * 70)

    print(
        ranked_summary[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    # Report the selected deployment model.
    print("\nSELECTED DEPLOYMENT MODEL")
    print("-" * 70)

    print(f"Configuration: {selected_model['configuration_id']}")
    print(f"Seed: {selected_seed}")
    print(f"Best epoch: {selected_model['best_epoch']}")
    print(f"Total epochs: {selected_model['total_epochs']}")
    print(f"Stopping reason: {selected_model['stopping_reason']}")

    print("\nBest checkpoint validation metrics:")

    for metric in METRIC_NAMES:
        value = selected_model[f"validation_{metric}"]
        print(f"{metric}: {value:.6f}")

    print(f"\nSelected checkpoint: {selected_checkpoint_path}")
    print(f"Total completed training runs: {len(training_results)}")
    print(f"Training summary saved to: {summary_path}")
    print("Final model training completed successfully.")


if __name__ == "__main__":
    main()