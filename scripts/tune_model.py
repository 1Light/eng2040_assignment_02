import numpy as np
import pandas as pd

from pathlib import Path
from itertools import product

from training_utils import (
    METRIC_NAMES,
    load_training_data,
    run_training,
    save_csv,
)


def main():

    # Step 1: Define the eight approved hyperparameter configurations.
    hidden_layer_options = [
        [128, 64, 32],
        [64, 32],
    ]

    learning_rate_options = [
        0.001,
        0.0003,
    ]

    weight_decay_options = [
        0.0001,
        0.001,
    ]

    configurations = []

    for index, (hidden_layers, learning_rate, weight_decay) in enumerate(
        product(
            hidden_layer_options,
            learning_rate_options,
            weight_decay_options,
        ),
        start=1,
    ):
        configurations.append({
            "configuration_id": f"config_{index:02d}",
            "hidden_layers": hidden_layers,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
        })

    assert len(configurations) == 8, (
        "Unexpected number of hyperparameter configurations."
    )

    # Step 2: Define the hyperparameter tuning seeds.
    seeds = [42, 43]

    # Step 3: Define the fixed training settings.
    max_epochs = 50
    batch_size = 512
    patience = 10
    min_delta = 0.0001

    output_dir = Path("results/tuning")
    output_dir.mkdir(parents=True, exist_ok=True)

    total_runs = len(configurations) * len(seeds)

    # Step 4: Load the training and validation datasets.
    (
        train_dataset,
        validation_dataset,
        model_features,
        data_references,
    ) = load_training_data()

    # Report the hyperparameter tuning settings.
    print("\nHYPERPARAMETER TUNING")
    print("-" * 70)

    print(f"Configurations: {len(configurations)}")
    print(f"Seeds: {seeds}")
    print(f"Total training runs: {total_runs}")
    print(f"Maximum epochs per run: {max_epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Early stopping patience: {patience}")
    print(f"Minimum improvement: {min_delta}")
    print(f"Results directory: {output_dir}")

    tuning_results = []
    run_number = 0

    # Step 5: Execute all eight configurations using both random seeds.
    for configuration in configurations:
        configuration_id = configuration["configuration_id"]

        run_summaries = []

        for seed in seeds:
            run_number += 1

            run_dir = (
                output_dir
                / configuration_id
                / f"seed_{seed}"
            )

            print(f"\nTuning run {run_number}/{total_runs}")

            # Step 6: Start, resume or skip the run using the shared training procedure.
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

            # Step 7: Collect the best checkpoint's validation metrics.
            run_summaries.append(summary)

        assert len(run_summaries) == len(seeds), (
            f"Incomplete training runs for {configuration_id}."
        )

        # Step 8: Calculate the mean and standard deviation across both seeds.
        configuration_result = {
            "configuration_id": configuration_id,
            "hidden_layers": configuration["hidden_layers"],
            "learning_rate": configuration["learning_rate"],
            "weight_decay": configuration["weight_decay"],
            "num_seeds": len(seeds),
        }

        for metric in METRIC_NAMES:
            values = [
                summary["best_validation_metrics"][metric]
                for summary in run_summaries
            ]

            configuration_result[f"mean_validation_{metric}"] = float(
                np.mean(values)
            )

            configuration_result[f"std_validation_{metric}"] = float(
                np.std(values, ddof=0)
            )

        tuning_results.append(configuration_result)

        # Report the aggregated results of the completed configuration.
        print(f"\nCONFIGURATION COMPLETED: {configuration_id}")
        print("-" * 70)

        for metric in METRIC_NAMES:
            mean = configuration_result[f"mean_validation_{metric}"]
            std = configuration_result[f"std_validation_{metric}"]

            print(f"{metric}: {mean:.6f} ± {std:.6f}")

    tuning_summary = pd.DataFrame(tuning_results)

    # Step 9: Select the configuration with the lowest mean validation Log Loss.
    best_index = tuning_summary["mean_validation_log_loss"].idxmin()

    tuning_summary["selected"] = False
    tuning_summary.loc[best_index, "selected"] = True

    # Verify that all configurations and training runs are represented.
    assert tuning_summary.shape == (8, 14), (
        "Unexpected tuning summary dimensions."
    )

    assert tuning_summary["configuration_id"].is_unique, (
        "Duplicate hyperparameter configurations found."
    )

    assert (tuning_summary["num_seeds"] == 2).all(), (
        "Not all configurations contain two training seeds."
    )

    assert tuning_summary["selected"].sum() == 1, (
        "Exactly one hyperparameter configuration must be selected."
    )

    # Step 10: Save the tuning summary and report the results.
    summary_path = output_dir / "tuning_summary.csv"

    save_csv(tuning_summary, summary_path)

    # Display all configurations ranked by mean validation Log Loss.
    ranked_summary = tuning_summary.sort_values(
        "mean_validation_log_loss"
    )

    display_columns = [
        "configuration_id",
        "hidden_layers",
        "learning_rate",
        "weight_decay",
        "mean_validation_log_loss",
        "mean_validation_brier_score",
        "mean_validation_roc_auc",
        "mean_validation_average_precision",
        "selected",
    ]

    print("\nHYPERPARAMETER TUNING RESULTS")
    print("-" * 70)

    print(
        ranked_summary[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    # Report the selected hyperparameter configuration.
    selected = tuning_summary.loc[best_index]

    print("\nSELECTED HYPERPARAMETER CONFIGURATION")
    print("-" * 70)

    print(f"Configuration: {selected['configuration_id']}")
    print(f"Hidden layers: {selected['hidden_layers']}")
    print(f"Learning rate: {selected['learning_rate']}")
    print(f"Weight decay: {selected['weight_decay']}")

    print("\nValidation metrics across both seeds:")

    for metric in METRIC_NAMES:
        mean = selected[f"mean_validation_{metric}"]
        std = selected[f"std_validation_{metric}"]

        print(f"{metric}: {mean:.6f} ± {std:.6f}")

    print(f"\nTotal completed training runs: {run_number}")
    print(f"Tuning summary saved to: {summary_path}")
    print("Hyperparameter tuning completed successfully.")


if __name__ == "__main__":
    main()