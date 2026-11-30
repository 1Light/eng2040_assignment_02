import json
import shutil
from pathlib import Path

import torch

from training_utils import calculate_file_hash


# 1. Define the source and deployment paths.
SOURCE_DIR = Path("results/training/seed_100")
SOURCE_CHECKPOINT = SOURCE_DIR / "best.pt"
SOURCE_CONFIG = SOURCE_DIR / "config.json"
SOURCE_PREPROCESSING = Path("data/preprocessed/preprocessing_config.json")

MODEL_VERSION = "v1"
DEPLOYMENT_DIR = Path("models") / MODEL_VERSION

MODEL_PATH = DEPLOYMENT_DIR / "model.pt"
PREPROCESSING_PATH = DEPLOYMENT_DIR / "preprocessing_config.json"
CONFIG_PATH = DEPLOYMENT_DIR / "config.json"


def main():
    # 2. Load the selected training checkpoint and training configuration.
    checkpoint = torch.load(
        SOURCE_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    with SOURCE_CONFIG.open("r") as file:
        training_config = json.load(file)

    # 3. Load and verify the fitted preprocessing configuration.
    with SOURCE_PREPROCESSING.open("r") as file:
        preprocessing_config = json.load(file)

    model_features = preprocessing_config["model_features"]

    if model_features != training_config["model_features"]:
        raise ValueError("Training and preprocessing feature orders do not match.")

    if len(model_features) != training_config["input_size"]:
        raise ValueError("The number of model features does not match the model input size.")

    if calculate_file_hash(SOURCE_PREPROCESSING) != training_config["data_references"]["preprocessing_config"]["sha256"]:
        raise ValueError("The preprocessing configuration has changed since training.")

    # 4. Extract and save the trained model weights.
    DEPLOYMENT_DIR.mkdir(parents=True, exist_ok=False)

    torch.save(checkpoint["model_state_dict"], MODEL_PATH)

    # 5. Copy the fitted preprocessing configuration.
    shutil.copyfile(SOURCE_PREPROCESSING, PREPROCESSING_PATH)

    # 6. Calculate the deployment artifact hashes.
    model_hash = calculate_file_hash(MODEL_PATH)
    preprocessing_hash = calculate_file_hash(PREPROCESSING_PATH)

    # 7. Create and save the deployment configuration.
    deployment_config = {
        "model_version": MODEL_VERSION,
        "configuration_id": training_config["configuration_id"],
        "model": training_config["model"],
        "input_size": training_config["input_size"],
        "hidden_layers": training_config["hidden_layers"],
        "activation": training_config["activation"],
        "output_size": training_config["output_size"],
        "seed": training_config["seed"],
        "model_features": model_features,
        "target_column": training_config["target_column"],
        "source_checkpoint": {
            "path": str(SOURCE_CHECKPOINT),
            "sha256": calculate_file_hash(SOURCE_CHECKPOINT)
        },
        "source_config": {
            "path": str(SOURCE_CONFIG),
            "sha256": calculate_file_hash(SOURCE_CONFIG)
        },
        "data_references": training_config["data_references"],
        "deployment_artifacts": {
            "model": {
                "path": str(MODEL_PATH),
                "sha256": model_hash
            },
            "preprocessing": {
                "path": str(PREPROCESSING_PATH),
                "sha256": preprocessing_hash
            }
        }
    }

    with CONFIG_PATH.open("w") as file:
        json.dump(deployment_config, file, indent=4)

    # 8. Print the deployment summary.
    print("\nModel Deployment Summary")
    print("-" * 50)
    print(f"Model version: {MODEL_VERSION}")
    print(f"Configuration ID: {training_config['configuration_id']}")
    print(f"Training seed: {training_config['seed']}")
    print(f"Model: {training_config['model']}")
    print(f"Input features: {len(model_features)}")
    print(f"Hidden layers: {training_config['hidden_layers']}")
    print(f"Output size: {training_config['output_size']}")

    print("\nDeployment Artifacts")
    print(f"Model weights: {MODEL_PATH}")
    print(f"Preprocessing configuration: {PREPROCESSING_PATH}")
    print(f"Deployment configuration: {CONFIG_PATH}")

    print("\nModel SHA-256:")
    print(model_hash)

    print("\nPreprocessing SHA-256:")
    print(preprocessing_hash)

    print("\nModel deployment completed successfully.")


if __name__ == "__main__":
    main()