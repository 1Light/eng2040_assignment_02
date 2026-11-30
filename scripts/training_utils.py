import os
import json
import time
import random
import hashlib
import platform
from copy import deepcopy
from pathlib import Path

# Configure deterministic CUDA matrix operations.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import sklearn
import torch

from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score,
    average_precision_score,
)

if __package__:
    from .model import BookingModel
else:
    from model import BookingModel


TARGET_COLUMN = "booked_within_7_days"

METRIC_NAMES = [
    "log_loss",
    "brier_score",
    "roc_auc",
    "average_precision",
]


# Step 1: Set random seeds and configure deterministic operations.
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(True)


# Step 2: Determine the training device.
def get_device():
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


# Calculate the SHA-256 hash of a file for data traceability.
def calculate_file_hash(path):
    file_hash = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            file_hash.update(chunk)

    return file_hash.hexdigest()


# Steps 3–4: Load training data, validation data and model input features.
def load_training_data():
    data_dir = Path("data/preprocessed")

    train_path = data_dir / "train.parquet"
    validation_path = data_dir / "validation.parquet"
    preprocessing_path = data_dir / "preprocessing_config.json"

    # Load the exact model input feature names and order.
    with preprocessing_path.open("r") as file:
        preprocessing_config = json.load(file)

    model_features = preprocessing_config["model_features"]

    assert len(model_features) == 67, (
        "Unexpected number of model input features."
    )

    assert len(set(model_features)) == 67, (
        "Duplicate model input feature names found."
    )

    # Load only the model input features and booking target.
    train = pd.read_parquet(
        train_path,
        columns=model_features + [TARGET_COLUMN],
    )

    validation = pd.read_parquet(
        validation_path,
        columns=model_features + [TARGET_COLUMN],
    )

    # Convert model inputs and booking targets into PyTorch tensors.
    train_inputs = torch.tensor(
        train[model_features].to_numpy(dtype=np.float32)
    )

    train_targets = torch.tensor(
        train[TARGET_COLUMN].to_numpy(dtype=np.float32)
    )

    validation_inputs = torch.tensor(
        validation[model_features].to_numpy(dtype=np.float32)
    )

    validation_targets = torch.tensor(
        validation[TARGET_COLUMN].to_numpy(dtype=np.float32)
    )

    # Verify model inputs and booking targets.
    for split, inputs, targets in [
        ("training", train_inputs, train_targets),
        ("validation", validation_inputs, validation_targets),
    ]:
        assert inputs.shape[1] == len(model_features), (
            f"Invalid input dimensions in the {split} dataset."
        )

        assert torch.isfinite(inputs).all().item(), (
            f"Missing or infinite inputs in the {split} dataset."
        )

        assert torch.all(
            (targets == 0) | (targets == 1)
        ).item(), f"Invalid booking targets in the {split} dataset."

        assert targets.unique().numel() == 2, (
            f"Both booking classes must exist in the {split} dataset."
        )

    # Construct PyTorch datasets.
    train_dataset = TensorDataset(
        train_inputs,
        train_targets,
    )

    validation_dataset = TensorDataset(
        validation_inputs,
        validation_targets,
    )

    # Record dataset paths and hashes for reproducibility.
    data_references = {
        "train": {
            "path": str(train_path),
            "sha256": calculate_file_hash(train_path),
            "num_records": len(train_dataset),
        },
        "validation": {
            "path": str(validation_path),
            "sha256": calculate_file_hash(validation_path),
            "num_records": len(validation_dataset),
        },
        "preprocessing_config": {
            "path": str(preprocessing_path),
            "sha256": calculate_file_hash(preprocessing_path),
        },
    }

    print(f"Training records: {len(train_dataset):,}")
    print(f"Validation records: {len(validation_dataset):,}")
    print(f"Model input features: {len(model_features)}")

    return (
        train_dataset,
        validation_dataset,
        model_features,
        data_references,
    )


# Step 5: Construct DataLoaders using a dedicated random generator.
def create_dataloaders(
    train_dataset,
    validation_dataset,
    batch_size,
    seed,
):
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    return train_loader, validation_loader, generator


# Step 6: Train the model for one epoch.
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()

    total_loss = 0.0
    total_records = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        # Clear gradients from the previous batch.
        optimizer.zero_grad()

        # Calculate predictions and training loss.
        logits = model(inputs)
        loss = criterion(logits, targets)

        # Calculate gradients and update model parameters.
        loss.backward()
        optimizer.step()

        # Accumulate loss according to the number of records.
        batch_size = targets.size(0)

        total_loss += loss.item() * batch_size
        total_records += batch_size

    return total_loss / total_records


# Step 7: Validate the model and calculate all four evaluation metrics.
@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_records = 0

    all_probabilities = []
    all_targets = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        # Calculate validation logits and loss.
        logits = model(inputs)
        loss = criterion(logits, targets)

        # Convert logits into booking probabilities.
        probabilities = torch.sigmoid(logits)

        # Accumulate validation loss.
        batch_size = targets.size(0)

        total_loss += loss.item() * batch_size
        total_records += batch_size

        # Collect probabilities and targets for dataset-level metrics.
        all_probabilities.append(probabilities.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    probabilities = np.concatenate(all_probabilities)
    targets = np.concatenate(all_targets)

    # Calculate metrics across the entire validation dataset.
    metrics = {
        "log_loss": float(total_loss / total_records),
        "brier_score": float(
            brier_score_loss(targets, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(targets, probabilities)
        ),
        "average_precision": float(
            average_precision_score(targets, probabilities)
        ),
    }

    assert all(np.isfinite(value) for value in metrics.values()), (
        "Non-finite validation metrics found."
    )

    return metrics


# Step 8: Save checkpoints and experiment files safely.
def save_checkpoint(checkpoint, path):
    path = Path(path)
    temporary_path = path.with_suffix(".pt.tmp")

    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


# Save a JSON file safely.
def save_json(data, path):
    path = Path(path)
    temporary_path = path.with_suffix(".json.tmp")

    with temporary_path.open("w") as file:
        json.dump(data, file, indent=4, allow_nan=False)

    os.replace(temporary_path, path)


# Save a CSV file safely.
def save_csv(dataframe, path):
    path = Path(path)
    temporary_path = path.with_suffix(".csv.tmp")

    dataframe.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


# Capture random generator states for training resumption.
def get_random_states(generator):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
        "dataloader": generator.get_state(),
    }


# Restore random generator states after an interruption.
def restore_random_states(states, generator):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])

    torch.set_rng_state(states["torch_cpu"])

    if states["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all(states["torch_cuda"])

    generator.set_state(states["dataloader"])


# Step 9: Update early stopping and determine whether training should stop.
def update_early_stopping(
    validation_log_loss,
    reference_loss,
    epochs_without_improvement,
    min_delta,
    patience,
):
    if reference_loss - validation_log_loss >= min_delta:
        reference_loss = validation_log_loss
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    should_stop = epochs_without_improvement >= patience

    return (
        reference_loss,
        epochs_without_improvement,
        should_stop,
    )


# Step 10: Load and verify an existing checkpoint for automatic resumption.
def load_checkpoint(path, config):
    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except Exception as error:
        raise RuntimeError(
            f"Unable to load checkpoint: {path}"
        ) from error

    required_fields = {
        "config",
        "epoch",
        "model_state_dict",
        "optimizer_state_dict",
        "validation_metrics",
        "best_validation_log_loss",
        "best_checkpoint",
        "early_stopping_state",
        "random_states",
        "history",
        "training_completed",
        "stopping_reason",
    }

    assert required_fields.issubset(checkpoint), (
        f"Missing required fields in checkpoint: {path}"
    )

    assert checkpoint["config"] == config, (
        f"Training configuration or data has changed: {path}"
    )

    assert checkpoint["epoch"] == len(checkpoint["history"]), (
        f"Checkpoint and training history are inconsistent: {path}"
    )

    assert isinstance(checkpoint["training_completed"], bool), (
        f"Invalid training completion status: {path}"
    )

    return checkpoint


# Step 11: Record the training hardware and software environment.
def get_environment(device):
    return {
        "platform": platform.platform(),
        "processor": platform.machine(),
        "python_version": platform.python_version(),
        "pytorch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None
        ),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "deterministic_algorithms": (
            torch.are_deterministic_algorithms_enabled()
        ),
        "cublas_workspace_config": (
            os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        ),
    }


# Record the configuration of an individual training run.
def create_run_config(
    configuration,
    seed,
    max_epochs,
    batch_size,
    patience,
    min_delta,
    model_features,
    data_references,
    device,
):
    return {
        "configuration_id": configuration["configuration_id"],
        "model": "MLP",
        "input_size": len(model_features),
        "hidden_layers": configuration["hidden_layers"],
        "activation": "ReLU",
        "output_size": 1,
        "optimizer": "AdamW",
        "learning_rate": configuration["learning_rate"],
        "weight_decay": configuration["weight_decay"],
        "loss_function": "BCEWithLogitsLoss",
        "class_weighting": False,
        "seed": seed,
        "max_epochs": max_epochs,
        "batch_size": batch_size,
        "early_stopping_patience": patience,
        "min_delta": min_delta,
        "num_workers": 0,
        "model_features": model_features,
        "target_column": TARGET_COLUMN,
        "data_references": data_references,
        "environment": get_environment(device),
    }


# Construct the summary of a completed training run.
def create_run_summary(checkpoint):
    best_checkpoint = checkpoint["best_checkpoint"]

    return {
        "configuration_id": checkpoint["config"]["configuration_id"],
        "seed": checkpoint["config"]["seed"],
        "best_epoch": best_checkpoint["epoch"],
        "total_epochs": checkpoint["epoch"],
        "stopping_reason": checkpoint["stopping_reason"],
        "training_duration_seconds": float(
            sum(
                record["epoch_duration_seconds"]
                for record in checkpoint["history"]
            )
        ),
        "best_validation_metrics": (
            best_checkpoint["validation_metrics"]
        ),
    }


# Synchronize saved experiment files with the latest checkpoint.
def synchronize_run_files(checkpoint, run_dir):
    save_csv(
        pd.DataFrame(checkpoint["history"]),
        run_dir / "history.csv",
    )

    save_checkpoint(
        checkpoint["best_checkpoint"],
        run_dir / "best.pt",
    )

    if checkpoint["training_completed"]:
        summary = create_run_summary(checkpoint)

        save_json(
            summary,
            run_dir / "summary.json",
        )


# Step 12: Execute the complete training procedure for an individual run.
def run_training(
    configuration,
    seed,
    train_dataset,
    validation_dataset,
    model_features,
    data_references,
    run_dir,
    max_epochs,
    batch_size=512,
    patience=10,
    min_delta=0.0001,
):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "config.json"
    latest_path = run_dir / "latest.pt"

    # Set the random seed and determine the training device.
    set_seed(seed)
    device = get_device()

    # Construct and record the training configuration.
    config = create_run_config(
        configuration=configuration,
        seed=seed,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        min_delta=min_delta,
        model_features=model_features,
        data_references=data_references,
        device=device,
    )

    print("\n" + "=" * 70)
    print(f"Configuration: {config['configuration_id']}")
    print(f"Seed: {seed}")
    print(f"Hidden layers: {config['hidden_layers']}")
    print(f"Learning rate: {config['learning_rate']}")
    print(f"Weight decay: {config['weight_decay']}")
    print(f"Maximum epochs: {max_epochs}")
    print(f"Device: {device}")
    print(f"Results directory: {run_dir}")
    print("=" * 70)

    # Check whether an existing configuration matches the current run.
    if config_path.exists():
        with config_path.open("r") as file:
            saved_config = json.load(file)

        assert saved_config == config, (
            f"Existing configuration does not match: {config_path}"
        )
    else:
        save_json(config, config_path)

    # Check whether training should start, resume or be skipped.
    checkpoint = None

    if latest_path.exists():
        checkpoint = load_checkpoint(latest_path, config)

        # Recover experiment files from the saved checkpoint.
        synchronize_run_files(checkpoint, run_dir)

        if checkpoint["training_completed"]:
            print("Training already completed. Skipping this run.")

            return create_run_summary(checkpoint)

    # Construct the DataLoaders.
    train_loader, validation_loader, generator = create_dataloaders(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        batch_size=batch_size,
        seed=seed,
    )

    # Initialize the model, loss function and optimizer.
    model = BookingModel(
        input_size=config["input_size"],
        hidden_layers=config["hidden_layers"],
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    # Initialize training history and early stopping state.
    start_epoch = 1
    history = []

    best_validation_log_loss = float("inf")
    best_checkpoint = None

    reference_loss = float("inf")
    epochs_without_improvement = 0

    # Restore the training state if an interrupted checkpoint exists.
    if checkpoint is not None:
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1
        history = checkpoint["history"]

        best_validation_log_loss = (
            checkpoint["best_validation_log_loss"]
        )

        best_checkpoint = checkpoint["best_checkpoint"]

        reference_loss = (
            checkpoint["early_stopping_state"]["reference_loss"]
        )

        epochs_without_improvement = (
            checkpoint["early_stopping_state"][
                "epochs_without_improvement"
            ]
        )

        restore_random_states(
            checkpoint["random_states"],
            generator,
        )

        print(f"Resuming training from epoch {start_epoch}.")

    else:
        print("Starting training from scratch.")

    # Execute training and validation for each epoch.
    for epoch in range(start_epoch, max_epochs + 1):
        epoch_start = time.perf_counter()

        train_log_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )

        validation_metrics = validate(
            model,
            validation_loader,
            criterion,
            device,
        )

        validation_log_loss = validation_metrics["log_loss"]

        # Update the early stopping state.
        (
            reference_loss,
            epochs_without_improvement,
            should_stop,
        ) = update_early_stopping(
            validation_log_loss=validation_log_loss,
            reference_loss=reference_loss,
            epochs_without_improvement=epochs_without_improvement,
            min_delta=min_delta,
            patience=patience,
        )

        early_stopping_state = {
            "reference_loss": reference_loss,
            "epochs_without_improvement": epochs_without_improvement,
        }

        # Determine whether the current epoch has the lowest validation loss.
        is_best = validation_log_loss < best_validation_log_loss

        if is_best:
            best_validation_log_loss = validation_log_loss

        # Construct the checkpoint for the current epoch.
        current_checkpoint = {
            "config": config,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_metrics": validation_metrics,
            "best_validation_log_loss": best_validation_log_loss,
            "early_stopping_state": early_stopping_state,
        }

        # Retain an independent copy of the best checkpoint.
        if is_best:
            best_checkpoint = deepcopy(current_checkpoint)

        # Record the epoch duration and metrics.
        epoch_duration = time.perf_counter() - epoch_start

        history.append({
            "epoch": epoch,
            "train_log_loss": train_log_loss,
            "validation_log_loss": validation_metrics["log_loss"],
            "validation_brier_score": validation_metrics["brier_score"],
            "validation_roc_auc": validation_metrics["roc_auc"],
            "validation_average_precision": (
                validation_metrics["average_precision"]
            ),
            "epoch_duration_seconds": epoch_duration,
        })

        # Determine whether training has completed.
        training_completed = should_stop or epoch == max_epochs

        if should_stop:
            stopping_reason = "early_stopping"
        elif epoch == max_epochs:
            stopping_reason = "maximum_epochs"
        else:
            stopping_reason = None

        # Construct the latest checkpoint for training resumption.
        latest_checkpoint = {
            **current_checkpoint,
            "best_checkpoint": best_checkpoint,
            "random_states": get_random_states(generator),
            "history": history,
            "training_completed": training_completed,
            "stopping_reason": stopping_reason,
        }

        # Save the latest checkpoint before updating other experiment files.
        save_checkpoint(
            latest_checkpoint,
            latest_path,
        )

        # Update the training history.
        save_csv(
            pd.DataFrame(history),
            run_dir / "history.csv",
        )

        # Update the best checkpoint whenever validation loss improves.
        if is_best:
            save_checkpoint(
                best_checkpoint,
                run_dir / "best.pt",
            )

        # Report the epoch results.
        best_marker = " | New best" if is_best else ""

        print(
            f"Epoch {epoch:03d}/{max_epochs} | "
            f"Train Log Loss: {train_log_loss:.6f} | "
            f"Validation Log Loss: {validation_metrics['log_loss']:.6f} | "
            f"Brier Score: {validation_metrics['brier_score']:.6f} | "
            f"ROC-AUC: {validation_metrics['roc_auc']:.6f} | "
            f"AP: {validation_metrics['average_precision']:.6f} | "
            f"Patience: {epochs_without_improvement}/{patience} | "
            f"Duration: {epoch_duration:.2f}s"
            f"{best_marker}",
            flush=True,
        )

        # Stop training when the stopping condition is reached.
        if training_completed:
            break

    # Save the completed training run summary.
    summary = create_run_summary(latest_checkpoint)

    save_json(
        summary,
        run_dir / "summary.json",
    )

    # Report the best checkpoint and final training results.
    print("\nTRAINING RUN COMPLETED")
    print("-" * 60)

    print(f"Configuration: {summary['configuration_id']}")
    print(f"Seed: {summary['seed']}")
    print(f"Total epochs: {summary['total_epochs']}")
    print(f"Best epoch: {summary['best_epoch']}")
    print(f"Stopping reason: {summary['stopping_reason']}")
    print(
        f"Training duration: "
        f"{summary['training_duration_seconds']:.2f} seconds"
    )

    print("\nBest checkpoint validation metrics:")

    for metric, value in summary["best_validation_metrics"].items():
        print(f"{metric}: {value:.6f}")

    print(f"\nResults saved to: {run_dir}")

    return summary