import json

import numpy as np
import pandas as pd
import torch

from inference.predict_booking_probability import (
    BookingPredictor,
    MODEL_FEATURES,
    MODEL_PATH,
    PREPROCESSING_PATH,
    CONFIG_PATH
)
from scripts.model import BookingModel
from scripts.preprocess_data import apply_preprocessing
from scripts.training_utils import calculate_file_hash


# Define the existing test data and evaluation paths.
TEST_DATA_PATH = "data/splits/test.parquet"
PREPROCESSED_TEST_PATH = "data/preprocessed/test.parquet"
TEST_PREDICTIONS_PATH = "results/evaluation/test_predictions.parquet"

SIGNATURE_PATH = CONFIG_PATH.parent / "signature.json"
ENVIRONMENT_PATH = CONFIG_PATH.parent / "environment.json"

SAMPLE_SIZE = 100
RANDOM_SEED = 42
TOLERANCE = 1e-6


def test_model_loading():
    # The deployed model weights in models/v1/model.pt are loaded successfully.
    with CONFIG_PATH.open("r") as file:
        config = json.load(file)

    model = BookingModel(
        input_size=config["input_size"],
        hidden_layers=config["hidden_layers"]
    )

    model_weights = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(model_weights)


def test_preprocessing_configuration_loading():
    # The fitted preprocessing configuration in models/v1/preprocessing_config.json is loaded successfully.
    with PREPROCESSING_PATH.open("r") as file:
        preprocessing_config = json.load(file)

    required_fields = [
        "imputation_medians",
        "categorical_categories",
        "individual_areas",
        "rare_areas",
        "numerical_means",
        "numerical_standard_deviations",
        "model_features"
    ]

    assert all(
        field in preprocessing_config for field in required_fields
    ), "Required preprocessing configuration fields are missing."


def test_model_configuration_loading():
    # The deployment configuration in models/v1/config.json is loaded successfully.
    with CONFIG_PATH.open("r") as file:
        config = json.load(file)

    assert config["model_version"] == "v1", "Incorrect model version."
    assert config["seed"] == 100, "Incorrect training seed."
    assert config["input_size"] == 67, "Incorrect model input size."
    assert config["hidden_layers"] == [128, 64, 32], (
        "Incorrect model architecture."
    )


def test_model_signature():
    # Verify that the model signature matches the deployed model
    # and fitted preprocessing configurations.
    with SIGNATURE_PATH.open("r") as file:
        signature = json.load(file)

    with CONFIG_PATH.open("r") as file:
        config = json.load(file)

    with PREPROCESSING_PATH.open("r") as file:
        preprocessing_config = json.load(file)

    assert signature["model_version"] == config["model_version"], (
        "Incorrect model version in the signature."
    )

    assert (
        signature["input"]["features"]
        == config["model_features"]
        == preprocessing_config["model_features"]
    ), "Model signature feature names or order do not match."

    assert signature["input"]["dtype"] == "float32", (
        "Incorrect input data type."
    )

    assert signature["input"]["shape"] == [None, config["input_size"]], (
        "Incorrect input shape."
    )

    assert signature["output"]["dtype"] == "float32", (
        "Incorrect output data type."
    )

    assert signature["output"]["shape"] == [None, config["output_size"]], (
        "Incorrect output shape."
    )

    assert signature["output"]["description"] == "Booking logit", (
        "Incorrect output description."
    )

    assert signature["output"]["transformation"] == "sigmoid", (
        "Incorrect output transformation."
    )

    assert signature["output"]["prediction"] == config["target_column"], (
        "Incorrect prediction target."
    )


def test_software_environment():
    # Verify that the deployment environment metadata contains
    # the required software and platform information.
    with ENVIRONMENT_PATH.open("r") as file:
        environment = json.load(file)

    required_fields = [
        "python_version",
        "operating_system",
        "operating_system_version",
        "machine_architecture",
        "python_implementation",
        "inference_device",
        "dependencies"
    ]

    assert all(
        field in environment and environment[field]
        for field in required_fields
    ), "Required environment metadata is missing."

    assert environment["inference_device"] == "cpu", (
        "Incorrect inference device."
    )

    required_dependencies = [
        "torch",
        "numpy",
        "pandas",
        "pyarrow",
        "fastapi",
        "pydantic",
        "uvicorn"
    ]

    assert all(
        isinstance(environment["dependencies"].get(package), str)
        and environment["dependencies"][package].strip()
        for package in required_dependencies
    ), "Required dependency versions are missing."


def test_artifact_integrity():
    # The SHA-256 hashes of the deployed model weights and fitted preprocessing configuration match those recorded in the deployment configuration.
    with CONFIG_PATH.open("r") as file:
        config = json.load(file)

    artifacts = config["deployment_artifacts"]

    assert calculate_file_hash(MODEL_PATH) == artifacts["model"]["sha256"], (
        "Model weights SHA-256 hash does not match."
    )

    assert (
        calculate_file_hash(PREPROCESSING_PATH)
        == artifacts["preprocessing"]["sha256"]
    ), "Preprocessing configuration SHA-256 hash does not match."


def test_feature_count_and_order(original_features, predictor):
    # The inference preprocessing pipeline transforms the 20 original input features into 67 model input features in the correct order.
    preprocessed_features = apply_preprocessing(
        original_features,
        predictor.preprocessing_config
    )

    assert original_features.shape == (SAMPLE_SIZE, 20), (
        "Incorrect original feature shape."
    )

    assert preprocessed_features.shape == (SAMPLE_SIZE, 67), (
        "Incorrect preprocessed feature shape."
    )

    assert (
        preprocessed_features.columns.tolist()
        == predictor.config["model_features"]
    ), "Preprocessed feature order does not match the model configuration."


def test_preprocessing_consistency(
    original_features,
    expected_preprocessed_features,
    predictor
):
    # The inference preprocessing pipeline produces the same feature values as the corresponding 100 existing preprocessed test records, within an absolute and relative numerical tolerance of 1e-6.
    preprocessed_features = apply_preprocessing(
        original_features,
        predictor.preprocessing_config
    )

    np.testing.assert_allclose(
        preprocessed_features.to_numpy(),
        expected_preprocessed_features.to_numpy(),
        rtol=TOLERANCE,
        atol=TOLERANCE
    )


def test_prediction_consistency(
    original_features,
    expected_probabilities,
    predictor
):
    # The deployed model produces the same booking probabilities as the original trained seed 100 model for the 100 selected test records, within an absolute and relative numerical tolerance of 1e-6.
    probabilities = predictor.predict(original_features)

    np.testing.assert_allclose(
        probabilities,
        expected_probabilities,
        rtol=TOLERANCE,
        atol=TOLERANCE
    )


def test_probability_validity(original_features, predictor):
    # All predicted booking probabilities are finite and between 0 and 1.
    probabilities = predictor.predict(original_features)

    assert probabilities.shape == (SAMPLE_SIZE,), (
        "Incorrect prediction shape."
    )

    assert np.isfinite(probabilities).all(), (
        "Non-finite booking probabilities found."
    )

    assert ((probabilities >= 0) & (probabilities <= 1)).all(), (
        "Booking probabilities outside the valid range found."
    )


def main():
    # Load the existing original features, preprocessed features and predictions.
    test_data = pd.read_parquet(TEST_DATA_PATH)
    preprocessed_test = pd.read_parquet(PREPROCESSED_TEST_PATH)
    test_predictions = pd.read_parquet(TEST_PREDICTIONS_PATH)

    # Verify that the three datasets contain corresponding test records.
    identification_columns = [
        "listing_id",
        "host_id",
        "snapshot_date",
        "night"
    ]

    assert len(test_data) == len(preprocessed_test) == len(test_predictions), (
        "The test datasets contain different numbers of records."
    )

    pd.testing.assert_frame_equal(
        test_data[identification_columns].reset_index(drop=True),
        test_predictions[identification_columns].reset_index(drop=True)
    )

    # Select the same 100 test records from all three datasets.
    sample_indices = test_data.sample(
        n=SAMPLE_SIZE,
        random_state=RANDOM_SEED
    ).index

    original_features = test_data.loc[
        sample_indices, MODEL_FEATURES
    ].copy()

    # Initialize the deployed predictor.
    predictor = BookingPredictor()

    expected_preprocessed_features = preprocessed_test.loc[
        sample_indices, predictor.config["model_features"]
    ].copy()

    expected_probabilities = test_predictions.loc[
        sample_indices, "mlp_seed_100_probability"
    ].to_numpy()

    # Define the ten tests using their expected-result descriptions.
    tests = [
        (
            "The deployed model weights in models/v1/model.pt are loaded successfully.",
            test_model_loading,
            ()
        ),
        (
            "The fitted preprocessing configuration in models/v1/preprocessing_config.json is loaded successfully.",
            test_preprocessing_configuration_loading,
            ()
        ),
        (
            "The deployment configuration in models/v1/config.json is loaded successfully.",
            test_model_configuration_loading,
            ()
        ),
        (
            "The model signature matches the deployed model and fitted preprocessing configurations.",
            test_model_signature,
            ()
        ),
        (
            "The software environment metadata contains the required platform information and dependency versions.",
            test_software_environment,
            ()
        ),
        (
            "The SHA-256 hashes of the deployed model weights and fitted preprocessing configuration match those recorded in the deployment configuration.",
            test_artifact_integrity,
            ()
        ),
        (
            "The inference preprocessing pipeline transforms the 20 original input features into 67 model input features in the correct order.",
            test_feature_count_and_order,
            (original_features, predictor)
        ),
        (
            "The inference preprocessing pipeline produces the same feature values as the corresponding 100 existing preprocessed test records, within an absolute and relative numerical tolerance of 1e-6.",
            test_preprocessing_consistency,
            (original_features, expected_preprocessed_features, predictor)
        ),
        (
            "The deployed model produces the same booking probabilities as the original trained seed 100 model for the 100 selected test records, within an absolute and relative numerical tolerance of 1e-6.",
            test_prediction_consistency,
            (original_features, expected_probabilities, predictor)
        ),
        (
            "All predicted booking probabilities are finite and between 0 and 1.",
            test_probability_validity,
            (original_features, predictor)
        )
    ]

    # Execute each test and report its result.
    passed = 0
    failed = 0

    print("\nModel and Preprocessing Verification")
    print("-" * 50)
    print(f"Model version: {predictor.model_version}")
    print(f"Number of sampled test records: {SAMPLE_SIZE}")
    print(f"Random seed: {RANDOM_SEED}\n")

    for test_name, test_function, arguments in tests:
        try:
            test_function(*arguments)
            print(f"[PASS] {test_name}")
            passed += 1

        except Exception as exception:
            print(f"[FAIL] {test_name}")
            print(f"       Reason: {exception}")
            failed += 1

    # Report the final testing summary.
    print("\nTesting Summary")
    print("-" * 50)
    print(f"Total tests: {len(tests)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()