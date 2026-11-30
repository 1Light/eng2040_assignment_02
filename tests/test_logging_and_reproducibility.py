import json
import math
import re
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID

import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient

from inference.api import create_app

from inference.predict_booking_probability import (
    MODEL_FEATURES,
    LISTING_FEATURES,
    MODEL_PATH,
    PREPROCESSING_PATH,
    CONFIG_PATH
)

from inference.recommend_price import InsufficientPricingDataError

from scripts.model import BookingModel
from scripts.preprocess_data import apply_preprocessing
from scripts.training_utils import calculate_file_hash


# 1. Define valid request inputs and numerical tolerance.
LISTING_ID = "L0006"
SNAPSHOT_DATE = "2026-11-01"
NIGHT = "2026-11-20"
RATE_EUR = 130.0
MODEL_VERSION = "v1"
TOLERANCE = 1e-6

ROOT = Path(__file__).resolve().parents[1]

PREDICTION_ENDPOINT = "/v1/predict-booking-probability"
RECOMMENDATION_ENDPOINT = "/v1/recommend-price"
ASSESSMENT_ENDPOINT = "/v1/assess-risk"

VALID_PREDICTION_REQUEST = {
    "listing_id": LISTING_ID,
    "night": NIGHT,
    "snapshot_date": SNAPSHOT_DATE,
    "rate_eur": RATE_EUR
}

VALID_RECOMMENDATION_REQUEST = {
    "listing_id": LISTING_ID,
    "night": NIGHT,
    "snapshot_date": SNAPSHOT_DATE
}

VALID_ASSESSMENT_REQUEST = {
    "listing_id": LISTING_ID,
    "snapshot_date": SNAPSHOT_DATE
}

EXPECTED_REFERENCE_PATHS = {
    "model": "models/v1/model.pt",
    "preprocessing": "models/v1/preprocessing_config.json",
    "listings": "data/cleaned/listings.parquet",
    "snapshots": "data/cleaned/snapshots.parquet",
    "raw_snapshots": "data/raw/snapshots.parquet"
}

COMMON_FIELDS = {
    "request_id",
    "timestamp",
    "endpoint",
    "status",
    "http_status_code",
    "model_version",
    "duration_ms",
    "request",
    "response"
}


# 2. Read all recorded JSONL log entries.
def read_log_entries(log_path):
    with log_path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


# Retrieve the log entry associated with a specific request ID.
def get_log_entry(log_path, request_id):
    matching_entries = [
        entry
        for entry in read_log_entries(log_path)
        if entry["request_id"] == request_id
    ]

    assert len(matching_entries) == 1, (
        "Expected exactly one log entry for the request ID."
    )

    return matching_entries[0]


# Submit a successful request and retrieve its response and log entry.
def submit_successful_request(client, log_path, endpoint, request):
    response = client.post(endpoint, json=request)

    assert response.status_code == 200, response.text

    result = response.json()

    entry = get_log_entry(
        log_path,
        result["request_id"]
    )

    return result, entry


# Verify the expected file references and their recorded SHA-256 hashes.
def validate_references(entry, expected_reference_names, expected_hashes):
    references = entry["references"]

    assert set(references) == set(expected_reference_names), (
        "Incorrect recorded file references."
    )

    for name in expected_reference_names:
        reference = references[name]

        assert set(reference) == {
            "path", "sha256"
        }, "Incorrect file reference fields."

        assert reference["path"] == EXPECTED_REFERENCE_PATHS[name], (
            f"Incorrect recorded path for {name}."
        )

        assert reference["sha256"] == expected_hashes[name], (
            f"Incorrect recorded SHA-256 hash for {name}."
        )


# Verify the recorded candidate evaluation details.
def validate_candidate_details(candidates, candidate_count):
    assert len(candidates) == candidate_count
    assert 1 <= candidate_count <= 21

    candidate_prices = []

    for candidate in candidates:
        assert set(candidate) == {
            "rate_eur",
            "booking_probability",
            "expected_revenue_eur"
        }, "Incorrect candidate evaluation fields."

        price = candidate["rate_eur"]
        probability = candidate["booking_probability"]
        revenue = candidate["expected_revenue_eur"]

        assert math.isfinite(price)
        assert price > 0

        assert math.isfinite(probability)
        assert 0 <= probability <= 1

        assert math.isfinite(revenue)
        assert revenue >= 0

        assert math.isclose(
            revenue,
            price * probability,
            rel_tol=TOLERANCE,
            abs_tol=TOLERANCE
        ), "Incorrect recorded candidate expected revenue."

        candidate_prices.append(price)

    assert len(candidate_prices) == len(set(candidate_prices)), (
        "Duplicate candidate prices were recorded."
    )


# 3. Verify log creation, append behavior, request IDs and common fields.
def test_log_file_creation(client, log_path, expected_hashes):
    # The JSONL log file is created when a business POST request is processed and contains exactly one valid JSON record for that request.
    assert not log_path.exists(), (
        "The temporary log file already exists."
    )

    response = client.post(
        PREDICTION_ENDPOINT,
        json=VALID_PREDICTION_REQUEST
    )

    assert response.status_code == 200, response.text
    assert log_path.is_file(), "The JSONL log file was not created."

    entries = read_log_entries(log_path)

    assert len(entries) == 1, (
        "Expected exactly one recorded request."
    )

    assert isinstance(entries[0], dict), (
        "The recorded JSON value is not an object."
    )


def test_log_append_behavior(client, log_path, expected_hashes):
    # New API request log entries are appended to the JSONL file without overwriting or modifying previously recorded entries.
    previous_entries = read_log_entries(log_path)
    previous_content = log_path.read_bytes()

    response = client.post(
        PREDICTION_ENDPOINT,
        json=VALID_PREDICTION_REQUEST
    )

    assert response.status_code == 200, response.text

    updated_entries = read_log_entries(log_path)
    updated_content = log_path.read_bytes()

    assert len(updated_entries) == len(previous_entries) + 1

    assert updated_entries[:-1] == previous_entries, (
        "Previously recorded log entries were modified."
    )

    assert updated_content.startswith(previous_content), (
        "The previous log file content was overwritten."
    )

    assert (
        updated_entries[-1]["request_id"]
        == response.json()["request_id"]
    ), "The new request was not appended correctly."


def test_request_id_consistency(client, log_path, expected_hashes):
    # The UUID4 request ID recorded in each business POST request log matches the request ID returned in the corresponding API response.
    requests = [
        (PREDICTION_ENDPOINT, VALID_PREDICTION_REQUEST),
        (RECOMMENDATION_ENDPOINT, VALID_RECOMMENDATION_REQUEST),
        (ASSESSMENT_ENDPOINT, VALID_ASSESSMENT_REQUEST)
    ]

    request_ids = []

    for endpoint, request in requests:
        result, entry = submit_successful_request(
            client,
            log_path,
            endpoint,
            request
        )

        assert UUID(result["request_id"]).version == 4

        assert entry["request_id"] == result["request_id"], (
            "The recorded request ID does not match the API response."
        )

        assert entry["response"]["request_id"] == result["request_id"]

        request_ids.append(result["request_id"])

    assert len(request_ids) == len(set(request_ids)), (
        "Duplicate request IDs were generated."
    )


def test_common_logging_fields(client, log_path, expected_hashes):
    # All nine approved common logging fields are present for a successful business POST request and contain valid request metadata, processing duration, original inputs and the exact API response.
    result, entry = submit_successful_request(
        client,
        log_path,
        PREDICTION_ENDPOINT,
        VALID_PREDICTION_REQUEST
    )

    assert COMMON_FIELDS.issubset(entry), (
        "Required common logging fields are missing."
    )

    assert UUID(entry["request_id"]).version == 4

    # Verify the UTC request timestamp.
    assert entry["timestamp"].endswith("Z"), (
        "The recorded timestamp is not in UTC."
    )

    timestamp = datetime.fromisoformat(
        entry["timestamp"].replace("Z", "+00:00")
    )

    assert timestamp.utcoffset() == timedelta(0)

    assert entry["endpoint"] == PREDICTION_ENDPOINT
    assert entry["status"] == "success"
    assert entry["http_status_code"] == 200
    assert entry["model_version"] == MODEL_VERSION

    assert math.isfinite(entry["duration_ms"])
    assert entry["duration_ms"] >= 0

    assert entry["request"] == VALID_PREDICTION_REQUEST, (
        "The recorded request does not match the submitted inputs."
    )

    assert entry["response"] == result, (
        "The recorded response does not match the API response."
    )


# 4. Verify successful, partially successful and unsuccessful request logging.
def test_successful_request_logging(client, log_path, expected_hashes):
    # Successful prediction, price recommendation and risk assessment requests contain all required file references, original inference features and applicable pricing and rental night details.

    # Case A: Successful booking probability prediction.
    prediction, prediction_entry = submit_successful_request(
        client,
        log_path,
        PREDICTION_ENDPOINT,
        VALID_PREDICTION_REQUEST
    )

    assert prediction_entry["status"] == "success"
    assert prediction_entry["http_status_code"] == 200
    assert prediction_entry["request"] == VALID_PREDICTION_REQUEST
    assert prediction_entry["response"] == prediction

    validate_references(
        prediction_entry,
        ["model", "preprocessing", "listings"],
        expected_hashes
    )

    assert set(prediction_entry["inference_inputs"]) == set(
        MODEL_FEATURES
    ), "Incorrect original prediction features."

    assert prediction_entry["inference_inputs"]["rate_eur"] == RATE_EUR

    assert "pricing_details" not in prediction_entry
    assert "exception_details" not in prediction_entry

    # Case B: Successful individual price recommendation.
    recommendation, recommendation_entry = submit_successful_request(
        client,
        log_path,
        RECOMMENDATION_ENDPOINT,
        VALID_RECOMMENDATION_REQUEST
    )

    assert recommendation_entry["status"] == "success"
    assert recommendation_entry["http_status_code"] == 200
    assert recommendation_entry["request"] == VALID_RECOMMENDATION_REQUEST
    assert recommendation_entry["response"] == recommendation

    validate_references(
        recommendation_entry,
        ["model", "preprocessing", "listings", "snapshots"],
        expected_hashes
    )

    assert set(recommendation_entry["inference_inputs"]) == set(
        MODEL_FEATURES
    )

    assert (
        recommendation_entry["inference_inputs"]["rate_eur"]
        == recommendation["recommended_rate_eur"]
    ), "The recorded inference price is not the recommended price."

    pricing_details = recommendation_entry["pricing_details"]

    expected_pricing_fields = {
        "pricing_source",
        "number_of_valid_historical_rental_night_records",
        "number_of_distinct_listings_considered",
        "p10",
        "p90",
        "candidate_count",
        "candidates"
    }

    assert set(pricing_details) == expected_pricing_fields

    assert pricing_details[
        "number_of_valid_historical_rental_night_records"
    ] >= 30

    assert pricing_details[
        "number_of_distinct_listings_considered"
    ] >= 1

    assert 0 < pricing_details["p10"] <= pricing_details["p90"]

    validate_candidate_details(
        pricing_details["candidates"],
        pricing_details["candidate_count"]
    )

    assert "exception_details" not in recommendation_entry

    # Case C: Successful upcoming 60-night risk assessment.
    assessment, assessment_entry = submit_successful_request(
        client,
        log_path,
        ASSESSMENT_ENDPOINT,
        VALID_ASSESSMENT_REQUEST
    )

    assert assessment_entry["status"] == "success"
    assert assessment_entry["http_status_code"] == 200
    assert assessment_entry["request"] == VALID_ASSESSMENT_REQUEST
    assert assessment_entry["response"] == assessment

    validate_references(
        assessment_entry,
        [
            "model",
            "preprocessing",
            "listings",
            "snapshots",
            "raw_snapshots"
        ],
        expected_hashes
    )

    assert set(assessment_entry["listing_features"]) == set(
        LISTING_FEATURES
    ), "Incorrect recorded listing features."

    assessment_pricing_details = assessment_entry["pricing_details"]

    assert set(assessment_pricing_details) == (
        expected_pricing_fields - {"candidates"}
    ), "Incorrect shared risk assessment pricing details."

    rental_night_details = assessment_entry["rental_night_details"]

    assert len(rental_night_details) == assessment["nights_assessed"]

    calendar_features = set(MODEL_FEATURES) - set(
        LISTING_FEATURES
    ) - {"rate_eur"}

    for rental_night, recorded_night in zip(
        assessment["rental_nights"],
        rental_night_details
    ):
        # Verify that all user-facing rental night fields are preserved.
        for field, value in rental_night.items():
            assert recorded_night[field] == value

        # Verify the original calendar features.
        assert calendar_features.issubset(recorded_night)

        assert "recommended_expected_revenue_eur" in recorded_night

        validate_candidate_details(
            recorded_night["candidates"],
            assessment_pricing_details["candidate_count"]
        )

    assert "exception_details" not in assessment_entry


def test_partial_success_logging(client, log_path, expected_hashes):
    # Partially successful risk assessment requests are logged with status partial_success, HTTP 200, the ranked rental night details and the approved pricing_error object without unavailable recommendation fields.

    # Force only the historical pricing stage to fail.
    with patch.object(
        client.app.state.recommender,
        "generate_candidate_prices",
        side_effect=InsufficientPricingDataError(
            "Controlled insufficient historical pricing data."
        )
    ):
        result, entry = submit_successful_request(
            client,
            log_path,
            ASSESSMENT_ENDPOINT,
            VALID_ASSESSMENT_REQUEST
        )

    assert COMMON_FIELDS.issubset(entry)

    assert entry["status"] == "partial_success"
    assert entry["http_status_code"] == 200
    assert entry["endpoint"] == ASSESSMENT_ENDPOINT
    assert entry["model_version"] == MODEL_VERSION

    assert entry["request"] == VALID_ASSESSMENT_REQUEST
    assert entry["response"] == result

    expected_pricing_error = {
        "error_code": "INSUFFICIENT_PRICING_DATA",
        "message": (
            "We're unable to recommend a price for this listing because "
            "there isn't enough historical pricing data for this property "
            "or similar properties in the same country. You can still "
            "provide your own nightly price to estimate its booking "
            "probability."
        )
    }

    assert entry["response"]["pricing_error"] == expected_pricing_error

    validate_references(
        entry,
        [
            "model",
            "preprocessing",
            "listings",
            "snapshots",
            "raw_snapshots"
        ],
        expected_hashes
    )

    assert set(entry["listing_features"]) == set(LISTING_FEATURES)

    rental_night_details = entry["rental_night_details"]

    assert len(rental_night_details) == result["nights_assessed"]

    unavailable_fields = {
        "recommended_rate_eur",
        "booking_probability_at_recommended_rate",
        "recommended_expected_revenue_eur",
        "candidates"
    }

    for rental_night, recorded_night in zip(
        result["rental_nights"],
        rental_night_details
    ):
        assert unavailable_fields.isdisjoint(rental_night)
        assert unavailable_fields.isdisjoint(recorded_night)

        for field, value in rental_night.items():
            assert recorded_night[field] == value

    assert "pricing_details" not in entry
    assert "exception_details" not in entry


def test_failed_request_logging(client, log_path, expected_hashes):
    # Failed business POST requests are logged with status failed, the correct HTTP status code, approved error code and error message, original request and exact API response.
    invalid_request = {
        **VALID_PREDICTION_REQUEST,
        "rate_eur": -10.0
    }

    response = client.post(
        PREDICTION_ENDPOINT,
        json=invalid_request
    )

    assert response.status_code == 422, response.text

    result = response.json()
    entry = get_log_entry(log_path, result["request_id"])

    assert COMMON_FIELDS.issubset(entry)

    assert entry["status"] == "failed"
    assert entry["http_status_code"] == 422
    assert entry["endpoint"] == PREDICTION_ENDPOINT
    assert entry["model_version"] == MODEL_VERSION

    assert entry["request"] == invalid_request
    assert entry["response"] == result

    assert result["error_code"] == "INVALID_PRICE"

    expected_message = (
        "Please provide a finite numerical price greater than zero, "
        "in EUR, without currency symbols, currency codes or other "
        "text. For example, 100.50."
    )

    assert result["message"] == expected_message

    assert set(result) == {
        "request_id",
        "error_code",
        "message"
    }

    # Validation failed before any inference resources were used.
    assert "references" not in entry
    assert "inference_inputs" not in entry
    assert "pricing_details" not in entry
    assert "exception_details" not in entry


# 5. Verify unexpected exception logging.
def test_unexpected_exception_logging(client, log_path, expected_hashes):
    # Unexpected internal failures are logged with status failed, HTTP 500, INTERNAL_SERVER_ERROR and the actual exception type, exception message and stack trace without exposing exception details in the API response.
    controlled_message = "Controlled prediction failure for logging."

    with patch.object(
        client.app.state.predictor,
        "predict",
        side_effect=RuntimeError(controlled_message)
    ):
        response = client.post(
            PREDICTION_ENDPOINT,
            json=VALID_PREDICTION_REQUEST
        )

    assert response.status_code == 500, response.text

    result = response.json()
    entry = get_log_entry(log_path, result["request_id"])

    assert COMMON_FIELDS.issubset(entry)

    assert entry["status"] == "failed"
    assert entry["http_status_code"] == 500
    assert entry["endpoint"] == PREDICTION_ENDPOINT

    assert entry["request"] == VALID_PREDICTION_REQUEST
    assert entry["response"] == result

    assert result["error_code"] == "INTERNAL_SERVER_ERROR"

    assert result["message"] == (
        "An unexpected error occurred while processing your request. "
        "Please try again later."
    )

    assert set(result) == {
        "request_id",
        "error_code",
        "message"
    }

    exception_details = entry["exception_details"]

    assert set(exception_details) == {
        "exception_type",
        "exception_message",
        "stack_trace"
    }

    assert exception_details["exception_type"] == "RuntimeError"

    assert exception_details["exception_message"] == controlled_message

    stack_trace = exception_details["stack_trace"]

    assert isinstance(stack_trace, str)
    assert stack_trace.strip()
    assert "Traceback" in stack_trace
    assert "RuntimeError" in stack_trace
    assert controlled_message in stack_trace

    assert controlled_message not in json.dumps(result)

    validate_references(
        entry,
        ["model", "preprocessing", "listings"],
        expected_hashes
    )


# 6. Independently reproduce predictions using saved deployment artifacts.
def reproduce_booking_probabilities(original_features):
    # Load the fitted preprocessing and deployment configurations.
    with PREPROCESSING_PATH.open("r") as file:
        preprocessing_config = json.load(file)

    with CONFIG_PATH.open("r") as file:
        config = json.load(file)

    # Apply the original fitted preprocessing pipeline.
    preprocessed_features = apply_preprocessing(
        original_features,
        preprocessing_config
    )

    assert preprocessed_features.columns.tolist() == (
        config["model_features"]
    )

    # Reconstruct the deployed model from its saved architecture and weights.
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
    model.eval()

    model_inputs = torch.from_numpy(
        preprocessed_features.to_numpy(
            dtype=np.float32,
            copy=True
        )
    )

    # Independently calculate the booking probabilities.
    with torch.inference_mode():
        logits = model(model_inputs)
        probabilities = torch.sigmoid(logits)

    return probabilities.numpy()


def test_booking_probability_reproducibility(
    client,
    log_path,
    expected_hashes
):
    # The booking probability recorded in a successful prediction response can be reproduced using its 20 recorded original inference features, saved fitted preprocessing configuration and deployed model weights within absolute and relative numerical tolerances of 1e-6.
    result, entry = submit_successful_request(
        client,
        log_path,
        PREDICTION_ENDPOINT,
        VALID_PREDICTION_REQUEST
    )

    recorded_features = entry["inference_inputs"]

    assert set(recorded_features) == set(MODEL_FEATURES)

    # Reconstruct the original model input exclusively from recorded features.
    original_features = pd.DataFrame(
        [recorded_features],
        columns=MODEL_FEATURES
    )

    reproduced_probabilities = reproduce_booking_probabilities(
        original_features
    )

    assert reproduced_probabilities.shape == (1,)

    reproduced_probability = float(reproduced_probabilities[0])

    recorded_probability = entry["response"]["booking_probability"]

    assert math.isclose(
        reproduced_probability,
        recorded_probability,
        rel_tol=TOLERANCE,
        abs_tol=TOLERANCE
    ), (
        f"Reproduced probability {reproduced_probability} "
        f"does not match recorded probability {recorded_probability}."
    )

    assert recorded_probability == result["booking_probability"]


# 7. Independently reproduce the recommended price from recorded inputs.
def test_recommended_price_reproducibility(
    client,
    log_path,
    expected_hashes
):
    # The recommended nightly price can be reproduced exactly using the recorded original inference features and candidate prices, with reproduced candidate booking probabilities and expected revenues matching their recorded values within absolute and relative numerical tolerances of 1e-6.
    result, entry = submit_successful_request(
        client,
        log_path,
        RECOMMENDATION_ENDPOINT,
        VALID_RECOMMENDATION_REQUEST
    )

    recorded_features = entry["inference_inputs"]
    recorded_candidates = entry["pricing_details"]["candidates"]

    assert set(recorded_features) == set(MODEL_FEATURES)

    candidate_prices = np.array([
        candidate["rate_eur"]
        for candidate in recorded_candidates
    ])

    recorded_probabilities = np.array([
        candidate["booking_probability"]
        for candidate in recorded_candidates
    ])

    recorded_revenues = np.array([
        candidate["expected_revenue_eur"]
        for candidate in recorded_candidates
    ])

    # Reconstruct the original features for every recorded candidate price.
    candidate_features = []

    for price in candidate_prices:
        features = recorded_features.copy()
        features["rate_eur"] = float(price)

        candidate_features.append(features)

    original_features = pd.DataFrame(
        candidate_features,
        columns=MODEL_FEATURES
    )

    # Reproduce all candidate booking probabilities in one batch.
    reproduced_probabilities = reproduce_booking_probabilities(
        original_features
    )

    np.testing.assert_allclose(
        reproduced_probabilities,
        recorded_probabilities,
        rtol=TOLERANCE,
        atol=TOLERANCE
    )

    # Independently calculate expected revenue for every candidate.
    reproduced_revenues = (
        candidate_prices * reproduced_probabilities
    )

    np.testing.assert_allclose(
        reproduced_revenues,
        recorded_revenues,
        rtol=TOLERANCE,
        atol=TOLERANCE
    )

    # Independently select the highest-revenue price.
    # If revenues are identical, select the lower candidate price.
    best_index = max(
        range(len(candidate_prices)),
        key=lambda index: (
            reproduced_revenues[index],
            -candidate_prices[index]
        )
    )

    reproduced_price = float(candidate_prices[best_index])

    reproduced_probability = float(
        reproduced_probabilities[best_index]
    )

    reproduced_revenue = float(
        reproduced_revenues[best_index]
    )

    assert (
        reproduced_price
        == entry["response"]["recommended_rate_eur"]
        == result["recommended_rate_eur"]
    ), "The reproduced recommended price does not match."

    assert math.isclose(
        reproduced_probability,
        entry["response"]["booking_probability"],
        rel_tol=TOLERANCE,
        abs_tol=TOLERANCE
    ), "The reproduced recommended-price probability does not match."

    assert math.isclose(
        reproduced_revenue,
        entry["response"]["expected_revenue_eur"],
        rel_tol=TOLERANCE,
        abs_tol=TOLERANCE
    ), "The reproduced expected revenue does not match."


def main():
    # Define the ten approved tests using their expected-result descriptions.
    tests = [
        (
            "The JSONL log file is created when a business POST request is processed and contains exactly one valid JSON record for that request.",
            test_log_file_creation
        ),
        (
            "New API request log entries are appended to the JSONL file without overwriting or modifying previously recorded entries.",
            test_log_append_behavior
        ),
        (
            "The UUID4 request ID recorded in each business POST request log matches the request ID returned in the corresponding API response.",
            test_request_id_consistency
        ),
        (
            "All nine approved common logging fields are present for a successful business POST request and contain valid request metadata, processing duration, original inputs and the exact API response.",
            test_common_logging_fields
        ),
        (
            "Successful prediction, price recommendation and risk assessment requests contain all required file references, original inference features and applicable pricing and rental night details.",
            test_successful_request_logging
        ),
        (
            "Partially successful risk assessment requests are logged with status partial_success, HTTP 200, the ranked rental night details and the approved pricing_error object without unavailable recommendation fields.",
            test_partial_success_logging
        ),
        (
            "Failed business POST requests are logged with status failed, the correct HTTP status code, approved error code and error message, original request and exact API response.",
            test_failed_request_logging
        ),
        (
            "Unexpected internal failures are logged with status failed, HTTP 500, INTERNAL_SERVER_ERROR and the actual exception type, exception message and stack trace without exposing exception details in the API response.",
            test_unexpected_exception_logging
        ),
        (
            "The booking probability recorded in a successful prediction response can be reproduced using its 20 recorded original inference features, saved fitted preprocessing configuration and deployed model weights within absolute and relative numerical tolerances of 1e-6.",
            test_booking_probability_reproducibility
        ),
        (
            "The recommended nightly price can be reproduced exactly using the recorded original inference features and candidate prices, with reproduced candidate booking probabilities and expected revenues matching their recorded values within absolute and relative numerical tolerances of 1e-6.",
            test_recommended_price_reproducibility
        )
    ]

    passed = 0
    failed = 0

    print("\nLogging and Reproducibility Verification")
    print("-" * 50)

    # Independently calculate the expected file hashes once.
    expected_hashes = {
        name: calculate_file_hash(ROOT / path)
        for name, path in EXPECTED_REFERENCE_PATHS.items()
    }

    # 8. Initialize the API using a temporary log file and execute all tests.
    with TemporaryDirectory() as temporary_directory:
        log_path = Path(temporary_directory) / "requests.jsonl"

        app = create_app(log_path=log_path)

        with TestClient(app) as client:
            for test_name, test_function in tests:
                try:
                    test_function(
                        client,
                        log_path,
                        expected_hashes
                    )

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